from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tarfile

import numpy as np
from PIL import Image

HORIZONS = (1, 4, 8, 16, 32, 64)
PAST = 8
TAU = 12.0
TRACK_LIMIT = 512
MOTION_FLOOR = 0.001
MODES = ("hold", "constant_velocity", "damped_velocity")


def forecast(past, horizon):
    if past.shape != (PAST, 3) or not np.isfinite(past).all():
        raise ValueError("Need precisely eight finite visible 3D observations")
    anchor = past[-1]
    t = np.arange(1-PAST, 1, dtype=np.float64)
    velocity = t @ (past-anchor) / (t @ t)
    h = np.asarray(horizon, dtype=np.float64)
    return np.stack((
        np.broadcast_to(anchor,(len(h),3)),
        anchor + h[:,None]*velocity,
        anchor - TAU*np.expm1(-h[:,None]/TAU)*velocity,
    )), float(np.linalg.norm(velocity))


def hidden_gaps(visible, in_frame):
    if visible.shape != in_frame.shape or visible.ndim != 1:
        raise ValueError("Need aligned 1D masks")
    hidden = in_frame & ~visible
    bounds = np.diff(np.r_[False,hidden,False].astype(np.int8))
    for begin, end in zip(np.flatnonzero(bounds == 1),np.flatnonzero(bounds == -1)):
        if (begin >= PAST and end < len(visible) and visible[begin-PAST:begin].all()
                and visible[end] and in_frame[end]):
            yield int(begin),int(end)


def unpack(archive, cache):
    cache.mkdir(parents=True, exist_ok=True)
    complete = cache / "scene-index.json"
    if complete.exists():
        return json.loads(complete.read_text())
    scenes = {}
    with tarfile.open(archive, mode="r|gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            p = PurePosixPath(member.name)
            if len(p.parts) < 3 or p.parts[0] != "sample" or any(n in {".","..","/"} for n in p.parts):
                continue
            scene = p.parts[1]
            if len(p.parts) == 3 and p.name in {"anno.npz","annot.npz"}:
                dest=cache/(scene+".npz")
                tmp=dest.with_suffix(".part")
                with tar.extractfile(member) as src,tmp.open("wb") as sink:
                    while data:=src.read(1024*1024):
                        sink.write(data)
                tmp.replace(dest)
                scenes.setdefault(scene,{})["annotations"] = dest.name
                scenes[scene]["archive_member"] = member.name
            elif len(p.parts) == 4 and p.parts[2] in {"rgbs","rgb"} and p.suffix.lower() in {".jpg",".png",".jpeg"}:
                meta=scenes.setdefault(scene,{})
                if "image_size" not in meta:
                    with Image.open(io.BytesIO(tar.extractfile(member).read())) as im:
                        meta["image_size"] = list(im.size)
    result = {k:v for k,v in scenes.items() if "annotations" in v}
    if not result or any("image_size" not in v for v in result.values()):
        raise ValueError("Missing sample annotations or RGB dimensions")
    complete.write_text(json.dumps(result,indent=2)+"\n")
    return result


def matrices(x, size, frames):
    x=np.asarray(x,dtype=np.float64)
    if x.shape == (size,size):
        return np.broadcast_to(x,(frames,size,size))
    if x.shape != (frames,size,size):
        raise ValueError(f"Unexpected camera array: {x.shape}")
    return x


def evaluate_scene(path, name, image_size):
    width,height=image_size
    with np.load(path,allow_pickle=False) as a:
        xyz_all=a["trajs_3d"]
        if xyz_all.ndim!=3 or xyz_all.shape[-1]!=3:
            raise ValueError("Unexpected world point shape")
        t,n,_=xyz_all.shape
        rng=np.random.default_rng(int.from_bytes(hashlib.sha256(f"po-hidden-v1:{name}".encode()).digest()[:8],"big"))
        idx=np.sort(rng.choice(n,min(n,TRACK_LIMIT),replace=False))
        xyz=xyz_all[:,idx].astype(np.float32)
        del xyz_all
        uv=a["trajs_2d"][:,idx]
        annotated_visible=a["visibs"][:,idx]>.5
        valid=a["valids"][:,idx]>.5
        e=matrices(a["extrinsics"],4,t)
        k=matrices(a["intrinsics"],3,t)
    pp=np.einsum("tij,tnj->tni",e[:,:3,:3],xyz)+e[:,:3,3][:,None,:]
    uvw=np.einsum("tij,tnj->tni",k,pp)
    with np.errstate(divide="ignore",invalid="ignore"):
        projected=uvw[...,:2]/uvw[...,2:]
    in_frame=(valid & np.isfinite(xyz).all(2) & np.isfinite(uv).all(2)
              & np.isfinite(projected).all(2) & (pp[...,2]>0)
              & (uv[...,0]>=1) & (uv[...,0]<width-1) & (uv[...,1]>=1) & (uv[...,1]<height-1))
    visible=annotated_visible & in_frame
    err=np.linalg.norm(uv[visible]-projected[visible],axis=1)
    if not len(err) or np.median(err)>2 or np.quantile(err,.95)>5:
        raise ValueError(f"Projected 3D labels do not align with 2D annotations for {name}")
    groups={group:{h:[] for h in HORIZONS} for group in ("all","moving_prefix")}
    track_groups={k:{h:set() for h in HORIZONS} for k in groups}
    for j in range(len(idx)):
        for start,end in hidden_gaps(visible[:,j],in_frame[:,j]):
            horizons=np.asarray([h for h in HORIZONS if h<=end-start])
            pred,speed=forecast(xyz[start-PAST:start,j],horizons)
            truth=xyz[start-1+horizons,j]
            error=np.linalg.norm(pred-truth[None],axis=2)
            for i,h in enumerate(horizons):
                groups["all"][h].append(error[:,i])
                track_groups["all"][h].add(j)
                if speed>=MOTION_FLOOR:
                    groups["moving_prefix"][h].append(error[:,i])
                    track_groups["moving_prefix"][h].add(j)
    def summarize(values, tracks):
        if not values:
            return {"events":0,"tracks":0}
        return {"events":len(values),"tracks":len(tracks),"mean":dict(zip(MODES,np.mean(values,axis=0).tolist()))}
    return {"scene":name,"frames":t,"tracks_total":n,"tracks_sampled":len(idx),
            "image_size":image_size,"projection_residual_p50_p95":np.quantile(err,[.5,.95]).tolist(),
            "groups":{group:{str(h):summarize(rows,track_groups[group][h]) for h,rows in entry.items()} for group,entry in groups.items()}}


def scene_average(rows):
    out={}
    for group in ("all","moving_prefix"):
        out[group]={}
        for h in HORIZONS:
            entries=[r["groups"][group][str(h)] for r in rows]
            entries=[r for r in entries if r["events"]]
            if not entries:
                out[group][str(h)]={"scenes":0,"events":0,"tracks":0}
                continue
            means={k:float(np.mean([r["mean"][k] for r in entries])) for k in MODES}
            out[group][str(h)]={"scenes":len(entries),"events":sum(r["events"] for r in entries),
                                "tracks":sum(r["tracks"] for r in entries),"mean":means}
    return out


def main():
    p=argparse.ArgumentParser(description="Privileged PointOdyssey diagnostic; not a benchmark/leaderboard score.")
    p.add_argument("archive",type=Path)
    p.add_argument("cache",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    index=unpack(args.archive,args.cache)
    rows=[]
    for n,entry in sorted(index.items()):
        row=evaluate_scene(args.cache/entry["annotations"],n,entry["image_size"])
        rows.append(row)
        print(n,row["frames"],row["tracks_sampled"],row["projection_residual_p50_p95"],flush=True)
    result={"protocol":{"horizons":HORIZONS,"prefix_frames":PAST,"damping_tau_frames":TAU,
                         "point_limit_per_scene":TRACK_LIMIT,"moving_prefix_min_world_units_per_frame":MOTION_FLOOR},
            "macro_by_scene":scene_average(rows),"scenes":rows}
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result["macro_by_scene"],indent=2),flush=True)


if __name__=="__main__":
    main()
