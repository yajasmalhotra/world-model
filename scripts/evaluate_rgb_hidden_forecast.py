from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_tapvid_memory import predict_all

SIZE=256
WINDOW=160
MAX_POINTS=72
PREFIX=8
TAU=12.
METHODS=("hold","constant_velocity","damped_velocity","gated_damped_velocity","raw_tracker_at_return")
BOUNDS=((1,8),(9,24),(25,10**9))


def prior_at(tracks, visible, point, t):
    past=np.flatnonzero(visible[point,:t])
    if not len(past):
        return None
    last=past[-1]
    if last==t-1 or last+1<PREFIX or not visible[point,last+1-PREFIX:last+1].all():
        return None
    history=tracks[point,last+1-PREFIX:last+1].astype(np.float64)
    dt=np.arange(1-PREFIX,1,dtype=np.float64)
    velocity=dt@(history-history[-1])/(dt@dt)
    h=t-last
    return np.stack([history[-1],history[-1]+h*velocity,
                     history[-1]-TAU*np.expm1(-h/TAU)*velocity])


def batch_priors(tracks, visible, points, times):
    n,t=visible.shape
    grid=np.arange(t)
    previous=np.maximum.accumulate(np.where(visible,grid[None],-1),axis=1)
    before=previous[points,times-1]
    bad=np.maximum.accumulate(np.where(~visible,grid[None],-1),axis=1)
    eligible=(before+1>=PREFIX)&(before<times-1)
    eligible &= before-bad[points,np.maximum(before,0)]>=PREFIX
    idx=np.flatnonzero(eligible)
    if not len(idx):
        return idx,np.empty((0,4,2))
    origin=before[idx]
    age=times[idx]-origin
    hist=tracks[points[idx,None],origin[:,None]+np.arange(1-PREFIX,1)].astype(np.float64)
    anchor=hist[:,-1]
    dt=np.arange(1-PREFIX,1,dtype=np.float64)
    velocity=np.einsum("p,epd->ed",dt,hist-anchor[:,None,:])/(dt@dt)
    damped=-TAU*np.expm1(-age[:,None]/TAU)
    steps=np.diff(hist,axis=1)
    median=np.median(steps,axis=1)
    speed=np.linalg.norm(median,axis=1)
    scatter=np.median(np.linalg.norm(steps-median[:,None,:],axis=2),axis=1)
    use=(age<=16)&(speed<=3)&(scatter<=np.maximum(.75,.75*speed))
    gated=damped*median*use[:,None]
    gated*=np.minimum(1.,12./np.maximum(np.linalg.norm(gated,axis=1),1e-9))[:,None]
    return idx,np.stack((anchor,anchor+age[:,None]*velocity,anchor+damped*velocity,anchor+gated),axis=1)


def first_returns(visible, valid, query):
    if not (len(valid)==len(visible) and 0<=query<len(visible)):
        raise ValueError("Invalid visibility or query")
    occluded=(~visible)&valid
    bounds=np.diff(np.r_[False,occluded,False].astype(np.int8))
    for begin,end in zip(np.flatnonzero(bounds==1),np.flatnonzero(bounds==-1)):
        if begin>query and end<len(visible) and visible[begin-1] and visible[end]:
            yield int(end),int(end-begin)


def decode(path):
    bgr=cv2.imread(str(path),cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Can't decode {path.name}")
    return cv2.cvtColor(cv2.resize(bgr,(SIZE,SIZE),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)


def extract_window(video_dir, name, gt, good, vis, offset, stop):
    keep=[]
    for j in np.flatnonzero(vis[offset:stop].any(axis=0)):
        ix=np.flatnonzero(vis[offset:stop,j])
        if ix[0]+PREFIX+1<stop-offset:
            keep.append((j,ix[0]))
    if not keep:
        return None
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256(f"rgb-forecast-v1:{name}:{offset}".encode()).digest()[:8],"big"))
    keep=np.array(keep)[np.sort(rng.choice(len(keep),min(MAX_POINTS,len(keep)),replace=False))]
    idx,tq=keep.T
    query=np.stack([tq,gt[offset+tq,idx,1],gt[offset+tq,idx,0]],axis=1)
    st=perf_counter()
    gray=[decode(video_dir/f"rgb_{t:05d}.jpg") for t in range(offset,stop)]
    decode_s=perf_counter()-st
    st=perf_counter()
    xy,occ=predict_all(gray,query,None,"screen_hold")
    track_s=perf_counter()-st
    actual=gt[offset:stop,idx].transpose(1,0,2)
    valid=good[offset:stop,idx].T
    ann=vis[offset:stop,idx].T
    return xy,occ,actual,valid,ann,tq,decode_s,track_s


def score_window(data):
    xy,occ,actual,valid,ann,tq,decode_s,track_s=data
    visible=(~occ)&np.isfinite(xy).all(-1)
    for j,t in enumerate(tq):
        visible[j,:t]=False
    candidates=[(j,t,gap) for j,q in enumerate(tq) for t,gap in first_returns(ann[j],valid[j],q)]
    events=[]
    forecast_s=0.
    if candidates:
        points,times,gaps=np.array(candidates).T
        start=perf_counter()
        ids,fc=batch_priors(xy,visible,points,times)
        forecast_s=perf_counter()-start
        j,t=points[ids],times[ids]
        err=np.linalg.norm(np.concatenate((fc,xy[j,t,None]),axis=1)-actual[j,t,None],axis=2)
        last_visible=np.maximum.accumulate(np.where(visible,np.arange(visible.shape[1])[None],-1),axis=1)
        ages=t-last_visible[j,t-1]
        events=np.column_stack((gaps[ids],visible[j,t],ages,err)).tolist()
    return {"annotated_returns":len(candidates),"eligible_returns":len(events),"point_queries":len(tq),
            "point_frames":int(xy.shape[0]*xy.shape[1]),"decode_s":decode_s,"track_s":track_s,
            "forecast_s":forecast_s,"events":events}


def scene(annotations, video_dir, name, cache):
    with np.load(annotations,allow_pickle=False) as p:
        shape=p["valids"].shape
        t,n=shape
        rng=np.random.default_rng(int.from_bytes(hashlib.sha256(f"rgb-source-v1:{name}".encode()).digest()[:8],"big"))
        idx=np.sort(rng.choice(n,min(n,768),replace=False))
        uv=p["trajs_2d"][:,idx].astype(np.float32)
        valid=p["valids"][:,idx]>.5
        vis=p["visibs"][:,idx]>.5
    first=min(video_dir.glob("rgb_*.jpg"))
    im=cv2.imread(str(first))
    h,w=im.shape[:2]
    uv*=np.array([SIZE/w,SIZE/h],dtype=np.float32)
    valid&=np.isfinite(uv).all(2)&(uv[:,:,0]>=1)&(uv[:,:,0]<SIZE-1)&(uv[:,:,1]>=1)&(uv[:,:,1]<SIZE-1)
    vis &= valid
    results=[]
    windows=list(range(0,t,WINDOW))
    for start in windows:
        stop=min(start+WINDOW,t)
        if stop-start<PREFIX+4:
            continue
        f=cache/f"{name}-{start}.npz"
        if f.exists():
            with np.load(f,allow_pickle=False) as a:
                arrays=[a[k] for k in ("xy","occ","gt","valid","ann","tq","decode_s","track_s")]
            data=tuple(arrays[:-2])+tuple(float(x) for x in arrays[-2:])
        else:
            data=extract_window(video_dir,name,uv,valid,vis,start,stop)
            if data is None:
                continue
            temp=f.with_suffix(".tmp.npz")
            np.savez_compressed(temp,**dict(zip(("xy","occ","gt","valid","ann","tq","decode_s","track_s"),data)))
            temp.replace(f)
        r=score_window(data)
        r["start"]=start
        results.append(r)
        print(name,start,r["point_queries"],r["annotated_returns"],r["eligible_returns"],flush=True)
    return {"scene":name,"frames":t,"sampled_annotation_tracks":len(idx),"windows":results}


def summarize(events):
    if not events:
        return {"events":0}
    a=np.array(events)
    errors=a[:,3:]
    return {"events":len(a),"already_visible_to_base_at_return":int(a[:,1].sum()),
            "last_track_age_frames_p50_p90":np.quantile(a[:,2],[.5,.9]).tolist(),
            "fraction_older_than_16":float((a[:,2]>16).mean()),
            "mean_px":dict(zip(METHODS,errors.mean(0).tolist())),
            "median_px":dict(zip(METHODS,np.median(errors,axis=0).tolist())),
            "within_8_px":dict(zip(METHODS,(errors<=8).mean(0).tolist()))}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("annotations",type=Path)
    p.add_argument("rgb",type=Path)
    p.add_argument("cache",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--scene",choices=("r4_new_f","scene_d78_0318_3rd"))
    args=p.parse_args()
    cv2.setNumThreads(1)
    args.cache.mkdir(parents=True,exist_ok=True)
    source=json.loads((args.annotations/"scene-index.json").read_text())
    scenes=[scene(args.annotations/m["annotations"],args.rgb/n,n,args.cache)
            for n,m in sorted(source.items()) if args.scene is None or args.scene == n]
    windows=[w for s in scenes for w in s["windows"]]
    rows=[e for w in windows for e in w["events"]]
    report={"protocol":{"image_size":SIZE,"window_frames":WINDOW,"max_points_per_window":MAX_POINTS,
                         "prefix_frames":PREFIX,"damping_tau_frames":TAU,
                         "gated_max_age":16,"gated_max_median_speed":3.,"gated_max_shift":12.,
                         "gated_scatter_rule":"median step scatter <= max(0.75 px, 0.75 * median speed)"},
            "scenes":len(scenes),"windows":len(windows),
            "by_gap":{f"{lo}-{hi if hi<10**9 else 'plus'}":summarize([e for e in rows if lo<=e[0]<=hi])
                      for lo,hi in BOUNDS},
            "all":summarize(rows),
            "by_scene":{s["scene"]:summarize([e for w in s["windows"] for e in w["events"]]) for s in scenes},
            "totals":{k:sum(w[k] for w in windows) for k in ("annotated_returns","eligible_returns","point_queries",
                       "point_frames","decode_s","track_s","forecast_s")}}
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":
    main()
