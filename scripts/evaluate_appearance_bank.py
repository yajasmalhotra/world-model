#!/usr/bin/env python3
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_rgb_hidden_forecast import decode, first_returns
from scripts.evaluate_tapvid_memory import predict_all, load_tapvid_api
from scripts.point_appearance_bank import AppearanceBank

MODES = ("baseline", "ungated", "gated")
HORIZONS = (0, 2, 4, 8)


def run_clip(frames, query, gt, valid, ann, cached=None, scorer=None, score_occ=None):
    tq = query[:,0].astype(int)
    events = [(j,t,gap) for j,q in enumerate(tq) for t,gap in first_returns(ann[j],valid[j],q)]
    bins = [[(j,t,h) for j,t,_ in events if t+h<len(frames) and ann[j,t:t+h+1].all()]
            for h in HORIZONS]
    hidden = (~ann)&valid&(np.arange(ann.shape[1])[None]>tq[:,None])
    predictions = {}
    for mode in MODES:
        bank = None if mode=="baseline" else AppearanceBank(len(query),gated=mode=="gated")
        st = perf_counter()
        xy, occ = predict_all(frames,query,None,"screen_hold",memory=bank)
        elapsed = perf_counter()-st
        if mode=="baseline" and cached is not None and any(
                not np.array_equal(x,y) for x,y in zip((xy,occ),cached)):
            raise ValueError("Frozen baseline changed")
        correct = (~occ)&ann&(np.linalg.norm(xy-gt,axis=-1)<=8)
        hits = [sum(int(correct[j,t:t+h+1].any()) for j,t,h in candidates) for candidates in bins]
        row = dict(hits=hits,false_visible=int((hidden&~occ).sum()),seconds=elapsed,
                   writes=bank.writes if bank else 0,recoveries=bank.recoveries if bank else 0)
        if scorer:
            m=scorer(query[None],score_occ[None],gt[None],occ[None],xy[None],"first")
            row["average_jaccard"]=float(m["average_jaccard"][0])
        else:
            error = {h:[] for h in (1,4,8,16)}
            for j, end, gap in events:
                first = end-gap
                for h, errs in error.items():
                    if gap>=h:
                        errs.append(float(np.linalg.norm(xy[j,first-1]-gt[j,first+h-1])))
            row["open_loop_count"]=[len(v) for v in error.values()]
            row["open_loop_error_sum"]=[sum(v) for v in error.values()]
        predictions[mode]=row
    return dict(denominators=[len(b) for b in bins],hidden_frames=int(hidden.sum()),modes=predictions)


def point_job(path, root):
    scene, start = path.stem.rsplit("-",1)
    start = int(start)
    with np.load(path,allow_pickle=False) as a:
        xy,occ,gt,valid,ann,tq = (a[k] for k in ("xy","occ","gt","valid","ann","tq"))
    j = np.arange(len(tq))
    q = np.stack((tq,gt[j,tq,1],gt[j,tq,0]),axis=1)
    frames=[decode(root/scene/f"rgb_{t:05d}.jpg") for t in range(start,start+ann.shape[1])]
    return dict(group=scene, clip=path.stem, **run_clip(frames,q,gt,valid,ann,(xy,occ)))


def real_job(path, scorer):
    with np.load(path,allow_pickle=False) as a:
        frames,q,gt,ann_occ,xy,occ=(a[k] for k in ("frames","query","gt","gt_occ","xy","baseline_occ"))
    # Official RoboTAP occlusion labels may include leaving the frame.
    valid = np.ones_like(ann_occ,dtype=bool)
    return dict(group=path.parent.name,clip=path.stem,
                **run_clip(frames,q,gt,valid,~ann_occ,(xy,occ),scorer,ann_occ))


def summarize(rows):
    def sum_rows(values):
        return np.sum(list(values),axis=0).tolist()
    out=dict(clips=len(rows),denominators=sum_rows(r["denominators"] for r in rows),
             hidden_frames=sum(r["hidden_frames"] for r in rows),modes={})
    for mode in MODES:
        ms=[r["modes"][mode] for r in rows]
        out["modes"][mode]={k:sum_rows(m[k] for m in ms)
                            for k in ms[0] if k != "average_jaccard"}
        if "average_jaccard" in ms[0]:
            out["modes"][mode]["macro_average_jaccard"]=float(np.mean([m["average_jaccard"] for m in ms]))
        else:
            m=out["modes"][mode]
            m["open_loop_mean_error"]=[s/n if n else None for s,n in
                                      zip(m["open_loop_error_sum"],m["open_loop_count"])]
    return out


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--point-cache",type=Path)
    p.add_argument("--rgb",type=Path)
    p.add_argument("--robotap",type=Path)
    p.add_argument("--tapvid-scorer",type=Path)
    p.add_argument("--output",required=True,type=Path)
    args=p.parse_args()
    cv2.setNumThreads(1)
    if args.point_cache and args.rgb and not args.robotap:
        paths=sorted(args.point_cache.glob("*-[0-9]*.npz"))
        def job(f):
            return point_job(f,args.rgb)
    elif args.robotap and args.tapvid_scorer and not args.point_cache:
        _,scorer=load_tapvid_api(args.tapvid_scorer)
        paths=sorted(args.robotap.glob("*/*.npz"))
        def job(f):
            return real_job(f,scorer)
    else:
        p.error("Provide exactly one complete dataset input")
    if not paths:
        p.error("No evaluation inputs")
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(job,paths))
    groups={s:summarize([r for r in rows if r["group"]==s]) for s in sorted({r["group"] for r in rows})}
    result=dict(horizons=HORIZONS,open_loop_hidden_horizons=(1,4,8,16),
                groups=groups,aggregate=summarize(rows),rows=rows)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result["aggregate"],indent=2))


if __name__=="__main__":
    main()
