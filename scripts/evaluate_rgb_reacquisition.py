#!/usr/bin/env python3
"""Compare fixed causal appearance reacquisition on frozen PointOdyssey RGB windows."""
from __future__ import annotations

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
from scripts.evaluate_tapvid_memory import predict_all

HORIZONS = (0, 2, 4, 8)


def global_fallback(frame, patch, predicted, age):
    if age < 8 or age % 6 != 2 or patch.std() < 6:
        return None
    peaks = []
    for size in (11, 13, 15):
        r = size // 2
        template = patch if size == 13 else cv2.resize(patch, (size, size), interpolation=cv2.INTER_LINEAR)
        scores = cv2.matchTemplate(frame, template, cv2.TM_CCOEFF_NORMED)
        for _ in range(2):
            _, score, _, (x, y) = cv2.minMaxLoc(scores)
            peaks.append((score, x+r, y+r))
            scores[max(0, y-4):y+5, max(0, x-4):x+5] = -1
    best, x, y = max(peaks)
    runner = max((s for s, u, v in peaks if max(abs(u-x), abs(v-y)) > 4), default=-1.)
    if best < .92 or best-runner < .07:
        return None
    if np.max(np.abs(np.array([x,y])-np.rint(predicted))) <= min(61,17+3*age):
        return None
    return np.array([x,y], dtype=np.float32)


def run_window(path, root):
    scene, start = path.stem.rsplit("-", 1)
    start = int(start)
    with np.load(path, allow_pickle=False) as a:
        cached, cached_occ, gt, valid, ann, tq = (a[k] for k in ("xy","occ","gt","valid","ann","tq"))
    n, length = ann.shape
    points = np.arange(n)
    query = np.stack((tq,gt[points,tq,1],gt[points,tq,0]), axis=1)
    events = [(j,t) for j,q in enumerate(tq) for t,_ in first_returns(ann[j],valid[j],q)]
    event_set = set(events)
    frames = [decode(root/scene/f"rgb_{t:05d}.jpg") for t in range(start,start+length)]
    elapsed, pairs = [], []
    for fallback in (None,global_fallback):
        st=perf_counter()
        pairs.append(predict_all(frames, query, None, "screen_hold", fallback=fallback))
        elapsed.append(perf_counter()-st)
    if any(not np.array_equal(x,y) for x,y in zip(pairs[0], (cached,cached_occ))):
        raise ValueError(f"Frozen baseline changed in {path.name}")
    tried = {}
    def audit(j, t, frame, patch, forecast, age, match):
        if (j,t) not in event_set:
            return
        x,y=np.rint(forecast).astype(int)
        u,v=np.rint(gt[j,t]).astype(int)
        r=min(61,17+3*age)
        if not (max(6,x-r)<=u<=min(frame.shape[1]-7,x+r) and max(6,y-r)<=v<=min(frame.shape[0]-7,y+r)):
            reason="outside_center_crop"
        elif patch.std()<6:
            reason="low_texture_template"
        else:
            target=frame[v-6:v+7,u-6:u+7]
            ncc=cv2.matchTemplate(target,patch,cv2.TM_CCOEFF_NORMED)[0,0]
            reason="weak_true_location" if ncc<.86 else "competing_peak_or_nearby_match"
        tried[(j,t)]=reason
    predict_all(frames, query, None, "screen_hold", audit=audit)
    hits = [(~occ)&ann&(np.linalg.norm(xy-gt,axis=-1)<=8) for xy,occ in pairs]
    diag = {}
    counts = np.zeros((len(HORIZONS),3), dtype=int)
    for j,t in events:
        for k,h in enumerate(HORIZONS):
            end=t+h+1
            if end<=length and ann[j,t:end].all():
                counts[k] += (1, hits[0][j,t:end].any(), hits[1][j,t:end].any())
        if not hits[0][j,t]:
            why=tried.get((j,t),"no_local_search")
            diag[why]=diag.get(why,0)+1
    hidden=valid&~ann&(np.arange(length)[None]>tq[:,None])
    return dict(scene=scene, counts=counts.tolist(),
                false_visible=[int(hidden.sum()),*[int((hidden&~occ).sum()) for _,occ in pairs]],
                summed_tracking_seconds=elapsed, baseline_missed_return_diagnostics=diag)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rgb",type=Path,required=True)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    cv2.setNumThreads(1)
    windows=sorted(args.cache.glob("*-[0-9]*.npz"))
    if not windows:
        p.error("No frozen evaluation windows found")
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(lambda f:run_window(f,args.rgb), windows))
    groups={s:[r for r in rows if r["scene"]==s] for s in sorted({r["scene"] for r in rows})}
    groups["combined"]=rows
    result={"horizons":HORIZONS,"output_order":["denominator","baseline","global_fallback"],"groups":{}}
    for group,members in groups.items():
        totals={k:np.sum([m[k] for m in members],axis=0).tolist()
                for k in ("counts","false_visible","summed_tracking_seconds")}
        diags=[m["baseline_missed_return_diagnostics"] for m in members]
        totals["baseline_missed_return_diagnostics"]={k:sum(d.get(k,0) for d in diags)
                        for k in sorted({k for d in diags for k in d})}
        result["groups"][group]={"windows":len(members),**totals}
    args.output.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
