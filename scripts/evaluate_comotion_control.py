#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_tapvid_memory import flow

PREFIX = 8
GAP = 16


def select_support(tracks, accepted, target):
    delta = np.diff(tracks, axis=0)
    error = np.mean(np.linalg.norm(delta-np.diff(target,axis=0)[:,None,:],axis=-1),axis=0)
    sep = np.linalg.norm(tracks[-1]-target[-1],axis=-1)
    mask = accepted.all(axis=0)&(sep>=24)&(sep<=95)&(error<=.65)
    eligible = np.flatnonzero(mask)
    return eligible[np.argsort(error[eligible],kind="stable")[:12]]


def advance(belief, previous, current, valid):
    d = (current-previous)[valid]
    if len(d)<3:
        return belief.copy(), False
    med = np.median(d,axis=0)
    if np.median(np.linalg.norm(d-med,axis=1))>.8:
        return belief.copy(), False
    return belief+med, True


def forecast(frames, query):
    features = cv2.goodFeaturesToTrack(frames[0],120,.04,5)
    if features is None:
        raise ValueError("No features")
    points=np.vstack((features[:,0],query)).astype(np.float32)
    history = [points[:-1].copy()]
    reliable = [np.ones(len(points)-1,dtype=bool)]
    direct = [points[-1].copy()]
    for t in range(1,PREFIX):
        points, good = flow(frames[t-1],frames[t],points)
        if not good[-1]:
            raise ValueError("Controlled direct query lost during visible prefix")
        history.append(points[:-1].copy())
        reliable.append(good[:-1])
        direct.append(points[-1].copy())
    support = select_support(np.array(history),np.array(reliable),np.array(direct))
    if len(support)==0:
        support_points=np.empty((0,2),dtype=np.float32)
    else:
        support_points=points[support].copy()
    pos=direct[-1]
    positions=[]
    used=[]
    for t in range(PREFIX,len(frames)):
        moved,good=flow(frames[t-1],frames[t],support_points)
        pos,updated=advance(pos,support_points,moved,good)
        support_points=moved[good]
        positions.append(pos.copy())
        used.append(updated)
    return np.array(positions), np.array(used), direct[-1], support_points.shape[0]


def render(seed, association):
    rng=np.random.default_rng(seed)
    patches=rng.integers(38,238,(3,21,21),dtype=np.uint8)
    drift=int(rng.integers(2,4))
    bend=int(rng.integers(3,7))
    speed=int(rng.integers(2,4))
    post=[drift*min(i,bend)-speed*max(0,i-bend) for i in range(1,GAP+1)]
    offset=np.array([drift*(i-(PREFIX-1)) for i in range(PREFIX)]+post)
    frames=[]
    truth=[]
    for t, dx in enumerate(offset):
        frame=np.full((256,256),28,dtype=np.uint8)
        for j,(x,y) in enumerate(((128+dx,64),(128-dx,192),(128+association*dx,128))):
            if j!=2 or t<PREFIX:
                frame[y-10:y+11,x-10:x+11]=patches[j]
        if t>=PREFIX:
            frame[110:146,60:196]=62
            truth.append((128+association*dx,128))
        frames.append(frame)
    return frames,np.array([128+association*offset[0],128]),np.array(truth)


def run(pairs):
    score={k:[] for k in ("correct_support","swapped_support","screen_hold","pre_gap_velocity")}
    motion=0
    still=0
    cv2.setNumThreads(1)
    for seed in range(pairs):
        a,b=[render(seed,sign) for sign in (1,-1)]
        if not all(np.array_equal(f,g) for f,g in zip(a[0][PREFIX:],b[0][PREFIX:])):
            raise AssertionError("Matched post-occlusion pixels differ")
        results=[forecast(f,q) for f,q,_ in (a,b)]
        for i,(f,q,y) in enumerate((a,b)):
            guess,used,last,_=results[i]
            truncated=forecast(f[:PREFIX+8],q)[0]
            if not np.array_equal(guess[:8],truncated):
                raise AssertionError("Predictions depend on future frames")
            other,_,other_last,_=results[1-i]
            velocity=(last-q)/(PREFIX-1)
            constant=last+np.arange(1,GAP+1)[:,None]*velocity
            for key,p in zip(score,(guess,last+other-other_last,np.broadcast_to(last,y.shape),constant)):
                score[key].append(np.linalg.norm(p-y,axis=1))
            motion+=int(used.sum())
            still+=int(np.count_nonzero(np.linalg.norm(y-last,axis=-1)>1))
    return {"pairs":pairs,"cases":2*pairs,"resolution":256,"observed_prefix":PREFIX,
            "hidden_frames":GAP,"supported_updates":motion,"moving_point_frames":still,
            "means_px":{k:np.mean(v,axis=0).tolist() for k,v in score.items()},
            "future_frame_truncation_verified":True,"matched_post_gap_rgb_verified":True}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--pairs",type=int,default=32)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.pairs<1:
        p.error("At least one pair is required")
    result=run(args.pairs)
    args.output.write_text(json.dumps(result,indent=2)+"\n")
    print({k:round(v[7],3) for k,v in result["means_px"].items()})


if __name__=="__main__":
    main()
