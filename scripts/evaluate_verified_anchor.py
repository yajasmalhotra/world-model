#!/usr/bin/env python3
"""CPU anchor write experiment; visibility and direct proposals are frozen."""
import argparse
import json
from pathlib import Path
import re
import sys
from time import perf_counter

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import evaluate_natural_comotion as protocol

ORDER=("screen_hold","camera_hold","verified_write","write_matched_random","all_eligible")
CONTROL_TRIALS=16
VAL_SHA="ed3dcac39968c08a220a3bf31d566d7a528d3cb0b8081b263d692e11a652d4f3"
SIZE=13
GYY,GXX=np.indices((SIZE,SIZE),dtype=np.float32)-SIZE//2


def features(frame, points):
    x=(points[:,0,None,None]+GXX).reshape(-1,SIZE).astype(np.float32)
    y=(points[:,1,None,None]+GYY).reshape(-1,SIZE).astype(np.float32)
    values=cv2.remap(frame,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).reshape(-1,SIZE*SIZE).astype(np.float32)
    values-=values.mean(axis=1,keepdims=True)
    magnitude=np.linalg.norm(values,axis=1)
    return values/np.maximum(magnitude[:,None],1e-6),magnitude>=6*np.sqrt(SIZE*SIZE)


def inside(points,frame):
    return ((points[:,0]>=6)&(points[:,0]<frame.shape[1]-6)&
            (points[:,1]>=6)&(points[:,1]<frame.shape[0]-6))


def eligible_set(visible,last_visible,streak_before,step,textured_cur,textured_pre,within):
    ok=visible&last_visible&textured_cur&textured_pre&within&(step<=12)
    groups=np.where(streak_before<4,0,np.where(streak_before<9,1,2))*3
    groups+=np.where(step<=1,0,np.where(step<=4,1,2))
    return ok,groups


def verified(frames,query,direct,occ):
    n,length=occ.shape
    tquery=query[:,0].astype(int)
    goal=np.zeros((n,SIZE*SIZE),dtype=np.float32)
    ref_ok=np.zeros(n,dtype=bool)
    prev_features=np.zeros_like(goal)
    prev_texture=np.zeros(n,dtype=bool)
    last_visible=np.zeros(n,dtype=bool)
    streak=np.zeros(n,dtype=int)
    anchor=np.zeros((n,2),dtype=np.float32)
    last_write=np.full(n,-1,dtype=int)
    path=np.zeros_like(direct)
    stamp=np.full((n,length),-1,dtype=int)
    elig=np.zeros((n,length),dtype=bool)
    accept=np.zeros_like(elig)
    strata=np.full((n,length),-1,dtype=np.int8)
    for t,frame in enumerate(frames):
        visible=(~occ[:,t])&(tquery<=t)
        current=np.zeros_like(goal)
        texture=np.zeros(n,dtype=bool)
        shaped=visible&inside(direct[:,t],frame)
        if shaped.any():
            current[shaped],texture[shaped]=features(frame,direct[shaped,t])
        init=tquery==t
        goal[init]=current[init]
        ref_ok[init]=texture[init]
        anchor[init]=direct[init,t]
        last_write[init]=t
        if t:
            step=np.linalg.norm(direct[:,t]-direct[:,t-1],axis=-1)
            candidates,groups=eligible_set(visible,last_visible,streak,step,texture,prev_texture,shaped)
            base=(np.sum(current*goal,axis=1)>=.78)&(np.sum(prev_features*goal,axis=1)>=.78)
            temporal=np.sum(current*prev_features,axis=1)>=.88
            writes=candidates&base&temporal&ref_ok
            anchor[writes]=direct[writes,t]
            last_write[writes]=t
            elig[:,t]=candidates
            accept[:,t]=writes
            strata[candidates,t]=groups[candidates]
        path[:,t]=anchor
        stamp[:,t]=last_write
        prev_features=current
        prev_texture=texture
        last_visible=visible
        streak=np.where(visible,streak+1,0)
    return path,stamp,elig,accept,strata


def choose_placebo(eligible,accept,stratum,rng):
    write=np.zeros_like(eligible)
    for group in np.unique(stratum[eligible]):
        pool=np.flatnonzero(eligible&(stratum==group))
        size=int(accept[pool].sum())
        if size:
            write[rng.choice(pool,size=size,replace=False)]=True
    return write


def replay(direct,query,eligible,accept,strata,*,seed=None):
    n,length=eligible.shape
    tquery=query[:,0].astype(int)
    rng=np.random.default_rng(seed)
    anchor=np.zeros((n,2),dtype=np.float32)
    result=np.zeros_like(direct)
    stamp=np.full((n,length),-1,dtype=int)
    last_write=np.full(n,-1,dtype=int)
    for t in range(length):
        write=eligible[:,t] if seed is None else choose_placebo(eligible[:,t],accept[:,t],strata[:,t],rng)
        write=write|(t==tquery)
        anchor[write]=direct[write,t]
        last_write[write]=t
        stamp[:,t]=last_write
        result[:,t]=anchor
    return result,stamp


def camera_baseline(frames,direct,occ,query):
    estimate=direct.copy()
    tq=query[:,0].astype(int)
    for t in range(1,len(frames)):
        affine=protocol.camera_transform(frames[t-1],frames[t],t)
        missing=occ[:,t]&(tq<t)
        estimate[missing,t]=protocol.transform(estimate[missing,t-1],affine)
    return estimate


def visit(frames,query,target,valid,vis,cache=None,causal=False,audit=False):
    st=perf_counter()
    direct,occ=protocol.predict_all(frames,query,None,"screen_hold")
    base_s=perf_counter()-st
    if cache is not None and any(not np.array_equal(a,b) for a,b in zip((direct,occ),cache)):
        raise ValueError("Frozen direct outputs changed")
    st=perf_counter()
    predicted,stamp,eligible,accept,strata=verified(frames,query,direct,occ)
    model_s=perf_counter()-st
    if causal:
        n=len(frames)//2
        past,old_occ=protocol.predict_all(frames[:n],query,None,"screen_hold")
        early=verified(frames[:n],query,past,old_occ)
        for full,short in zip((predicted,stamp,eligible,accept,strata),early):
            np.testing.assert_array_equal(full[:,:n],short)
    def err(x,j,t):
        return np.linalg.norm(x[j,t]-target[j,t],axis=-1)
    cand=list(protocol.cases(vis,valid,query[:,0].astype(int)))
    row=dict(base_s=base_s,verify_s=model_s,cases=len(cand),candidates=int(eligible.sum()),writes=int(accept.sum()))
    if not cand:
        return row
    j,begin,t=np.array(cand).T
    cam=camera_baseline(frames,direct,occ,query)
    all_eligible,all_stamp=replay(direct,query,eligible,accept,strata)
    placebo=[replay(direct,query,eligible,accept,strata,seed=s) for s in range(CONTROL_TRIALS)]
    losses=np.stack([err(pos,j,t) for pos,_ in placebo])
    placebo_stamps=np.stack([written[j,t] for _,written in placebo])
    errors=np.array([err(direct,j,t),err(cam,j,t),err(predicted,j,t),losses.mean(0),err(all_eligible,j,t)])
    last=np.maximum.accumulate(np.where(~occ,np.arange(occ.shape[-1])[None],-1),axis=1)
    stale=t-last[j,t]>8
    onset=begin-1
    row.update(errors=errors.sum(axis=1,dtype=np.float64).tolist(),stale_n=int(stale.sum()),
               stale_errors=errors[:,stale].sum(axis=1,dtype=np.float64).tolist(),
               onset_direct=float(err(direct,j,onset).sum()),
               onset_verified=float(err(predicted,j,onset).sum()),
               control_errors=losses.sum(axis=1,dtype=np.float64).tolist(),
               h8_changed=int((np.linalg.norm(predicted[j,t]-direct[j,t],axis=-1)>1e-4).sum()),
               h8_age_sum=[int((t-last[j,t]).sum()),int((t-stamp[j,t]).sum()),
                           float((t[None]-placebo_stamps).mean(axis=0).sum()),int((t-all_stamp[j,t]).sum())],
               h8_old_query_only=int((stamp[j,t]==query[j,0]).sum()),
               h8_old_query_only_when_eligible=int(((stamp[j,t]==query[j,0])&np.maximum.accumulate(eligible,axis=1)[j,t]).sum()),
               stale_origin_age_sum=int((onset[stale]-last[j[stale],onset[stale]]).sum()))
    return row


def group_id(name):
    name=protocol.source_id(re.sub(r"_(?:ego|exo)centric$", "", name.lower()))
    stem=re.match(r"^(scene_[a-z]\d+|seminar_g\d+|r\d+|ani(?:ma)?\d+)(?:_|$)",name)
    if not stem:
        return name
    return stem[1].replace("anima","ani")


def select_groups(fresh,exclusions):
    grouped={}
    for n,size in sorted(fresh["scenes"].items()):
        if size==321 and group_id(n) not in exclusions:
            grouped.setdefault(group_id(n),n)
    keys=sorted(grouped,key=lambda k:protocol.stable_int("verified-anchor-heldout-v1:"+k))[:8]
    if len(keys)!=8:
        raise ValueError(f"Only {len(keys)} qualifying fresh normalized groups")
    return [(k,grouped[k]) for k in keys]


def summarize(rows):
    positive=[r for r in rows if r["cases"]]
    groups={}
    for source in sorted({r["source"] for r in positive}):
        rr=[r for r in positive if r["source"]==source]
        n=sum(r["cases"] for r in rr)
        groups[source]=dict(cases=n,macro=(np.sum([r["errors"] for r in rr],axis=0)/n).tolist(),
                            per_seed=(np.sum([r["control_errors"] for r in rr],axis=0)/n).tolist(),
                            onset_direct=sum(r["onset_direct"] for r in rr)/n,
                            onset_verified=sum(r["onset_verified"] for r in rr)/n,
                            h8_ages=(np.sum([r["h8_age_sum"] for r in rr],axis=0)/n).tolist())
    macro=np.mean([r["macro"] for r in groups.values()],axis=0)
    error_by_seed=np.mean([r["per_seed"] for r in groups.values()],axis=0)
    paired=np.array([g["macro"][0]-g["macro"][2] for g in groups.values()])
    ci=np.quantile(np.random.default_rng(190).choice(paired,(12000,len(paired)),replace=True).mean(1)/macro[0],[.025,.975])
    base_s=sum(r["base_s"] for r in rows)
    gate_s=sum(r["verify_s"] for r in rows)
    return dict(order=ORDER,source_count=len(groups),n=sum(r["cases"] for r in positive),groups=groups,
                source_macro=macro.tolist(),per_seed_source_macro=error_by_seed.tolist(),
                paired_source_bootstrap_improvement_vs_screen_hold=ci.tolist(),
                runtime_ratio=(base_s+gate_s)/base_s,
                h8_age_source_macro=np.mean([g["h8_ages"] for g in groups.values()],axis=0).tolist(),
                h8_age_order=["screen_hold","verified_write","write_matched_random","all_eligible"],
                pooled_counts={k:sum(r.get(k,0) for r in rows) for k in
                               ("candidates","writes","stale_n","h8_changed","stale_origin_age_sum",
                                "h8_old_query_only","h8_old_query_only_when_eligible")},
                rows=rows)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--fresh",type=Path)
    p.add_argument("--excluded-test-manifest",type=Path)
    p.add_argument("--dev-cache",type=Path)
    p.add_argument("--rgb",type=Path)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    cv2.setNumThreads(1)
    protocol.visit=visit
    rows=[]
    if args.fresh and args.excluded_test_manifest and not args.dev_cache:
        fresh=json.loads((args.fresh/"manifest.json").read_text())
        if fresh["sha256"]!=VAL_SHA or fresh["bytes"]!=20399261433:
            raise ValueError("Unexpected validation archive")
        excluded=json.loads(args.excluded_test_manifest.read_text())
        if excluded["sha256"]!="14b457a456035c11d0e8b5d5f96d658be1b97cbfbe0f266f6358f16eb4cffdea":
            raise ValueError("Unexpected excluded test archive")
        ex={group_id(s) for s in (*excluded["scenes"],"r4_new_f","scene_d78_0318_3rd")}
        for source,name in select_groups(fresh,ex):
            for offset in (0,160):
                stats=protocol.native_window(args.fresh/name,offset)
                rows.append(dict(source=source,scene=name,offset=offset,**stats))
                print(name,offset,stats["cases"],flush=True)
    elif args.dev_cache and args.rgb and not args.fresh:
        for f in sorted(args.dev_cache.glob("*-[0-9]*.npz")):
            scene,offset=f.stem.rsplit("-",1)
            if int(offset) not in (0,160):continue
            rows.append(dict(source=protocol.source_id(scene),scene=scene,offset=int(offset),
                             **protocol.cached_window(f,args.rgb)))
    else:
        p.error("Choose the verified validation archive with test exclusion, or development cache and RGB")
    result=summarize(rows)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print({k:v for k,v in result.items() if k not in ("rows","groups")},flush=True)


if __name__=="__main__":
    main()
