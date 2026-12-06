#!/usr/bin/env python3
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_rgb_hidden_forecast import decode
from scripts.evaluate_tapvid_memory import camera_transform, flow, predict_all, transform

HISTORY = 6
WINDOW = 160
MODES = ("screen_hold","camera_hold","correct_support","shuffled_support")


def stable_int(value):
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:8],"big")


def feature_step(previous, current, tracked, t, next_id):
    if tracked:
        idx = np.array(list(tracked))
        moved, good = flow(previous,current,np.array(list(tracked.values())))
        now = dict(zip(idx[good],moved[good]))
    else:
        now = {}
    if current is not None and t%8==0:
        mask = np.full_like(current,255)
        for x,y in now.values():
            cv2.circle(mask,(int(x),int(y)),4,0,-1)
        capacity = 160-len(now)
        if capacity>0:
            corners=cv2.goodFeaturesToTrack(current,capacity,.01,5,mask=mask)
            if corners is not None:
                for xy in corners[:,0]:
                    now[next_id]=xy
                    next_id+=1
    return now,next_id


def match_prefix(target, features_history, affines):
    ids = [k for k in features_history[-1] if all(k in d for d in features_history[:-1])]
    if not ids:
        return ()
    xy = np.array([[d[k] for k in ids] for d in features_history])
    a = np.array([b-transform(p,m) for p,b,m in zip(xy[:-1],xy[1:],affines)])
    expected = np.array([b-transform(p[None],m)[0] for p,b,m in zip(target[:-1],target[1:],affines)])
    err=np.mean(np.linalg.norm(a-expected[:,None,:],axis=-1),axis=0)
    dist=np.linalg.norm(xy[-1]-target[-1],axis=-1)
    candidates=np.flatnonzero((err<=.9)&(dist>=10)&(dist<=75))
    loss=err[candidates]+dist[candidates]*.004
    return tuple(ids[i] for i in candidates[np.argsort(loss,kind="stable")[:8]])


def support_shift(ids, old, new, affine, believed):
    kept=[k for k in ids if k in old and k in new]
    if len(kept)<3:
        return None
    prev=np.array([old[k] for k in kept])
    nxt=np.array([new[k] for k in kept])
    delta=nxt-transform(prev,affine)
    med=np.median(delta,axis=0)
    if (np.median(np.linalg.norm(delta-med,axis=-1))>1. or np.linalg.norm(med)>8.
            or np.min(np.linalg.norm(prev-believed,axis=-1))>90.):
        return None
    return med


def roll(frames, query, direct, occluded):
    n,length=occluded.shape
    tquery=query[:,0].astype(int)
    outputs=np.repeat(direct[None],3,axis=0)
    coverage=np.zeros((2,n,length),dtype=bool)
    ages=np.zeros((n,length),dtype=int)
    history=[]
    matrices=[]
    assoc=[() for _ in query]
    frozen=[[() for _ in query] for _ in range(2)]
    previous={}
    next_id=0
    age=np.zeros(n,dtype=int)
    for t,frame in enumerate(frames):
        current,next_id=feature_step(frames[t-1] if t else None,frame,previous,t,next_id)
        history=(history+[current])[-HISTORY:]
        if t:
            affine=camera_transform(frames[t-1],frame,t)
            matrices=(matrices+[affine])[-(HISTORY-1):]
            active=np.flatnonzero(tquery<t)
            lost=active[occluded[active,t]]
            for j in lost:
                if age[j]==0:
                    frozen[0][j]=assoc[j]
                    frozen[1][j]=assoc[(j+max(1,n//2))%n] if n>1 else ()
                age[j]+=1
                outputs[:,j,t]=transform(outputs[:,j,t-1],affine)
                for v in range(2):
                    med=support_shift(frozen[v][j],previous,current,affine,outputs[v+1,j,t-1])
                    if med is not None:
                        outputs[v+1,j,t]+=med
                        coverage[v,j,t]=True
            visible=active[~occluded[active,t]]
            age[visible]=0
            if t>=HISTORY-1:
                for j in visible:
                    # A missing/recovered step clears association until a fresh prefix exists.
                    if tquery[j]>t-HISTORY+1 or occluded[j,t-HISTORY+1:t+1].any():
                        assoc[j]=()
                    elif t%3==0 or not assoc[j]:
                        assoc[j]=match_prefix(direct[j,t-HISTORY+1:t+1],history,matrices)
        ages[:,t]=age
        previous=current
    return outputs,coverage,ages


def cases(visible,valid,tq):
    for j,q in enumerate(tq):
        hidden=valid[j]&~visible[j]
        edges=np.diff(np.r_[False,hidden,False].astype(np.int8))
        for begin,end in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)):
            if begin>q and end-begin>=8 and valid[j,begin-1] and visible[j,begin-1]:
                yield j,begin,begin+7


def visit(train,query,target,valid,vis,cache=None,causal=False,audit=False):
    s=perf_counter()
    direct,occ=predict_all(train,query,None,"screen_hold")
    base_s=perf_counter()-s
    if cache is not None and any(not np.array_equal(a,b) for a,b in zip((direct,occ),cache)):
        raise ValueError("Changed frozen baseline")
    s=perf_counter()
    pred,used,ages=roll(train,query,direct,occ)
    extra_s=perf_counter()-s
    if causal:
        mid=len(train)//2
        q=query.copy()
        p,o=predict_all(train[:mid],q,None,"screen_hold")
        ahead=roll(train[:mid],q,p,o)
        for full,short in zip((pred,used,ages),ahead):
            np.testing.assert_array_equal(full[...,:mid,:] if full.ndim==4 else full[...,:mid],short)
    cand=list(cases(vis,valid,query[:,0].astype(int)))
    if not cand:
        return {"cases":0,"base_seconds":base_s,"extra_seconds":extra_s}
    j,start,t=np.array(cand).T
    allpred=np.concatenate((direct[None],pred))
    errors=np.linalg.norm(allpred[:,j,t]-target[j,t],axis=-1)
    move=np.linalg.norm(target[j,t]-target[j,start-1],axis=-1)>=4.
    result=dict(cases=len(cand),error_sum=errors.sum(axis=1).tolist(),
                support_used=int(used[0,j,t].sum()),shuffled_used=int(used[1,j,t].sum()),
                tracker_lost=int(occ[j,t].sum()),coverage_ever=int(sum(used[0,k,b:e+1].any() for k,b,e in cand)),
                moving=int(move.sum()),moving_error_sum=errors[:,move].sum(axis=1).tolist(),
                stationary_error_sum=errors[:,~move].sum(axis=1).tolist(),
                age_bins={label:[int(m.sum()),*errors[:,m].sum(axis=1).tolist()]
                          for label,m in {"direct_visible":ages[j,t]==0,"lost_1_8":(ages[j,t]>0)&(ages[j,t]<=8),"lost_gt8":ages[j,t]>8}.items()},
                base_seconds=base_s,extra_seconds=extra_s)
    if audit:
        changed=np.linalg.norm(allpred[2,j,t]-allpred[1,j,t],axis=-1)>1e-4
        result.update(emitted_changed=int(changed.sum()),
                      emitted_oracle_error=float(errors[1,changed].sum()),
                      emitted_actual_error_saved=float((errors[1,changed]-errors[2,changed]).sum()))
    return result


def cached_window(p,rgb,audit=False):
    scene,offset=p.stem.rsplit("-",1)
    st=int(offset)
    with np.load(p,allow_pickle=False) as z:
        xy,occ,gt,good,ann,tq=(z[k] for k in ("xy","occ","gt","valid","ann","tq"))
    frames=[decode(rgb/scene/f"rgb_{t:05d}.jpg") for t in range(st,st+gt.shape[1])]
    i=np.arange(len(tq))
    q=np.column_stack((tq,gt[i,tq,1],gt[i,tq,0]))
    return visit(frames,q,gt,good,ann,(xy,occ),causal=st==0,audit=audit)


def native_window(path,offset,audit=False):
    files=[path/f"rgb_{t:05d}.jpg" for t in range(offset,offset+WINDOW)]
    if not all(f.exists() for f in files):
        raise ValueError(f"Missing fixed frame window: {path.name}/{offset}")
    first=cv2.imread(str(files[0]),cv2.IMREAD_GRAYSCALE)
    h,w=first.shape
    with np.load(path/"anno.npz",allow_pickle=False) as a:
        gt=a["trajs_2d"][offset:offset+WINDOW].astype(np.float32)*[256/w,256/h]
        valid=a["valids"][offset:offset+WINDOW]>.5
        ann=a["visibs"][offset:offset+WINDOW]>.5
    valid &= np.isfinite(gt).all(-1)&(gt[...,0]>=1)&(gt[...,0]<255)&(gt[...,1]>=1)&(gt[...,1]<255)
    ann &= valid
    eligible=np.flatnonzero(ann[:WINDOW-12].any(axis=0))
    if len(eligible)<1:
        raise ValueError(f"No queries: {path.name}/{offset}")
    selected=np.sort(np.random.default_rng(stable_int(f"comotion-query-v1:{path.name}:{offset}")).choice(
        eligible,min(len(eligible),64),replace=False))
    gt=gt[:,selected].transpose(1,0,2).astype(np.float32)
    valid=valid[:,selected].T
    ann=ann[:,selected].T
    tq=np.argmax(ann,axis=1)
    i=np.arange(len(tq))
    query=np.column_stack((tq,gt[i,tq,1],gt[i,tq,0]))
    return visit([decode(f) for f in files],query,gt,valid,ann,causal=offset==0,audit=audit)


def source_id(name):
    return re.sub(r"(?:_(?:1st\d*|3rd\d*|ego\d*|cam\d+|view\d+))+$","",name.lower())


def summarize(rows):
    positive=[r for r in rows if r["cases"]]
    def stats(rs):
        return {k: np.sum([r[k] for r in rs],axis=0).tolist() for k in
                ("cases","error_sum","support_used","shuffled_used","tracker_lost","coverage_ever","moving",
                 "moving_error_sum","stationary_error_sum")}
    by_source={s:stats([r for r in positive if r["source"]==s]) for s in sorted({r["source"] for r in positive})}
    totals=stats(positive)
    avg=np.array([np.array(s["error_sum"])/s["cases"] for s in by_source.values()])
    improvements=(avg[:,0]-avg[:,2])/avg[:,0].mean()
    ci=np.quantile(np.random.default_rng(42).choice(improvements,(10000,len(avg)),replace=True).mean(axis=1),[.025,.975])
    base=sum(r["base_seconds"] for r in rows)
    extra=sum(r["extra_seconds"] for r in rows)
    return dict(metric_order=MODES,by_source=by_source,counts=totals,macro_mean_pixels=avg.mean(axis=0).tolist(),
                paired_source_bootstrap_relative_gain_ci95=ci.tolist(),tracking_seconds=[base,base+extra],
                rows=rows)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dev-cache",type=Path)
    p.add_argument("--rgb",type=Path)
    p.add_argument("--holdout",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--audit",action="store_true",help="Add emitted support-vs-camera coverage counters")
    args=p.parse_args()
    cv2.setNumThreads(1)
    rows=[]
    if args.dev_cache and args.rgb and not args.holdout:
        for f in sorted(args.dev_cache.glob("*-[0-9]*.npz")):
            scene,offset=f.stem.rsplit("-",1)
            if int(offset) not in (0,160): continue
            rows.append(dict(source=source_id(scene),scene=scene,start=int(offset),**cached_window(f,args.rgb,audit=args.audit)))
    elif args.holdout and not args.dev_cache:
        manifest=json.loads((args.holdout/"manifest.json").read_text())
        groups={}
        excluded={source_id(x) for x in ("r4_new_f","scene_d78_0318_3rd")}
        for n,size in sorted(manifest["scenes"].items()):
            if size==321 and source_id(n) not in excluded:
                groups.setdefault(source_id(n),n)
        selected=sorted(groups,key=lambda k:stable_int("comotion-heldout-v1:"+k))[:8]
        if len(selected)!=8:
            raise ValueError(f"Only {len(selected)} unique complete sources")
        for s in selected:
            name=groups[s]
            for offset in (0,160):
                r=native_window(args.holdout/name,offset,audit=args.audit)
                rows.append(dict(source=s,scene=name,start=offset,**r))
                print(name,offset,r["cases"],flush=True)
    else:
        p.error("Choose unpacked holdout or paired development cache and RGB")
    result=summarize(rows)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print({k:v for k,v in result.items() if k not in ("by_source","rows")},flush=True)


if __name__=="__main__":
    main()
