"""Retrospective PointOdyssey label-oracle diagnostics, not inference."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import evaluate_natural_comotion as experiment

ORDER=("h8_screen","pre_gap_hold","oracle_anchor_hold","oracle_motion_only")


def measure(frames,query,target,valid,visible,**_):
    xy,occ=experiment.predict_all(frames,query,None,"screen_hold")
    cand=list(experiment.cases(visible,valid,query[:,0].astype(int)))
    if not cand:
        return {"n":0}
    j,start,t=np.array(cand).T
    last=np.maximum.accumulate(np.where(~occ,np.arange(occ.shape[-1])[None],-1),axis=1)
    old=t-last[j,t]
    pre=xy[j,start-1]
    known=target[j,start-1]
    true_end=target[j,t]
    actual=xy[j,t]
    predictions=np.array([actual,pre,known,pre+true_end-known])
    err=np.linalg.norm(predictions-true_end,axis=-1)
    stale=old>8
    np.testing.assert_array_equal(actual[stale],pre[stale])
    buckets={"all":np.ones(len(j),dtype=bool),"declared_visible_h8":old==0,
             "tracker_lost_for_1_to_8_at_h8":(old>0)&(old<=8),"tracker_lost_over_8_at_h8":stale}
    return {"n":len(j),"buckets":{k:dict(n=int(b.sum()),sum_errors=err[:,b].sum(axis=1,dtype=np.float64).tolist())
                                    for k,b in buckets.items()}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",required=True,type=Path)
    p.add_argument("--primary",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    verified=json.loads((a.data/"manifest.json").read_text())
    if verified["sha256"]!="14b457a456035c11d0e8b5d5f96d658be1b97cbfbe0f266f6358f16eb4cffdea":
        raise ValueError("Archive identity changed")
    d=json.loads(a.primary.read_text())
    experiment.cv2.setNumThreads(1)
    experiment.visit=measure
    sources={}
    for row in d["rows"]:
        scene=row["scene"]
        r=experiment.native_window(a.data/scene,row["start"])
        if r["n"]!=row["cases"] or (r["n"] and not np.isclose(
                r["buckets"]["all"]["sum_errors"][0],row["error_sum"][0],atol=.01,rtol=0)):
            raise ValueError(f"Baseline replay mismatch: {scene}/{row['start']}")
        if not r["n"]: continue
        bins=sources.setdefault(row["source"],{})
        for key,b in r["buckets"].items():
            prev=bins.setdefault(key,dict(n=0,sum_errors=np.zeros(len(ORDER))))
            prev["n"]+=b["n"]
            prev["sum_errors"]+=b["sum_errors"]
        print(scene,row["start"],r["n"],flush=True)
    stats={}
    for k in next(iter(sources.values())):
        v=[s[k] for s in sources.values() if s[k]["n"]]
        n=sum(s["n"] for s in v)
        stats[k]={"n":n,"source_count":len(v),
                  "event_macro_means":(sum(s["sum_errors"] for s in v)/n).tolist(),
                  "source_macro_means":np.mean([s["sum_errors"]/s["n"] for s in v],axis=0).tolist()}
    allmacro=stats["all"]["source_macro_means"][0]
    changed_only=[]
    for s in sources.values():
        base=s["all"]["sum_errors"][0]
        sub=s["tracker_lost_over_8_at_h8"]["sum_errors"]
        changed_only.append((base-sub[0]+sub)/s["all"]["n"])
    restricted=np.mean(changed_only,axis=0)
    o=dict(order=ORDER,buckets=stats,
           stale_only_oracle_source_macro=restricted.tolist(),
           stale_only_oracle_relative_gain=((allmacro-restricted)/allmacro).tolist(),
           scope="Label oracle uses verified primary windows. No new candidate was fitted or scored.")
    a.output.write_text(json.dumps(o,indent=2,allow_nan=False)+"\n")
    print(json.dumps(o,indent=2),flush=True)

if __name__=="__main__":
    main()
