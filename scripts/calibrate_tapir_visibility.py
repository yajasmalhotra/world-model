#!/usr/bin/env python3
"""Train a small causal visibility calibrator with leave-one-development-video-out selection."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_tapvid_memory import load_archive, load_tapvid_api
from scripts.evaluate_tapir_memory import METRICS, adaptive_color
from scripts.hillclimb_tapvid import color_features, dev_video, score_color_path

THRESHOLDS = (.32,.38,.44,.50,.56,.62,.68)


def logits(p):
    p = np.clip(p,1e-4,1-1e-4)
    return np.log(p)-np.log1p(-p)


def causal_features(p, xy, query, appearance=None):
    """Frame t receives no image- or track-derived features after t."""
    n, frames = p.shape
    tq = query[:,0].astype(int)
    age = np.arange(frames)[None]-tq[:,None]
    smooth = np.zeros_like(p)
    speed = np.zeros_like(p)
    previous = np.zeros(n,dtype=p.dtype)
    for t in range(frames):
        new = age[:,t] <= 0
        previous = np.where(new,p[:,t],.75*previous+.25*p[:,t])
        smooth[:,t] = previous
        if t:
            speed[:,t] = np.linalg.norm(xy[:,t]-xy[:,t-1],axis=1)*(~new)
    edge = np.minimum(xy,256-xy).min(axis=-1)
    base = [logits(p),logits(smooth),np.log1p(speed),np.clip(edge,-32,32)/32,
            np.log1p(np.maximum(age,0))/5]
    if appearance is not None:
        base.extend(logits(c) for c in appearance)
    return np.stack(base,axis=-1)


def fit(rows, memory):
    k = "memory" if memory else "confidence"
    features, targets, weights = [], [], []
    for r in rows:
        active = r["active"]
        x = r[k][active]
        features.append(x)
        targets.append((~r["occluded"])[active])
        weights.append(np.ones(len(x))/len(x))
    w = np.concatenate(weights)
    model = make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=250))
    return model.fit(np.concatenate(features),np.concatenate(targets),
                     logisticregression__sample_weight=w*(len(w)/len(rows)))


def predict(model, features):
    return model.predict_proba(features.reshape(-1,features.shape[-1]))[:,1].reshape(features.shape[:-1])


def score_visibility(metric,row,prob,threshold):
    v = metric(row["query"][None],row["occluded"][None],row["target"][None],
               (prob < threshold)[None],row["xy"][None],"first")
    return {k:float(v[k][0]) for k in METRICS}


def build_rows(a, data, archive, sample, development):
    for name,item in data.items():
        if dev_video(name) != development:
            continue
        cache = a.cache / (archive[:12]+"-"+hashlib.sha256(name.encode()).hexdigest()[:12]+".npz")
        with np.load(cache, allow_pickle=False) as v:
            xy,p,saved_query = v["xy"],v["p"],v["query"]
        raw = item["video"]
        video = raw if raw.shape[1:3] == (256,256) else np.stack([
            np.asarray(Image.fromarray(f).resize((256,256),Image.Resampling.LANCZOS)) for f in raw])
        ex = sample(item["occluded"],item["points"]*np.array([256,256]),video)
        query = ex["query_points"][0]
        np.testing.assert_array_equal(saved_query,query)
        color = color_features(video)
        app = (score_color_path(color,xy,query),adaptive_color(color,xy,query,p))
        yield {"name":name,"query":query,"occluded":ex["occluded"][0],"target":ex["target_points"][0],
               "xy":xy,"p":p,"active":np.arange(len(video))[None]>query[:,0,None],
               "confidence":causal_features(p,xy,query),
               "memory":causal_features(p,xy,query,app)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--tapnet-root",type=Path,required=True)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    with a.archive.open("rb") as h:
        sha=hashlib.file_digest(h,"sha256").hexdigest()
    sample,metric=load_tapvid_api(a.tapnet_root/"tapnet/tapvid/evaluation_datasets.py")
    data=load_archive(a.archive)
    dev=list(build_rows(a,data,sha,sample,True))
    thresholds={}
    cv={}
    models={}
    for name in ("confidence","memory"):
        holdout_prob=[]
        for idx,r in enumerate(dev):
            model=fit(dev[:idx]+dev[idx+1:],name=="memory")
            holdout_prob.append(predict(model,r[name]))
        cv[name]={t:float(np.mean([score_visibility(metric,r,prob,t)["average_jaccard"]
                                  for r,prob in zip(dev,holdout_prob)])) for t in THRESHOLDS}
        thresholds[name]=max(THRESHOLDS,key=cv[name].get)
        models[name]=fit(dev,name=="memory")
    print("development threshold selection",thresholds,flush=True)
    rows=[]
    for r in build_rows(a,data,sha,sample,False):
        scores={"tapir_default":score_visibility(metric,r,r["p"],.5)}
        for key in models:
            scores[key]=score_visibility(metric,r,predict(models[key],r[key]),thresholds[key])
        rows.append({"video":r["name"],"scores":scores})
    summary={k:{m:float(np.mean([r["scores"][k][m] for r in rows])) for m in METRICS}
             for k in rows[0]["scores"]}
    ci={}
    for base in ("tapir_default","confidence"):
        delta=np.array([r["scores"]["memory"]["average_jaccard"]-r["scores"][base]["average_jaccard"] for r in rows])
        draws=np.random.default_rng(19).choice(delta,(4000,len(rows)),replace=True).mean(axis=1)
        ci[base]=np.quantile(draws,[.025,.975]).tolist()
    report={"development_videos":len(dev),"holdout_videos":len(rows),"thresholds":thresholds,
            "development_cross_validation_aj":cv,"heldout_scores":summary,
            "appearance_delta_vs_baseline_ci95":ci,"per_video":rows}
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(summary,ci,flush=True)


if __name__=="__main__":
    main()
