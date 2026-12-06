#!/usr/bin/env python3
"""Compare learned point tracking with and without the repo's appearance memory."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_tapvid_memory import load_archive, load_tapvid_api
from scripts.hillclimb_tapvid import at, color_features, dev_video, match_color, score_color_path

CHECKPOINT_SHA = "87c1e752cf5ce56e3e2f7da460aeb4d40fc826d04ef2939bade86a5c7495377f"
METRICS = ("average_jaccard", "average_pts_within_thresh", "occlusion_accuracy")


def adaptive_color(features, tracks, query, probability):
    """Update each appearance bank only from confident past predictions."""
    tq = query[:,0].astype(int)
    ref = np.stack([at(features[t],xy[None])[0] for t,xy in zip(tq,query[:,[2,1]])]).astype(np.float32)
    last = ref.copy()
    output = np.zeros_like(probability)
    for t,(img,xy) in enumerate(zip(features,tracks.swapaxes(0,1))):
        a = match_color(img,xy,ref)
        b = match_color(img,xy,last)
        output[:,t] = np.maximum(a,b)
        good = (t > tq) & (probability[:,t] > .78) & (output[:,t] > .40)
        current = at(img,xy).astype(np.float32)
        last[good] = .7 * last[good] + .3 * current[good]
    return output


def score_variants(video, query, points, p):
    features = color_features(video)
    query_color = score_color_path(features,points,query)
    rolling_color = adaptive_color(features,points,query,p)
    variants = {"tapir_default": p >= .5}
    for threshold in (.32,.38,.44,.50,.56,.62,.68):
        variants[f"confidence@{threshold:.2f}"] = p >= threshold
        for name, appearance in (("query",query_color),("adaptive",rolling_color)):
            for w in (.10,.20,.35):
                variants[f"{name}:{w:.2f}@{threshold:.2f}"] = ((1-w)*p + w*appearance) >= threshold
    return variants


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--tapnet-root",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--threads",type=int,default=5)
    p.add_argument("--phase",choices=["all","dev","holdout"],default="all")
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--selection",type=Path,help="Frozen selection JSON used for a standalone holdout run")
    a = p.parse_args()
    if a.phase == "holdout" and a.selection is None:
        p.error("--selection must point to a completed development run")
    import torch
    sys.path.insert(0,str(a.tapnet_root.resolve()))
    from tapnet.torch.tapir_model import TAPIR
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    with a.checkpoint.open("rb") as handle:
        if hashlib.file_digest(handle,"sha256").hexdigest() != CHECKPOINT_SHA:
            raise ValueError("Use the pinned public online BootsTAPIR checkpoint")
    sample, metric = load_tapvid_api(a.tapnet_root / "tapnet/tapvid/evaluation_datasets.py")
    data = load_archive(a.archive)
    # Free the original-resolution DAVIS clips before allocating model activations.
    for row in data.values():
        raw = row["video"]
        if raw.shape[1:3] != (256,256):
            row["video"] = np.stack([np.asarray(Image.fromarray(f).resize((256,256),Image.Resampling.LANCZOS))
                                     for f in raw])
    del raw
    gc.collect()
    model = TAPIR(pyramid_level=1,use_casual_conv=True).eval()
    model.load_state_dict(torch.load(a.checkpoint,map_location="cpu",weights_only=True))
    a.cache.mkdir(parents=True,exist_ok=True)
    with a.archive.open("rb") as handle:
        archive_key = hashlib.file_digest(handle,"sha256").hexdigest()
    selection = None
    if a.phase == "holdout":
        selection = json.loads(a.selection.read_text())["selection"]
    report = {"dataset_sha256":archive_key, "checkpoint_sha256":CHECKPOINT_SHA}
    for phase in ("dev","holdout"):
        if a.phase not in {"all",phase}:
            continue
        metrics = []
        for name,row in data.items():
            if dev_video(name) != (phase=="dev"):
                continue
            raw = row["video"]
            video = raw if raw.shape[1:3] == (256,256) else np.stack([
                np.asarray(Image.fromarray(f).resize((256,256),Image.Resampling.LANCZOS)) for f in raw])
            ex = sample(row["occluded"],row["points"]*np.array([256,256]),video)
            query = ex["query_points"][0]
            cache = a.cache / (archive_key[:12]+"-"+hashlib.sha256(name.encode()).hexdigest()[:12]+".npz")
            if cache.exists():
                with np.load(cache,allow_pickle=False) as saved:
                    xy,prob = saved["xy"],saved["p"]
                    np.testing.assert_array_equal(saved["query"],query)
            else:
                x = torch.from_numpy(video).float().div_(127.5).sub_(1.)[None]
                q = torch.as_tensor(query,dtype=torch.float32)[None]
                with torch.inference_mode():
                    pred = model(x,q,query_chunk_size=12,refinement_resolutions=[(256,256)])
                    xy = pred["tracks"][0].numpy()
                    prob = (torch.sigmoid(-pred["occlusion"][0])*torch.sigmoid(-pred["expected_dist"][0])).numpy()
                np.savez_compressed(cache,xy=xy,p=prob,query=query)
                del pred,x,q
                gc.collect()
            scores = {}
            variants = score_variants(video,query,xy,prob)
            keys = variants if phase=="dev" else set(selection.values()) | {"tapir_default"}
            for key in keys:
                result = metric(ex["query_points"],ex["occluded"],ex["target_points"],
                                ~variants[key][None],xy[None],"first")
                scores[key] = {metric:float(result[metric][0]) for metric in METRICS}
            metrics.append({"video":name,"queries":len(query),"metrics":scores})
            print(phase,name,{k:round(scores[k][METRICS[0]]*100,2) for k in scores
                              if k=="tapir_default" or (selection and k in selection.values())},flush=True)
        summary = {k:{m:float(np.mean([r["metrics"][k][m] for r in metrics])) for m in METRICS}
                   for k in sorted(metrics[0]["metrics"])}
        if phase == "dev":
            best = lambda names:max(names,key=lambda k:summary[k][METRICS[0]])
            selection = {"confidence":best(k for k in summary if k.startswith("confidence")),
                         "memory":best(k for k in summary if k.startswith(("query:","adaptive:")))}
        ci = {}
        for key in selection.values():
            for base in {"tapir_default",selection["confidence"]} - {key}:
                delta = np.array([r["metrics"][key][METRICS[0]]-r["metrics"][base][METRICS[0]] for r in metrics])
                draws = np.random.default_rng(19).choice(delta,(4000,len(delta)),replace=True).mean(axis=1)
                ci[f"{key}-vs-{base}"] = np.quantile(draws,[.025,.975]).tolist()
        report[phase] = {"videos":len(metrics),"queries":sum(r["queries"] for r in metrics),
                         "scores":summary,"paired_aj_delta_ci95":ci,"per_video":metrics}
        report["selection"] = selection
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        print(phase, "selection",selection,"default",summary["tapir_default"],
              "scores",{k:summary[k] for k in selection.values()},flush=True)


if __name__ == "__main__":
    main()
