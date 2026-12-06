#!/usr/bin/env python3
"""Development-only selection of flow and visibility for the TAP-Vid adapter."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_tapvid_memory import (
    camera_transform, flow, load_archive, load_tapvid_api, patch_at, predict_all, reacquire,
)

THRESHOLDS = (.18, .30, .42, .54, .66, .78)


def dev_video(name):
    return int(hashlib.sha256(f"tapvid-hill-v1:{name}".encode()).hexdigest()[:8], 16) % 3 == 0


def at(image, xy):
    xy = np.asarray(xy, dtype=np.float32).reshape(-1, 1, 2)
    out = cv2.remap(image, xy, None, interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE)
    return out[:, 0]


def in_frame(p):
    return ((p >= 1.) & (p <= 254.)).all(axis=-1)


def color_features(video):
    return [cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_RGB2LAB), (5, 5), 0) for f in video]


def match_color(feature, pos, references):
    errors = np.abs(at(feature, pos).astype(np.float32) - references)
    errors = .5 * errors[:, 0] + errors[:, 1] + errors[:, 2]
    return np.exp(-errors / 22) * in_frame(pos)


def score_color_path(features, tracks, query):
    tq = np.rint(query[:, 0]).astype(int)
    ref = np.stack([at(features[t], xy[None])[0] for t, xy in zip(tq, query[:, [2, 1]])]).astype(np.float32)
    return np.stack([match_color(f, p, ref) for f, p in zip(features, tracks.swapaxes(0, 1))], axis=1)


def make_flow(gray):
    # Distinct constructs to avoid propagating state from a reverse estimate.
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    back = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    dis.setUseSpatialPropagation(True)
    back.setUseSpatialPropagation(True)
    for a, b in zip(gray, gray[1:]):
        yield dis.calc(a, b, None), back.calc(b, a, None)


def estimate_dense(gray, features, query, matrices):
    """Track with dense flow and retry a color anchor when flow becomes inconsistent."""
    n, tmax = len(query), len(gray)
    tq = np.rint(query[:, 0]).astype(int)
    xy = query[:, [2, 1]].astype(np.float32)
    reference = np.stack([at(features[t], p[None])[0] for t, p in zip(tq, xy)]).astype(np.float32)
    outputs = {}
    for use_anchor in (False, True):
        outputs[use_anchor] = (np.zeros((n,tmax,2), dtype=np.float32),
                               np.zeros((n,tmax), dtype=np.float32),
                               np.zeros((n,2), dtype=np.float32),
                               np.zeros((n,2), dtype=np.float32))
    for ti in range(tmax):
        if ti == 0:
            flow_iter = iter(make_flow(gray))
        else:
            forward, backward = next(flow_iter)
        active = tq < ti
        start = tq == ti
        for use_anchor, (tracks, confidences, p, anchor) in outputs.items():
            p[start] = xy[start]
            anchor[start] = xy[start]
            confidences[start,ti] = 1.
            if ti and active.any():
                points = p[active]
                expected = points + at(forward, points)
                reverse = expected + at(backward, expected)
                cycle = np.linalg.norm(reverse - points, axis=1)
                color = match_color(features[ti], expected, reference[active])
                direct = color * np.exp(-cycle / 4.)
                mat = matrices[ti-1]
                current_anchor = anchor[active] @ mat[:,:2].T + mat[:,2]
                if use_anchor:
                    # Prefer the best supported bounded candidate, but allow the
                    # remembered point to revive the track after a bad flow jump.
                    anchored = match_color(features[ti], current_anchor, reference[active])
                    restore = (direct < .36) & (anchored > direct + .15) & (anchored > .62)
                    expected[restore] = current_anchor[restore]
                    direct[restore] = .85 * anchored[restore]
                valid = in_frame(expected)
                p[active] = np.where(valid[:,None], expected, points)
                anchor[active] = np.where((direct > .8)[:,None], expected, current_anchor)
                confidences[active,ti] = direct * valid
            tracks[:,ti] = p
    return {("dense_anchor" if key else "dense_flow"): value[:2] for key, value in outputs.items()}


def keyframe_recovery(gray, query, global_retry):
    """Carry a short-lived appearance keyframe in addition to the query patch."""
    n, tmax = len(query), len(gray)
    tq = np.rint(query[:,0]).astype(int)
    pos = np.zeros((n,2), dtype=np.float32)
    vel = np.zeros_like(pos)
    age = np.zeros(n, dtype=np.int32)
    recent_time = np.zeros(n, dtype=np.int32)
    vis = np.zeros(n, dtype=bool)
    origin = np.zeros((n,13,13), dtype=np.uint8)
    recent = origin.copy()
    tracks = np.zeros((n,tmax,2), dtype=np.float32)
    occ = np.ones((n,tmax), dtype=bool)
    for t, frame in enumerate(gray):
        if t:
            indices = np.flatnonzero(tq < t)
            live = indices[vis[indices]]
            forecast = (pos + vel * np.exp(-age[:,None]/6)).astype(np.float32)
            proposal, good = flow(gray[t-1], frame, pos[live], guess=forecast[live])
            vis[indices] = False
            age[indices] += 1
            ok = live[good]
            delta = proposal[good] - pos[ok]
            vel[ok] = .7 * vel[ok] + .3 * delta
            pos[ok] = proposal[good]
            vis[ok] = True
            age[ok] = 0
            for j in ok[t - recent_time[ok] >= 4]:
                recent[j] = patch_at(frame,pos[j])
                recent_time[j] = t
            for j in indices[~vis[indices]]:
                match = None
                for template in (recent[j],origin[j]):
                    match = reacquire(frame,template,forecast[j],age[j])
                    if match is not None:
                        break
                if match is None and global_retry and age[j] >= 6 and age[j] % 4 == 2 and origin[j].std() >= 8:
                    response = cv2.matchTemplate(frame, origin[j], cv2.TM_CCOEFF_NORMED)
                    _, best, _, (x,y) = cv2.minMaxLoc(response)
                    response[max(0,y-5):y+6,max(0,x-5):x+6] = -1.
                    if best >= .92 and best-response.max() >= .10:
                        match = np.array([x+6,y+6])
                pos[j] = forecast[j] if match is None else match
                if match is not None:
                    age[j] = 0
                    vis[j] = True
                    vel[j] = 0.
        for j in np.flatnonzero(tq==t):
            pos[j] = query[j,[2,1]]
            origin[j] = recent[j] = patch_at(frame,pos[j])
            recent_time[j] = t
            vis[j] = True
        tracks[:,t]=pos
        occ[:,t]=~vis
    return tracks,occ


def candidates(video, query, stage, chosen=None):
    gray = [cv2.cvtColor(f,cv2.COLOR_RGB2GRAY) for f in video]
    mats = [camera_transform(a,b,i) for i,(a,b) in enumerate(zip(gray,gray[1:]))]
    cx = color_features(video)
    base, occ = predict_all(gray, query, mats, "camera_damped")
    screen, screen_occ = predict_all(gray, query, mats, "screen_hold")
    yield "baseline", base, occ
    yield "screen_baseline", screen, screen_occ
    if chosen in {"baseline","screen_baseline"}:
        return
    paths = {}
    if stage == "primary":
        paths = {"screen_color": (screen, score_color_path(cx, screen, query)),
                 "damped_color": (base, score_color_path(cx, base, query))}
        if chosen is None or chosen.startswith("dense_"):
            paths.update(estimate_dense(gray, cx, query, mats))
    else:
        static = np.broadcast_to(query[:,None,[2,1]],base.shape).astype(np.float32)
        yield "static_visible", static, np.zeros_like(occ)
        paths = {"static_color": (static, score_color_path(cx, static, query))}
        cs = score_color_path(cx,screen,query)
        cd = score_color_path(cx,base,query)
        paths.update({"screen_blend": (screen, .65*cs + .35*(~screen_occ)),
                      "damped_blend": (base, .65*cd + .35*(~occ))})
        if chosen is None or chosen.startswith("keyframe"):
            for global_retry in (False, True):
                pos, hidden = keyframe_recovery(gray,query,global_retry)
                name = "keyframe_global" if global_retry else "keyframe_local"
                yield name, pos, hidden
                paths[name+"_blend"] = (pos,.65*score_color_path(cx,pos,query)+.35*(~hidden))
    for name,(p,c) in paths.items():
        for th in THRESHOLDS:
            yield f"{name}@{th:.2f}", p, c < th


def mean(rows, name):
    return {k: float(np.mean([x["scores"][name][k] for x in rows]))
            for k in rows[0]["scores"][name]}


def evaluate(args, data=None):
    source = args.tapnet_root / "tapnet/tapvid/evaluation_datasets.py"
    sample, score = load_tapvid_api(source)
    data = load_archive(args.archive) if data is None else data
    videos = data.items() if isinstance(data,dict) else ((str(i), x) for i,x in enumerate(data))
    rows = []
    for name, item in videos:
        development = dev_video(name)
        if development != (args.phase == "dev"):
            continue
        raw = item["video"]
        video = raw if raw.shape[1:3] == (256,256) else np.stack([
            np.asarray(Image.fromarray(f).resize((256,256),Image.Resampling.LANCZOS)) for f in raw])
        ex = sample(item["occluded"], item["points"]*np.array([256,256]),video)
        row = {"name":str(name),"queries":len(ex["query_points"][0]),"scores":{}}
        for variant, xy, occluded in candidates(video,ex["query_points"][0],args.stage,args.chosen):
            if args.phase == "holdout" and variant not in {"baseline", "screen_baseline", args.chosen}:
                continue
            result = score(ex["query_points"],ex["occluded"],ex["target_points"],occluded[None],xy[None],"first")
            row["scores"][variant] = {k:float(result[k][0]) for k in (
                "average_jaccard","average_pts_within_thresh","occlusion_accuracy")}
        rows.append(row)
        print(name,{k:round(v["average_jaccard"],4) for k,v in row["scores"].items()
                    if k in {"baseline", args.chosen, "screen_color@0.42", "dense_anchor@0.42"}},flush=True)
    summary={k:mean(rows,k) for k in rows[0]["scores"]}
    chosen = max(summary,key=lambda k:summary[k]["average_jaccard"]) if args.phase=="dev" else args.chosen
    delta=np.array([r["scores"][chosen]["average_jaccard"]-r["scores"]["baseline"]["average_jaccard"] for r in rows])
    boot=np.random.default_rng(17).choice(delta,(4000,len(delta)),replace=True).mean(axis=1)
    report={"phase":args.phase,"stage":args.stage,"chosen":chosen,"videos":len(rows),"queries":sum(r["queries"] for r in rows),
            "scores":summary,"delta_aj_vs_baseline_ci95":np.quantile(boot,[.025,.975]).tolist(),"per_video":rows}
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("chosen",chosen, "scores",summary[chosen],"baseline",summary["baseline"],flush=True)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--tapnet-root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--stage",choices=["primary","refine"],default="primary")
    p.add_argument("--phase",choices=["dev","holdout","auto"],required=True)
    p.add_argument("--chosen")
    args=p.parse_args()
    if (args.phase == "holdout") != (args.chosen is not None):
        p.error("--chosen is required for holdout only and must be the frozen development winner")
    cv2.setNumThreads(2)
    if args.phase == "auto":
        archive = load_archive(args.archive)
        out = args.output
        args.phase = "dev"
        args.output = out.with_name(out.stem+"-dev.json")
        args.chosen = evaluate(args, archive)["chosen"]
        args.phase = "holdout"
        args.output = out.with_name(out.stem+"-holdout.json")
        evaluate(args, archive)
    else:
        evaluate(args)
