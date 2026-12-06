#!/usr/bin/env python3
"""Score the camera-motion memory adapter with DeepMind's TAP-Vid first-query metrics."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
import zipfile
from pathlib import Path
from typing import Mapping

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_persistbench_motion import NumpyDataOnly


SCORER_SHA256 = "90cd01e53e23f6d489d3a6cd840cfd93fed4c1a6f4a0dfd373933cc164f0e570"
MODES = ("screen_hold", "camera_hold", "camera_damped")


def load_tapvid_api(path):
    """Use the upstream NumPy-only functions, without importing its TF data loaders."""
    if hashlib.sha256(path.read_bytes()).hexdigest() != SCORER_SHA256:
        raise ValueError("Use the pinned upstream TAP-Vid scorer documented in the benchmark guide")
    wanted = {"sample_queries_first", "compute_tapvid_metrics"}
    body = [node for node in ast.parse(path.read_text()).body
            if isinstance(node, ast.FunctionDef) and node.name in wanted]
    if {node.name for node in body} != wanted:
        raise ValueError("Expected both upstream query and metric functions")
    scope = {"np": np, "Mapping": Mapping, "__builtins__": __builtins__}
    exec(compile(ast.Module(body, type_ignores=[]), str(path), "exec"), scope)
    return scope["sample_queries_first"], scope["compute_tapvid_metrics"]


def load_archive(path):
    with zipfile.ZipFile(path) as archive:
        pickles = [name for name in archive.namelist() if name.endswith(".pkl")]
        if len(pickles) != 1:
            raise ValueError("Expected one dataset pickle in the official archive")
        with archive.open(pickles[0]) as handle:
            return NumpyDataOnly(handle).load()


def legal(points, image):
    height, width = image.shape
    return ((points[:, 0] >= 0) & (points[:, 0] < width) &
            (points[:, 1] >= 0) & (points[:, 1] < height))


def flow(previous, current, points, guess=None):
    if len(points) == 0:
        return points, np.zeros(0, dtype=bool)
    src = points.astype(np.float32).reshape(-1, 1, 2)
    opt = dict(winSize=(15, 15), maxLevel=3,
               criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 18, .03))
    guess = None if guess is None else guess.astype(np.float32).reshape(-1, 1, 2)
    out, status, error = cv2.calcOpticalFlowPyrLK(previous, current, src, guess,
                                                 flags=0 if guess is None else cv2.OPTFLOW_USE_INITIAL_FLOW, **opt)
    if out is None:
        return points, np.zeros(len(points), dtype=bool)
    backward, back_status, _ = cv2.calcOpticalFlowPyrLK(current, previous, out, None, **opt)
    good = (status[:, 0] > 0) & (back_status[:, 0] > 0) & (error[:, 0] < 22)
    good &= np.linalg.norm((backward - src)[:, 0], axis=1) < 1.5
    good &= legal(out[:, 0], current)
    return out[:, 0], good


def camera_transform(previous, current, seed):
    cv2.setRNGSeed(seed)
    corners = cv2.goodFeaturesToTrack(previous, 180, .01, 8)
    if corners is not None and len(corners) >= 12:
        old = corners[:, 0]
        moved, good = flow(previous, current, old)
        if good.sum() >= 12:
            matrix, inliers = cv2.estimateAffinePartial2D(
                old[good], moved[good], method=cv2.RANSAC, ransacReprojThreshold=2,
                maxIters=400, confidence=.98, refineIters=5)
            if matrix is not None and inliers.mean() >= .55 and .9 <= np.linalg.det(matrix[:, :2]) <= 1.12:
                return matrix.astype(np.float32)
    return np.eye(2, 3, dtype=np.float32)


def transform(points, matrix):
    return points @ matrix[:, :2].T + matrix[:, 2]


def patch_at(frame, point):
    return cv2.getRectSubPix(frame, (13, 13), tuple(map(float, point)))


def reacquire(frame, patch, predicted, age):
    radius = min(61, 17 + 3 * age)
    x, y = np.rint(predicted).astype(int)
    x0, y0 = max(0, x-radius-6), max(0, y-radius-6)
    x1, y1 = min(frame.shape[1], x+radius+7), min(frame.shape[0], y+radius+7)
    if x1-x0 < 13 or y1-y0 < 13 or patch.std() < 6:
        return None
    scores = cv2.matchTemplate(frame[y0:y1, x0:x1], patch, cv2.TM_CCOEFF_NORMED)
    _, best, _, (xx, yy) = cv2.minMaxLoc(scores)
    if best < .86:
        return None
    scores[max(0, yy-4):yy+5, max(0, xx-4):xx+5] = -1
    if best - scores.max() < .07:
        return None
    return np.array([x0+xx+6, y0+yy+6], dtype=np.float32)


def predict_all(frames, query, matrices, mode, *, fallback=None, audit=None, memory=None):
    """Point predictions depend only on video and the point's own initial query."""
    n, tmax = len(query), len(frames)
    pos = np.zeros((n, 2), dtype=np.float32)
    vel = np.zeros_like(pos)
    age = np.zeros(n, dtype=np.int32)
    visible = np.zeros(n, dtype=bool)
    patches = np.zeros((n, 13, 13), dtype=np.uint8)
    tracks = np.zeros((n, tmax, 2), dtype=np.float32)
    hidden = np.ones((n, tmax), dtype=bool)
    tquery = np.rint(query[:, 0]).astype(int)
    for t, frame in enumerate(frames):
        if t:
            active = np.flatnonzero(tquery < t)
            tracked = active[visible[active]]
            lost = active[~visible[active]]
            matrix = matrices[t-1] if mode != "screen_hold" else np.eye(2, 3, dtype=np.float32)
            prior = transform(pos, matrix)
            vel = vel @ matrix[:, :2].T
            forecast = prior + vel * np.exp(-age[:, None]/8) if mode == "camera_damped" else prior
            estimate, good = flow(frames[t-1], frame, pos[tracked], guess=forecast[tracked])
            visible[active] = False
            age[active] += 1
            pos[active] = forecast[active]
            accepted = tracked[good]
            pos[accepted] = estimate[good]
            vel[accepted] = .65*vel[accepted] + .35*(estimate[good] - prior[accepted])
            visible[accepted] = True
            age[accepted] = 0
            if memory is not None:
                memory.observe(t, frame, accepted, pos, np.r_[lost, tracked[~good]])
            for idx in np.r_[lost, tracked[~good]]:
                match = reacquire(frame, patches[idx], forecast[idx], age[idx])
                if audit is not None:
                    audit(idx, t, frame, patches[idx], forecast[idx], age[idx], match)
                if match is None and memory is not None:
                    match = memory.recover(idx, frame, forecast[idx], age[idx])
                if match is None and fallback is not None:
                    match = fallback(frame, patches[idx], forecast[idx], age[idx])
                if match is not None:
                    pos[idx] = match
                    age[idx] = 0
                    visible[idx] = True
                    vel[idx] = 0.
        for idx in np.flatnonzero(tquery == t):
            pos[idx] = query[idx, [2, 1]]
            patches[idx] = patch_at(frame, pos[idx])
            if memory is not None:
                memory.initialize(idx, patches[idx])
            visible[idx] = True
        tracks[:, t] = pos
        hidden[:, t] = ~visible
    return tracks, hidden


def evaluate(archive, source):
    sample, score = load_tapvid_api(source)
    data = load_archive(archive)
    videos = data.items() if isinstance(data, dict) else enumerate(data)
    rows = []
    for name, item in videos:
        video = item["video"]
        native_resolution = video.shape[1:3]
        if native_resolution != (256, 256):
            video = np.stack([np.asarray(Image.fromarray(f).resize((256, 256), Image.Resampling.LANCZOS))
                              for f in video])
        scale = np.array([256, 256])
        ex = sample(item["occluded"], item["points"]*scale, video)
        query = ex["query_points"][0]
        gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in video]
        matrices = [camera_transform(a, b, seed) for seed, (a, b) in enumerate(zip(gray, gray[1:]))]
        row = {"video": str(name), "frames": len(video), "native_resolution": native_resolution, "queries": len(query), "scores": {}}
        for mode in MODES:
            tracks, occluded = predict_all(gray, query, matrices, mode)
            scores = score(ex["query_points"], ex["occluded"], ex["target_points"],
                           occluded[None], tracks[None], "first")
            row["scores"][mode] = {k: float(v[0]) for k, v in scores.items()}
        rows.append(row)
        print(row["video"], len(video), len(query), [round(row["scores"][m]["average_jaccard"]*100,2)
                                                        for m in MODES], flush=True)
    result = {}
    for mode in MODES:
        result[mode] = {k: float(np.mean([r["scores"][mode][k] for r in rows]))
                        for k in rows[0]["scores"][mode]}
    differences = np.array([r["scores"]["camera_damped"]["average_jaccard"]
                            -r["scores"]["screen_hold"]["average_jaccard"] for r in rows])
    draws = np.random.default_rng(13).choice(differences, size=(4000,len(rows)), replace=True).mean(axis=1)
    return {"videos": len(rows), "queries": sum(r["queries"] for r in rows), "mean": result,
            "camera_damped_vs_screen_hold_aj_delta_ci95": np.quantile(draws, [.025,.975]).tolist(), "per_video": rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--tapnet-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    cv2.setNumThreads(args.threads)
    source = args.tapnet_root / "tapnet/tapvid/evaluation_datasets.py"
    results = evaluate(args.archive, source)
    results["metric_source_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    results["query_mode"] = "first"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in results.items() if k!="per_video"}, indent=2))


if __name__ == "__main__":
    main()
