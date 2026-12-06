#!/usr/bin/env python3
"""Causal camera-compensated motion diagnostic on the public PersistBench release."""
from __future__ import annotations

import argparse
import hashlib
import io
import itertools
import json
import pickle
import re
import tarfile
import sys
from pathlib import Path
from collections import Counter

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.camera_motion_memory import extrapolate, lift, project, tangent_velocity, triangulated_hold


class NumpyDataOnly(pickle.Unpickler):
    def find_class(self, module, name):
        if module in {"numpy.core.multiarray", "numpy._core.multiarray"} and name in {"_reconstruct", "scalar"}:
            return getattr((np._core if hasattr(np, "_core") else np.core).multiarray, name)
        if module == "numpy" and name in {"ndarray", "dtype"}:
            return getattr(np, name)
        raise pickle.UnpicklingError(f"Unexpected NumPy file dependency: {module}.{name}")


def load_dict(data):
    stream = io.BytesIO(data)
    version = np.lib.format.read_magic(stream)
    header = {(1, 0): np.lib.format.read_array_header_1_0,
              (2, 0): np.lib.format.read_array_header_2_0}[version]
    shape, _, dtype = header(stream)
    if shape != () or not dtype.hasobject:
        raise ValueError("Expected a scalar NumPy object containing a data dictionary")
    result = NumpyDataOnly(stream).load().item()
    if not isinstance(result, dict):
        raise ValueError("Expected a NumPy data dictionary")
    return result


def archive_entries(path):
    with tarfile.open(path, "r|") as archive:
        for member in archive:
            parts = member.name.removeprefix("./").split("/")
            if not member.isfile() or len(parts) < 4 or parts[0] not in {"dynamic", "static"}:
                continue
            key = "/".join(parts[3:])
            if key in {"visibility_dict.npy", "view_0/camera_params.npy", "center/camera_params.npy"} or (
                re.fullmatch(r"(center|view_0)/masks/[^/]+\.png", key)
            ):
                with archive.extractfile(member) as handle:
                    yield "/".join(parts[:3]), key, handle.read()


def mask_stats(data):
    with Image.open(io.BytesIO(data)) as image:
        y, x = np.nonzero(np.asarray(image.convert("L")))
    return (np.array([x.mean(), y.mean()]), len(x)) if len(x) else (None, 0)


def build_case(pair_id, files):
    load = lambda name: load_dict(files[name])
    vis = np.asarray(load("visibility_dict.npy")["view_0_visibility"], dtype=float)
    query, ref = load("view_0/camera_params.npy"), load("center/camera_params.npy")
    qr, rr = query["cam_poses"][:, :3, :3], ref["cam_poses"][:, :3, :3]
    qk, rk = query["cam_intrinsic"], ref["cam_intrinsic"]
    camera = query["cam_poses"][:, :3, 3]
    if not np.allclose(camera, ref["cam_poses"][:, :3, 3]):
        raise ValueError("Reference and query must share the same camera center per frame")
    qfiles = sorted(k for k in files if k.startswith("view_0/masks/"))
    rfiles = sorted(k for k in files if k.startswith("center/masks/"))
    if not (len(vis) == len(qr) == len(rr) == len(qfiles) == len(rfiles)):
        raise ValueError("Frame counts do not match")
    if [k.rsplit("/", 1)[-1] for k in qfiles] != [k.rsplit("/", 1)[-1] for k in rfiles]:
        raise ValueError("Reference and query frame labels differ")
    # First off-screen episode after a well-observed prefix; no reappearance update.
    usable = np.flatnonzero(vis > 0.7)
    if not len(usable):
        return "no_visible_prefix"
    absent = np.flatnonzero((vis == 0) & (np.arange(len(vis)) > usable[0]))
    if not len(absent):
        return "no_fully_offscreen_interval"
    start = absent[0]
    last = np.flatnonzero(vis[start:] != 0)
    end = start + last[0] if len(last) else len(vis)
    seen = usable[usable < start][-16:]
    points = [(i, mask_stats(files[qfiles[i]])[0]) for i in seen]
    points = [(i, p) for i, p in points if p is not None]
    if len(points) < 5:
        return "fewer_than_five_visible_centroids"
    times, pixels = np.array([i for i, _ in points]), np.stack([p for _, p in points])
    rays = lift(pixels, qk, qr[times])
    velocity = tangent_velocity(rays, times)
    target = [(i, *mask_stats(files[rfiles[i]])) for i in range(start, end, 4)]
    target = [(i, p, a) for i, p, a in target if p is not None]
    if not target:
        return "no_reference_centroids"
    idx = np.array([i for i, _, _ in target])
    gt_px = np.stack([p for _, p, _ in target])
    gt_rays = lift(gt_px, rk, rr[idx])
    scale = np.sqrt(np.mean([a for _, _, a in target]))
    steps = idx - times[-1]
    predictions = {
        "image_hold": lift(np.broadcast_to(pixels[-1], gt_px.shape), qk, qr[idx]),
        "world_hold": np.broadcast_to(rays[-1], gt_rays.shape),
        "triangulated_hold": triangulated_hold(rays, camera[times], camera[idx]),
        "world_cv": extrapolate(rays[-1], velocity, steps, np.inf),
        **{f"damped_{tau}": extrapolate(rays[-1], velocity, steps, tau) for tau in (8, 16, 32, 64)},
    }
    stats = {}
    for name, forecast in predictions.items():
        angular = np.degrees(np.arccos(np.sum(forecast * gt_rays, axis=1).clip(-1., 1.)))
        pred_px, front = project(forecast, rk, rr[idx])
        score = np.where(front, np.exp(-np.linalg.norm(pred_px - gt_px, axis=1) / scale), 0.)
        stats[name] = {"angular_error_deg": float(angular.mean()), "motion_center_score": float(score.mean())}
    # Remove the crop number as well as the target-object suffix from the split key.
    source = pair_id.split("/")[1].rsplit("_", 1)[0][-11:]
    return {"pair": pair_id, "source": source, "frames": len(idx), "stats": stats}


def calibration_source(source):
    return int(hashlib.sha256(source.encode()).hexdigest(), 16) % 4 == 0


def summarize(rows, methods):
    return {key: {metric: float(np.mean([r["stats"][key][metric] for r in rows]))
                  for metric in ("angular_error_deg", "motion_center_score")} for key in methods}


def read_cases(path, expected_hash):
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != expected_hash.lower():
        raise ValueError("Archive SHA-256 differs from the declared release")
    rows, skipped, unique = [], Counter(), set()
    for pair, entries in itertools.groupby(archive_entries(path), key=lambda x: x[0]):
        if pair in unique:
            raise ValueError("Shard is not grouped by case")
        unique.add(pair)
        sample = build_case(pair, {key: data for _, key, data in entries})
        if isinstance(sample, str):
            skipped[sample] += 1
        else:
            rows.append(sample)
    return rows, {"sha256": digest, "cases_seen": len(unique), "skipped": dict(skipped)}


def clustered_interval(test, new, old):
    clusters = {}
    for r in test:
        delta = r["stats"][new]["motion_center_score"] - r["stats"][old]["motion_center_score"]
        clusters.setdefault(r["source"], []).append(delta)
    sums = np.array([sum(v) for v in clusters.values()])
    counts = np.array([len(v) for v in clusters.values()])
    indices = np.random.default_rng(17).integers(len(sums), size=(4000, len(sums)))
    boot = sums[indices].sum(axis=1) / counts[indices].sum(axis=1)
    return {"mean_delta": float(sums.sum() / counts.sum()),
            "ci95": np.quantile(boot, [.025, .975]).tolist()}


def summarize_groups(rows, methods):
    groups = {}
    for subset in ("all", "dynamic", "static"):
        group = [r for r in rows if subset == "all" or r["pair"].startswith(subset + "/")]
        if group:
            groups[subset] = {"pairs": len(group), "source_videos": len({r["source"] for r in group}),
                              "frames": sum(r["frames"] for r in group), "metrics": summarize(group, methods)}
    return groups


def evaluate_frozen(test, best):
    if not test:
        raise ValueError("No held-out cases remain")
    return {"groups": summarize_groups(test, ("image_hold", "world_hold", "world_cv", "triangulated_hold", best)),
            "paired_delta_vs_world_cv": clustered_interval(test, best, "world_cv"),
            "paired_delta_vs_world_hold": clustered_interval(test, best, "world_hold"),
            "triangulated_delta_vs_world_hold": clustered_interval(test, "triangulated_hold", "world_hold")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="Verified public PersistBench .tar shard")
    parser.add_argument("--sha256", required=True, help="Publisher-listed SHA-256 for the input shard")
    parser.add_argument("--holdout-archive", type=Path, help="Optional second shard for a frozen replication")
    parser.add_argument("--holdout-sha256")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.holdout_archive) != bool(args.holdout_sha256):
        parser.error("--holdout-archive and --holdout-sha256 go together")
    rows, metadata = read_cases(args.archive, args.sha256)
    cal = [row for row in rows if calibration_source(row["source"])]
    test = [row for row in rows if not calibration_source(row["source"])]
    if not cal or not test:
        raise ValueError("Expected distinct calibration and test sources")
    methods = tuple(rows[0]["stats"])
    calibration = summarize(cal, methods)
    best = max((k for k in methods if k.startswith("damped_")),
               key=lambda k: calibration[k]["motion_center_score"])
    output = {"development_archive": metadata, "calibration_cases": len(cal),
              "calibration_source_videos": len({r["source"] for r in cal}),
              "selected_memory": best, "calibration_metrics": calibration, "held_out": evaluate_frozen(test, best)}
    if args.holdout_archive:
        extra, metadata = read_cases(args.holdout_archive, args.holdout_sha256)
        used_sources = {r["source"] for r in rows}
        fresh = [r for r in extra if r["source"] not in used_sources]
        output["replication"] = {"archive": metadata, "overlap_cases_excluded": len(extra) - len(fresh),
                                 **evaluate_frozen(fresh, best)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
