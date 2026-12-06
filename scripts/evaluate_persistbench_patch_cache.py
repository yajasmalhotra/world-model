import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import tarfile
import tempfile
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_persistbench_motion import load_dict
from scripts.persistbench_patch_cache import patch_cache
from scripts.persistbench_ray_memory import bidirectional_ray_memory


def source_id(case):
    return case.split("/")[1].rsplit("_", 1)[0][-11:]


def select_cases(names, excluded, per_subset, subsets):
    unique = {"/".join(n.split("/")[:3]) for n in names if n.endswith("/view_0/video.mp4")}
    selected = []
    for subset in subsets:
        group = {n for n in unique if n.startswith(subset + "/")}
        ordered = sorted(group, key=lambda n: hashlib.sha256(f"depth-patch-v1/{n}".encode()).digest())
        chosen = 0
        for case in ordered:
            key = source_id(case)
            if key not in excluded:
                selected.append(case)
                excluded.add(key)
                chosen += 1
                if chosen == per_subset:
                    break
        if chosen != per_subset:
            raise ValueError(f"Only {chosen} independent {subset} cases")
    return selected


def read_video(path):
    cap = cv2.VideoCapture(str(path))
    w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    frames = []
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(cv2.resize(bgr, (384, 288), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            frames.append(rgb)
    finally:
        cap.release()
    return np.stack(frames), np.diag([384 / w, 288 / h, 1.])


def score_case(archive, case):
    def read(rel):
        with archive.extractfile(f"{case}/{rel}") as f:
            return f.read()

    with tempfile.TemporaryDirectory() as folder:
        temp = Path(folder) / "video.mp4"
        videos, cameras = [], []
        for view in ("view_0", "center"):
            temp.write_bytes(read(f"{view}/video.mp4"))
            video, scale = read_video(temp)
            params = load_dict(read(f"{view}/camera_params.npy"))
            cameras.append(dict(cam_poses=params["cam_poses"], cam_intrinsic=scale @ params["cam_intrinsic"]))
            videos.append(video)
    source, target = videos
    source_camera, target_camera = cameras
    visible = np.asarray(load_dict(read("visibility_dict.npy"))["view_0_visibility"])
    if not (len(visible) == len(source) == len(target)):
        raise ValueError("Frame counts differ")
    available = np.flatnonzero(visible == 0)
    if len(available) < 12:
        raise ValueError(f"Too few invisible frames in {case}")
    frames = available[np.rint(np.linspace(0, len(available) - 1, 12)).astype(int)]
    seen = np.flatnonzero(visible > 0)
    nearest = np.abs(frames[:, None] - seen).min(axis=1) if len(seen) else None
    masks = []
    for i in frames:
        im = cv2.imdecode(np.frombuffer(read(f"center/masks/mask_{i:04d}.png"), np.uint8), cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(im, (384, 288), interpolation=cv2.INTER_NEAREST) > 127
        if not mask.any():
            raise ValueError(f"Empty scoring mask {case} at {i}")
        masks.append(mask)
    delta = target_camera["cam_poses"][:, :3, 3] - source_camera["cam_poses"][:, :3, 3]
    centers = source_camera["cam_poses"][:, :3, 3]
    methods = {}
    for name, predict in (
        ("ray", bidirectional_ray_memory),
        ("patch_rotation", lambda *args: patch_cache(*args, finite_depth=False, bidirectional=True)),
        ("patch_depth", lambda *args: patch_cache(*args, bidirectional=True)),
    ):
        start = time.perf_counter()
        impl, valid = predict(source, source_camera, target_camera)
        elapsed = time.perf_counter() - start
        if name == "ray":
            base = impl[frames]
        changes = np.any(impl[frames] != base, axis=-1)
        sliced = zip(impl[frames], target[frames], masks, strict=True)
        mae = [np.abs(a[m].astype(np.int16) - b[m]).mean() for a, b, m in sliced]
        methods[name] = dict(
            mae=float(np.mean(mae)),
            coverage_percent=float(100 * np.mean([v[m].mean() for v, m in zip(valid[frames], masks)])),
            changed_percent=float(100 * np.mean([v[m].mean() for v, m in zip(changes, masks)])),
            inference_seconds=elapsed,
        )
    return dict(case=case, input_frames=len(source), scored_frames=frames.tolist(),
                nearest_visible_frame_distances=None if nearest is None else nearest.tolist(),
                max_same_time_camera_offset=float(np.linalg.norm(delta, axis=1).max()),
                camera_displacement=float(np.linalg.norm(centers - centers[0], axis=1).max()), methods=methods)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("output", type=Path)
    parser.add_argument("--per-subset", type=int, default=8)
    parser.add_argument("--subsets", nargs="+", choices=("static", "dynamic"), default=("static", "dynamic"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    with args.archive.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != args.sha256.lower():
        raise ValueError("Archive SHA-256 mismatch")
    previous = Path(__file__).resolve().parents[1] / "docs" / "benchmarks"
    excluded = set()
    for name in ("persistbench-ray-memory-external.json", "persistbench-ray-memory-samples.json",
                 "persistbench-cpu-motion.json"):
        for case in re.findall(r'(?:static|dynamic)/[^/" ]+/obj_[0-9]+', (previous / name).read_text()):
            excluded.add(source_id(case))
    with tarfile.open(args.archive, "r:") as archive:
        cases = select_cases(archive.getnames(), excluded.copy(), args.per_subset, args.subsets)
        rows = []
        for case in cases:
            row = score_case(archive, case)
            rows.append(row)
            print(json.dumps(row), flush=True)
    args.output.write_text(json.dumps(dict(archive_sha256=digest, excluded_sources=sorted(excluded),
                                           cases=rows), indent=2) + "\n")


if __name__ == "__main__":
    main()
