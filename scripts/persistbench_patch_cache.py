from collections import deque

import cv2
import numpy as np

from scripts.persistbench_ray_memory import ray_memory


def triangulate_pixels(older, newer, old_pose, new_pose, k):
    k_inv = np.linalg.inv(k)
    a = np.c_[older, np.ones(len(older))] @ k_inv.T
    b = np.c_[newer, np.ones(len(newer))] @ k_inv.T
    oa = (a / np.linalg.norm(a, axis=1, keepdims=True)) @ old_pose[:3, :3].T
    ob = (b / np.linalg.norm(b, axis=1, keepdims=True)) @ new_pose[:3, :3].T
    cosine = np.einsum("ij,ij->i", oa, ob)
    # Reject near-parallel rays before fitting poorly constrained depths.
    parallax = cosine < np.cos(np.deg2rad(0.75))

    def matrix(pose):
        r = pose[:3, :3].T
        return np.column_stack((r, -r @ pose[:3, 3]))

    pa, pb = matrix(old_pose), matrix(new_pose)
    value = cv2.triangulatePoints(pa, pb, a[:, :2].T, b[:, :2].T).T
    with np.errstate(divide="ignore", invalid="ignore"):
        xyz = value[:, :3] / value[:, 3:]
        first, second = xyz @ pa[:, :3].T + pa[:, 3], xyz @ pb[:, :3].T + pb[:, 3]
        old_uv, new_uv = first @ k.T, second @ k.T
        old_err = np.linalg.norm(old_uv[:, :2] / old_uv[:, 2:] - older, axis=1)
        new_err = np.linalg.norm(new_uv[:, :2] / new_uv[:, 2:] - newer, axis=1)
    return np.where(parallax & (first[:, 2] > 0) & (second[:, 2] > 0)
                    & (old_err <= 1.5) & (new_err <= 1.5), second[:, 2], np.nan)


def patch_pixels(frame, points, depth, k_inv, radius=3):
    h, w = frame.shape[:2]
    centers = np.rint(points).astype(np.int32)
    x, y = centers.T
    ok = np.isfinite(depth) & (depth > 0) & (x >= radius) & (x < w - radius) & (y >= radius) & (y < h - radius)
    axis = np.arange(-radius, radius + 1)
    offsets = np.column_stack(tuple(v.ravel() for v in np.meshgrid(axis, axis)))
    xy = (centers[ok, None, :] + offsets).reshape(-1, 2)
    rays = np.c_[xy, np.ones(len(xy))] @ k_inv.T
    color = frame[xy[:, 1], xy[:, 0]]
    return rays, rays * np.repeat(depth[ok], len(offsets))[:, None], color


def rasterize(rgb, age, patch, source_pose, target_pose, k, patch_age, finite_depth=True):
    rays, xyz, colors = patch
    relative = target_pose[:3, :3].T @ source_pose[:3, :3]
    camera = np.einsum("ij,kj->ki", relative, xyz if finite_depth else rays)
    if finite_depth:
        camera += target_pose[:3, :3].T @ (source_pose[:3, 3] - target_pose[:3, 3])
    front = camera[:, 2] > 1e-6
    camera, colors = camera[front], colors[front]
    uv = np.einsum("ij,kj->ki", k, camera)
    xy = np.rint(uv[:, :2] / uv[:, 2:])
    h, w = age.shape
    inside = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    x, y = xy[inside].astype(np.int32).T
    pos = y * w + x
    # Nearest positive depth wins within each splat; never replace current evidence.
    order = np.lexsort((camera[inside, 2], pos))
    _, first = np.unique(pos[order], return_index=True)
    chosen = order[first]
    chosen = chosen[age[y[chosen], x[chosen]] >= patch_age]
    rgb[y[chosen], x[chosen]] = colors[inside][chosen]
    age[y[chosen], x[chosen]] = patch_age


def _cache_pass(frames, source, target, stride, slots, finite_depth):
    out, _, age = ray_memory(frames, source, target, return_age=True)
    poses, views = np.asarray(source["cam_poses"]), np.asarray(target["cam_poses"])
    k, target_k = np.asarray(source["cam_intrinsic"]), np.asarray(target["cam_intrinsic"])
    k_inv = np.linalg.inv(k)
    rgb = frames if frames.dtype == np.uint8 else np.rint(np.clip(frames, 0, 1) * 255).astype(np.uint8)
    history, bank = deque(maxlen=slots), deque(maxlen=slots)
    features = cv2.ORB_create(nfeatures=600)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    for t, frame in enumerate(rgb):
        if t % stride == 0:
            key, desc = features.detectAndCompute(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), None)
            if desc is not None:
                depths = np.full(len(key), np.nan)
                points = np.array([v.pt for v in key])
                for i, old_points, old_desc in reversed(history):
                    if np.linalg.norm(poses[t, :3, 3] - poses[i, :3, 3]) < 1e-6:
                        continue
                    reverse = {m.queryIdx: m.trainIdx for m in matcher.match(old_desc, desc)}
                    pairs = [(a.queryIdx, a.trainIdx) for matches in matcher.knnMatch(desc, old_desc, k=2)
                             if len(matches) == 2 for a, b in [matches]
                             if a.distance < 0.75 * b.distance and reverse.get(a.trainIdx) == a.queryIdx
                             and np.isnan(depths[a.queryIdx])]
                    if pairs:
                        now, old = np.array(pairs).T
                        depths[now] = triangulate_pixels(old_points[old], points[now], poses[i], poses[t], k)
                history.append((t, points, desc))
                if np.isfinite(depths).any():
                    bank.append((t, patch_pixels(frame, points, depths, k_inv)))
        if np.all(age[t] == 0):
            continue
        for i, patch in reversed(bank):
            if i != t and t - i <= stride * slots:
                rasterize(out[t], age[t], patch, poses[i], views[t], target_k, t - i, finite_depth)
    return out, age


def patch_cache(frames, source, target, stride=8, slots=4, finite_depth=True, bidirectional=False):
    if not isinstance(stride, int) or not isinstance(slots, int) or stride < 1 or slots < 1:
        raise ValueError("stride and slots must be positive integers")
    out, age = _cache_pass(frames, source, target, stride, slots, finite_depth)
    if bidirectional:
        def reverse(camera):
            return dict(camera, cam_poses=np.asarray(camera["cam_poses"])[::-1])
        other, other_age = _cache_pass(frames[::-1], reverse(source), reverse(target), stride, slots, finite_depth)
        closer = other_age[::-1] < age
        out[closer] = other[::-1][closer]
        age[closer] = other_age[::-1][closer]
    return out, age < len(frames)
