from __future__ import annotations

import cv2
import numpy as np


def rotation_warp(image, source_rotation, target_rotation, source_k, target_k):
    h, w = image.shape[:2]
    matrix = target_k @ target_rotation.T @ source_rotation @ np.linalg.inv(source_k)
    grid_y, grid_x = np.indices((h, w), dtype=np.float32)
    inverse = np.linalg.inv(matrix)
    z = inverse[2, 0] * grid_x + inverse[2, 1] * grid_y + inverse[2, 2]
    valid = cv2.warpPerspective(np.ones((h, w), np.uint8), matrix, (w, h),
                                flags=cv2.INTER_NEAREST).astype(bool) & (z > 1e-6)
    warped = cv2.warpPerspective(image, matrix, (w, h), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REPLICATE)
    return warped, valid


def ray_memory(frames, source, target, memory_size=12, keyframe_angle_deg=8.0, return_age=False):
    if frames.ndim != 4 or frames.shape[-1] != 3 or not len(frames):
        raise ValueError("Expected a nonempty T,H,W,3 RGB sequence")
    if memory_size < 0 or not 0 < keyframe_angle_deg < 180:
        raise ValueError("Invalid memory configuration")
    rs = np.asarray(source["cam_poses"], dtype=np.float64)
    rt = np.asarray(target["cam_poses"], dtype=np.float64)
    ks = np.asarray(source["cam_intrinsic"], dtype=np.float64)
    kt = np.asarray(target["cam_intrinsic"], dtype=np.float64)
    if rs.shape != (len(frames), 4, 4) or rt.shape != rs.shape or ks.shape != (3, 3) or kt.shape != (3, 3):
        raise ValueError("Camera shapes must match the PersistBench contract")
    rgb = frames if frames.dtype == np.uint8 else np.rint(np.clip(frames, 0, 1) * 255).astype(np.uint8)
    output = np.zeros_like(rgb)
    coverage = np.zeros(rgb.shape[:3], dtype=bool)
    age = np.full(rgb.shape[:3], len(rgb), dtype=np.int32) if return_age else None
    keys: list[tuple[int, int]] = []
    cos_angle = np.cos(np.deg2rad(keyframe_angle_deg))
    for t, frame in enumerate(rgb):
        dst, good = rotation_warp(frame, rs[t,:3,:3], rt[t,:3,:3], ks, kt)
        output[t,good] = dst[good]
        coverage[t] = good
        if age is not None:
            age[t,good] = 0
        for _, i in reversed(sorted(keys, key=lambda pair: pair[1])):
            if coverage[t].all():
                break
            dst, good = rotation_warp(rgb[i], rs[i,:3,:3], rt[t,:3,:3], ks, kt)
            new = good & ~coverage[t]
            output[t,new] = dst[new]
            if age is not None:
                age[t,new] = t - i
            coverage[t] |= new
        if memory_size:
            direction = rs[t,:3,2]
            sims = [float(rs[i,:3,2] @ direction) for i, _ in keys]
            if sims and max(sims) >= cos_angle:
                best = int(np.argmax(sims))
                key, _ = keys[best]
                keys[best] = (key, t)
            else:
                if len(keys) >= memory_size:
                    keys.remove(min(keys, key=lambda pair: pair[1]))
                keys.append((t, t))
    if return_age:
        return output, coverage, age
    return output, coverage


def bidirectional_ray_memory(frames, source, target, memory_size=12, keyframe_angle_deg=8.0):
    forward, seen_f, age_f = ray_memory(frames, source, target, memory_size, keyframe_angle_deg, return_age=True)
    reverse = lambda c: dict(c, cam_poses=c["cam_poses"][::-1])
    backward, seen_b, age_b = ray_memory(frames[::-1], reverse(source), reverse(target),
                                         memory_size, keyframe_angle_deg, return_age=True)
    prefer_b = seen_b[::-1] & (age_b[::-1] < age_f)
    forward[prefer_b] = backward[::-1][prefer_b]
    return forward, seen_f | seen_b[::-1]
