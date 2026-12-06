from __future__ import annotations

import cv2
import numpy as np

from scripts.persistbench_ray_memory import ray_memory


def interpolate_supported(past, future, past_age, future_age, supported, flow_models):
    h, w = past.shape[:2]
    low_w, low_h = max(16, w // 3), max(16, h // 3)
    gray = [cv2.resize(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), (low_w, low_h),
                       interpolation=cv2.INTER_AREA) for frame in (past, future)]
    forward = flow_models[0].calc(gray[0], gray[1], None)
    backward = flow_models[1].calc(gray[1], gray[0], None)

    def rescale(flow):
        return cv2.resize(flow, (w, h), interpolation=cv2.INTER_LINEAR) * np.array(
            [w / low_w, h / low_h], dtype=np.float32)

    forward, backward = rescale(forward), rescale(backward)
    iy, ix = np.indices((h, w), dtype=np.float32)
    duration = past_age.astype(np.float32) + future_age.astype(np.float32)
    alpha = past_age.astype(np.float32) / np.maximum(duration, 1)
    pa_x, pa_y = ix - alpha * forward[..., 0], iy - alpha * forward[..., 1]
    fa_x, fa_y = ix - (1 - alpha) * backward[..., 0], iy - (1 - alpha) * backward[..., 1]
    def sample(image, x, y, mode=cv2.INTER_LINEAR):
        return cv2.remap(image, x, y, mode, borderMode=cv2.BORDER_CONSTANT)
    displace = np.hypot(forward[..., 0], forward[..., 1])
    reverse = sample(backward, ix + forward[..., 0], iy + forward[..., 1])
    cycle = np.linalg.norm(forward + reverse, axis=-1)
    enough = supported & (displace >= 1.25) & (displace <= min(w, h) * .3)
    enough &= (cycle <= 2.5 + .15 * displace)
    age_ok = lambda age, x, y: abs(sample(age.astype(np.float32), x, y, cv2.INTER_NEAREST) - age) <= 3
    enough &= age_ok(past_age, pa_x, pa_y) & age_ok(future_age, fa_x, fa_y)
    enough &= (pa_x >= 0) & (pa_y >= 0) & (pa_x <= w-1) & (pa_y <= h-1)
    enough &= (fa_x >= 0) & (fa_y >= 0) & (fa_x <= w-1) & (fa_y <= h-1)
    a = sample(past, pa_x, pa_y)
    b = sample(future, fa_x, fa_y)
    if not enough.any():
        return a, enough
    disagreement = np.abs(a.astype(np.int16) - b).mean(axis=-1)
    enough &= disagreement <= 45
    closest = np.where((alpha <= .5)[..., None], a, b)
    return closest, enough


def flow_bridge_ray_memory(frames, source, target, memory_size=12, keyframe_angle_deg=8.0):
    then, seen_p, age_p = ray_memory(frames, source, target, memory_size, keyframe_angle_deg, return_age=True)
    def reverse(c):
        return dict(c, cam_poses=c["cam_poses"][::-1])
    later, seen_f, age_f = ray_memory(frames[::-1], reverse(source), reverse(target), memory_size,
                                     keyframe_angle_deg, return_age=True)
    later, seen_f, age_f = later[::-1], seen_f[::-1], age_f[::-1]
    pred = then.copy()
    take = seen_f & (age_f < age_p)
    pred[take] = later[take]
    flow_models = tuple(cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST) for _ in range(2))
    changed = np.zeros(seen_p.shape, dtype=bool)
    for t in range(len(frames)):
        eligible = (seen_p[t] & seen_f[t] & (age_p[t] > 0) & (age_f[t] > 0)
                    & ((age_p[t] + age_f[t]) <= 120))
        if eligible.sum() < 64:
            continue
        interp, use = interpolate_supported(then[t], later[t], age_p[t], age_f[t], eligible, flow_models)
        pred[t,use] = interp[use]
        changed[t] = use
    return pred, seen_p | seen_f, changed
