from __future__ import annotations

import cv2
import numpy as np

from scripts.persistbench_ray_memory import ray_memory, rotation_warp


def extrapolate_supported(older, last, valid_old, valid_last, horizon, stride, flows):
    h, w = last.shape[:2]
    low_w, low_h = max(16, w // 3), max(16, h // 3)
    gray = [cv2.resize(cv2.cvtColor(im,cv2.COLOR_RGB2GRAY),(low_w,low_h),interpolation=cv2.INTER_AREA)
            for im in (older,last)]
    scale = np.array([w/low_w,h/low_h],np.float32)
    forward = cv2.resize(flows[0].calc(*gray,None),(w,h))*scale
    reverse = cv2.resize(flows[1].calc(*gray[::-1],None),(w,h))*scale
    iy, ix = np.indices((h,w),dtype=np.float32)

    def sample(im, x, y, nearest=False):
        return cv2.remap(im,x,y,cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR)

    px, py = ix+reverse[...,0], iy+reverse[...,1]
    cycle = np.linalg.norm(reverse+sample(forward,px,py),axis=-1)
    movement = np.linalg.norm(reverse,axis=-1)
    tracked = (valid_last & sample(valid_old.astype(np.uint8),px,py,True).astype(bool)
               & (movement>1.0) & (movement<.15*min(h,w)) & (cycle<1.5+.15*movement))
    tracked &= (px>=1)&(py>=1)&(px<w-2)&(py<h-2)
    damped_steps = min(4.,18.*(-np.expm1(-horizon/18))/stride)
    xi = ix + np.float32(damped_steps)*reverse[...,0]
    yi = iy + np.float32(damped_steps)*reverse[...,1]
    pred = sample(last,xi,yi)
    valid = (valid_last & sample(tracked.astype(np.uint8),xi,yi,True).astype(bool)
             & (xi>=1)&(yi>=1)&(xi<w-2)&(yi<h-2))
    return pred, valid


def one_sided_ray_memory(frames, source, target, memory_size=12, keyframe_angle_deg=8.):
    def flip(c):
        return dict(c,cam_poses=c["cam_poses"][::-1])

    rgb = frames if frames.dtype==np.uint8 else np.rint(np.clip(frames,0,1)*255).astype(np.uint8)
    a, sa, age_a = ray_memory(rgb,source,target,memory_size,keyframe_angle_deg,return_age=True)
    b, sb, age_b = ray_memory(rgb[::-1],flip(source),flip(target),memory_size,keyframe_angle_deg,return_age=True)
    b, sb, age_b = b[::-1], sb[::-1], age_b[::-1]
    take_b = sb & (age_b<age_a)
    out = a
    out[take_b] = b[take_b]
    covered = sa|sb
    changed = np.zeros_like(covered)
    rs, rt = source["cam_poses"][:,:3,:3],target["cam_poses"][:,:3,:3]
    ks, kt = source["cam_intrinsic"],target["cam_intrinsic"]
    flows = tuple(cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST) for _ in range(2))
    for t in range(len(rgb)):
        for from_future, age in enumerate((age_a[t],age_b[t])):
            chosen = (take_b[t] if from_future else ~take_b[t]) & covered[t]
            chosen &= (age>0) & (age<=144)
            if chosen.sum()<64:
                continue
            counts=np.bincount(age[chosen])
            span=int(np.argmax(counts))
            step=-1 if from_future else 1
            i=t-step*span
            available=i if step==1 else len(rgb)-1-i
            stride=min(6,available)
            if stride<1:
                continue
            warp = lambda k: rotation_warp(rgb[k],rs[k],rt[t],ks,kt)
            old, vo = warp(i-step*stride)
            last, vl = warp(i)
            moved, good = extrapolate_supported(old,last,vo,vl,span,stride,flows)
            use = chosen & (age==span) & good
            out[t,use]=moved[use]
            changed[t] |= use
    return out,covered,changed
