import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.persistbench_ray_memory import bidirectional_ray_memory, ray_memory

def read_video(path, width=384, height=288):
    capture = cv2.VideoCapture(str(path))
    w = capture.get(cv2.CAP_PROP_FRAME_WIDTH)
    h = capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
    frames = []
    while True:
        ok, bgr = capture.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(cv2.resize(bgr,(width,height),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB))
    capture.release()
    return np.stack(frames), np.diag([width/w,height/h,1.])

def cameras(path, scale):
    d = np.load(path,allow_pickle=True).item()
    return {"cam_intrinsic":scale @ d["cam_intrinsic"],"cam_poses":d["cam_poses"]}

parser = argparse.ArgumentParser(description='Evaluate public sample diagnostics, not official PersistBench metrics.')
parser.add_argument('samples', type=Path)
parser.add_argument('output', type=Path)
args = parser.parse_args()
cv2.setNumThreads(1)
out=[]
for case in sorted(args.samples.glob('*/*/obj_*')):
    subset=case.relative_to(args.samples).parts[0]
    source, s = read_video(case/'view_0'/'video.mp4')
    target, t = read_video(case/'center'/'video.mp4')
    cameras_in = cameras(case/'view_0'/'camera_params.npy',s)
    cameras_out = cameras(case/'center'/'camera_params.npy',t)
    vis = np.load(case/'visibility_dict.npy',allow_pickle=True).item()['view_0_visibility']
    assert len(source) == len(target) == len(vis)
    invisible = vis < .3
    distance = np.linalg.norm(cameras_in["cam_poses"][:,:3,3]-cameras_out["cam_poses"][:,:3,3],axis=1)
    masks=[(int(f.stem.split('_')[-1]),cv2.resize(cv2.imread(str(f),0),(384,288),interpolation=cv2.INTER_NEAREST)>127)
           for f in sorted((case/'center'/'masks').glob('mask_*.png'))]
    assert len(masks) == 12 and all(invisible[i] and m.any() for i,m in masks)
    rows = {"case":str(case.relative_to(args.samples)),"subset":subset,"frames":len(source),
            "max_baseline_translation":float(distance.max()),"variants":{}}
    for n in (0,12,"bidirectional"):
        st=time.monotonic()
        pred, valid = (bidirectional_ray_memory(source,cameras_in,cameras_out) if n == "bidirectional" else ray_memory(source,cameras_in,cameras_out,n))
        err=np.abs(pred.astype(np.float32)-target)
        row={"invisible_frames":int(invisible.sum()),"offscreen_coverage_percent":float(100*valid[invisible].mean()),
             "offscreen_rgb_mae":float(err[invisible].mean()),
             "sampled_mask_frames":len(masks),
             "masked_coverage_percent":float(100*np.mean([valid[i,m].mean() for i,m in masks])),
             "masked_rgb_mae":float(np.mean([err[i,m].mean() for i,m in masks])),
             "elapsed_seconds":time.monotonic()-st}
        rows["variants"][str(n)] = row
    out.append(rows)
    print(json.dumps(rows),flush=True)
args.output.write_text(json.dumps(out,indent=2)+"\n")
