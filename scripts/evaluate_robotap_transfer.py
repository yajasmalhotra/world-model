#!/usr/bin/env python3
import argparse
import io
import json
import os
import pickle
import struct
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.evaluate_persistbench_motion import NumpyDataOnly
from scripts.evaluate_tapvid_memory import load_tapvid_api, predict_all
from scripts.hillclimb_tapvid import color_features, score_color_path

URL = "https://storage.googleapis.com/dm-tapnet/robotap/robotap.zip?generation=1693927735577112"
SIZE = 13558087507
CHUNK = 32 * 1024 * 1024
DURATIONS = (1, 4, 16, 64, 256)
RADII = np.array([1, 2, 4, 8, 16])
MODES = ("screen_baseline", "screen_color@0.42")
KEYS = ("average_jaccard", "average_pts_within_thresh", "occlusion_accuracy")


class RemoteZip(io.RawIOBase):
    def __init__(self, workdir):
        self.workdir = workdir
        self.pos, self.start, self.data = 0, -1, b""

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, SIZE)[whence] + offset
        return self.pos

    def read(self, size=-1):
        limit = SIZE if size < 0 else min(SIZE, self.pos + size)
        parts = []
        while self.pos < limit:
            if not self.start <= self.pos < self.start + len(self.data):
                start = self.pos
                stop = min(SIZE, start + CHUNK) - 1
                expected = f"bytes {start}-{stop}/{SIZE}"
                req = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{stop}"})
                ranges = self.workdir / "ranges"
                ranges.mkdir(exist_ok=True)
                local = ranges / f"{start}-{stop}.bin"
                if local.exists() and local.stat().st_size == stop + 1 - start:
                    self.start, self.data = start, local.read_bytes()
                    continue
                for trial in range(4):
                    try:
                        with urllib.request.urlopen(req, timeout=50) as response:
                            if response.status != 206 or response.headers.get("Content-Range") != expected:
                                raise IOError("Incorrect archive range")
                            buf = response.read()
                        if len(buf) != stop + 1 - start:
                            raise IOError("Short archive range")
                        tmp = local.with_suffix(f".{os.getpid()}.tmp")
                        tmp.write_bytes(buf)
                        tmp.replace(local)
                        self.start, self.data = start, buf
                        break
                    except (OSError, ValueError):
                        if trial == 3:
                            raise
                        time.sleep(2 ** trial)
            offset = self.pos - self.start
            take = min(limit - self.pos, len(self.data) - offset)
            parts.append(self.data[offset:offset + take])
            self.pos += take
        return b"".join(parts)


class ClipUnpickler(pickle._Unpickler):
    dispatch = pickle._Unpickler.dispatch.copy()
    def find_class(self, module, name):
        if (module, name) == ("mediapy", "_VideoArray"):
            return np.ndarray
        return NumpyDataOnly.find_class(self, module, name)

    def __init__(self, handle, callback, cached=None):
        super().__init__(handle)
        self.callback = callback
        self.cached = cached or (lambda name: False)

    def load_video_bytes(self, size):
        parent = self.metastack[-1] if self.metastack else []
        if (len(self.metastack) != 3 or len(self.stack) != 4 or len(parent) < 2
            or not isinstance(parent[-2], str) or parent[-2] != "video"):
            self.append(self.read(size))
            return
        _, shape, dtype, fortran = self.stack
        if (not isinstance(shape, tuple) or len(shape) != 4 or shape[-1] != 3
            or dtype != np.uint8 or fortran or size != int(np.prod(shape))):
            raise pickle.UnpicklingError("Unexpected native RGB video layout")
        frames, height, width, _ = shape
        name = self.metastack[-2][-2]
        if self.cached(name):
            unread = size
            while unread:
                amount = min(4 * 1024 * 1024, unread)
                self.read(amount)
                unread -= amount
            self.stack[1] = (0, 256, 256, 3)
            self.append(b"")
            return
        resized = np.empty((frames, 256, 256, 3), dtype=np.uint8)
        frame_size = height * width * 3
        for index in range(frames):
            raw = self.read(frame_size)
            f = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3)
            resized[index] = f if (height, width) == (256, 256) else np.asarray(
                Image.fromarray(f).resize((256, 256), Image.Resampling.LANCZOS))
        self.stack[1] = resized.shape
        self.append(resized.tobytes())

    def load_binbytes(self):
        self.load_video_bytes(struct.unpack("<I", self.read(4))[0])

    def load_binbytes8(self):
        self.load_video_bytes(struct.unpack("<Q", self.read(8))[0])

    dispatch[pickle.BINBYTES[0]] = load_binbytes
    dispatch[pickle.BINBYTES8[0]] = load_binbytes8

    def load_setitems(self):
        super().load_setitems()
        obj = self.stack[-1]
        if len(self.metastack) != 1 or set(obj) != {"video", "points", "occluded"}:
            return
        name = self.stack[-2]
        if not isinstance(name, str):
            raise pickle.UnpicklingError("No clip name in parent mapping")
        self.callback(name, obj)
        obj.clear()
        for index, value in self.memo.items():
            if isinstance(value, (bytes, np.ndarray)) and (value.nbytes if isinstance(value, np.ndarray) else len(value)) > 4096:
                self.memo[index] = None

    dispatch[pickle.SETITEMS[0]] = load_setitems


def re_detection(ex, xy, pred_occ):
    gt = ex["target_points"][0]
    visible = ~ex["occluded"][0]
    t_query = ex["query_points"][0, :, 0].astype(int)
    within = np.linalg.norm(xy - gt, axis=-1)[..., None] <= RADII
    pred_visible = ~pred_occ[..., None]
    gt_visible = visible[..., None]
    tp = within & pred_visible & gt_visible
    denom = gt_visible.astype(np.int8) + (pred_visible & (~within | ~gt_visible))
    sums = np.zeros(len(DURATIONS))
    counts = np.zeros(len(DURATIONS), dtype=int)
    for n, v in enumerate(visible):
        previous_visible = t_query[n]
        record = 0
        for t in np.flatnonzero(v & (np.arange(len(v)) > t_query[n])):
            gap = t - previous_visible - 1
            previous_visible = t
            if gap <= record:
                continue
            record = gap
            score = (tp[n,t:].sum(axis=0) / denom[n,t:].sum(axis=0)).mean()
            include = gap >= np.array(DURATIONS)
            sums[include] += score
            counts[include] += 1
    return ([float(s/c) if c else None for s,c in zip(sums,counts)], counts.tolist())


def run_split(split, limit, workdir, source):
    cv2.setNumThreads(1)
    sample, score = load_tapvid_api(source)
    cache = workdir / "cache" / str(split)
    cache.mkdir(parents=True, exist_ok=True)
    if (cache / "complete").exists():
        return
    n = 0

    def clip(name, item):
        nonlocal n
        if Path(name).name != name:
            raise ValueError(name)
        n += 1
        target = cache / (name + ".npz")
        if not target.exists():
            raw = item["video"]
            video = raw if raw.shape[1:3] == (256, 256) else np.stack([
                np.asarray(Image.fromarray(f).resize((256,256), Image.Resampling.LANCZOS)) for f in raw])
            ex = sample(item["occluded"],item["points"] * np.array([256,256]),video)
            query = ex["query_points"][0]
            gray = [cv2.cvtColor(f,cv2.COLOR_RGB2GRAY) for f in video]
            xy, hidden = predict_all(gray, query, None, "screen_hold")
            color = score_color_path(color_features(video), xy, query)
            row = {"name":name,"split":split,"frames":len(video),"queries":len(query),"scores":{},"rd":{}}
            for mode, occ in zip(MODES, (hidden, color < .42)):
                scores = score(ex["query_points"], ex["occluded"], ex["target_points"],occ[None],xy[None],"first")
                row["scores"][mode] = {k:float(scores[k][0]) for k in KEYS}
                row["rd"][mode], row["rd_counts"] = re_detection(ex, xy, occ)
            temp = target.with_suffix(".tmp.npz")
            np.savez_compressed(temp, xy=xy, baseline_occ=hidden, color=color, query=query,
                                gt=ex["target_points"][0], gt_occ=ex["occluded"][0],
                                row=json.dumps(row, allow_nan=False))
            temp.replace(target)
            print(split,n,name,len(video),len(query),*(round(row["scores"][m][KEYS[0]]*100,2) for m in MODES),flush=True)
        if limit and n >= limit:
            raise StopIteration

    with zipfile.ZipFile(RemoteZip(workdir)) as archive, archive.open(f"robotap/robotap_split{split}.pkl") as handle:
        try:
            result = ClipUnpickler(handle, clip, lambda name: (cache / (name + ".npz")).exists()).load()
            if not result or len(result) != n or any(result.values()):
                raise ValueError("Not all clips streamed")
            (cache / "complete").write_text(str(n)+"\n")
        except StopIteration:
            if not limit:
                raise


def summarize(workdir):
    rows = []
    for file in sorted((workdir/"cache").glob("*/*.npz")):
        with np.load(file) as d:
            rows.append(json.loads(str(d["row"])))
    if not rows:
        raise ValueError("No cached results to summarize")

    def ci(values):
        a = np.array(values)
        return np.quantile(np.random.default_rng(17).choice(a,(12000,len(a)),replace=True).mean(axis=1),[.025,.975]).tolist()
    out = {"videos":len(rows),"queries":sum(r["queries"] for r in rows),
           "split_complete":len(list((workdir/"cache").glob("*/complete"))),
           "rd_durations":DURATIONS,"rd_counts":np.sum([r["rd_counts"] for r in rows],axis=0).tolist(),
           "rd_videos":[sum(r["rd_counts"][i]!=0 for r in rows) for i in range(len(DURATIONS))],
           "scores":{m:{k:float(np.mean([r["scores"][m][k] for r in rows])) for k in KEYS} for m in MODES},
           "rd_by_duration":{m:[float(np.mean([r["rd"][m][i] for r in rows if r["rd"][m][i] is not None]))
                              if any(r["rd"][m][i] is not None for r in rows) else None for i in range(len(DURATIONS))] for m in MODES},
           "aj_delta_ci95":ci([r["scores"][MODES[1]][KEYS[0]]-r["scores"][MODES[0]][KEYS[0]] for r in rows])}
    for mode in MODES:
        per_video = [np.mean([v for v in r["rd"][mode] if v is not None])
                     for r in rows if any(v is not None for v in r["rd"][mode])]
        out.setdefault("rd",{})[mode] = float(np.mean(per_video)) if per_video else None
    print(json.dumps(out,indent=2,allow_nan=False))
    out["per_video"] = rows
    dest = workdir / ("robotap-results.json" if out["videos"] == 265 and out["split_complete"] == 5 else "robotap-partial.json")
    dest.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workdir",type=Path,required=True)
    p.add_argument("--scorer",type=Path,required=True)
    p.add_argument("--split",type=int,choices=range(5))
    p.add_argument("--limit",type=int)
    a = p.parse_args()
    a.workdir.mkdir(parents=True,exist_ok=True)
    if a.split is None:
        summarize(a.workdir)
    else:
        run_split(a.split,a.limit,a.workdir,a.scorer)
