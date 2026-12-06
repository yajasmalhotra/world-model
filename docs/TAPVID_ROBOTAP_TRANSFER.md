# Does frozen RGB-Stacking visibility transfer to RoboTAP?

A transfer test of the causal CPU TAP-Vid adapter, not of Belief-JEPA weights. Compare the original `screen_hold` visibility and query-frame CIELAB score at the frozen threshold 0.42. The comparison reuses one set of point coordinates; no RoboTAP clips are used for tuning. The equivalent RGB-Stacking holdout comparison was 19.03 to 60.37 AJ (+41.33 pp), with 72.24 PCK in both cases.

- [Official RoboTAP data](https://github.com/google-deepmind/tapnet/blob/main/tapnet/tapvid/README.md#downloading-robotap): five public evaluation pickles and 265 named clips. Archive object generation 1693927735577112, ETag 08dc00f12b10a7d70e0afd53ab822762, 13,558,087,507 bytes. Range reads keep raw videos off RAM except for the clip currently decoded by each worker. Cache outputs by clip.
- Existing adapter commit `c9f5d2ff4bc4d6378195a483777068bcb4cdbe90`, 256 px inputs using the existing PIL Lanczos preprocessing, CV2 one thread, NumPy, no training.
- [Official TAP-Vid scorer](https://github.com/google-deepmind/tapnet/blob/ceedd60bb9f6c9f7c74796e4445aff6c6ddf7c9b/tapnet/tapvid/evaluation_datasets.py): first visible query, later labels only for scoring, equally weight videos. AJ change uses a paired video bootstrap; a filename-prefix analysis checks sensitivity to potentially correlated views.
- [TAPNext++ recovery metric](https://github.com/google-deepmind/tapnet/blob/main/tapnet/tapnextpp/metrics/aj_rd.py): NumPy adaptation, distances 1/2/4/8/16 px, record-length occlusion gaps at least 1/4/16/64/256 frames, excludes pre-query gaps and initial query, scores from reappearance to end. Average eligible thresholds within each clip, then eligible clips. Counts and clip coverage are reported per gap. Not a hidden-motion metric.
- [Published TAPNext++ PyTorch checkpoint](https://github.com/google-deepmind/tapnet/blob/main/tapnet/tapnextpp/README.md) scores of 61.1 AJ and 52.6 AJ_RD are context, not newly reproduced, and any comparison should state preprocessing and query-eligibility details.

## Results

All **265 clips and 11,592 first-query tracks**, equal clip weights.

| Variant | AJ | PCK | Occlusion accuracy | AJ_RD |
|---|---:|---:|---:|---:|
| `screen_baseline` | 44.46 | 62.14 | 74.77 | 12.78 |
| `screen_color@0.42` | 46.40 | 62.14 | 74.63 | 11.81 |

AJ change **+1.94 pp**; 95% paired clip-bootstrap interval +1.11 to +2.80 pp. Treating common filename prefixes as groups gives +1.23 to +2.60 pp across 52 groups (sensitivity check, not verified independent episodes).

Exploratory name-based camera split: wrist-named clips (82) -3.49 pp AJ; other clips (183) +4.38 pp. No gate was fit or applied to these clips.

| Gap floor (frames) | Eligible clips | Record-gap events | Baseline AJ_RD | Color AJ_RD |
|---|---:|---:|---:|---:|
| 1 | 260 | 5,977 | 13.63 | 12.66 |
| 4 | 259 | 5,706 | 13.48 | 12.47 |
| 16 | 252 | 4,418 | 12.20 | 11.58 |
| 64 | 197 | 1,892 | 9.23 | 9.04 |
| 256 | 15 | 105 | 2.58 | 3.91 |

The fixed-color rule has a much smaller gain in the real footage than RGB-Stacking. It does not improve overall tracking after reappearance. Identical PCK is expected because the coordinates are identical; this experiment changes the reported visibility flag only. The camera split is diagnostic, not a new held-out result.

## Reproduce

Python 3.12; `numpy==2.5.5`, `opencv-python-headless==5.1.0.95`, `pillow==13.0.0`. The pinned scorer is linked above. Allow about 14 GB for archive ranges and additional space for cached predictions. Run the splits as separate processes if desired; restart the same split with the same work directory to resume. Use a single worker per split.

```sh
scorer=/path/to/tapnet/tapnet/tapvid/evaluation_datasets.py
workdir=/path/to/robotap-transfer
for split in 0 1 2 3 4; do
  OPENBLAS_NUM_THREADS=1 python scripts/evaluate_robotap_transfer.py --workdir "$workdir" --scorer "$scorer" --split "$split"
done
python scripts/evaluate_robotap_transfer.py --workdir "$workdir" --scorer "$scorer"
```

[Aggregate scorecard](benchmarks/robotap-transfer.json). This was not submitted to a leaderboard.
