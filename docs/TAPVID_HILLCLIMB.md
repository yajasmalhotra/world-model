# TAP-Vid hill climb: fixing visibility without changing the evaluator

We retain the [original TAP-Vid scorer and settings](TAPVID_MOTION_MEMORY.md). This experiment is the causal CPU adapter, **not** a retrained Belief-JEPA checkpoint.

The original loop predicted coordinates and visibility together: when optical flow lost a point, the visibility decision often stayed wrong even when the stored coordinates were useful. We tested a separate appearance check: compare a small, blurred CIELAB neighborhood at the predicted point with its single query-frame appearance. This does not consume ground-truth masks, later keypoints, or future frames. We also tried forward/backward dense optical flow with an anchor fallback, and on DAVIS a second round tested appearance/flow blending and short-lived keyframes for re-detection.

## Selection and scoring

- Partition each official public test split deterministically by the video name (or RGB sequence index). Development assignment is `sha256("tapvid-hill-v1:" + name)[:8] % 3 == 0`, interpreting those eight hex digits as an integer.
- DAVIS has 13 development and 17 held-out videos; RGB-Stacking has 17 development and 33 held-out videos. Pick variants and visibility thresholds by development AJ only, then freeze settings before scoring the remaining videos. These are internal holdouts in **public** benchmark data, not a new blind leaderboard split.
- Inputs are still only the video and the point's own first query. The official first-query scorer equally weights videos. Report a paired video bootstrap for the AJ change, not a frame-level confidence interval.

## Reproduce

Use the version-pinned TAP-Vid checkout and data files from the [initial report](TAPVID_MOTION_MEMORY.md). Run one dataset at a time on memory-constrained machines.

```sh
python scripts/hillclimb_tapvid.py --archive /path/to/rgb.zip --tapnet-root /path/to/tapnet --phase auto --stage primary --output /tmp/rgb-hill.json
python scripts/hillclimb_tapvid.py --archive /path/to/davis.zip --tapnet-root /path/to/tapnet --phase dev --stage primary --output /tmp/davis-primary.json
python scripts/hillclimb_tapvid.py --archive /path/to/davis.zip --tapnet-root /path/to/tapnet --phase auto --stage refine --output /tmp/davis-hill.json
```

The `auto` mode saves the development and held-out runs separately. It evaluates the winner alongside both original baselines on holdout, without re-ranking variants there.

## Held-out results

Values are percentages. The baseline is the original camera-damped adapter.

| Benchmark | Held-out videos | Baseline AJ | Frozen winner AJ | AJ Δ, 95% paired CI | Baseline → winner OA |
|---|---:|---:|---:|---:|---:|
| DAVIS | 17 | 36.86 | 37.26 | +0.41 pp (-0.18, +1.10) | 71.27 → 71.34 |
| RGB-Stacking | 33 | 19.18 | 60.37 | +41.18 pp (+38.48, +43.88) | 41.20 → 78.87 |

RGB-Stacking: using the plain screen tracker with a query-color visibility check was the clear winner. Relative to the screen-only tracker, the point locations and PCK are identical, so the AJ gain isolates the visibility decision. DAVIS: the development winner mixes camera-damped tracking validity with appearance confidence, rather than using color alone. Neither result is an official public submission or a neural-model improvement. See the [machine-readable scorecard](benchmarks/tapvid-hillclimb.json) for per-video results.
