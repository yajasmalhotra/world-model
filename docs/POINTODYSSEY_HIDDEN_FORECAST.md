# CPU diagnostic: forecast the point, not the whole view

This is a **privileged 3D-state diagnostic**: predictors get actually annotated 3D positions for eight consecutive visible frames before a gap. Hidden positions, later observations and reappearance times are not inputs. It is not a video-tracker, Belief-JEPA, or leaderboard score.

The [official PointOdyssey sample](https://huggingface.co/datasets/aharley/pointodyssey/blob/main/sample.tar.gz) provided two synthetic scenes. The tar matched the published SHA-256 `436e6a5a01702cebcf8be97254ea583457fd60177e2aba671b90ed578912167f`. We sampled 512 point tracks per scene deterministically. As in the [author's dataloader](https://github.com/aharley/pips2/blob/master/datasets/pointodysseydataset_3d.py), validity is separate from visibility and extrinsics map world points to camera space. The p95 reprojection residual on valid visible points was 0.30 and 0.36 pixels. Score only valid, finite, in-frame hidden gaps that end in a visible observation, not out-of-frame disappearances. A horizon is included only while the point remains hidden.

Compare last-position hold, constant velocity, and the same velocity with exponential decay (fixed time constant 12 frames). Both velocity models fit the same eight samples, anchored at the last visible point. No parameters were chosen from the results. Each cell is the mean Euclidean 3D error in dataset world units, first averaged over matching events within a scene, then weighted equally across two scenes. Each horizon includes only events long enough for that row, so cross-row comparisons also change the event population. Moving prefixes have fitted speed at least 0.001 world units/frame.

| Horizon (frames) | Moving events | Contributing tracks | Hold | Constant velocity | Damped velocity |
|---:|---:|---:|---:|---:|---:|
| 1 | 11,878 | 750 | 0.0213 | 0.0127 | 0.0127 |
| 4 | 2,631 | 673 | 0.0748 | 0.0621 | 0.0572 |
| 8 | 1,219 | 557 | 0.1167 | 0.1204 | 0.0993 |
| 16 | 684 | 415 | 0.1751 | 0.2577 | 0.1704 |
| 32 | 343 | 283 | 0.2091 | 0.5242 | 0.2367 |
| 64 | 109 | 102 | 0.2396 | 1.4759 | 0.3421 |

Damping beat both alternatives at eight frames in each scene. At 32 and 64 frames, hold won in the scene-average, but the two scenes disagreed on the best prior. Constant velocity was the worst of the three at 16–64 frames in both scenes. This supports a short-horizon damped prior as a candidate, not a universal switch rule; the next test needs independent scenes with RGB-derived tracks. No default model change or public submission.

```sh
python scripts/evaluate_pointodyssey_hidden.py /path/to/sample.tar.gz /path/to/annotation-cache /tmp/pointodyssey-hidden.json
```

[Complete scorecard, including stationary prefixes and scene breakdowns](benchmarks/pointodyssey-hidden-forecast.json).
