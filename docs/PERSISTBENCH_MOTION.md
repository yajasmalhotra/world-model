# Camera-aligned motion memory on PersistBench

[Tracking Is Not Permanence](https://arxiv.org/abs/2610.07355) finds that a frozen V-JEPA 2 predictor quickly loses evidence of a moving occluded object under dense context. Its latent present/absent readout is different from a trajectory score. This experiment tests the explicit-memory hypothesis on [PersistBench](https://arxiv.org/abs/2609.20819), using the authors' [released data](https://huggingface.co/datasets/persistbench-neurips26/PersistBench) from real 360° videos, not this repository's simulator.

## Protocol

The test is **causal center forecasting with annotated input tracks**, not the leaderboard. For each target, take up to 16 query-mask centroids with visibility above 0.7 before the first fully out-of-view interval. Require at least five. Roll forward without seeing later query images, masks, or object reappearance; the released visibility schedule selects the interval and is not a rollout feature. The known camera poses/intrinsics are allowed; reference images are never read and their masks are used only for scoring. This bypasses object detection and is not end-to-end visual tracking.

| Method | Forecast |
|---|---|
| Image hold | Keep last screen coordinate, transformed using each future query camera. |
| World-direction hold | Undo camera rotation and keep the last world ray. This is a bearing, not a metric 3D position. |
| World constant velocity | Fit angular velocity in the tangent plane of that bearing and continue it on the sphere. |
| Damped angular velocity | Let angular velocity decay exponentially while the target is unseen. |
| Triangulated hold | Fit a stationary 3D anchor from observed rays and camera translation; fall back to direction hold when the fit is underconstrained or implausible. |

Average angular error within each case over every fourth frame of the fully off-screen interval, then average cases equally. Also report a center-only diagnostic using the official motion score's exponential center-distance formula. This diagnostic uses a different frame subset, annotated inputs, and no generated video or tracker; the resulting numbers are **not comparable to published leaderboard scores**.

Calibration picks the damping time constant from 8, 16, 32, or 64 frames on a hash-selected quarter of source-video IDs from shard 5. Test on the rest of shard 5, and freeze the same choice on shard 1 after removing source-video overlap with shard 5. Confidence intervals resample source videos, not frames or individual targets. The dataset's camera path is known; this run does not infer camera pose or estimate target masks.

## Reproduce

Download the two public archives under `shards/` from the dataset above. No dataset files are included in this repository. From the repository root:

```sh
python scripts/evaluate_persistbench_motion.py \
  --archive /path/to/shard-0005.tar \
  --sha256 6e6e8b08c5949c00e86bc2314f0fcbc01c6cfcf2f969b92ff19ec96dec15eda1 \
  --holdout-archive /path/to/shard-0001.tar \
  --holdout-sha256 a9d73a763319a2bba9a909cc2f98b496a5cf0a06747e4cb88c9afa37737e88d6 \
  --output results/persistbench_motion.json
```

## Results

Both reported sets contain dynamic cases. The 23 eligible static pairs in shard 5 are from one source video, which landed in calibration; do not generalize these results to static cases.

| Method | Shard 5 held-out center score ↑ | Shard 5 error ↓ | Shard 1 frozen center score ↑ | Shard 1 error ↓ |
|---|---:|---:|---:|---:|
| Image hold | 0.018 | 61.5° | 0.013 | 66.9° |
| World-direction hold | 0.464 | 21.6° | 0.407 | 30.9° |
| World constant velocity | 0.315 | 32.9° | 0.298 | 30.5° |
| Damped angular velocity (16 frames) | 0.462 | 21.1° | 0.414 | 28.9° |
| Triangulated hold | **0.496** | **20.3°** | **0.508** | **22.3°** |

Shard 5: 60 calibration cases from 20 source videos and 147 held-out cases from 56 source videos (3,540 scored frames). Two cases had too few visible centroids. Shard 1: 153 held-out cases from 30 previously unseen source videos (3,629 frames), after excluding 52 overlapping pairs and four with too few visible centroids.

Straight velocity extrapolation is worse than retaining a camera-aligned bearing on the center score. Damping recovers much of that gap but its gain over direction hold is not distinguishable from zero on either set. The stationary 3D anchor produced the strongest aggregate result on both shards despite the dynamic-only test composition. On the untouched second shard it reduced angular error about 28% relative to direction hold. This result isolates an explicit geometry prior; it does not establish that a learned JEPA model improved or that it beat any paper's reported score. A like-for-like next experiment is to substitute model-tracked visible centroids and estimated camera poses, then score the identical cases.
