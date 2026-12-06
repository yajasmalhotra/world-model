# TAP-Vid: camera-motion memory scores

This benchmark answers a different question from the [PersistBench camera diagnostic](PERSISTBENCH_MOTION.md). Given a set of 2D points at their first visible frame, follow each independent point through the input video and predict visibility. DAVIS contains 30 real videos; RGB-Stacking contains 50 controlled robotics scenes. We use [DeepMind's public datasets and first-query protocol](https://github.com/google-deepmind/tapnet/blob/ceedd60bb9f6c9f7c74796e4445aff6c6ddf7c9b/tapnet/tapvid/README.md#evaluating-on-tap-vid), including its unmodified NumPy metric functions, 256 × 256 Lanczos resizing when required, and equal video weighting.

The model evaluated here is a causal CPU baseline, not a trained Belief-JEPA checkpoint. Lucas–Kanade flow estimates visible motion and a remembered query patch allows local re-detection. The three variants keep a point fixed in screen coordinates when lost, estimate camera motion by a global image transform and hold the compensated point, or also extrapolate its decaying residual velocity. We do not infer a true 3D position or use additional annotated masks, depth, ground-truth visibility or later point labels at inference. A global image transform may be affected by dominant moving foreground.

| Metric | What it means |
|---|---|
| AJ | Average Jaccard across spatial thresholds; rewards accurate visible points and penalizes incorrect points and visibility. |
| PCK | Mean accuracy at 1, 2, 4, 8 and 16 pixels on ground-truth-visible points. |
| OA | Occlusion accuracy. |

The TAP-Vid 2D evaluator does not award credit for spatial accuracy while a point is fully hidden. A memory prior only affects its headline score if it helps visibility or reacquisition later. Public official-protocol evaluation is not a submission to any leaderboard. PersistBench's published suite needs rendered target-view RGB sequences and separately judges presence, motion and appearance. The existing repo's 3D point forecast cannot directly enter that suite.

## Reproduce

Use Python 3.11+ and install NumPy, Pillow, and OpenCV:

```sh
pip install numpy Pillow opencv-python-headless
git clone https://github.com/google-deepmind/tapnet.git /path/to/tapnet
git -C /path/to/tapnet checkout ceedd60bb9f6c9f7c74796e4445aff6c6ddf7c9b
curl -Lf https://storage.googleapis.com/dm-tapnet/tapvid_davis.zip -o /path/to/davis.zip
curl -Lf https://storage.googleapis.com/dm-tapnet/tapvid_rgb_stacking.zip -o /path/to/rgb.zip
python scripts/evaluate_tapvid_memory.py --archive /path/to/davis.zip --tapnet-root /path/to/tapnet --output results/tapvid_davis.json
python scripts/evaluate_tapvid_memory.py --archive /path/to/rgb.zip --tapnet-root /path/to/tapnet --output results/tapvid_rgb_stacking.json
```

Each archive expands to roughly 2.5 GB of arrays in memory, so use adequate RAM or run the two commands sequentially. Video data are not included in this repo. The script writes per-video scores and a 4,000-draw paired video bootstrap for the AJ change between damped memory and screen hold.

## Results

Full test splits, first query, equal weight per video; values are percentages.
[DAVIS and RGB-Stacking scorecard](benchmarks/tapvid-motion.json).

| Model | DAVIS AJ ↑ | DAVIS PCK ↑ | DAVIS OA ↑ | RGB AJ ↑ | RGB PCK ↑ | RGB OA ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Screen hold | 36.87 | 48.66 | 70.03 | 18.41 | 71.80 | 40.10 |
| Camera hold | 36.98 | 49.83 | 69.73 | 18.52 | 32.57 | 39.89 |
| Camera + damped motion | 36.98 | 50.23 | 69.79 | 18.43 | 32.50 | 39.58 |
| CoTracker3 online, published reference | 63.80 | 76.30 | 90.20 | 71.70 | 83.60 | 91.10 |

DAVIS: 30 videos, 650 queries. RGB-Stacking: 50 videos, 1,498 queries. CoTracker3's values are from [Table 1, Kub+15k](https://arxiv.org/html/2410.11831#S4.T1), not a rerun. These CPU baselines are not competitive with the learned reference.

On DAVIS, camera compensation improved visible-point accuracy but not enough to improve AJ convincingly. Damped minus screen-hold AJ: +0.11 percentage points (95% paired video-bootstrap interval −0.27 to +0.63). On RGB-Stacking the same difference was +0.02 points (interval −0.32 to +0.36), and compensation materially harmed PCK. PCK ignores the predicted visibility decision, so RGB's screen-hold PCK is not evidence of reliable visible tracking; its occlusion accuracy and Jaccard scores remain low. These experiments do not show a robust AJ benefit from the motion prior. The next useful comparison would hold a strong point tracker fixed and test the prior only after its visibility score drops, rather than treating optical-flow failures as dynamics failures.
