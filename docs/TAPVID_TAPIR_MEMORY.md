# DAVIS: compare a learned tracker and an explicit appearance memory

Use DeepMind's public [online BootsTAPIR checkpoint](https://github.com/google-deepmind/tapnet#checkpoints) as a stronger frozen point predictor; this is not additional JEPA training. The backbone outputs 2D points, occlusion logits and distance uncertainty. Keep its predicted coordinates fixed to isolate visibility effects. Compare its default confidence at 0.5, calibration of that confidence alone, and calibration augmented with the query-frame appearance or a causal reference updated only on high-confidence frames. A second logistic experiment trains on the development videos only, selecting thresholds by leave-one-development-video-out cross-validation, with an appearance-free calibration control.

Use the same 13 development and 17 holdout DAVIS videos as the prior hill climb. This is a split inside the released benchmark, not a blind leaderboard submission. Queries and scoring use the pinned DeepMind TAP-Vid first-query protocol. The backbone gets one initial query per track and the video. The color memory and logistic features never read the labels at inference. The public model's improvement over the original CPU tracker is distinct from the incremental effect of this repo's calibration.

## Reproduce

Requirements in addition to the previous TAP-Vid scripts: CPU PyTorch, dm-tree, einshape and scikit-learn. Use the original 256 × 256 protocol and the pinned scorer from the [TAP-Vid report](TAPVID_MOTION_MEMORY.md).

```sh
curl -Lf https://storage.googleapis.com/dm-tapnet/bootstap/causal_bootstapir_checkpoint.pt -o causal.pt
python scripts/evaluate_tapir_memory.py --archive /path/to/davis.zip --tapnet-root /path/to/tapnet --checkpoint causal.pt --cache results/tapir_tracks --output results/tapir_memory.json
python scripts/calibrate_tapir_visibility.py --archive /path/to/davis.zip --tapnet-root /path/to/tapnet --cache results/tapir_tracks --output results/tapir_calibration.json
```

The script verifies the checkpoint digest and saves predictions locally so calibration does not repeat the neural tracker.

## Held-out results

17 videos, 370 query tracks. Metrics are percentages; confidence intervals resample videos.

| Method | AJ ↑ | PCK ↑ | Occlusion accuracy ↑ |
|---|---:|---:|---:|
| Original CPU tracker | 36.86 | 49.82 | 71.27 |
| Original CPU tracker plus prior DAVIS visibility blend | 37.26 | 49.82 | 71.34 |
| Frozen online BootsTAPIR | 56.41 | 69.55 | 84.81 |
| BootsTAPIR + tuned confidence threshold | 56.41 | 69.55 | 84.81 |
| BootsTAPIR + tuned appearance blend | 56.44 | 69.55 | 84.79 |
| BootsTAPIR + learned calibration (no appearance) | 56.40 | 69.55 | 86.04 |
| BootsTAPIR + learned calibration (with appearance) | 56.29 | 69.55 | 85.93 |

The public tracker changed AJ by +19.56 pp versus the original CPU tracker (95% paired interval [+15.26, +23.88] pp). The appearance blend changed AJ by +0.03 pp versus threshold tuning alone (95% interval [-0.14, +0.18] pp). In the logistic test, adding appearance changed AJ by -0.11 pp versus its appearance-free control (95% interval [-0.17, -0.05] pp).

[Machine-readable results](benchmarks/tapvid-tapir-memory.json). No leaderboard submission.
