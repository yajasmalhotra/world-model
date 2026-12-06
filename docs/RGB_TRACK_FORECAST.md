# Does a damped prior help on RGB tracks?

The previous [PointOdyssey diagnostic](POINTODYSSEY_HIDDEN_FORECAST.md) gave the predictor known 3D positions before each gap. Here the first annotated visible point is the only localization input from annotations. Afterwards, a frozen causal OpenCV screen-hold/patch-recovery tracker sees RGB frames only. Each PointOdyssey scene is split into non-overlapping 160-frame windows, at most 72 fixed-seed queries per window, with 256×256 processing. These are the same two published scenes as the earlier 3D diagnostic, not independent new source scenes. The use of independent 160-frame tracking windows is not the official PointOdyssey test protocol.

At ground-truth reappearance, score a forecast made **before that frame**, only when the tracker was already missing and had eight uninterrupted model-visible observations before the gap. Hold, constant velocity, and the 12-frame exponential damping response share these observations. The conservative fourth option uses median observed step, holds after 16 frames, rejects high speed or scatter, and clips the resulting shift to 12 pixels. That gate was specified after seeing the first scene's ungated result, before inspecting the second result, and was not selected on the RoboTAP audit. Visibility itself is unchanged. The raw tracker sees the return frame; it is context, not a strictly comparable prior.

| Data | Eligible returns | Hold | Constant velocity | Damped | Gated damped | Raw tracker, with current frame |
|---|---:|---:|---:|---:|---:|---:|
| PointOdyssey RGB | 3,515 | 39.18 | 96.60 | 46.31 | 39.21 | 39.17 |
| RoboTAP retained cache | 558 | 47.17 | 213.24 | 59.99 | 47.29 | 46.21 |

Values are mean pixel error, lower is better. PointOdyssey eligibility was 3,515 of 14,598 annotated in-frame returns. Even among eligible ground-truth gaps of 1–8 frames, the last model-visible estimate was a median of 46 frames old and was more than 16 frames old 78.3% of the time. This is materially different from having a recent clean position and velocity. RoboTAP uses a convenience subset of 44 retained cache clips, not the full benchmark, and can include out-of-frame gaps because hidden coordinates are not usable for that classification. Do not pool the columns across datasets or interpret the counts as independent events. Keep the default model unchanged. Improving the frequency and accuracy of visual re-acquisition is a higher-priority next test than tuning the motion decay.

## CPU timing, not a GPU estimate

On this x86-64 AMD EPYC execution environment, the 24-window dense replay (257,400 point/frame proposals per run) had median timings of **1.274 s** for scalar hold/linear/damped evaluation versus **0.071 s** for batched replay including the extra gated calculation. The original three match numerically. This is an isolated CPU post-processing measurement, not end-to-end model acceleration. Across the two tracking workers, summed single-thread times were 15.19 s for decode/preprocessing and 27.72 s for tracking. No GPU speed or accuracy was measured. Algorithmic reductions in work and batched operations are reusable, but GPU launch overhead, device transfers and memory-access patterns still require [profiling on the target device](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/).

## Reproduce

Use the official PointOdyssey sample archive and verified annotation extraction from the [3D diagnostic](POINTODYSSEY_HIDDEN_FORECAST.md), plus the corresponding `rgbs/*.jpg` files under each source-scene directory. Use the earlier [RoboTAP evaluator](TAPVID_ROBOTAP_TRANSFER.md) to create the retained cache format. Images and raw prediction caches are not committed.

```sh
OPENBLAS_NUM_THREADS=1 python scripts/evaluate_rgb_hidden_forecast.py annotations rgb window-cache pointodyssey.json
OPENBLAS_NUM_THREADS=1 python scripts/time_rgb_forecast_replay.py window-cache cpu-timing.json
OPENBLAS_NUM_THREADS=1 python scripts/audit_rgb_forecast_cache.py robotap-cache robotap-audit.json
```

[PointOdyssey scorecard](benchmarks/pointodyssey-rgb-forecast.json) · [RoboTAP cache audit](benchmarks/robotap-rgb-forecast-audit.json) · [CPU timing](benchmarks/rgb-forecast-cpu-timing.json). No official score or submission.
