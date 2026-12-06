# CPU experiment: freeze appearance memory through occlusion

[Causal-JEPA](https://proceedings.mlr.press/v306/nam26c.html) motivates separating an object's identity from its current observation. [Temporal Slot Activation](https://arxiv.org/abs/2606.13714) motivates freezing memory when visibility is uncertain. This is a classical tracking ablation inspired by those ideas, not an implementation of either model. [Tracking Is Not Permanence](https://arxiv.org/abs/2610.07355) motivates scoring before and after reappearance separately.

## Frozen comparison

- **Baseline:** OpenCV forward-backward flow, plus the unchanged local match against the initial 13 × 13 grayscale query patch at 256 × 256.
- **Ungated bank:** On every sixth frame, an accepted optical-flow observation can add one textured nonduplicate patch to a three-item FIFO. Writes stop on loss and do not come from the same frame as a successful template recovery.
- **Gated bank:** Same, but writes require six consecutive accepted flow estimates and normalized correlation of at least .65 with the immutable query patch. A loss resets the streak.
- Both banks are only consulted when the original tracker declines a local match. Use exactly the same crop, minimum similarity (.86) and spatial peak margin (.07). The maximum score across stored patch maps must pass both checks. Neither variant reads target annotations, widens the search, or changes the default tracker. Settings were fixed before scoring.

The PointOdyssey diagnostic reuses the 24 frozen windows across two synthetic scenes from the [previous experiment](RGB_REACQUISITION.md). The RoboTAP transfer slice uses the first six clips in original archive order from each of the five public splits, chosen without scores. These are a separate real-video dataset but not the whole benchmark or a random sample; correlated camera views are possible. RoboTAP visibility flags may include out-of-frame absences, so use RoboTAP for reacquisition and AJ, not hidden-position errors.

A reacquisition hit is reported visible and within eight pixels. Count all annotated visible-occluded-visible events, independent of tracker predictions, and require the entire requested latency horizon to remain visible for that horizon's denominator. For the hidden forecast, freeze the inferred coordinate at the last annotated visible frame before each in-frame PointOdyssey gap and compare it with the hidden target position 1, 4, 8, or 16 frames later. Annotations are used only to select and score this open-loop replay; the predictor does not see any frame from the gap. Every eligible event contributes regardless of whether tracking succeeded at the boundary. Hidden-position metrics therefore test whether better recovery gave later gaps better starting positions, not whether the bank modeled motion behind an occluder.

Timing sums per-clip CPU tracking wall times across two workers, excluding decode and scoring. RoboTAP AJ is clip-macro averaged using the pinned official first-query scorer.

```sh
python scripts/evaluate_appearance_bank.py --point-cache FROZEN_WINDOWS --rgb POINTODYSSEY_RGB --output pointodyssey.json
python scripts/evaluate_appearance_bank.py --robotap ROBOTAP_INPUTS --tapvid-scorer evaluation_datasets.py --output robotap.json
python -m unittest discover -s tests -p 'test_appearance_bank.py'
```

RoboTAP inputs are grouped by archive split in subdirectories under ROBOTAP_INPUTS. Each NPZ contains grayscale frames, official first queries and post-query annotations (`frames`, `query`, `gt`, `gt_occ`), and the frozen reference tracks (`xy`, `baseline_occ`). Read only the [official splits](https://github.com/google-deepmind/tapnet/blob/main/tapnet/tapvid/README.md#downloading-robotap), resizing RGB to 256 × 256 with PIL Lanczos if needed and converting to grayscale after resizing.

## PointOdyssey results

| CPU variant | Immediate hits (14,598) | Hits by frame 8 (3,353) | False visible (69,465) | Tracking time |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 5,555 (38.05%) | 1,275 (38.03%) | 42.67% | 32.16 s |
| Ungated bank | 5,846 (40.05%) | 1,359 (40.53%) | 47.15% | 65.51 s |
| Gated bank | 5,752 (39.40%) | 1,343 (40.05%) | 45.09% | 53.91 s |

The gate reduced the ungated bank's extra false positives, but neither matched the baseline on false visibility. Open-loop forecast errors at hidden frames 1/4/8/16 (eligible events: 14,598/3,287/1,319/474): baseline 20.67/19.25/20.51/25.05 px; gated 20.72/19.62/20.70/25.02 px; ungated 20.95/19.94/20.77/24.94 px. This supports a modest recovery tradeoff, not a meaningful hidden-motion improvement. At each horizon the visible-duration denominator changes, so compare variants within a horizon, not raw rates across horizons.

## RoboTAP transfer and decision

| CPU variant | Immediate hits (910) | Hits by frame 8 (757) | False visible (79,977) | TAP-Vid AJ | Tracking time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 124 (13.63%) | 176 (23.25%) | 31.08% | 48.25% | 26.31 s |
| Ungated | 132 (14.51%) | 182 (24.04%) | 43.49% | 47.18% | 56.07 s |
| Gated | 135 (14.84%) | 187 (24.70%) | 38.31% | 47.74% | 54.98 s |

On real clips gate-controlled writes recovered 11 more annotated returns immediately but produced 5,780 more false-visible point-frames and lowered AJ by 0.50 points. The markers have different denominators and cannot be traded off as equal counts. The fixed gate was better than ungated memory here but wasn't better than the baseline overall.

**Decision:** Keep both variants opt-in. More appearance snapshots did not deliver a net tracking gain under the false-visibility guardrail or a consistent gain on open-loop hidden localization. No GPU was used, and no official PersistBench evaluation or submission was performed.

[PointOdyssey aggregate](benchmarks/pointodyssey-appearance-bank.json) · [RoboTAP aggregate and clip IDs](benchmarks/robotap-appearance-bank.json)
