# CPU appearance reacquisition on PointOdyssey RGB

Follow-up to [the RGB forecast ablation](RGB_TRACK_FORECAST.md), not an official leaderboard result. Both arms use the same first visible query and causal grayscale frames at 256 × 256, with no label access after the query during prediction. There are 24 frozen windows from two public PointOdyssey sample scenes. The rerun must exactly reproduce baseline coordinates and visibility in every frozen window.

The candidate preserves Lucas–Kanade and local template matching. Only after local failure, at lost ages 8, 14, 20, and so on, it compares the original query patch at sizes 11, 13 and 15 across the frame. It requires normalized correlation of at least .92 and a margin of .07 over the best spatially separate candidate (from up to two peaks per scale, suppressing a ±4 pixel square). It only accepts a best match outside the current local search radius. The settings were fixed before viewing results. Neither the default tracker nor public benchmark adapters enable it.

A return counts only when the tracker is reporting visible and within 8 px of the annotated point. Any hidden or misplaced prediction is a miss. Denominators include all annotated in-frame returns, independent of the tracker output. Delayed recovery counts the first valid hit in frames 0 through the indicated horizon; the visible annotation must cover the entire horizon. False visibility is the fraction of annotated in-frame hidden point-frames after the query predicted visible. Baseline audit labels are post-hoc, using the rounded annotated return location, not used by either tracker. Rounded NCC is only a proxy for template quality at nearby subpixel sites. CPU timing sums inference wall time per window across two workers, excluding decoding and the baseline audit; it is not GPU or full application timing.

Rebuild the frozen windows via [the prior report](RGB_TRACK_FORECAST.md), then run:

```sh
python scripts/evaluate_rgb_reacquisition.py --rgb RGB_ROOT --cache FROZEN_WINDOWS --output result.json
python -m unittest discover -s tests -p 'test_rgb*.py'
```

## Results

| Frames after return | Eligible returns | Baseline hits | Full-frame fallback hits |
| ---: | ---: | ---: | ---: |
| 0 | 14,598 | 5,555 | 5,555 |
| 2 | 7,706 | 2,916 | 2,916 |
| 4 | 5,408 | 2,039 | 2,039 |
| 8 | 3,353 | 1,275 | 1,275 |

Each scene separately also had identical hit counts at every horizon. False-visible hidden point-frames rose from 29,641/69,465 (42.67%) to 29,772/69,465 (42.86%). Summed tracking times were 30.81 s versus 82.62 s (2.68×). This is one timing pass, not a general speed benchmark.

Of 9,043 baseline misses at frame zero, 5,168 (57.1%) had the annotated center within the local crop but insufficient patch correlation at that location, 1,370 (15.2%) were outside the crop when local search ran, and 1,258 (13.9%) had no local search. The remaining 744 had a low-texture initial template and 503 had adequate true-location NCC but a competing peak, ambiguity or nearby match. These are disjoint diagnostic categories, not evidence that a different template would necessarily recover those points.

**Decision:** Do not enable this fallback. A better next CPU hypothesis is a small bank of high-confidence templates from before the point was lost, validated on independent scenes with the same false-visible guardrail. Two synthetic scenes do not establish generalization or an official PersistBench score. See [aggregate data](benchmarks/pointodyssey-rgb-reacquisition.json).
