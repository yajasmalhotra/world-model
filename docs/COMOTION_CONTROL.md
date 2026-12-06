# Using a visible support to update a hidden point

After the [appearance bank](CPU_APPEARANCE_BANK.md) helped recovery but did not improve hidden-position error, the next model hypothesis is to keep an association to a nearby, still-visible part of the object, rather than extrapolate stale velocity. For example, when a point on a gripper is hidden, another part of the gripper may still indicate where it is. [Causal-JEPA](https://proceedings.mlr.press/v306/nam26c.html) motivates using object relationships, and [Tracking Is Not Permanence](https://arxiv.org/abs/2610.07355) motivates scoring the hidden state before reappearance. Neither paper establishes that this co-motion rule works.

## Matched RGB mechanism check

For each of 32 pairs, render two RGB-equivalent grayscale videos with identical pixels while the target is hidden. In the visible prefix the target co-moves with a different support in the two videos. Both candidate supports remain visible and move in opposing directions, with a change in direction during the gap. Use the first query, track corners and the direct point with forward-backward Lucas–Kanade in the visible prefix, and freeze support identities when the rendered observation stream masks the target. The controller knows the synthetic mask start; this is a controlled missing-observation probe, not a natural occlusion detector. Propagate only by the median displacement of still-tracked support features and hold when support is unavailable. No hidden positions enter the prediction path. Compare against static screen hold (also camera hold in this stationary-camera setup), linear pre-gap velocity, and intentionally swapped support displacement.

Across 64 cases at the eighth still-hidden frame, mean error was 0.003 px with the selected support, 5.782 px for hold, 17.034 px for pre-gap velocity, and 11.563 px with the swapped support. Predictions through hidden frame 8 were exactly unchanged when future frames were removed. This is a mechanism sanity check in deliberately favorable paired scenes, not an estimate of real-world improvement or leaderboard performance.

```bash
python scripts/evaluate_comotion_control.py --pairs 32 --output control.json
python -m unittest discover -s tests -p test_comotion_control.py
```

[Full frame-by-frame aggregates](benchmarks/comotion-matched-control.json)

## Next stage: frozen held-out gate

Develop on the two known PointOdyssey sample scenes. Before inspecting new scores, freeze associations using causal RGB-only accepted target and support flow, compensate for camera motion, and allow no future observations or annotations after the first query during inference. A support can move a hidden estimate without changing its visibility flag. Select eight independent unused PointOdyssey source scenes by a fixed hash of source ID, with synchronized views grouped, two non-overlapping 160-frame windows per scene and up to 64 queries per window. Score the emitted position at the eighth valid hidden frame, including no eventual return and failed trackers, equally weighting sources. Compare screen hold, camera-only hold, and shuffled support identities. Report coverage, moving/static strata, errors by last reliable direct observation age, and a paired source-bootstrap interval. Advance only with at least 10% lower error than both hold baselines, a paired interval excluding zero against screen hold, correct identity beating shuffled identity, identical visibility outputs, and at most 1.5× baseline single-thread CPU runtime. If eight independent sources with eligible gaps aren't available, report the offline result as inconclusive. No case in the controlled test substitutes for this gate or official PersistBench scoring.
