# Does identity verification improve which positions enter memory?

The [anchor audit](HIDDEN_ANCHOR_AUDIT.md) found stale positions dominated hard eighth-hidden-frame errors, but a label oracle cannot identify deployable corrections. This CPU experiment isolates a single change to position memory. Do not train a hidden-dynamics model or change visibility flags before this test.

## Frozen candidate and controls

Within each window use unchanged RGB OpenCV `screen_hold` proposals. Keep a separate backup coordinate initialized by the first query. At frame t, both the proposal at t−1 and the current proposal must be direct-visible, textured (13×13 grayscale patch standard deviation ≥6), fit inside the image, and step at most 12 px. Use the original query patch as immutable identity. Accept the current position into backup only if both consecutive patches correlate with the query by ≥.78, and correlate with each other by ≥.88. Delay confirmation of a new trajectory until there is evidence in a second RGB frame; the emitted position at t uses no image beyond t. Hold backup between writes, even if the unmodified proposer makes new claims. The gate does not create or relocate direct observations or change output visibility.

For each frame and each combined proposed step bin (≤1, >1–4, >4–12) and preceding direct-visible streak bin (1–3, 4–8, ≥9), select the **same number** of eligible writes uniformly without replacement. Average 16 predeclared random seeds (0–15). This controls for update volume, apparent motion and recent direct-observation continuity, but does not guarantee identical per-query ages. Also compare writing all eligible observations, screen hold and affine camera-compensated hold. Measure candidate wall time as direct proposer plus verified replay; exclude data reading, placebo controls, camera hold and diagnostic scoring. Prefix truncation checks enforce causality.

## Fresh data and gate

Use the pinned official PointOdyssey [validation archive](https://huggingface.co/datasets/aharley/pointodyssey/resolve/4a2ec9492ca732dc3611adbb2a94248cc2bbe3eb/val.tar.gz), 20,399,261,433 bytes, SHA-256 `ed3dcac39968c08a220a3bf31d566d7a528d3cb0b8081b263d692e11a652d4f3`. Exclude every normalized source represented in the previous test archive, not just the eight scored, and both known development scenes. Conservatively group recognized scene, room, and animated-asset stems even when recording suffixes differ (for example, `scene_d78_0318_3rd` and `scene_d78_ego1`). Hash the remaining source IDs and select eight groups; use the first lexicographic complete sequence per group. Freeze windows at frames 0–159 and 160–319 and choose up to 64 deterministic first-visible queries per window. Score causal output at the eighth annotated in-frame hidden step, even if the tracker failed or if there is no reappearance. Macro-average within source then equally over sources. Separately report pre-gap error, write coverage, and events for which the direct tracker has already lost the point before the gap. Labels are not used by any update rule. Below eight eligible independent sources is inconclusive.

Advance only if verified writes reduce H8 source-macro error at least 10% versus both holds, the paired-source bootstrap interval excludes zero versus screen hold, the verified arm beats the write-matched placebo average, and the measured single-arm CPU time is at most 1.5× direct only. Do not retune on scored validation windows. The default stays unchanged if the gate fails. This diagnostic cannot establish any official leaderboard rank.

```bash
# In an empty data directory, use the extractor's verified manifest.
curl -fsSL 'https://huggingface.co/datasets/aharley/pointodyssey/resolve/4a2ec9492ca732dc3611adbb2a94248cc2bbe3eb/val.tar.gz' | python /path/to/scripts/extract_verified_anchor_validation.py
# From the repository:
python scripts/evaluate_verified_anchor.py --fresh UPPER_DATA --excluded-test-manifest docs/benchmarks/pointodyssey-comotion-stream-manifest.json --output result.json
```

For constrained storage, `scripts/compact_comotion_annotations.py` can retain just the early rows and tracked 2D annotations while extraction proceeds.

Development smoke test, using only the two old sample scenes (263 H8 events), scored 30.99 px screen hold, 29.00 camera, 37.29 verified writes, 32.26 matched placebo, 30.56 all eligible. The candidate was not retuned after seeing these results; the fresh run tests whether the failure transfers.
