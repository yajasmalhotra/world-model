# Held-out PointOdyssey: sparse co-motion did not improve hidden localization

The [frozen protocol](NATURAL_COMOTION_PROTOCOL.md) tested whether an RGB-visible support can help estimate where a point is while hidden. The earlier [paired synthetic control](COMOTION_CONTROL.md) was a mechanism check, not an estimate of performance on natural occlusion.

The complete 26,521,309,703-byte official PointOdyssey test archive matched its published SHA-256. Thirteen sequences yielded nine normalized source groups; eight were selected by the preregistered hash. Known camera suffix variants, including `_ego1` and `_3rd`, were grouped before full scoring, and both development scene groups were excluded. Two 160-frame windows per selected source yielded 1,085 valid eighth-hidden-frame queries, including events with no eventual return. All eight sources contributed. The incomplete sequential transfer earlier in the session was recovered with verified byte ranges; only the fully hashed archive counts here.

| Method | Source-macro mean error at hidden frame 8 |
| --- | ---: |
| Hold last position in the image | **24.63 px** |
| Camera-compensated hold | 25.70 px |
| Camera plus selected support | 25.81 px |
| Camera plus shuffled support | 25.80 px |

Selected support was 4.77% worse than screen hold and 0.40% worse than camera hold on the source-weighted metric. The paired source bootstrap for relative improvement over screen hold was −12.98% to +3.47%. Selected support did not beat the shuffled control. Combined diagnostic tracking time was 45.41 s versus 18.57 s for direct tracking alone (2.45×); this includes all three replay controls, not an optimized single-arm production timing. Visibility was identical by construction. The candidate missed the preregistered accuracy and attribution gates and stays off by default. No GPU run or leaderboard submission was made.

[Window-level scores](benchmarks/pointodyssey-comotion-holdout.json) · [Verified stream manifest](benchmarks/pointodyssey-comotion-stream-manifest.json)

## Why the candidate did not clear the gate

In a separate scoring-only replay, all original window counts and error sums matched exactly. The emitted support estimate differed from camera hold on 142/1,085 events (13.1%), including effects that carried over from previous support updates. Even if every changed prediction were replaced with the exact hidden coordinate while every other camera-hold estimate stayed fixed, source-macro error would be 22.77 px: 11.42% below camera hold but only 7.57% below screen hold, short of the 10% gate against both. The actual selected supports did not even improve over camera hold. Better estimates within the same set of updates are insufficient; future work needs both more useful updates and better evidence that a support genuinely shares the hidden point's motion. Consider testing those separately on fresh sources. [Audit totals](benchmarks/pointodyssey-comotion-oracle-audit.json)

To reproduce the diagnostic without changing predictions or event selection:

```bash
python scripts/evaluate_natural_comotion.py --holdout POINTODYSSEY_DATA --output holdout_result.json
python scripts/evaluate_natural_comotion.py --holdout POINTODYSSEY_DATA --audit --output replay.json
python scripts/summarize_comotion_replay.py holdout_result.json replay.json diagnostic.json
```
