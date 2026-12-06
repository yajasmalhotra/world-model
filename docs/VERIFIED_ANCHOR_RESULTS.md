# Fresh PointOdyssey validation: verification kept older, worse anchors

This is the result of the [frozen two-frame verification experiment](VERIFIED_ANCHOR_PROTOCOL.md) motivated by the [stale-anchor audit](HIDDEN_ANCHOR_AUDIT.md). The full official validation archive matched the pinned SHA-256 and 20,399,261,433-byte size. Fifteen archived sequences yielded eight complete source groups after conservative asset/recording grouping and exclusion of all old test and development groups. Before scoring, the overlap normalization explicitly equated suffixes such as `egobody_egocentric` and `egobody_3rd`; no model threshold or gate changed from the frozen protocol. All eight groups contributed H8 events: 945 total over 16 fixed windows.

| Arm | Source-macro mean error at hidden frame 8 |
| --- | ---: |
| Screen hold | 32.38 px |
| Camera-compensated hold | 34.57 px |
| Two-frame verified writes | 35.37 px |
| Write-matched random, mean of 16 seeds | 32.41 px |
| Write every eligible proposal | **31.09 px** |

The verification rule was 9.25% worse than screen hold and worse than all 16 write-matched placebo seeds. The paired source-bootstrap interval for improvement versus screen hold was −30.60% to +9.50%. Writing every eligible proposal was 3.97% better than screen hold on this diagnostic, short of the 10% gate. Matching per frame and by proposal streak and motion bins controls the number of writes, not the distribution of writes over individual points.

The verifier accepted 28,700 of 58,248 eligible proposals. Its saved coordinate averaged 49.03 frames old at H8 versus 32.44 for the matched random controls and 27.16 for screen hold (source macro). It left the original query unchanged at H8 on 208 of 945 events, including 92 with an eligible later write opportunity. At the last annotated-visible frame, its error was already 31.03 px versus 27.81 px for the direct tracker. In the 483 events where direct tracking was lost before the gap, its last reported observation already predated the last annotated-visible frame by a pooled mean of 49.9 frames. These diagnostics are consistent with verification concentrating writes on easy-looking observations and starving other tracks of fresh positions; they do not by themselves show that any particular rejected observation was correct. Runtime was 1.021× screen hold and visibility was unchanged by construction.

**Decision:** Do not use this verification rule by default. A stricter check on the same proposals did not repair stale tracks and often made them older. The next useful hypothesis is to obtain better direct location proposals while the point is still visible, or maintain multiple plausible entry positions instead of freezing one early anchor. Develop on old data, then freeze and test on fresh scenes. No official leaderboard score or submission was made.

[Window-level scores](benchmarks/pointodyssey-verified-anchor-validation.json) · [Verified stream manifest](benchmarks/pointodyssey-verified-anchor-manifest.json)
