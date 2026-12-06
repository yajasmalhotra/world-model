# Is the hidden estimate wrong before the point disappears?

This is a retrospective label-oracle audit of the [already used eight-source PointOdyssey holdout](NATURAL_COMOTION_RESULTS.md), not a model comparison, a new holdout, or a leaderboard score. The CPU replay uses the exact original windows, first queries and eighth-hidden-frame events. It verifies the baseline error sum and event count against all 16 primary windows. Annotation positions enter only the retrospective counterfactuals below. No estimator was trained or tuned.

Let p be the direct tracker's estimate just before annotated occlusion onset, g the true point at that time, and d the true screen-space displacement from onset to the eighth hidden frame. Compare the actual tracker's H8 output, holding p, holding the privileged starting location g, and applying the privileged motion d to p. By construction, g+d is exact. This is not an additive causal decomposition: anchor and displacement errors can cancel, and d includes camera motion as well as target motion. Neither privileged arm is a deployable predictor.

| Slice | Events | Actual H8 screen tracker | Hold its pre-gap position | Exact pre-gap anchor, then hold | Its pre-gap position + exact motion |
| --- | ---: | ---: | ---: | ---: | ---: |
| All events | 1,085 | 24.63 px | 25.81 px | 10.48 px | 20.69 px |
| Tracker had already lost the point before occlusion | 538 | 39.24 px | 39.24 px | 11.26 px | 34.16 px |
| Tracker loss began during the annotated gap | 65 | 21.43 px | 25.10 px | 17.50 px | 12.37 px |

Numbers are means within a source then equally averaged across sources that contributed events to that row. Eight sources contribute to the first two rows and six to the third. The stale group is defined at H8 by more than eight frames since the last reported visible estimate; in every one of those events the direct tracker held the same coordinate from immediately before the gap to H8. The 482 remaining events are labeled hidden at H8 but reported visible by the direct tracker. They are not proof of correct detection, even if some estimates are close.

Over the complete event set, substituting a perfect anchor and no dynamics only on the stale group brings error from 24.63 to 11.84 px (52% lower); replacing motion only on that same group brings it to 22.29 px (9.5% lower). These are diagnostic headroom calculations, not expected improvements. For the much smaller fresh-loss cohort the ordering reverses, so fresh estimates and hidden-state dynamics should be tested separately.

```bash
python scripts/audit_hidden_anchor_motion.py --data POINTODYSSEY_DATA --primary holdout_result.json --output anchor_motion.json
```

[Audit data](benchmarks/pointodyssey-anchor-motion-audit.json)
