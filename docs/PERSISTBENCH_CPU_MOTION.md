# CPU motion-compensation ablation

The fixed starting point is nearest-observation [bidirectional ray memory](PERSISTBENCH_RAY_MEMORY.md). Compare two changes on CPU, with no evaluation labels passed into the predictor:

- **Two-sided flow.** Interpolate past and future source observations projected into the same target view, when both cover the ray, the gap is at most 120 frames, and the estimated forward and backward flows agree.
- **One-sided flow.** Compare two observations on the available side of a gap, estimate flow after camera compensation, and extrapolate with decay. Limit changes to later target pixels that have reliable motion and source coverage. Preserve currently visible pixels in both methods.

Each case reports masked RGB mean absolute error (MAE, lower is better) at 12 evenly spaced invisible frames. The target masks are used for scoring only. The 16-case development set is the same as the previous diverse-source diagnostic. The two-sided confirmation adds 12 cases, one per previously unused source from the checksum-verified rendered release shards 3, 6 and 7. Sort within subset by SHA-256 of `ray-bridge-confirm-v1/<case path>`; select eight dynamic and four static cases and exclude earlier sources. These are not official metrics.

| Set | Cases | Unchanged ray baseline | Two-sided flow | One-sided flow |
|---|---:|---:|---:|---:|
| Development, moving | 8 | 55.208 | 55.208 | 55.214 |
| Development, static | 8 | 46.079 | 46.079 | 46.030 |
| Confirmation, moving | 8 | 51.126 | 51.126 | Not run |
| Confirmation, static | 4 | 47.876 | 47.876 | Not run |

In the eight moving development cases, 64.6% of sampled target-object pixels had coverage from exactly one temporal side and 35.4% had none. None had both. The two-sided method changed zero sampled target-object pixels across all 28 cases. The one-sided method changed 6.8% of the moving-object pixels but did not lower mean error. Keep both methods experimental and leave the default adapter unchanged. A more promising next step is to track the object while it is visible and forecast its position, instead of interpolating whole views.

For the sample directory layout `<subset>/<case>/<object>/`, save the 12 evenly spaced invisible-frame masks in `center/masks`, and use:

```sh
python scripts/diagnose_persistbench_samples.py /path/to/samples /tmp/cpu-motion.json \
  --methods bidirectional flow_bridge one_sided support
```

[Per-case results](benchmarks/persistbench-cpu-motion.json). No official score, GPU run, or leaderboard submission.
