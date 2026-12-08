# Where the CPU cache gets its pixels

Test the same 24 independent-source clips and 288 fully invisible input frames as the [depth-patch diagnostic](PERSISTBENCH_DEPTH_PATCH_CACHE.md). These are development cases, not a fresh holdout or the full leaderboard. Read the existing ray and depth-patch implementations without changing their defaults. Score at 384 × 288; averages weight each source equally.

For each target-mask pixel, reconstruct the winning ray donor using forward/backward age maps. Verify bit-exact recomposition against the actual RGB result. Apply the same warp and bilinear interpolation to the source's binary object mask. An output pixel counts as object-only when every contributing sample is on the object mask. Count mixed samples separately. A filled pixel is not necessarily a pixel from the target object.

Also allow an oracle to choose any input frame marked at least partially visible for every target pixel, subject to the same rotation-only warp. This measures geometric opportunity, not a model run. Absolute frame offsets count available frames on either side of the query because the benchmark supports offline clip-to-clip inference. Oracle windows do not limit the existing ray cache.

| Subset | Ray fills | Ray object-only | Ray mixed | Oracle ≤32 frames | Oracle ≤64 | Oracle ≤96 | Oracle unrestricted |
|---|---:|---:|---:|---:|---:|---:|---:|
| Static | 94.84% | 60.34% | 2.61% | 14.95% | 32.79% | 45.97% | 72.92% |
| Dynamic | 58.36% | 19.30% | 1.20% | 4.79% | 13.76% | 21.93% | 37.86% |

## Extend patch retention without changing matching

Use the same stride (8), ORB budget (600), patch size (7 × 7) and matching-history slots (4). Independently extend only the patch bank and rendering lifetime. Trace exact selected source pixels through the depth test, age competition and bidirectional pass. Verify default 32-frame RGB and coverage are bit-exact against the uninstrumented implementation.

| Subset | Object-only at 32 | Object-only at 64 | Object-only at 96 | 96 vs 32, paired source bootstrap 95% interval | Pixels changed at 96 vs 32 |
|---|---:|---:|---:|---:|---:|
| Static | 60.35% | 60.41% | 60.57% | +0.22 pp (-0.01 pp to +0.55 pp) | 0.87% |
| Dynamic | 19.30% | 19.45% | 20.15% | +0.86 pp (approximately 0 to +1.98 pp) | 1.26% |

Keeping patches three times longer adds less than one percentage point of object-only coverage in either split; the paired intervals include zero. Fixing history length alone is unlikely to close the gap. For moving objects, even hindsight selection with the same rotation-only geometry reaches only 37.86%. A next CPU test should compare motion-aware placement with denser static reprojection on new source clips, and measure output quality as well as donor identity.

Only the retrospective diagnostics use the object masks; the renderers do not. A pixel can come from the same object and still be outdated or in the wrong place. The rotation-only oracle cannot measure what a better geometry or motion model might recover. Neither measure is an official PersistBench score.

[Per-source counts](benchmarks/persistbench-donor-provenance.json).
