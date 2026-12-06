# Frozen natural-occlusion co-motion experiment

This is the follow-up to [the matched control](COMOTION_CONTROL.md), not a leaderboard submission. A sparse feature bank is computed once per image step. For directly visible targets, compare six-frame camera-compensated motion and nearby features. Lock up to eight associations when the unchanged baseline becomes uncertain, and use the robust displacement of at least three surviving, agreeing supports. If none is trustworthy, fall back to camera-only propagation. Never change the direct tracker's visibility flag or match/recovery outputs. Shuffle support ownership by a fixed half-roll of the query order as a negative control. The estimator sees only RGB and its initial target query; score the predicted position at the eighth still-hidden frame, including gaps that never end in a visible return. Treat all post-query labels as scoring-only.

Compare direct screen hold, camera-compensated hold using the same affine steps, correct support owners, and shuffled owners. Summarize source-macro error and paired source-bootstrap improvement versus screen hold. A pass requires at least 10% relative improvement over both holds, a positive interval versus screen hold, correct associations better than shuffled, unchanged visibility, and at most 1.5× CPU time. Time includes direct tracking and the shared replay computing all controls, so it is a conservative prototype cost, not an optimized-path runtime or GPU claim.

- PointOdyssey source: pinned [test archive](https://huggingface.co/datasets/aharley/pointodyssey/resolve/4a2ec9492ca732dc3611adbb2a94248cc2bbe3eb/test.tar.gz), 26,521,309,703 bytes, SHA-256 `14b457a456035c11d0e8b5d5f96d658be1b97cbfbe0f266f6358f16eb4cffdea`.
- Keep only frames 0–319 and annotations, no depth, masks or archive copies. Exclude the two previously used sample scenes. Group common camera-suffix variants and stably hash source IDs to select eight complete sources; fix windows 0–159 and 160–319. Fix up to 64 first-query points per window with a source-specific seeded draw. No test-label threshold changes.
- Development smoke test on two previously used scenes, first two windows each: 263 eligible events. Source-macro eighth-hidden-frame error = 30.99 px screen hold, 29.00 px camera hold, 28.54 px correct support, 28.91 px shuffled. Correct support modified only seven estimates on the scored frame and nine at any point by that frame. Combined diagnostic tracking replay was 12.01 s vs 5.66 s baseline. This development result is below the gate and is not an independent validation.

```bash
# In an empty holdout data directory; supply the full path to the extraction script.
set -o pipefail
curl -fsSL 'https://huggingface.co/datasets/aharley/pointodyssey/resolve/4a2ec9492ca732dc3611adbb2a94248cc2bbe3eb/test.tar.gz' | python /path/to/scripts/extract_comotion_holdout.py
# From the repo checkout:
python scripts/evaluate_natural_comotion.py --holdout POINTODYSSEY_DATA --output holdout_result.json
```
