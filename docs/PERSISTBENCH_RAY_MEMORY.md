# PersistBench leaderboard track

The [public PersistBench board](https://therealguangzhaohe-persitbenchleaderboard.hf.space/) defaults to object permanence during invisible segments, across both subsets. On 2026-12-06 it had 12 entries, led by GEN3C at 85.51% and TrajectoryCrafter at 79.68%. Beating at least 90% of the current incumbents requires strictly beating 11 of 12, so the score must exceed 79.68% on the same published protocol. Snapshot scores are rounded, so a displayed tie does not count. Re-fetch the board before evaluating the submission gate.

```sh
curl -fsS https://therealguangzhaohe-persitbenchleaderboard.hf.space/api/scores -o /tmp/persistbench-board.json
python scripts/persistbench_rank_gate.py /tmp/persistbench-board.json
```

## RGB inference baseline

[The PersistBench adapter](../scripts/persistbench_adapter.py) consumes only the allowed input RGB sequence and the input and target camera parameters. It projects an observed ray from one camera to another using the rotational homography. It keeps the current observation wherever that observation covers target pixels; the causal variant fills additional pixels with recent observations held in an angular keyframe bank. The offline variant can also use the closest observation later in the **input** clip, not the target clip. Unobserved pixels remain black. Both are geometry baselines, not Belief-JEPA checkpoint results. The warp assumes a shared optical center; it neglects parallax otherwise. The bank does not model independent object movement, and stale foreground is a possible failure.

The official `BaseModel` prediction entry point and PNG output were smoke-tested locally with PersistBench 0.1.7 (upstream commit `c888e25bfcfc405b54dc1da46764ad9e85d277ce`).

## Exploratory sample result

Four [released sample cases](https://huggingface.co/datasets/persistbench-neurips26/PersistBench/tree/main/samples), all from **one source video**, with 12 evenly spaced invisible frames per case. Scores below are percent target-mask pixels covered by some observed RGB ray, not verified object presence. Target masks and pixels are used only in the diagnostic, never in model inference.

| Cases | Frame-only | Causal memory | Bidirectional memory |
|---|---:|---:|---:|
| Static (2) | 0.0 | 78.3 | 99.0 |
| Dynamic (2) | 0.0 | 35.1 | 61.1 |

The added colors lowered masked RGB error on both static cases and raised it on both dynamic cases. Filling a pixel from a known ray does not establish the object is really there at that time. Dynamic motion is the next model improvement, and these cases are not a leaderboard evaluation. [Per-case diagnostics](benchmarks/persistbench-ray-memory-samples.json).

## Diverse-source diagnostic

Freeze the same three configurations. Select eight static and eight dynamic cases from checksum-verified rendered archives 7 and 3, with one case per source and excluding the original sample source. Within each subset, sort case paths by SHA-256 of `ray-diagnostic-v1/<case path>`, then take the first eight not already represented. Evaluate 12 evenly spaced invisible frames per case. The earlier four samples were not included.

| Cases | Frame-only masked MAE | Causal masked MAE | Bidirectional masked MAE | Bidirectional mask coverage |
|---|---:|---:|---:|---:|
| Static (8) | 126.13 | 70.58 | 46.08 | 99.80% |
| Dynamic (8) | 80.26 | 61.57 | 55.21 | 64.60% |

Masked MAE is mean absolute RGB error on 0–255 channel values, where smaller is better. The offline memory candidate is worth an official pilot; unseen moving-foreground gaps remain. No score here is comparable to the leaderboard. [Per-case diagnostic results](benchmarks/persistbench-ray-memory-external.json).

## Evaluation gate

Use the [official inference and scoring pipeline](https://github.com/guangzhaohe/PersistBench#evaluation), initially on a small pilot, followed by the published 2,000-case run only for a promising candidate. For inference, use either `scripts/persistbench_adapter.py:CausalRayMemory` or `scripts/persistbench_adapter.py:BidirectionalRayMemory` as `--model`. Keep throughput, all three official metrics, and dynamic failure cases. Do not select on or train on benchmark labels. The scorer needs a CUDA metric worker, the pinned SAM2 and DINO models, and the [default Qwen judge](https://github.com/guangzhaohe/PersistBench/blob/main/serving/qwen/README.md) through DashScope or separate self-hosting. The [official submission instructions](https://github.com/guangzhaohe/PersistBench/blob/main/docs/submissions.md) require full coverage and the packaged report from the unmodified scoring tool. If the verified comparable score clears the live gate, package and submit; a diagnostic score cannot clear it.
