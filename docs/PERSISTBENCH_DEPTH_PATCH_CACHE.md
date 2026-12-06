# CPU depth-aware RGB patch memory

[GEN3C](https://research.nvidia.com/labs/toronto-ai/GEN3C/) renders a depth-backed RGB cache into the requested view before a video diffusion model refines it. [TrajectoryCrafter](https://arxiv.org/html/2609.20819v1#A6.SS1) also warps observed RGB into the target camera before filling missing content. This experiment isolates the reprojection idea. It adds neither diffusion nor a trained Belief-JEPA checkpoint.

Every eight frames, cache 7×7 RGB patches around ORB matches across nearby input frames. Infer center depth from the supplied poses and intrinsics. Reject ambiguous matches, low-parallax rays, points behind either camera, and large reprojection errors. Treat each small patch as locally fronto-parallel and splat it with a depth test into the target camera. Current same-time RGB remains authoritative; cached patches can fill holes or replace equally old or older colors. If depth is unavailable, preserve the existing rotation-only renderer. The cache looks back at most 32 input frames in each pass. This is sparse, assumes scene points are static while triangulating, and does not predict independent object motion.

- **Ray**: existing nearest-observation bidirectional ray renderer.
- **Rotation-only patches**: same selected RGB patches, ignore translation when projecting them.
- **Depth patches**: finite-depth reprojection using both rotation and translation.

The comparison uses only the permitted input clip and camera parameters. The bidirectional versions can use later frames from that input clip, not the target clip, so they are not online trackers. Reference RGB and masks are used for diagnostics only.

Run the CPU inference adapter with `scripts/persistbench_adapter.py:BidirectionalDepthPatchCache` or its strictly causal counterpart `scripts/persistbench_adapter.py:DepthPatchCache`. Existing adapters and model defaults are unchanged.

## Real-video diagnostic

Use the official rendered release, shards 4 (dynamic) and 8 (static), verifying their SHA-256 values. Within each subset, rank case paths by the SHA-256 of `depth-patch-v1/<case path>` and choose 12, at most one per original video and excluding sources used in the earlier RGB ray/motion diagnostics. Score masked RGB mean absolute error (MAE, lower is better) on 12 evenly spaced fully invisible frames per case; average equally across source videos. This does not measure official object permanence.

| Subset | Sources | Ray MAE | Rotation-only patch MAE | Depth patch MAE | Target pixels changed by depth |
|---|---:|---:|---:|---:|---:|
| Static | 12 | 36.0935 | 36.0930 | 36.0759 | 0.044% |
| Dynamic | 12 | 59.9302 | 59.9302 | 59.9273 | 0.011% |

The paired source bootstrap intervals for depth minus ray MAE include zero: −0.0483 to +0.0010 (static), and −0.0073 to 0.0000 (dynamic). Mean CPU inference time observed during the diagnostic was about 1.28× the ray baseline across both sets. The implementation does correct known translation in a controlled textured-plane test (42.07 → 35.74 MAE; rotation-only patches remain at 42.07), but it almost never changes the target object on the released clips. 154 of 288 scored times (83 static, 71 dynamic) are more than 32 frames away from *any* input frame annotated as showing part of the target. Those annotations are used only in this retrospective measurement, not by the renderer.

Keep this experiment opt-in. The result argues against relying on sparse, short-lived patches here; it does not show that depth-aware reprojection is ineffective. A more informative follow-on would measure target coverage from a denser, longer-lived cache before adding an image generator, and keep the static and moving split separate.

```sh
OPENBLAS_NUM_THREADS=1 python scripts/evaluate_persistbench_patch_cache.py shard-0004.tar \
  9ab877f3fd255401c69870904fe4b54a2172185b46ea3d5598f6a6b2c55ad133 dynamic.json --subsets dynamic --per-subset 12
OPENBLAS_NUM_THREADS=1 python scripts/evaluate_persistbench_patch_cache.py shard-0008.tar \
  d095f97aedb27921006a7e707be8fd5826b2e70b94ed7af30b3a0f1eb2ed3186 static.json --subsets static --per-subset 12
```

[Per-case CPU results](benchmarks/persistbench-depth-patch-cache.json). Nineteen PersistBench tests passed; both adapters wrote exact RGB PNGs in a PersistBench 0.1.7 identity-camera smoke test. No official score or submission.
