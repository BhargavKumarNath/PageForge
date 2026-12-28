# GPU session 1 protocol

Written before the session is run. Deviations go at the bottom. Script: `benchmarks/gpu_session_1.py`.

```bash
uv sync --locked --extra cu13 && uv run --no-sync python benchmarks/gpu_session_1.py
```

Run it on the RTX 4070 with nothing else using the GPU, on mains power, from a clean checkout of the commit under test. Raw results go to `benchmarks/results/gpu_session_1/<UTC time>-<commit>.json`. No run overwrites another. The file is rewritten after each section, so a crash loses at most one section.

## Budget (modelled, not measured)

| Section | Time | Peak device memory |
|---|---|---|
| `tests`: all test suites and the GPU attestation | 2 min | 1 GB |
| `profile`: TinyLlama gap | 3 min | 2.6 GB |
| `contexts`: 1k to 4k tokens | 4 min | 2.7 GB |
| `layouts`: token-major against slabs | 2 min | 4.0 GB |
| `graph`: CuPy inside `torch.cuda.graph` | under 1 min | under 0.1 GB |
| Total, including model loads | **about 12 min** | **4.0 GB, plus about 0.5 GB of CUDA context** |

The first run also downloads the CUDA packages (about 3 GB) and models (GPT-2, TinyLlama 2.2 GB, Qwen3-0.6B 1.5 GB). The script caps its own allocations at 6.5 GB, so going over fails with an out-of-memory error instead of spilling into system memory and distorting the timings.

## Questions and fixed methods

1. **`profile`. Why does fused scatter leave 3.14 ms on TinyLlama but 0.70 ms on GPT-2?**
   - Re-measure both gaps: 12-token prompt, 10 warm-up and 60 timed decode steps, 6 trials, rotated order, CUDA events.
   - Ablate one part of the paged step at a time on TinyLlama: page-table upload cached, gather skipped, `cat` input made contiguous, scatter skipped. The skipping variants produce wrong logits and are used for timing only.
   - Host time inside the page-table upload, gather, scatter and whole cache update, per step.
   - torch profiler over 20 steps: GPU time per kernel name, launches per step, and GPU idle time between kernels.
   - *Reading it:* an ablation explains the share of the gap that disappears with it. If the ablations together explain less than 70%, the cause is still open and the write-up says so. The first suspect is the blocking page-table upload.
2. **`contexts`. What do the two full-history copies cost at real lengths?**
   - `DynamicCache` against `PagedKVCache` (fused). Qwen3-0.6B (bf16) at 1024, 2048 and 4096 tokens; TinyLlama (fp16) at 1024 and 1900, since it stops at 2048.
   - Random token prompt, 5 warm-up and 30 timed steps, 5 trials, rotated order. Peak allocated memory of each, including scratch.
   - Logits of 8 greedy steps compared with `DynamicCache`. Anything but exact equality is a failure.
3. **`layouts`. Token-major rows or per-layer slabs for in-place decode?**
   - Qwen3-0.6B geometry (28 layers, 8 KV heads, 2 query heads each, head_dim 128, page size 16) in bf16, 2048 pages in random order. One attention-shaped read kernel, compiled twice with only the address function changed.
   - Batch x length: 32 x 256, 32 x 1024, 8 x 4096, 1 x 4096. A pass is one launch per layer. 20 passes per round, 2 rounds, layouts alternated.
   - Also: appending one token per sequence, and copying one 4096-token sequence out (the swap path).
   - Outputs of the two layouts must be bit-identical, and match an fp64 reference to 1e-3 relative error. Otherwise the timings are void.
   - *Decision:* Phase 2 uses slabs if their median read time is at most 1.02x token-major in all three cases with batch 8 or more. Otherwise token-major stays and section 3 of the plan changes. Append and swap-out are reported and do not decide.
4. **`graph`. Does a CuPy kernel replay inside `torch.cuda.graph`?**
   - A kernel that reads its offset from a device buffer must follow changes to data and offset on replay.
   - A kernel that takes the offset by value is expected to keep the captured one. This confirms weakness 4 in the plan.
   - A graph mixing torch and CuPy work must match eager execution, and the production gather and fused scatter must capture unchanged.
   - Launch cost of 100 kernels, eager against replayed.
   - *Decision:* if the first or third check fails, Phase 3 uses `cuda.core`.

## Rules

- No trial count, length or threshold changes after seeing a result.
- Clocks, temperature, power and throttle reasons are sampled every second throughout.
- If more than 5% of a section's samples show thermal slowdown (reason bits 0x08, 0x20 or 0x40), the section is repeated once after a 60 s pause. Both attempts are kept, and the later one counts.
- Every timing is stored raw.

## Deviations

(none yet)
