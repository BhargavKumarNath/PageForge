# GPU session 1 protocol

Written before the session is run. Deviations go at the bottom. Script: `benchmarks/gpu_session_1.py`.

```bash
uv run --locked --extra cu13 python benchmarks/gpu_session_1.py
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

Two runs on 2026-12-29, both complete: `20261229T162708Z-e4cd71c09.json` (run 1) and `20261229T163453Z-fa8a12c4b.json` (run 2).

- **CUDA headers added by hand.** The Windows `cu13` install has no CUDA headers, so CuPy could not compile. `nvidia-cuda-runtime` 13.0.96 was installed next to it before the runs. It is now part of the `cu13` extra and `uv.lock`.
- **Two runs instead of one.** The protocol asks for one. Both are kept and reported.
- **Throttling.** The repeated `tests` section of run 1 was still throttled in 6.9% of its samples, above the 5% limit. It holds pass or fail results, no timings, so nothing is voided. All timing sections were at or below 2.0%.
- **`graph` has no telemetry.** It takes 0.25 s and the sampler reads once a second. Its launch costs have no clock or temperature record.
- **Impossible power readings.** 12 samples, all in `tests`, read exactly 590.01 W on a laptop GPU. They are sensor errors. No decision uses power.
- **The `fused` variant was not fused on TinyLlama and Qwen3.** See the first result.

## Results

All numbers measured, run 1 / run 2, unless labelled.

**`tests`.** 67 of 67 GPU tests passed in both runs.

**1. `profile`: cause open by the protocol's rule, and the question was based on a false premise.**

| | GPT-2 | TinyLlama |
|---|---|---|
| `DynamicCache` step | 6.47 / 5.64 ms | 19.70 / 19.00 ms |
| Paged step | 8.00 / 6.68 ms | 26.19 / 25.07 ms |
| Gap | 1.54 / 1.04 ms | 6.49 / 6.07 ms |
| Relative overhead | +24% / +18% | +33% / +32% |
| Relative overhead in the README, from November | +21% | +28% |

- **Fused scatter never ran on TinyLlama.** The profiler shows 46 `paged_copy` launches per step (2 gathers, 44 per-layer scatters) and no `paged_scatter_layers` launch. On GPT-2 it shows the fused launch. The code explains it: for a single new token, rotary embeddings give K and V different strides on an axis of length 1, and the kernel's input check declined them. Fixed after the session. The same code, model code and transformers version produced the 3.14 ms in the README, so that figure almost certainly measures the fallback too [inferred, not profiled then].
- **Share of the gap removed by each ablation:**

| Ablation | Run 1 | Run 2 |
|---|---|---|
| Page table cached | -5% | -2% |
| Gather skipped | -41% | 7% |
| `cat` input contiguous | -93% | -26% |
| Scatter skipped | 21% | 86% |
| Sum | -118% | 65% |

- **Run 1's shares are unusable.** Four of its 36 trials have medians of 39 to 46 ms, against 20 to 28 ms for the rest, and the protocol averages trials. Run 2 has none. (Not in the protocol, computed afterwards: with the median over trials, skipping scatter removes 84% in run 1 and 88% in run 2.)
- **The 70% rule is ambiguous.** It asks what the ablations explain "together". Reading A, the sum of the four shares: 65%, so the cause is open. Reading B, the largest single ablation: 86%, so scatter explains the gap. The rule should have said which. The stricter reading A stands as the formal result.
- **The page-table upload is not the cause.** Caching it made the step slightly slower in both runs, and it costs 0.05 ms of host time.
- **Still open:** the TinyLlama gap with the fused kernel actually running. Not measured.

**2. `contexts`: logits bit-identical everywhere (maximum difference 0.0).**

| Model, tokens | `DynamicCache` | Paged | Gap |
|---|---|---|---|
| Qwen3-0.6B, 1024 | 32.58 / 32.96 ms | 40.55 / 40.78 ms | 7.97 / 7.82 ms |
| Qwen3-0.6B, 2048 | 33.09 / 32.73 ms | 40.67 / 41.09 ms | 7.58 / 8.36 ms |
| Qwen3-0.6B, 4096 | 33.17 / 32.72 ms | 40.68 / 40.70 ms | 7.51 / 7.98 ms |
| TinyLlama, 1024 | 19.28 / 20.34 ms | 25.49 / 25.52 ms | 6.21 / 5.18 ms |
| TinyLlama, 1900 | 19.08 / 20.80 ms | 25.24 / 27.79 ms | 6.16 / 7.00 ms |

- **The gap does not grow with length.** Copy arithmetic predicts that the extra copy costs 1.0 ms more at 1024 tokens and 4.2 ms more at 4096 [model]. That did not show up in the step time. Even `DynamicCache`, which also copies the history once, stays flat.
- The memory does grow: at 4096 tokens the paged path peaks 463 MB higher than `DynamicCache`, close to one full copy of the 470 MB of KV.
- These steps also used the per-layer fallback on both models.

**3. `layouts`: decision, slabs.** Outputs are bit-identical between layouts and within 1.5e-6 of the fp64 reference.

| Slab time / token-major time | Run 1 | Run 2 |
|---|---|---|
| 32 x 256 (decides) | 0.627 | 0.631 |
| 32 x 1024 (decides) | 0.610 | 0.613 |
| 8 x 4096 (decides) | 0.556 | 0.560 |
| 1 x 4096 | 1.060 | 1.066 |
| Append | 1.035 | 0.989 |
| Swap-out | 0.813 | 0.849 |

Slabs read KV at 181 to 232 GB/s in the deciding cases, but at 58 to 59 GB/s for a single sequence, where only 8 thread blocks are active.

**4. `graph`: decision, CuPy kernels inside `torch.cuda.graph`.** Every probe passed in both runs. A by-value offset keeps its captured value on replay, which confirms weakness 4 of the plan. 100 launches cost 1.48 / 1.59 ms of host time eagerly and 0.019 / 0.022 ms replayed.
