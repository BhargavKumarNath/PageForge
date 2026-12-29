# GPU session 2 protocol

Written before the session is run. Deviations go at the bottom. Script: `benchmarks/gpu_session_2.py`. It covers what the plan called sessions 2 (kernels) and 3 (engine and external baselines), and the GPU part of Phase 4.

```bash
uv run --locked --extra cu13 python benchmarks/gpu_session_2.py
```

Run it on the RTX 4070 with nothing else using the GPU, on mains power, from a clean checkout of the commit under test. Raw results go to `benchmarks/results/gpu_session_2/<UTC time>-<commit>.json`. No run overwrites another. The file is rewritten after each section, so a crash loses at most one section.

## Budget (modelled, not measured)

| Section | Time | Peak device memory |
|---|---|---|
| `tests`: all test suites and the GPU attestation | 4 min | 1.5 GB |
| `attention`: the decode kernel, its options, and FlashAttention | 2 min | 2.8 GB |
| `gap`: session 1's open question | 2 min | 2.6 GB |
| `engine`: step time against the bandwidth floor | 2 min | 4.8 GB |
| `traffic`: throughput and latency against transformers | 6 min | 5.5 GB |
| `pressure`: twice more KV than fits | 5 min | 3.5 GB |
| `packing`: is reading shared pages once worth building? | 1 min | 3.0 GB |
| Total, including model loads | **about 23 min** | **5.5 GB, plus about 0.5 GB of CUDA context** |

The script caps its own allocations at 6.5 GB, so going over fails with an out-of-memory error instead of spilling into system memory. Models: GPT-2, TinyLlama-1.1B, Qwen3-0.6B, all used in session 1.

## How a gate is decided

Session 1's rules were ambiguous in two places. This is the rule for every gate below, with no exception.

- Variants run back to back in each round, in rotated order. A round gives one value: the ratio of medians, or an efficiency.
- The estimate is the median over rounds. Its 95% interval comes from 10,000 bootstrap resamples of the rounds with a fixed seed.
- **Met:** the whole interval is on the right side of the limit. **Failed:** the whole interval is on the wrong side. **Undecided:** anything else.
- A gate over several cases is met if every case is met, failed if any case failed, and undecided otherwise.
- Undecided is written up as "not shown". It changes no design choice.

## Questions and fixed methods

1. **`tests`. Does the 4070 compute what the CPU computes?** Every suite (tests that need a C++ compiler are not run on that laptop; they ran on Linux), including: the 32 golden hashes of the decode kernel, stale table entries, engine graphs against eager execution bit for bit, and the engine under failures. *Decision (C):* any differing golden hash means the CPU no longer vouches for the GPU. Then the sections below still run, and the plan's section C is reopened.
2. **`attention`. What does the decode kernel cost next to FlashAttention's, and what do its guarantees cost?**
   - One decode step of one layer: store the new K and V, attend over the whole history. A pass is 4 layers. bf16, pages in random order, KV geometry of Qwen3-0.6B (8 KV heads, 2 query heads each, dim 128) and TinyLlama (4, 8, 64).
   - Batch x tokens: 32 x 512, 32 x 2048, 8 x 2048 decide. 1 x 2048 is reported.
   - Variants: `paged` as shipped; `no_tags`, without the generation check; `fast`, without the bit contract (the compiler may fuse and reorder); `flash`, FlashAttention 2.8.3.post2.
   - 20 rounds per variant after one that is not counted. Each is one replay of a CUDA graph with 10 passes, timed with CUDA events. So no variant waits for Python, and this is how the engine runs.
   - **How FlashAttention runs here:** its own kernels, compiled from the official source for sm_89 on Linux and launched through CuPy (`benchmarks/flash/`), with the parameters and split count that `flash_attn_with_kvcache` would choose. It has no official Windows wheel. Its pages hold 256 tokens because it accepts nothing smaller, ours hold 16. That favours FlashAttention.
   - Outputs of all variants must match an fp64 reference to a relative error of 1% per query head (bf16 alone rounds by up to 0.4%). A variant that does not match is void, and so is every gate that uses it.
   - *Gate B:* `paged` / `flash` at most 1.10. Failed: the engine moves to FlashAttention's kernel and 256-token pages, and ours stays as the reference.
   - *Gate C:* `paged` / `fast` at most 1.05. Failed: the bit contract becomes a verification mode.
   - *Gate F:* `paged` / `no_tags` at most 1.01. Failed: tags stay on, and the write-up gives the cost.
3. **`gap`. How far is the old cache path from `DynamicCache` now that fused scatter really runs?** GPT-2 and TinyLlama in fp16, method of session 1 (12-token prompt, 10 warm-up and 60 timed steps), 10 trials. An untimed run counts how often the one-launch scatter ran. If it fell back even once, the result is void. Reported as the median over trials. No gate.
4. **`engine`. How close is a batched decode step to the bandwidth floor?**
   - Qwen3-0.6B in bf16. Batch 1, 8 and 32. Random prompts of 480 tokens less half the batch, then 64 timed decode steps, so lengths average 512. CUDA graphs are on in every second step. Wall clock around `Engine.step`, which includes scheduling, uploads and reading the tokens back. 10 rounds, and the median step of each.
   - The floor is the time to read every weight that a step uses and the batch's KV (its actual lengths) once at 225 GB/s, the copy speed measured in November. The input embedding counts only if it is also the output layer.
   - *Gate D:* floor / step time at least 0.70 at batch 32 with graphs.
   - The same measurement for TinyLlama at batch 32 is reported.
5. **`traffic`. What does a user get, next to transformers' own continuous batching?**
   - Qwen3-0.6B in bf16, greedy, end of text ignored, at most 32 requests at a time, 2.0 GB of KV for each engine. All requests arrive at once.
   - `random`: 96 requests, prompts of 16 to 512 tokens, outputs of 16 to 256, uniform, fixed seed. `shared`: 64 requests with one 1024-token prefix, 16 to 128 tokens of their own, 128 output tokens.
   - 3 trials in rotated order, after a warm-up run of 8 short requests that is not counted.
   - Output tokens per second from the first submission to the last token; time to first token and time between tokens, median and 99th percentile; peak device memory with the weights.
   - transformers runs with its defaults, except for the KV size and a limit of 4096 tokens per step. Without that limit it sizes itself for the whole card, over this session's memory cap. Our limit is 512. It runs once with its default block of 256 tokens and once with 32. Its better throughput counts.
   - **Limitation:** transformers has a faster decode path that needs FlashAttention, which it cannot get here (no Windows build for torch 2.14). So this is its SDPA path. nano-vLLM needs FlashAttention and vLLM needs Linux; both stay open. No gate, and no claim about engines that did not run.
   - At least 90% of the requests must start with the same token in both engines, otherwise the comparison is void.
6. **`pressure`. Does every request get the same bits when only half of the KV fits?**
   - Qwen3-0.6B in bf16, `exact=True`, 16 slots, 24 requests with prompts of 64 to 512 tokens and 64 to 128 output tokens. The reference runs each request alone in the same engine. The pool then shrinks to half of what the 16 largest requests hold at their ends.
   - Every row of logits is hashed on the device (64 bits), including the ones that a preempted request computes again.
   - *Gate G:* with recomputation forced, with swapping forced, and with the calibrated choice: every request completes, all tokens and all hashes equal the reference. One difference fails it. The write-up then says how many rows differ.
   - Also reported, 3 trials in rotated order: total time of each of the three, the calibrated costs, and what the scheduler chose. Not a gate: how many requests give the same tokens with `exact=False`.
7. **`packing`. Could reading shared pages once per batch pay off?** (Decides Phase 5.)
   - Qwen3-0.6B in bf16. 32 requests share a 1024-token prefix and have about 128 tokens of their own.
   - The wall clock gives the step time `T` with graphs: 10 rounds, median of 16 steps each. After that, the profiler gives the decode kernel's GPU time per step, `K`, without graphs: 10 rounds of 8 steps.
   - Reading each shared page once would save at most `s = 1 - (1024 + 32 * 128) / (32 * 1152) = 86%` of `K`, so the speed-up is at most `T / (T - s * K)`.
   - *Gate E:* that bound is at least 1.5, the gain the plan asks of packing. Failed or undecided: packing is not built.

## Rules

- No question, count, length or threshold changes after seeing a result.
- Clocks, temperature, power and throttle reasons are sampled five times a second throughout. Power readings above 200 W are sensor errors on this laptop and are marked, not deleted.
- If more than 5% of a section's samples show thermal slowdown (reason bits 0x08, 0x20 or 0x40), the section is repeated once after a 60 s pause. Both attempts are kept, and the later one counts.
- The profiler can stay attached to a process and slow it down. Only `packing` uses it, last, after its own wall-clock timings.
- Every timing is stored raw.
- The first run that completes counts. If a section fails, only that section is run again with `--only`, and both files are kept.

## Deviations

Run 1 on 2026-12-29, commit `3aa27ef`: `20261229T210304Z-3aa27ef48.json`, and `20261229T210434Z-3aa27ef48.json` for the repeat of the failed sections.

- **Six of seven sections crashed, in both files, before any timing.** No gate has a result. The cause was a bug of ours: `CudaBackend` handed tensors to CuPy through DLPack, which makes CuPy's own stream wait for torch's. CUDA forbids that while torch's stream is being captured into a graph (error 906). Torch then stayed on the broken capture stream, so the next section failed too, whatever it did: that is why `gap` failed.
- **Why the rehearsal missed it:** it replaced the method that had the bug.
- **Fixed after run 1:** the backend passes plain addresses. A failed capture restores the stream and leaves no graph behind. The rehearsal now runs the real `CudaBackend` on a stand-in for CuPy, which gives the same error in the same sections with the old code.
- **The whole session is run again on the fixed code.** No question, method, count or threshold has changed. The rule that the first complete run counts applies to that run.

## Results of run 1

Only `tests` finished. All numbers are measured on the RTX 4070 Laptop, driver 621.24.

- **The 4070 gives the same bits as the CPU:** all 32 golden hashes are equal, also with other page placements and page sizes. By the decision rule for C, the CPU's checks vouch for the GPU. The speed part of gate C is open.
- **Stale entries are caught on the GPU:** 165 of 165 injected faults, and the other requests keep their bits.
- **GPU tests:** 104 passed, 20 failed. 19 tests capture a graph or use the engine, which does. The last one, `test_copy_round_trip`, ran right after a failed capture and died on its first allocation. So the engine has not completed a request on a GPU yet.
- **Tests without a GPU:** 82 Rust and 167 Python tests passed, 0 failed, 130 not run (no C++ compiler on that laptop).
