# GPU session 4 protocol: the gates again, with the tensor core kernel

Written before the session is run. Deviations and results go at the bottom. Script: `benchmarks/gpu_session_4.py`.

```bash
uv run --locked --extra cu13 python benchmarks/gpu_session_4.py
```

[Session 2](GPU_SESSION_2_PROTOCOL.md#results) failed gates B and C on TinyLlama's shape, and could not show F. [Session 3](GPU_SESSION_3_PROTOCOL.md#results) found the cause: the arithmetic of 8 query heads per KV head. Since then the kernel has two builds.

- **The fast build** computes on the tensor cores. It is the default of `Engine`. It checks generations. Its bits do not depend on placement, batch or sharing, but the CPU cannot reproduce them.
- **The exact build** keeps the bit contract. `Engine(exact=True)`, `verify` and the golden hashes use it.

The engine's default path changed, so D, E and G are measured again as well.

## Questions

Sections, cases, counts, limits and decision rules are those of session 2, and the script calls session 2's code. Only the names of the kernel variants mean something new, because the shipped kernel is another one.

| Gate | Question | Session 2 measured | Now |
|---|---|---|---|
| B | At most 1.10x FlashAttention's time | shipped kernel / FlashAttention | `paged` / `flash`: the same question, with the fast build as the shipped kernel |
| C | The bit contract costs at most 5% | shipped kernel, which kept it / the build without it | `exact` / `paged`: the same question, but the shipped kernel is the one without it |
| D | At least 0.70 of the bandwidth floor at batch 32 | `Engine` as a user starts it | the same |
| E | Reading shared pages once could gain at least 1.5x | bound from the kernel's share of a step | the same |
| F | The generation check costs at most 1% | shipped kernel / without the check | `paged` / `no_tags`: the same, both fast builds |
| G | Same bits with half of the KV memory | `exact=True` | the same |

- B, C and F: 32 x 512, 32 x 2048 and 8 x 2048 decide, on the shapes of Qwen3-0.6B and TinyLlama. 1 x 2048 is reported.
- `gap` and `traffic` of session 2 have no gate and are not repeated. So the throughput figures of session 2 remain those of the old kernel.

## What follows from each verdict

- **B failed:** then the choice is between FlashAttention's kernel for the shapes that need it, and ours with its cost stated. The generation check, exact mode and small pages count against the measured gap.
- **C:** the bit contract already is a verification mode, as session 2 required. The result says what that mode costs. Met on every case would mean that the fast build is not worth having.
- **D failed:** the plan's efficiency claim is withdrawn.
- **E failed or undecided:** packing is not built. **E met:** it is built, and stays only if it measures at least 1.5x on the workload of `packing`.
- **F failed or undecided:** the check stays on, and the write-up gives its cost.
- **G failed:** exact mode has a defect.

## Known before the run

The fast build was tuned on this laptop with the bench of `attention`, at the same shapes and sizes. So B, C and F are expected: about 0.97 to 1.01 for B, up to 2.2 for C, and about 1.002 for F. Those runs chose the kernel and are not results. No limit was adapted to them. D, E and G have not been tried with the new kernel.

## Rules

- As in session 2: rotated order, one value per round, bootstrap intervals, one repeat of a section with more than 5% thermally throttled samples, and raw timings in the file.
- Before the run the script checks mains power, other programs on the GPU, and at most 50 °C.
- The first run that completes counts. If a section crashes, only that section runs again, and both files are kept.
- About 6 minutes [model, from session 2's times].

## Runs

| Run | Code (`files_sha256`) | File in `benchmarks/results/gpu_session_4/` |
|---|---|---|
| 1 | `4aa4f7cbd820ec35e9a9164d5abcda10e883fb5d3fd5da5b7b4ec613bc12485d` | `20261230T061657Z-4aa4f7cbd.json`: `attention` |
| 2 | the same | `20261230T061900Z-4aa4f7cbd.json`: `engine` |
| 3 | the same | `20261230T062041Z-4aa4f7cbd.json`: `pressure` |
| 4 | the same | `20261230T062158Z-4aa4f7cbd.json`: `packing` |

## Deviations

- **Run 1 was stopped from outside** during `engine`, because the laptop ran low on main memory. The script had not failed. `attention` was complete and saved, so it counts and is not repeated. `engine` had printed and saved nothing. Written before the next run: `engine`, `pressure` and `packing` run with `--only`, each in a process of its own, so that memory is released in between. The code, questions, counts and limits stay the same.

## Results

Measured on the RTX 4070 Laptop, except the floors and the saved share, which are modelled. Brackets hold the 95% interval. No section was thermally throttled or repeated.

| Gate | Question | Session 2 | Now |
|---|---|---|---|
| B | At most 1.10x FlashAttention's time | failed | **Met**, 0.96x to 1.01x |
| C | The bit contract costs at most 5% | failed | **Failed**: 1% to 2% on Qwen3, 1.77x to 2.23x the time on TinyLlama |
| D | At least 0.70 of the bandwidth floor at batch 32 | met, 0.84 | **Met**, 0.88 |
| E | Packing could gain at least 1.5x | met, 1.87x | **Met** by its formula, 1.71x. See below |
| F | The generation check costs at most 1% | undecided | **Met**, at most 0.5% |
| G | Same bits with half of the KV memory | met | **Met** |

**1. `attention`.** Milliseconds per layer, and ratios. `paged` is the fast build, which `Engine` uses by default.

| Case | `paged` | `exact` | `flash` | B: `paged` / `flash` | C: `exact` / `paged` | F: `paged` / `no_tags` |
|---|---|---|---|---|---|---|
| Qwen3 32 x 512 | 0.278 | 0.282 | 0.286 | 0.970 | 1.015 | 1.002 [1.001, 1.003] |
| Qwen3 32 x 2048 | 1.082 | 1.108 | 1.124 | 0.963 | 1.024 | 1.001 [1.000, 1.001] |
| Qwen3 8 x 2048 | 0.274 | 0.278 | 0.280 | 0.979 | 1.014 | 1.003 [1.002, 1.003] |
| Qwen3 1 x 2048 (reported only) | 0.045 | 0.069 | 0.027 | 1.64 | 1.54 | 1.026 [1.017, 1.034] |
| TinyLlama 32 x 512 | 0.075 | 0.141 | 0.078 | 0.971 [0.964, 0.978] | 1.88 | 1.002 [1.002, 1.003] |
| TinyLlama 32 x 2048 | 0.279 | 0.495 | 0.282 | 0.992 [0.990, 0.994] | 1.77 | 1.003 [1.003, 1.005] |
| TinyLlama 8 x 2048 | 0.077 | 0.173 | 0.077 | 1.009 [1.005, 1.013] | 2.23 | 0.997 [0.996, 1.001] |
| TinyLlama 1 x 2048 (reported only) | 0.057 | 0.204 | 0.016 | 3.55 | 3.58 | 1.032 [1.031, 1.034] |

- The largest error against fp64 is 0.34%, and no fault was raised.
- **A single sequence is still slow:** 1.6x to 3.5x FlashAttention's time, and there the generation check costs 3%. We start one block per KV head, FlashAttention splits a sequence over many. The gates do not cover this case, because the engine is batched.
- **C failed by more than before,** because the build without the contract got faster, not because the exact one got slower.

**2. `engine`.** Decode steps at a mean length of 512 tokens, with graphs.

| | Floor | Step | Floor / step | Session 2 |
|---|---|---|---|---|
| Qwen3, batch 1 | 5.56 ms | 7.34 ms | 0.76 | 0.70 |
| Qwen3, batch 8 | 7.39 ms | 9.23 ms | 0.80 | 0.76 |
| Qwen3, batch 32 (decides) | 13.65 ms | 15.46 ms | **0.88** [0.881, 0.883] | 0.84 |
| TinyLlama, batch 32 | 10.84 ms | 12.02 ms | 0.90 | 0.72 |

**3. `pressure`.** Recomputation, swapping and the calibrated choice each complete all 24 requests in all 3 trials, with every token and all 2,371 rows of logits equal to the uncontended run.

- Total time: 3.84 s [3.82, 3.86] with recomputation, 3.78 s [3.77, 3.79] with swapping, 3.75 s calibrated, which chose to swap.
- With `exact=False`, 2,347 of the 2,371 rows differ, and 9 of 24 requests get other tokens. Session 2 had 304 rows and 1 request. The reference is the exact build, and `exact=False` now runs another kernel with other rounding, so nearly every row differs in some bit.

**4. `packing`.** The kernel takes 48% of a step [47%, 48%], 6.16 of 12.80 ms. By session 2's formula packing could gain at most 1.71x [1.68, 1.71].

**This formula is too generous.** It assumes that the kernel's time follows the bytes it asks for. Here it asks for 686 GB/s, from a memory that delivers at most 256, so the L2 cache already saves most of the repeated reads. [Session 5](GPU_SESSION_5_PROTOCOL.md) measures what is left.
