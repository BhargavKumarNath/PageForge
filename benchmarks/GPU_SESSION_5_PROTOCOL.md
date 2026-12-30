# GPU session 5 protocol: how fast could prefix packing be at best?

Written before the session is run. Deviations and results go at the bottom. Script: `benchmarks/gpu_session_5.py`.

```bash
uv run --locked --extra cu13 python benchmarks/gpu_session_5.py
```

## Why gate E needs a second look

[Session 4](GPU_SESSION_4_PROTOCOL.md#results) met gate E: by session 2's formula, packing could gain at most 1.71x. That verdict stays on record. The formula has a gap that its numbers show:

- It assumes that the kernel's time follows the bytes it **asks for**. On this workload it asks for 151 MB per layer and takes 0.22 ms, which is 686 GB/s. The memory delivers at most 256 GB/s. So the L2 cache already serves most of the repeated reads of the shared prefix. PAT reports the same effect, see section 2 of the plan.
- Packing cannot save what the cache already saves. It still has to read every distinct byte from memory once: 21 MB per layer, 2.3 ms per step at 256 GB/s. That bounds the gain at 1.43x [model].

A model is not enough to drop a phase that a gate allows. This session measures the bound. It needs no packed kernel.

## Method

Workload, model, batch and counts are those of `packing` in session 2: Qwen3-0.6B in bf16, 32 requests, a shared prefix of 1024 tokens and about 128 tokens of their own, CUDA graphs, 10 rounds with the median of 16 steps each. Three batches take turns in rotated order:

| Batch | Each request holds | It stands for |
|---|---|---|
| `shared` | the prefix and 128 tokens of its own | sharing without packing, as shipped |
| `same_bytes` | 160 tokens of its own, no page shared | a perfect packed step: 32 x 160 tokens are as many bytes as the prefix once and 32 x 128 tokens |
| `own_only` | 128 tokens of its own, no page shared | a packed step for which the prefix costs nothing |

A real packed step reads the same bytes as `same_bytes`. On top of that it does the arithmetic of all query heads over the prefix, and merges two partial results per query head. So `shared` / `same_bytes` is more than packing can gain with this kernel.

## Question

**Could packing reach 1.5x?** The value of a round is the step time of `shared` over that of `same_bytes`.

- *Met* (the whole 95% interval is at least 1.5): packing is built, and stays only if it measures 1.5x itself.
- *Undecided:* packing is built as well, since the bound does not rule it out.
- *Failed* (the whole interval is below 1.5): packing cannot reach its goal. It is not built, and the write-up says so.
- *Void* if the first 64 pages of `shared` are not the same in all rows, or if any first page is the same in the other two batches.

Reported: `shared` / `own_only`, and the kernel's GPU time in each batch from the profiler, after all wall times.

## Rules

As in session 4: mains power, no other program on the GPU, at most 50 °C at the start, one repeat of a section with more than 5% thermally throttled samples. The first run that completes counts.

## Runs

| Run | Code (`files_sha256`) | File in `benchmarks/results/gpu_session_5/` |
|---|---|---|
| 1 | `4aa4f7cbd820ec35e9a9164d5abcda10e883fb5d3fd5da5b7b4ec613bc12485d` | `20261230T062734Z-4aa4f7cbd.json` |

No deviations. 4.2 minutes, no thermal throttling, no repeat.

## Results

Measured on the RTX 4070 Laptop. Brackets hold the 95% interval.

**Could packing reach 1.5x? No: at most 1.26x [1.263, 1.265].** The run is valid: all 64 prefix pages were the same in every row of `shared`, and no first page was shared in the other batches.

| Batch | Step | Kernel, per step | `shared` / this |
|---|---|---|---|
| `shared` | 12.78 ms | 6.01 ms | |
| `same_bytes` | 10.11 ms | 2.96 ms | **1.26x** |
| `own_only` | 9.67 ms | 2.46 ms | 1.32x [1.319, 1.324] |

- Even a prefix that costs nothing at all would give 1.32x. So the missing gain is not a question of how well a packed kernel is written.
- **Prefix packing is not built.** Sharing without packing stays.
- This holds for this GPU, whose L2 cache holds one layer's 4 MB of shared KV, and for a 1024-token prefix at batch 32 on Qwen3-0.6B. A prefix that does not fit in the cache, or a model with more of its time in attention, was not measured.
