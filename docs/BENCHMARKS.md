# Benchmarks

How the numbers were made, what they are, and how to repeat them. Newest results first; older ones stay because later work refers to them.

## Method

- **The protocol comes first.** Questions, methods and the result that counts as failure are written down before a run. What went differently is listed under "Deviations".
- **Failures stay.** A failed goal keeps its verdict. A later attempt gets a new protocol and a new file.
- **Every number has a label:** measured, modelled or taken from a source.
- **Raw data is kept.** Only the scripts write `benchmarks/results/`, and they refuse to do so without a GPU. Nothing there is edited by hand.
- **Verdicts use intervals.** From session 2 on, a goal is met only if the whole 95% interval is on the right side. If it straddles the limit, the answer is "undecided".
- **Heat is watched.** A section with more than 5% thermally throttled samples is repeated once, and the write-up says so.

## Sessions

| Session | Question | Outcome |
|---|---|---|
| [Version 0.2](../benchmarks/PHASE4_PROTOCOL.md) | Page sizes, fused scatter, a second model | 1.8x the sequences with mixed lengths |
| [1](../benchmarks/GPU_SESSION_1_PROTOCOL.md) | Which pool layout? Do CuPy kernels work in CUDA graphs? | One slab per layer. Yes |
| [2](../benchmarks/GPU_SESSION_2_PROTOCOL.md) | Does the engine meet its goals? | D, E and G met, B and C failed, F undecided |
| [3](../benchmarks/GPU_SESSION_3_PROTOCOL.md) | Why is the kernel slow on TinyLlama? | The arithmetic of 8 query heads per KV head |
| [4](../benchmarks/GPU_SESSION_4_PROTOCOL.md) | The goals again, with a new kernel | B, D, E, F and G met, C failed |
| [5](../benchmarks/GPU_SESSION_5_PROTOCOL.md) | Can reading shared prefixes once pay off? | At most 1.26x, so it was not built |

The protocols call the goals "gates":

| Gate | Goal |
|---|---|
| B | The decode kernel takes at most 1.10x FlashAttention's time |
| C | Equal bits on CPU and GPU cost at most 5% |
| D | A decode step reaches at least 0.70 of the bandwidth floor at batch 32 |
| E | Reading shared pages once could gain at least 1.5x. This only allows building it |
| F | The generation check costs at most 1% |
| G | With half of the memory, every request completes with the same bits |

Protocols are records and are not rewritten. Where they mention "the plan" or a "phase", they mean an internal planning document. What it decided is now in [DESIGN_DECISIONS.md](DESIGN_DECISIONS.md).

## Files in `benchmarks/results/`

| File | Content |
|---|---|
| `gpu_session_N/<time>-<code>.json` | Raw data of one run: environment, timings, temperatures |
| `sessions.json` | The figures of the sessions that the dashboard shows, computed by `export_dashboard.py` |
| `tests.json`, `gpu_attestation.json` | The last complete test run on the GPU, and a hash of the code that ran |
| `results.json`, `phase4.json`, `profile.json`, `vllm_gpt2.json` | Version 0.2 |

## Run it yourself

You need an NVIDIA GPU with driver 580 or newer, and the `cu13` extra (see [CONTRIBUTING.md](CONTRIBUTING.md)).

```bash
uv run python benchmarks/gpu_session_4.py                    # the engine's goals
uv run python benchmarks/gpu_session_4.py --only attention   # one section, into its own file
uv run python benchmarks/gpu_record.py                       # does the recorded GPU run match this code?
uv run python benchmarks/export_dashboard.py                 # new results to the dashboard
```

The sessions refuse to start on battery, on a warm GPU, or while another program uses it. They need several GB of main memory.

Compare ratios, not milliseconds: absolute step times on the same laptop changed by 1.7x to 1.9x between two software versions.

## Not measured

Other GPUs, vLLM and nano-vLLM on the same workload, `transformers` with FlashAttention, and throughput under traffic with the current kernel. The 2.86x and 5.96x against `transformers` below are from session 2, with the older kernel and a GPU that was throttled by heat.

---

## GPU sessions 3 to 5

2026-12-30, same laptop. Protocols and all results: [session 3](../benchmarks/GPU_SESSION_3_PROTOCOL.md#results), [session 4](../benchmarks/GPU_SESSION_4_PROTOCOL.md#results), [session 5](../benchmarks/GPU_SESSION_5_PROTOCOL.md#results). Measured, unless labelled:

- **Session 3, why the kernel was slow on TinyLlama:** the arithmetic of 8 query heads per KV head. With the same bytes read it took 1.99x the time of one query head. The number of thread blocks was not the cause.
- **Session 4, the gates again with a kernel for the tensor cores:**

| Goal | Result | |
|---|---|---|
| At most 1.10x FlashAttention's time | 0.96x to 1.01x | met |
| Same bits on CPU and GPU for at most 5% | 1% to 2% on Qwen3, 1.77x to 2.23x the time on TinyLlama | **failed**, so it is a mode |
| At least 0.70 of the bandwidth floor (modelled) at batch 32 | 0.88, a step takes 15.5 ms on Qwen3-0.6B. TinyLlama: 0.90 | met |
| Generation check for at most 1% | at most 0.5% | met |
| Same bits with half of the KV memory, `exact=True` | 0 of 2,371 rows of logits differ | met |

- **Session 5, a negative result:** reading a shared prefix once per batch was planned, if it could speed up decode by 1.5x. It cannot. A batch that reads only the bytes which such a kernel must still read is 1.26x faster. The GPU's L2 cache already saves most of the repeated reads. So it was not built.
- **Not measured:** other GPUs, vLLM, nano-vLLM, transformers with FlashAttention, and traffic with the new kernel.

## GPU session 2

2026-12-29, native Windows 11, driver 621.24. Protocol, all results and deviations: [`benchmarks/GPU_SESSION_2_PROTOCOL.md`](../benchmarks/GPU_SESSION_2_PROTOCOL.md#results). Measured with the kernel of that day. The engine and kernel figures are superseded by [session 4](#gpu-sessions-3-to-5), the traffic figures were not measured again:

- **Engine:** a decode step at batch 32 and 512 tokens takes 16.3 ms on Qwen3-0.6B. That is 0.84 of the bandwidth floor (modelled); the goal was 0.70. TinyLlama reaches 0.72.
- **Against transformers' continuous batching:** 1282 against 454 output tokens per second on random lengths (2.86x), 1079 against 181 with a shared 1024-token prefix (5.96x). **Two limits:** transformers ran without FlashAttention, which it needs for its fast path and cannot get on this machine, and the GPU was throttled by heat in 67% of the samples. vLLM and nano-vLLM were not run.
- **Memory pressure:** with half of the KV memory that the requests want, all complete, and with `exact=True` every logit has the same bits.
- **The decode kernel lost to FlashAttention's on TinyLlama:** it takes 2.0x to 2.6x as long for batches of 8 and 32. On Qwen3-0.6B the two are equal within 1%. For a single sequence ours is much slower on both, 3.5x and 15x.
- **`PagedKVCache`, with fused scatter really running:** +1.09 ms (+19%) over `DynamicCache` on GPT-2, +1.20 ms (+7%) on TinyLlama.

## GPU session 1

2026-12-29, two runs, native Windows 11, driver 621.24. Protocol, all results and deviations: [`benchmarks/GPU_SESSION_1_PROTOCOL.md`](../benchmarks/GPU_SESSION_1_PROTOCOL.md#results). Measured, run 1 / run 2:

- **Correctness:** logits bit-identical to `DynamicCache` on Qwen3-0.6B up to 4096 tokens and TinyLlama up to 1900.
- **Pool layout:** one slab per layer reads KV in 0.56x to 0.63x the time of today's layout for batches of 8 and 32, and 1.06x for a single 4096-token sequence. PageForge 2.0 uses slabs.
- **CUDA graphs:** CuPy kernels replay inside `torch.cuda.graph`. Launching 100 kernels costs 1.5 ms of host time eagerly and 0.02 ms replayed.
- **Cost:** GPT-2 +24% / +18% over `DynamicCache`, TinyLlama +33% / +32%, Qwen3-0.6B about 8 ms on 33 ms, flat from 1k to 4k tokens. The TinyLlama and Qwen3 figures are for the per-layer fallback.
- Absolute step times are 1.7x to 1.9x the November ones, `DynamicCache` included (TinyLlama 19 ms, 10.69 ms then). OS, driver and torch all differ and the cause was not isolated, so compare overheads, not milliseconds.

## Version 0.2: sweeps, fused scatter, a second model, vLLM

Protocol written first: [`benchmarks/PHASE4_PROTOCOL.md`](../benchmarks/PHASE4_PROTOCOL.md). Script: `benchmarks/phase4.py`; numbers: `benchmarks/results/phase4.json` and `vllm_gpt2.json`.

**Page size** (302 MB budget, GPT-2 geometry, 20 random arrival orders, lengths 16 to 512): sequences admitted 29.1 / 28.8 / 28.0 / 26.9 for page size 8 / 16 / 32 / 64 (sd about 2.6), i.e. 1.82x to 1.68x the static 512-token layout; internal waste 1.2% / 2.6% / 5.2% / 10.0%; gather 226 / 221 / 197 / 197 GB/s. Decode latency is the same at every page size (paged overhead +86% to +87%). Pool size from 128 to 2048 pages gives 1.68x to 1.83x static at every size. The earlier "128 vs 15 sequences" figure is a best case; with mixed lengths the gain is about 1.8x.

**Fused scatter** (one kernel launch for all layers per decode step, pointers passed by value): GPT-2 paged decode p50 6.37 ms to 4.11 ms against 3.41 ms for HF DynamicCache, overhead +87% to +21%, a 76% smaller gap (trial range 0.62 to 0.75 ms). TinyLlama 1.1B (22 layers, 4 KV heads, GQA): 10.69 ms dynamic, 14.68 ms paged, 13.70 ms fused (+37% to +28%). Logits are bit-identical to DynamicCache for both models (max abs difference 0.0, 4 prompts x 50 steps).

**Correction.** The remaining gap was 0.70 ms on GPT-2 but 3.14 ms on TinyLlama. GPU session 1 found why the two are not comparable: fused scatter never ran on TinyLlama, so its "fused" figure is the per-layer path with the scatters moved to the end of the step. Fixed, and measured again in [GPU session 2](#gpu-session-2).

**vLLM** (0.33.0, isolated environment, GPT-2 fp16, batch 1, CUDA graphs on, `gpu_memory_utilization=0.5`): 1.35 ms per token (12 trials of (101 tokens minus 1 token) / 100, range 1.34 to 1.56). **Do not read this as a ratio against the PageForge numbers.** The two runs used different prompts, and vLLM was timed by wall clock over whole requests while PageForge was timed per step with CUDA events. vLLM also replays a captured CUDA graph with its own attention kernels, where PageForge runs eagerly through HF. It is not the floor for this GPU either: streaming GPT-2's weights once at the measured 225 GB/s takes about 1.10 ms (modelled). A comparison with the same prompts and the same clock is still to be run.

## Version 0.2: capacity, latency and kernels

All numbers: RTX 4070 Laptop GPU (sm_89, 8 GB), driver 595.99, PyTorch 2.14 (CUDA 13.0), CuPy 14.2, transformers 5.17, GPT-2 small fp16, page size 16. Reproduce with `uv run python benchmarks/run_benchmarks.py`; raw output in [`benchmarks/results/results.json`](../benchmarks/results/results.json).

### Capacity and memory

| Measurement | Static pre-alloc (512) | PageForge | |
|---|---|---|---|
| Sequences that fit in a 302 MB KV budget, lengths uniform in 16 to 512 (mean of 20 orders) | 16 | 28.8 | **1.8×** |
| Same budget, each sequence stopped at 59 tokens (best case) | 15 | 128 | 8.5× |
| KV memory held by 32 sequences at decode step 50 | 604.2 MB | 75.5 MB | 8.0× |
| Same 32 sequences in HF `DynamicCache` | | | 69.6 MB |

The mixed-length row runs the real allocator on random lengths until it is full. The best-case row admits real GPT-2 sequences until `MemoryError`, against the measured bytes of one `StaticCache(max_cache_len=512)`. "MB held" excludes the per-step gather scratch. The advantage depends on sequence length: it is largest for short sequences and shrinks as they approach the reservation.

### Latency

| Cache | P50 | P99 |
|---|---|---|
| HF `DynamicCache` | 3.79 ms | 5.87 ms |
| PageForge `PagedKVCache`, per-layer scatter | 7.14 ms | 10.31 ms |
| Overhead | **+88%** | **+75%** |

Batch 1, 9-token prompt, 6 trials × 100 decode steps (10 warm-up each), CUDA events, trial order alternated. This is the older per-layer path (`fused_scatter=False`). The default fused path is measured in [the 0.2 sweeps](#version-02-sweeps-fused-scatter-a-second-model-vllm).

**Where the overhead goes** (`uv run python benchmarks/profile_decode.py`, [`results/profile.json`](../benchmarks/results/profile.json)): GPU busy time per decode step is the same for both caches, 1.75 ms paged vs 1.79 ms `DynamicCache`, even though the paged step launches 27 more kernels (2 gathers, 24 per-layer scatters, one page-table upload). The difference is on the CPU: the paged update path spends **3.3 ms of host time per step** in Python and CuPy launch code, which matches the 3.35 ms P50 gap. At batch 1, GPT-2 decode is launch-bound for both caches, so the fix is fewer, cheaper launches, not faster kernels.

### Kernels and allocator

| | Measured |
|---|---|
| `gather_kv`, 2,048 tokens, all 144 layer-heads, random page order | **225 GB/s** (a plain device-to-device copy of the same bytes: 225 GB/s) |
| `scatter_kv_layer`, 2,048 tokens, one layer | 84 GB/s (1.5 KB strided writes per token) |
| Rust allocator through the Python bindings, before 0.3 | 34.9M pages/s (500 cycles × 16 sequences × 8 pages, 0 leaks) |

GB/s counts bytes read plus written.
