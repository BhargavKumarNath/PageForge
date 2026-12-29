# PageForge

**Paged KV-cache for LLM inference: a Rust allocator and scheduler, an attention kernel that reads pages in place, and a continuous batching engine for `transformers` models.**

**[Live dashboard](https://page-forge-five.vercel.app/)** · [CI](.github/workflows/ci.yml) · numbers below come from [`benchmarks/results/`](benchmarks/results/)

A from-scratch implementation of the core idea behind [vLLM's PagedAttention](https://arxiv.org/abs/2309.06180). Instead of reserving a KV-cache for `max_seq_len` tokens per sequence up front, sequences take fixed-size *pages* from a shared pool as they grow and hand them back when they finish.

There are two ways in:

- **`Engine`** (new in 0.3): many requests at once, with prefix sharing, and swap or recompute when memory runs out. **It does not have a successful GPU run yet:** the first attempt hit a bug, now fixed. Its tests run on the CPU, with the same kernel source.
- **`PagedKVCache`**: a drop-in `transformers` cache for one sequence. Everything measured below is this one.

Measured on an RTX 4070 Laptop GPU with GPT-2 small (fp16), on 2026-11-10:

| | Result |
|---|---|
| Capacity | About **1.8x** the sequences of a static 512-token layout in the same 302 MB, with mixed lengths of 16 to 512 tokens. Best case, when every sequence is short (59 tokens): 128 vs 15, or 8.5x |
| Correctness | Logits **bit-identical** to Hugging Face `DynamicCache` (max abs diff **0.0**, 4 prompts x 50 greedy steps) |
| Cost | Decode step P50 **+21%** over `DynamicCache` on GPT-2 (3.41 to 4.11 ms) with fused scatter (the default). TinyLlama 1.1B: +28%, but without fused scatter, see [below](#gpu-session-1) |
| Memory | 32 sequences at decode step 50 hold **75.5 MB** of pages, against 604.2 MB pre-allocated and 69.6 MB in `DynamicCache` |

**GPU status: unverified.** These numbers predate the 2.0 work. The last GPU run (2026-12-29, commit `3aa27ef`) passed 104 GPU tests and failed 20, all because of [one bug](benchmarks/GPU_SESSION_2_PROTOCOL.md#deviations) that is fixed since. `python benchmarks/gpu_record.py` reports whether the last GPU test run still matches the code.

What comes next, and why: [`docs/PAGEFORGE_2_PLAN.md`](docs/PAGEFORGE_2_PLAN.md). What changed: [`CHANGELOG.md`](CHANGELOG.md).

---

## The engine

```
requests -> Scheduler (Rust) -> one step of work -> Backend -> commit, or abort and nothing changed
            pages, tables,       decode batch,      Cuda: NVRTC kernels, CUDA graphs
            prefix index         prompt chunk,      Host: the same kernel source, compiled for the CPU
                                 swap
```

- **Attention reads pages in place.** One launch per layer stores the new token and attends over all of a sequence's pages. No gather, no concatenation. A decode step makes one upload, and tests count both exactly.
- **CPU and GPU give the same bits.** `paged.cu` compiles with NVRTC and with a C++ compiler, uses only correctly rounded operations, and adds in a fixed order. The RTX 4070 gives all 32 golden hashes of the CPU build (measured).
- **A stale block table entry cannot leak another request's memory.** Each entry carries its page's generation, and the kernel checks it. On a mismatch the request fails. All 275 injected faults were caught (measured, CPU). It does not catch a stale entry to a page that is still in use, see [the plan](docs/PAGEFORGE_2_PLAN.md#f-generation-tagged-pages-n1).
- **Twice more KV than fits is fine.** Every request completes. With `exact=True` every logit has the same bits as in an uncontended run (measured on the CPU with tiny models).

None of these ideas is new. The plan lists [who had them first](docs/PAGEFORGE_2_PLAN.md#2-research-findings). What is still open, and how it will be decided: [GPU session 2](benchmarks/GPU_SESSION_2_PROTOCOL.md).

## Version 0.2: sweeps, fused scatter, a second model, vLLM

Protocol written first: [`benchmarks/PHASE4_PROTOCOL.md`](benchmarks/PHASE4_PROTOCOL.md). Script: `benchmarks/phase4.py`; numbers: `benchmarks/results/phase4.json` and `vllm_gpt2.json`.

**Page size** (302 MB budget, GPT-2 geometry, 20 random arrival orders, lengths 16 to 512): sequences admitted 29.1 / 28.8 / 28.0 / 26.9 for page size 8 / 16 / 32 / 64 (sd about 2.6), i.e. 1.82x to 1.68x the static 512-token layout; internal waste 1.2% / 2.6% / 5.2% / 10.0%; gather 226 / 221 / 197 / 197 GB/s. Decode latency is the same at every page size (paged overhead +86% to +87%). Pool size from 128 to 2048 pages gives 1.68x to 1.83x static at every size. The earlier "128 vs 15 sequences" figure is a best case; with mixed lengths the gain is about 1.8x.

**Fused scatter** (one kernel launch for all layers per decode step, pointers passed by value): GPT-2 paged decode p50 6.37 ms to 4.11 ms against 3.41 ms for HF DynamicCache, overhead +87% to +21%, a 76% smaller gap (trial range 0.62 to 0.75 ms). TinyLlama 1.1B (22 layers, 4 KV heads, GQA): 10.69 ms dynamic, 14.68 ms paged, 13.70 ms fused (+37% to +28%). Logits are bit-identical to DynamicCache for both models (max abs difference 0.0, 4 prompts x 50 steps).

**Correction.** The remaining gap was 0.70 ms on GPT-2 but 3.14 ms on TinyLlama. GPU session 1 found why the two are not comparable: fused scatter never ran on TinyLlama, so its "fused" figure is the per-layer path with the scatters moved to the end of the step. Fixed, not yet re-measured.

**vLLM** (0.33.0, isolated environment, GPT-2 fp16, batch 1, CUDA graphs on, `gpu_memory_utilization=0.5`): 1.35 ms per token (12 trials of (101 tokens minus 1 token) / 100, range 1.34 to 1.56). **Do not read this as a ratio against the PageForge numbers.** The two runs used different prompts, and vLLM was timed by wall clock over whole requests while PageForge was timed per step with CUDA events. vLLM also replays a captured CUDA graph with its own attention kernels, where PageForge runs eagerly through HF. It is not the floor for this GPU either: streaming GPT-2's weights once at the measured 225 GB/s takes about 1.10 ms (modelled). A comparison with the same prompts and the same clock is still to be run.

## GPU session 1

2026-12-29, two runs, native Windows 11, driver 621.24. Protocol, all results and deviations: [`benchmarks/GPU_SESSION_1_PROTOCOL.md`](benchmarks/GPU_SESSION_1_PROTOCOL.md#results). Measured, run 1 / run 2:

- **Correctness:** logits bit-identical to `DynamicCache` on Qwen3-0.6B up to 4096 tokens and TinyLlama up to 1900.
- **Pool layout:** one slab per layer reads KV in 0.56x to 0.63x the time of today's layout for batches of 8 and 32, and 1.06x for a single 4096-token sequence. PageForge 2.0 uses slabs.
- **CUDA graphs:** CuPy kernels replay inside `torch.cuda.graph`. Launching 100 kernels costs 1.5 ms of host time eagerly and 0.02 ms replayed.
- **Cost:** GPT-2 +24% / +18% over `DynamicCache`, TinyLlama +33% / +32%, Qwen3-0.6B about 8 ms on 33 ms, flat from 1k to 4k tokens. The TinyLlama and Qwen3 figures are for the per-layer fallback.
- Absolute step times are 1.7x to 1.9x the November ones, `DynamicCache` included (TinyLlama 19 ms, 10.69 ms then). OS, driver and torch all differ and the cause was not isolated, so compare overheads, not milliseconds.

## Project history

This repo started as **SymboLR**, a genetic-programming engine in Rust that used MAP-Elites search to evolve symbolic learning-rate formulas of the form `lr = f(t, g, Δl)`. The search found formulas, but they gamed the proxy: the synthetic training tasks were easy enough that any learning rate in `[0.01, 10.0]` worked, so the system picked high-LR formulas that converged fast on proxies and fell apart on real training runs. I could not close that proxy-to-real gap without solving the original problem, so I pivoted to a problem with ground truth I can measure on hardware. Same stack (Rust, CUDA, PyTorch, PyO3), different problem: PageForge.

The first PageForge source tree was lost in a machine migration before it was pushed; only the dashboard survived. Everything in `pageforge-rs/`, `pageforge/` and `tests/` was rebuilt and every number re-measured. Numbers from the first version are not quoted anywhere.

---

## Problem

A KV-cache stores, for every generated token, a key and a value vector per layer per head. For GPT-2 small in fp16:

```
2 (K+V) × 12 layers × 12 heads × 64 dims × 2 bytes = 36,864 bytes per token
```

A server that pre-allocates `max_seq_len = 512` tokens per sequence (what `transformers.StaticCache` does, and what fixed-slot servers do) commits **18.9 MB per sequence** (measured) at the first token, whether the sequence ends after 10 tokens or 500. Most of that memory is never written.

Hugging Face's default `DynamicCache` does not pre-allocate: it grows with `torch.cat` every step. Its byte count is close to PageForge's (69.6 MB vs 75.5 MB for the 32-sequence case above, measured). What paging adds over it is a **fixed, shared pool** with an allocator that can admit, bound and recycle sequences, which is what a server needs to schedule many requests in a known amount of memory.

## Design of the cache

```
Forward pass:      reserve(seq 0, 9 tokens)   → step 0 may write [page 3]
Work queued:       submit(step 0)             → fence 1
Pass succeeded:    commit(step 0)             → seq 0 has 9 tokens   (abort: nothing changed)
8 tokens later:    reserve(seq 0, 1 token)    → [page 3, page 7]
Sequence ends:     free_seq(0)                → pages 3, 7 in quarantine
GPU passes fence:  retire(fence)              → pages 3, 7 free again (reuse, FIFO)
```

```
transformers model
    │  past_key_values=PagedKVCache(pool)        pageforge/cache.py
    ▼
PagedKVCache (DynamicCache subclass, one per sequence)
    ├── layer 0 update: open a step, reserve pages, gather all layers' history (2 kernel calls)
    ├── each layer:     return cat(past, new)
    └── last layer:     scatter every layer's new tokens (1 kernel call), commit the step
    │
PagedPool                                         pageforge/pool.py
    ├── _pageforge.PageForge  (Rust, PyO3)        pageforge-rs/src/
    │     pool.rs:  refcounts, FIFO free list, quarantine behind fences
    │     core.rs:  sequences, block tables, reserve → submit → commit | abort
    └── pool_k, pool_v: (n_pages, page_size, n_layers × n_heads, head_dim)  fp16 / bf16
            │
            ▼
    paged_copy kernel (CuPy RawKernel, NVRTC)     pageforge/kernels/kv_cache.py
```

**Decisions and why**

- **All layers in one pool row.** A token's K for every layer and head sits in one contiguous row, so a decode step gathers the whole history with 2 kernel calls instead of 2 × n_layers.
- **One kernel for every copy.** Gather, scatter, scatter-at-offset and per-layer scatter are all "copy rows between a dense tensor and paged rows, optionally into a column slice". One kernel handles both directions, using 16-byte vector loads when widths and offsets are multiples of 8 fp16 values and 2-byte loads otherwise. It copies raw 16-bit words, so fp16 and bf16 work alike.
- **CuPy RawKernel instead of a PyTorch C++ extension.** NVRTC compiles at runtime, so there is no host-compiler toolchain to match. Tensors cross over with DLPack (zero-copy), and kernels launch on torch's current stream, so no extra synchronisation is needed.
- **Every forward pass is a transaction.** Lengths and block tables change only at commit, so a pass that dies half-way leaves no trace. Running out of pages raises `MemoryError` and reserves nothing, so a scheduler can try to admit a request and back off cleanly.
- **Freed pages wait for the GPU.** A page that a queued kernel may still read is not reused until the fence of that work has passed. The fence is a CUDA event per forward pass. A full pool waits for the oldest event before it gives up.
- **The core is Rust with no dependencies, no Python and no CUDA.** That is what lets it run ten million steps in a simulator in seconds, and be model-checked. The PyO3 wrapper is a feature flag.
- **Exact parity as the correctness bar.** `update()` returns the same `cat(past, new)` tensors `DynamicCache` does, so attention sees identical inputs and the logits match to the bit. Tests assert `== 0.0`, not a tolerance.

Limits of `PagedKVCache`: one sequence per cache object (batch size 1), no `crop`, beam search or sliding-window layers, and attention runs on a gathered contiguous copy. The engine has none of these.

---

## Performance

All numbers: RTX 4070 Laptop GPU (sm_89, 8 GB), driver 595.99, PyTorch 2.14 (CUDA 13.0), CuPy 14.2, transformers 5.17, GPT-2 small fp16, page size 16. Reproduce with `uv run python benchmarks/run_benchmarks.py`; raw output in [`benchmarks/results/results.json`](benchmarks/results/results.json).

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

**Where the overhead goes** (`uv run python benchmarks/profile_decode.py`, [`results/profile.json`](benchmarks/results/profile.json)): GPU busy time per decode step is the same for both caches, 1.75 ms paged vs 1.79 ms `DynamicCache`, even though the paged step launches 27 more kernels (2 gathers, 24 per-layer scatters, one page-table upload). The difference is on the CPU: the paged update path spends **3.3 ms of host time per step** in Python and CuPy launch code, which matches the 3.35 ms P50 gap. At batch 1, GPT-2 decode is launch-bound for both caches, so the fix is fewer, cheaper launches, not faster kernels.

### Kernels and allocator

| | Measured |
|---|---|
| `gather_kv`, 2,048 tokens, all 144 layer-heads, random page order | **225 GB/s** (a plain device-to-device copy of the same bytes: 225 GB/s) |
| `scatter_kv_layer`, 2,048 tokens, one layer | 84 GB/s (1.5 KB strided writes per token) |
| Rust allocator through the Python bindings, before 0.3 | 34.9M pages/s (500 cycles × 16 sequences × 8 pages, 0 leaks) |

GB/s counts bytes read plus written.

---

## Tests

Every test is **passed**, **failed** or **not run**. A test that needs a GPU and did not get one is not run, never passed.

```bash
uv run pytest                              # ends with "status: N passed, N failed, N not run"
uv run python benchmarks/record_tests.py   # all suites; on the GPU machine, also records the results
uv run python benchmarks/gpu_record.py     # does the recorded GPU run match this code?
```

| Suite | What it checks | GPU |
|---|---|---|
| `pageforge-rs` (`cargo test`) | Core, scheduler and prefix index rules, the four audited defects, linear-time free, and random call sequences whose every reply must match a naive reference model | no |
| `pageforge-rs/sim` (`cargo run --release -p pageforge-sim`) | Core, scheduler and prefix index under random device timing and injected faults; see below | no |
| `cargo kani` | Proofs that no operation breaks the page rules, from any valid state of a three-page pool | no |
| `cargo mutants` | Changes the Rust code in every way it can think of and fails if the tests miss one | no |
| `tests/test_allocator.py`, `tests/test_pool.py` | The bindings, and pages waiting for (stand-in) CUDA events | no |
| `tests/test_cache_cpu.py` | `PagedKVCache` in tiny GPT-2 and Llama models, with CPU stand-ins for the kernels: logits identical to `DynamicCache`, failed forwards retried, no aliasing, no leaks | no |
| `tests/test_paged.py` | The decode kernel on the CPU: fp64 reference, golden hashes, stale entries, any thread order, sanitizers, NVRTC for sm_89 | no |
| `tests/test_engine.py` | The engine on the CPU with tiny GPT-2, Llama and Qwen3 models: logits, sharing, failures at every point, twice more KV than fits, replayed graphs | no |
| `tests/test_gpu_session_1.py`, `tests/test_gpu_session_2.py`, `tests/test_flash.py` | Rehearsals of the GPU sessions, and the FlashAttention baseline's parameters | no |
| `tests/test_cli.py`, `tests/test_gpu_record.py` | CLI output is computed, CPU runs cannot overwrite GPU results | no |
| `tests/test_kernels.py`, `tests/test_fused_scatter.py` | The real CUDA kernels, bit for bit | yes |
| `tests/test_cache.py` | GPT-2 logits identical to `DynamicCache` over 50 steps, `model.generate()` parity, interleaving, reuse | yes |
| `tests/test_cuda_trace.py` | A decode step does nothing that a CUDA graph cannot hold. Needs the CUDA build of torch | no |
| `tests/test_paged_gpu.py`, `tests/test_engine_gpu.py` | Golden hashes, stale entries, graphs against eager execution, and the engine under pressure and out of memory, on the GPU | yes |

**Simulator.** The device has several streams, and its memory records which request, step, position and layer wrote each slot, so any wrong read is caught when it happens. Faults: a pass that dies after any layer, a full pool, cancellation at any moment, late fences, failed swaps, and prefix hashes cut to 4 bits so that they collide. A violation prints the command that replays it from its seed. Planted bugs check that the simulator notices.

A complete run on the GPU machine writes `benchmarks/results/gpu_attestation.json`: commit, device, driver and a hash of every GPU-relevant file. When one of those files changes, CI reports "GPU unverified" and the release gate fails until the GPU tests run again.

---

## Setup

Python 3.12 through [uv](https://docs.astral.sh/uv/), and Rust 1.85 or newer. Pick one extra; they cannot be combined.

```bash
uv sync --extra cu13    # NVIDIA GPU: CUDA 13 torch and CuPy, driver 580 or newer
uv sync --extra cpu     # no GPU: allocator, cache logic, simulator, CLI
uv run pytest
```

This also builds the Rust extension. Benchmarks: `uv run python benchmarks/run_benchmarks.py` writes `benchmarks/results/results.json`, on a GPU only.

Dashboard: `cd dashboard && npm install && npm run dev`. It reads the JSON files the benchmark scripts copy into `dashboard/lib/measured/`.

---

## Usage

### Engine

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from pageforge.engine import Engine, Sampling

name = "Qwen/Qwen3-0.6B"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).cuda()

engine = Engine(model, pages=1024, slots=32, swap_bytes=2 * 10**9)  # 1024 pages of 16 tokens: 1.9 GB
prompts = [tok(p).input_ids for p in ("The quick brown fox", "Paging works because")]
for done in engine.generate(prompts, 64, stop=[tok.eos_token_id]):
    print(tok.decode(done.tokens))

request = engine.add(prompts[0], 64, sampling=Sampling(temperature=0.8, top_k=40, seed=1))
while not (finished := engine.step()):  # one step for all requests; returns those that ended with it
    pass
```

Llama, Qwen3 and GPT-2 are tested. One GPU, greedy or top-k sampling, no HTTP server. It also runs on the CPU, slowly, if a C++ compiler is installed.

### Single sequence

```python
from transformers import GPT2LMHeadModel, AutoTokenizer
from pageforge.cache import PagedKVCache
import torch

model = GPT2LMHeadModel.from_pretrained("gpt2").cuda().half().eval()
tok = AutoTokenizer.from_pretrained("gpt2")
ids = tok("The quick brown fox", return_tensors="pt").input_ids.cuda()

cache = PagedKVCache(n_pages=512, page_size=16, config=model.config)  # private pool

with torch.no_grad():
    out = model(ids, past_key_values=cache, use_cache=True)
    next_tok = out.logits[:, -1, :].argmax(-1, keepdim=True)
    for _ in range(49):
        out = model(next_tok, past_key_values=cache, use_cache=True)
        next_tok = out.logits[:, -1, :].argmax(-1, keepdim=True)

print(tok.decode(next_tok[0]))
cache.free()  # pages go back to the pool
```

### Shared pool: multiple sequences

```python
import torch
from transformers import AutoTokenizer, GPT2LMHeadModel
from pageforge.cache import PagedKVCache
from pageforge.pool import PagedPool

model = GPT2LMHeadModel.from_pretrained("gpt2").cuda().half().eval()
tok = AutoTokenizer.from_pretrained("gpt2")
pool = PagedPool.for_model(model.config, n_pages=64, page_size=16)  # one pool, many sequences


def step(cache, ids):
    with torch.no_grad():
        return model(ids, past_key_values=cache, use_cache=True).logits[:, -1:].argmax(-1)


a, b = PagedKVCache(pool=pool), PagedKVCache(pool=pool)
next_a = step(a, tok("Paging works because", return_tensors="pt").input_ids.cuda())
next_b = step(b, tok("The allocator returns", return_tensors="pt").input_ids.cuda())
print(pool.used_pages(), "pages in use")  # one page each

a.free()  # a's page goes back to the free list
print(pool.free_pages(), "of", pool.n_pages, "pages free")
# When the pool is full, the forward pass raises MemoryError and allocates
# nothing, so a scheduler can wrap admission in try/except.
```

A sequence's length advances only when a forward pass commits, so a pass that fails between layers can simply be retried. The cache commits at its last layer update. To cover failures after that point as well (the last attention block, `lm_head`), wrap the pass:

```python
with cache.step():
    out = model(ids, past_key_values=cache, use_cache=True)
```

Pages go back to the pool on `free()`, or when the cache is dropped.

---

## CLI

```bash
pageforge info                         # versions, Rust extension, GPU
pageforge run "The quick brown"        # generate through the paged cache (GPU)
pageforge run "The quick brown" --cpu  # generate on the CPU with the stock cache
pageforge pool status --seqs 32        # memory by sequence length (page arithmetic)
pageforge pool simulate                # page ids the allocator hands out across two batches
pageforge pool stress                  # allocator throughput and leak check
pageforge bench latency                # quick decode P50/P99 vs DynamicCache (GPU)
pageforge demo                         # animated view of the allocator
```

`demo` and the `pool` commands run the real Rust allocator and need no GPU. Output says whether a figure is measured or modelled.

---

## Roadmap

[`docs/PAGEFORGE_2_PLAN.md`](docs/PAGEFORGE_2_PLAN.md) is the plan, with the evidence for each step and the results that would change it. Built: transactional core and simulator, attention that reads pages directly, continuous batching with prefix sharing, swap under memory pressure. Next: their confirmation on the GPU, which also decides whether to read shared prefixes only once per batch.

---

## Reference

Kwon, W. et al. (2023). **Efficient Memory Management for Large Language Model Serving with PagedAttention.** SOSP '23. [arXiv:2309.06180](https://arxiv.org/abs/2309.06180)
