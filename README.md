# PageForge

[![CI](https://github.com/BhargavKumarNath/PageForge/actions/workflows/ci.yml/badge.svg)](https://github.com/BhargavKumarNath/PageForge/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Paged KV-cache for LLM inference: a Rust allocator and scheduler, an attention kernel that reads pages in place, and a continuous batching engine for `transformers` models.**

A language model keeps a key and a value for every token it has read. Many servers reserve room for the longest possible request up front, and most of it stays empty. PageForge hands the memory out in small pages as each request grows. It is a from-scratch implementation of the core idea behind [vLLM's PagedAttention](https://arxiv.org/abs/2309.06180).

[![The dashboard: two simulated memory pools side by side](docs/images/dashboard.png)](https://page-forge-five.vercel.app/)

**[Open the dashboard](https://page-forge-five.vercel.app/)** for an interactive explanation of the system and every result.

## Results

Measured on one RTX 4070 Laptop GPU (8 GB), unless labelled.

| | Result |
|---|---|
| Capacity | **1.8x** the requests of a static 512-token layout in the same memory, with mixed lengths of 16 to 512 tokens. Best case, all requests short: 8.5x |
| Kernel | 0.96x to 1.01x the time of FlashAttention's decode kernel in batches of 8 and 32, with pages of 16 tokens instead of 256 |
| Decode step | 15.5 ms at batch 32 on Qwen3-0.6B, which is 0.88 of the bandwidth floor (modelled) |
| Memory pressure | With half of the KV memory they want, all requests complete. With `exact=True`, 0 of 2,371 rows of logits differ from a run without pressure |
| Isolation | A stale block table entry is refused by the kernel. The check costs at most 0.5% in batches |

**What did not work:** equal bits on CPU and GPU were meant to cost at most 5%. They take up to 2.2x the kernel's time on TinyLlama, so they are a mode and not the default. For a single sequence the kernel takes 1.6x to 3.5x as long as FlashAttention's. All results, limits and failed goals: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Documentation

| | |
|---|---|
| [Architecture](docs/ARCHITECTURE.md) | How it works, from a request to the bytes on the GPU |
| [Design decisions](docs/DESIGN_DECISIONS.md) | Why it is built this way, what was rejected, known limits, prior art |
| [Benchmarks](docs/BENCHMARKS.md) | All measurements, how they were made, and how to repeat them |
| [Contributing](docs/CONTRIBUTING.md) | Setup, checks and rules |
| [Changelog](CHANGELOG.md) | What changed |

## Setup

Python 3.12 through [uv](https://docs.astral.sh/uv/), and Rust 1.85 or newer. Pick one extra; they cannot be combined.

```bash
uv sync --extra cu13    # NVIDIA GPU: CUDA 13 torch and CuPy, driver 580 or newer
uv sync --extra cpu     # no GPU: allocator, cache logic, simulator, CLI
uv run pytest
```

This also builds the Rust extension. Benchmarks: `uv run python benchmarks/run_benchmarks.py` writes `benchmarks/results/results.json`, on a GPU only.

Dashboard: `cd dashboard && npm ci && npm run dev`. It reads the JSON files the benchmark scripts copy into `dashboard/lib/measured/`. After a GPU session, run `python benchmarks/export_dashboard.py`.

## Usage

There are two ways in. `Engine` runs many requests at once, with prefix sharing, and swap or recompute when memory runs out. `PagedKVCache` is a drop-in `transformers` cache for one sequence.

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

## Problem

A KV-cache stores, for every generated token, a key and a value vector per layer per head. For GPT-2 small in fp16:

```
2 (K+V) × 12 layers × 12 heads × 64 dims × 2 bytes = 36,864 bytes per token
```

A server that pre-allocates `max_seq_len = 512` tokens per sequence (what `transformers.StaticCache` does, and what fixed-slot servers do) commits **18.9 MB per sequence** (measured) at the first token, whether the sequence ends after 10 tokens or 500. Most of that memory is never written.

Hugging Face's default `DynamicCache` does not pre-allocate: it grows with `torch.cat` every step. Its byte count is close to PageForge's (69.6 MB vs 75.5 MB for the 32-sequence case above, measured). What paging adds over it is a **fixed, shared pool** with an allocator that can admit, bound and recycle sequences, which is what a server needs to schedule many requests in a known amount of memory.

## The engine

```
requests -> Scheduler (Rust) -> one step of work -> Backend -> commit, or abort and nothing changed
            pages, tables,       decode batch,      Cuda: NVRTC kernels, CUDA graphs
            prefix index         prompt chunk,      Host: the same kernel source, compiled for the CPU
                                 swap
```

- **Attention reads pages in place.** One launch per layer stores the new token and attends over all of a sequence's pages. No gather, no concatenation. A decode step makes one upload, and tests count both exactly.
- **As fast as FlashAttention's decode kernel in batches,** with pages of 16 tokens instead of 256: 0.96x to 1.01x its time for batches of 8 and 32 on Qwen3 and TinyLlama. This build uses the GPU's tensor cores. A single sequence takes 1.6x to 3.5x as long as FlashAttention's.
- **An exact build gives the same bits on CPU and GPU.** `paged.cu` compiles with NVRTC and with a C++ compiler. The exact build uses only correctly rounded operations and adds in a fixed order. 32 golden hashes are in the repository, and the 4070 gives all of them. `Engine(exact=True)` and the tests use it. It costs 1% to 2% of the kernel's time on Qwen3 but takes 1.8x to 2.2x as long on TinyLlama, so it is not the default.
- **A stale block table entry cannot leak another request's memory.** Each entry carries its page's generation, and the kernel checks it. On a mismatch the request fails. All injected faults were caught, in both builds and on both devices. In batches the check costs at most 0.5% of the kernel's time. It does not catch a stale entry to a page that is still in use, see [known limits](docs/DESIGN_DECISIONS.md#known-limits).
- **Twice more KV than fits is fine.** Every request completes. With `exact=True` every logit has the same bits as in an uncontended run (measured on the 4070 with Qwen3-0.6B and half of the KV memory it wants). Without it, results can depend on the load: 9 of 24 requests got other tokens than in the exact run.

None of these ideas is new. See [who had them first](docs/DESIGN_DECISIONS.md#prior-art).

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
| `tests/test_paged.py` | Both builds of the decode kernel on the CPU, with an emulated tensor core: fp64 reference, golden hashes, stale entries, any thread order, sanitizers (in CI, not run on the laptop), NVRTC for sm_89 | no |
| `tests/test_engine.py` | The engine on the CPU with tiny GPT-2, Llama and Qwen3 models: logits, sharing, failures at every point, twice more KV than fits, replayed graphs | no |
| `tests/test_gpu_session_1.py` to `tests/test_gpu_session_5.py`, `tests/test_flash.py` | Rehearsals of the GPU sessions with the real launch code and a stand-in for CuPy, and the FlashAttention baseline's parameters | no |
| `tests/test_cli.py`, `tests/test_gpu_record.py`, `tests/test_export_dashboard.py` | CLI output is computed, CPU runs cannot overwrite GPU results, the dashboard shows the newest ones | no |
| `tests/test_kernels.py`, `tests/test_fused_scatter.py` | The real CUDA kernels, bit for bit | yes |
| `tests/test_cache.py` | GPT-2 logits identical to `DynamicCache` over 50 steps, `model.generate()` parity, interleaving, reuse | yes |
| `tests/test_paged_gpu.py`, `tests/test_engine_gpu.py` | Golden hashes, the fast build against fp64, stale entries, graphs against eager execution, and the engine under pressure and out of memory, on the GPU | yes |

**Simulator.** The device has several streams, and its memory records which request, step, position and layer wrote each slot, so any wrong read is caught when it happens. Faults: a pass that dies after any layer, a full pool, cancellation at any moment, late fences, failed swaps, and prefix hashes cut to 4 bits so that they collide. A violation prints the command that replays it from its seed. Planted bugs check that the simulator notices.

The last complete run on the GPU was on 2026-12-30: 154 of 154 GPU tests passed. Such a run writes `benchmarks/results/gpu_attestation.json`: commit, device, driver and a hash of every GPU-relevant file, so it also names code that is not committed. When one of those files changes, CI reports "GPU unverified" and the release gate fails until the GPU tests run again.

## Project history

This repo started as **SymboLR**, a genetic-programming engine in Rust that used MAP-Elites search to evolve symbolic learning-rate formulas of the form `lr = f(t, g, Δl)`. The search found formulas, but they gamed the proxy: the synthetic training tasks were easy enough that any learning rate in `[0.01, 10.0]` worked, so the system picked high-LR formulas that converged fast on proxies and fell apart on real training runs. I could not close that proxy-to-real gap without solving the original problem, so I pivoted to a problem with ground truth I can measure on hardware. Same stack (Rust, CUDA, PyTorch, PyO3), different problem: PageForge.

The first PageForge source tree was lost in a machine migration before it was pushed; only the dashboard survived. Everything in `pageforge-rs/`, `pageforge/` and `tests/` was rebuilt and every number re-measured. Numbers from the first version are not quoted anywhere.

## Reference

Kwon, W. et al. (2023). **Efficient Memory Management for Large Language Model Serving with PagedAttention.** SOSP '23. [arXiv:2309.06180](https://arxiv.org/abs/2309.06180)

## License

[MIT](LICENSE). The FlashAttention kernels in `benchmarks/flash/` have [their own license](benchmarks/flash/LICENSE).
