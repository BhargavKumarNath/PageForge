# Changelog

## 0.3.0 (unreleased)

PageForge 2.0. How it works: [architecture](docs/ARCHITECTURE.md). Why: [design decisions](docs/DESIGN_DECISIONS.md).

### Breaking
- `PagedKVCache` no longer takes `seq_id`. The pool assigns ids, so two caches can never share one.
- `fused_scatter` defaults to `True`. Pass `False` for the per-layer path.
- Removed `pageforge config`, `pageforge bench vram` and `pageforge bench multi`. The first had no effect; `pageforge pool status` and `pageforge pool simulate` cover the others.
- Python 3.12 or newer. Install with `uv sync --extra cpu` or `uv sync --extra cu13`; the `requirements*.txt` files are gone. CuPy is now the CUDA 13 build, matching torch.
- The Rust core has a new API: `create_seq`, `reserve`, `submit`, `commit`, `abort`, `retire`, `fork_prefix`. `alloc_for_seq` and `ensure_capacity` are gone, and callers can no longer choose sequence ids.
- `PagedPool.reserve` and `close_step` replace `ensure_capacity`. `free_pages()` counts pages that still wait for the GPU, because `reserve` can use them; `quarantined_pages()` counts those alone.

### Fixed
- A CUDA graph capture that failed left torch on the capture stream, kept the unfinished graph for later steps, and made the next kernel launch fail. The engine now cleans up all three.
- Two threads or processes that built the same CPU kernel at once failed on Windows with "Access is denied".
- The CPU kernel build needs no GCC runtime libraries on `PATH` on Windows.
- The decode kernel could not be captured in a CUDA graph: its tensors were converted for CuPy outside torch's stream.
- The FlashAttention baseline could not start: its kernels need more shared memory than CUDA allows by default.
- Fused scatter silently fell back to two launches per layer on every model with rotary embeddings (Llama, Qwen3). Earlier "fused" timings for TinyLlama measure the fallback.
- `uv sync --extra cu13` on native Windows lacked the CUDA headers CuPy needs.
- With several steps open at once and no free page, a decode step of a newer request could wait for an older request that was still in its prompt, for ever. The older one now goes on. The engine runs one step at a time and never got there.
- `PagedKVCache(pool, seq_id=0)` followed by `PagedKVCache(pool)` gave both caches the same pages.
- A forward pass that failed between layers corrupted the cache for the retry: silently on the per-layer path, with an error on the fused path.
- Dropping a cache without calling `free()` leaked its pages for the life of the pool.
- Freeing n pages took O(n^2) time.
- `record_tests.py` overwrote recorded GPU results when run without a GPU.
- `pageforge demo` printed fixed text for savings and leaks, and `pageforge pool stress` reported sequence operations as pages.

### Measured
- [GPU session 4](benchmarks/GPU_SESSION_4_PROTOCOL.md#results) on the RTX 4070, with the new kernel build: 0.96x to 1.01x FlashAttention's time in batches (2.0x to 2.6x before on TinyLlama), 0.88 of the bandwidth floor at batch 32, at most 0.5% for the generation check, and every bit kept with half of the KV memory in `exact` mode. **One gate failed again:** the bit contract takes 1.8x to 2.2x the time on TinyLlama, so it is a mode and not the default.
- [GPU session 5](benchmarks/GPU_SESSION_5_PROTOCOL.md#results): reading a shared prefix once per batch could speed up decode by at most 1.26x, against a goal of 1.5x. **Not built.**
- [GPU session 3](benchmarks/GPU_SESSION_3_PROTOCOL.md#results): the kernel was slow on TinyLlama because of the arithmetic of 8 query heads per KV head.
- [GPU session 2](benchmarks/GPU_SESSION_2_PROTOCOL.md#results) on the RTX 4070: 124 of 124 GPU tests passed, and the GPU gives all 32 golden hashes. The engine reaches 0.84 of the bandwidth floor at batch 32 and keeps every bit with half of the KV memory. **The decode kernel failed two gates:** on TinyLlama it takes 2.0x to 2.6x FlashAttention's time, and its bit contract costs up to 13%.
- [GPU session 1](benchmarks/GPU_SESSION_1_PROTOCOL.md#results) on the RTX 4070: 67 of 67 GPU tests passed. Per-layer slabs read KV in 0.56x to 0.63x the time of the current layout for batches of 8 and 32. CuPy kernels replay inside `torch.cuda.graph`.

### Changed
- `Engine` computes attention with a second build of `paged.cu` for the GPU's tensor cores, on models whose head_dim is a multiple of 64. Its bits differ between CPU and GPU. `exact=True` and `python -m pageforge.verify` use the exact build, which gives the same golden hashes as before.
- `benchmarks/record_tests.py` runs the test suites in parallel, and attests uncommitted code by the hash of its files. It refuses if those files change during the run.
- Benchmark sessions refuse to start on battery, on a warm GPU or next to another program that uses it.
- The dashboard shows the engine: goals and results, the decode kernel next to FlashAttention, step times and throughput, with their limits. It leads with the capacity for mixed lengths (1.8x) and not with the best case. `benchmarks/export_dashboard.py` writes its numbers from the raw results.
- The dashboard is redesigned to explain the project to somebody who does not know it: two simulated pools side by side, a memory calculator, the life of a page step by step, question cards, and interactive charts with every number as a table. Light and dark, phone and keyboard. The charts are plain HTML and SVG, so Tailwind, Recharts and the icon library are gone and the page loads 106 kB instead of 201 kB. The typeface is Geist.
- The README leads with the engine's results. The measurement history moved to `docs/BENCHMARKS.md` and the design of the cache to `docs/ARCHITECTURE.md`.

### Added
Tested on the CPU and on the RTX 4070.
- `pageforge.engine.Engine`: continuous batching for unmodified transformers models. Chunked prefill, prefix sharing with copy-on-write, greedy and top-k sampling, CUDA graphs. A step that raises changes nothing.
- When pages run out, the engine evicts cached prefixes, then swaps the newest request to host memory or computes it again, whichever is measured to be cheaper. With `exact=True` every request gets the same bits as without load.
- A decode kernel that reads pages in place (`pageforge/kernels/paged.cu`). The same source compiles for the CPU and gives the same bits; golden hashes are in the repository (`python -m pageforge.verify`).
- Block table entries carry the page's generation. The kernel refuses a stale entry, and that request fails instead of answering from another one's memory.
- FlashAttention's decode kernels as a benchmark baseline that runs on native Windows (`benchmarks/flash/`).

And:
- Transactional steps, refcounted pages, prefix sharing in the core, and quarantine for freed pages until the GPU has passed their last fence.
- `pageforge-sim`, a deterministic simulator with provenance tags and fault injection, which drives the real scheduler and prefix index; a proptest state machine; Kani proofs; mutation testing. All run in CI.
- `with cache.step():` makes a whole forward pass all-or-nothing, including the part after the last cache update.
- Test status is passed, failed or not run, and GPU runs are attested (`benchmarks/gpu_record.py`).
