# Changelog

## 0.3.0 (unreleased)

PageForge 2.0, Phases 0 to 4 of [the plan](docs/PAGEFORGE_2_PLAN.md).

### Breaking
- `PagedKVCache` no longer takes `seq_id`. The pool assigns ids, so two caches can never share one.
- `fused_scatter` defaults to `True`. Pass `False` for the per-layer path.
- Removed `pageforge config`, `pageforge bench vram` and `pageforge bench multi`. The first had no effect; `pageforge pool status` and `pageforge pool simulate` cover the others.
- Python 3.12 or newer. Install with `uv sync --extra cpu` or `uv sync --extra cu13`; the `requirements*.txt` files are gone. CuPy is now the CUDA 13 build, matching torch.
- The Rust core has a new API: `create_seq`, `reserve`, `submit`, `commit`, `abort`, `retire`, `fork_prefix`. `alloc_for_seq` and `ensure_capacity` are gone, and callers can no longer choose sequence ids.
- `PagedPool.reserve` and `close_step` replace `ensure_capacity`. `free_pages()` counts pages that still wait for the GPU, because `reserve` can use them; `quarantined_pages()` counts those alone.

### Fixed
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
- [GPU session 1](benchmarks/GPU_SESSION_1_PROTOCOL.md#results) on the RTX 4070: 67 of 67 GPU tests passed. Per-layer slabs read KV in 0.56x to 0.63x the time of the current layout for batches of 8 and 32. CuPy kernels replay inside `torch.cuda.graph`.

### Added
Built and tested on the CPU. The decode kernel gives the same bits on an RTX 4070. **The engine has no successful GPU run yet**; [GPU session 2](benchmarks/GPU_SESSION_2_PROTOCOL.md) has to be run again after a fix.
- `pageforge.engine.Engine`: continuous batching for unmodified transformers models. Chunked prefill, prefix sharing with copy-on-write, greedy and top-k sampling, CUDA graphs. A step that raises changes nothing.
- When pages run out, the engine evicts cached prefixes, then swaps the newest request to host memory or computes it again, whichever is measured to be cheaper. With `exact=True` every request gets the same bits as without load.
- A decode kernel that reads pages in place (`pageforge/kernels/paged.cu`). The same source compiles for the CPU and gives the same bits; golden hashes are in the repository (`python -m pageforge.verify`).
- Block table entries carry the page's generation. The kernel refuses a stale entry, and that request fails instead of answering from another one's memory.
- FlashAttention's decode kernels as a benchmark baseline that runs on native Windows (`benchmarks/flash/`).

And, since Phase 1:
- Transactional steps, refcounted pages, prefix sharing in the core, and quarantine for freed pages until the GPU has passed their last fence.
- `pageforge-sim`, a deterministic simulator with provenance tags and fault injection, which drives the real scheduler and prefix index; a proptest state machine; Kani proofs; mutation testing. All run in CI.
- `with cache.step():` makes a whole forward pass all-or-nothing, including the part after the last cache update.
- Test status is passed, failed or not run, and GPU runs are attested (`benchmarks/gpu_record.py`).
