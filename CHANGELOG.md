# Changelog

## 0.3.0 (unreleased)

PageForge 2.0, Phases 0 and 1 of [the plan](docs/PAGEFORGE_2_PLAN.md).

### Breaking
- `PagedKVCache` no longer takes `seq_id`. The pool assigns ids, so two caches can never share one.
- `fused_scatter` defaults to `True`. Pass `False` for the per-layer path.
- Removed `pageforge config`, `pageforge bench vram` and `pageforge bench multi`. The first had no effect; `pageforge pool status` and `pageforge pool simulate` cover the others.
- Python 3.12 or newer. Install with `uv sync --extra cpu` or `uv sync --extra cu13`; the `requirements*.txt` files are gone. CuPy is now the CUDA 13 build, matching torch.

- The Rust core has a new API: `create_seq`, `reserve`, `submit`, `commit`, `abort`, `retire`, `fork_prefix`. `alloc_for_seq` and `ensure_capacity` are gone, and callers can no longer choose sequence ids.
- `PagedPool.reserve` and `close_step` replace `ensure_capacity`. `free_pages()` counts pages that still wait for the GPU, because `reserve` can use them; `quarantined_pages()` counts those alone.

### Fixed
- `PagedKVCache(pool, seq_id=0)` followed by `PagedKVCache(pool)` gave both caches the same pages.
- A forward pass that failed between layers corrupted the cache for the retry: silently on the per-layer path, with an error on the fused path.
- Dropping a cache without calling `free()` leaked its pages for the life of the pool.
- Freeing n pages took O(n^2) time.
- `record_tests.py` overwrote recorded GPU results when run without a GPU.
- `pageforge demo` printed fixed text for savings and leaks, and `pageforge pool stress` reported sequence operations as pages.

### Added
- Transactional steps, refcounted pages, prefix sharing in the core, and quarantine for freed pages until the GPU has passed their last fence.
- `pageforge-sim`, a deterministic simulator with provenance tags and fault injection; a proptest state machine; Kani proofs; mutation testing. All run in CI.
- `with cache.step():` makes a whole forward pass all-or-nothing, including the part after the last cache update.
- Test status is passed, failed or not run, and GPU runs are attested (`benchmarks/gpu_record.py`).
