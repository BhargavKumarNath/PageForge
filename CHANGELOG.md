# Changelog

## 0.3.0 (unreleased)

PageForge 2.0, Phases 0 and 1 of [the plan](docs/PAGEFORGE_2_PLAN.md).

### Breaking
- `PagedKVCache` no longer takes `seq_id`. The pool assigns ids, so two caches can never share one.
- `fused_scatter` defaults to `True`. Pass `False` for the per-layer path.
- Removed `pageforge config`, `pageforge bench vram` and `pageforge bench multi`. The first had no effect; `pageforge pool status` and `pageforge pool simulate` cover the others.
- Python 3.12 or newer. Install with `uv sync --extra cpu` or `uv sync --extra cu13`; the `requirements*.txt` files are gone. CuPy is now the CUDA 13 build, matching torch.

### Fixed
- `PagedKVCache(pool, seq_id=0)` followed by `PagedKVCache(pool)` gave both caches the same pages.
- A forward pass that failed between layers corrupted the cache for the retry: silently on the per-layer path, with an error on the fused path.
- Dropping a cache without calling `free()` leaked its pages for the life of the pool.
- Freeing n pages took O(n^2) time.
- `record_tests.py` overwrote recorded GPU results when run without a GPU.
- `pageforge demo` printed fixed text for savings and leaks, and `pageforge pool stress` reported sequence operations as pages.

### Added
- `with cache.step():` makes a whole forward pass all-or-nothing, including the part after the last cache update.
- Test status is passed, failed or not run, and GPU runs are attested (`benchmarks/gpu_record.py`).
