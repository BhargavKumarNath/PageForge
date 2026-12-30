# Contributing

## Setup

Python 3.12 through [uv](https://docs.astral.sh/uv/), and Rust 1.85 or newer. Pick one extra. They cannot be combined.

```bash
uv sync --extra cpu     # no GPU
uv sync --extra cu13    # NVIDIA GPU, driver 580 or newer
uv run pytest
```

This also builds the Rust extension. After a change in `pageforge-rs/`, build it again:

```bash
uv sync --extra cpu --reinstall-package pageforge-rs
```

The kernel tests need a C++ compiler on the `PATH` (g++ 13 or clang++ 15, or newer) and are reported as "not run" without one. On Windows, g++ from WinLibs works.

## Before a pull request

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest

cd pageforge-rs
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo clippy --features python -- -D warnings
cargo test
```

After a change to the pool, the core, the prefix index or the scheduler, also run these in `pageforge-rs/`. CI runs them too.

```bash
cargo run --release -p pageforge-sim -- --steps 10000000    # about half a minute
cargo mutants -j 3                                          # a "missed" mutant is a failure
cargo kani -p pageforge-rs -j 4 --output-format terse       # Linux and macOS only
```

For the dashboard: `cd dashboard && npm ci && npm run build`.

## GPU code

CI has no GPU. If you change a file that can affect the GPU, `python benchmarks/gpu_record.py` reports "GPU unverified" until someone runs this on a machine with one:

```bash
uv run python benchmarks/record_tests.py
```

It runs every suite and records the result with a hash of the code. A pull request may be unverified. A release may not.

`paged.cu` holds two builds:

- A change to the **exact build** must keep all golden hashes. Do not regenerate them to make a test pass.
- The **fast build** has no hashes. Check it against fp64 on the GPU (`tests/test_paged_gpu.py`), and time it.

## Rules

- **Reproduce a bug with a failing test before you fix it.**
- **A test that did not run is "not run",** never "passed".
- **Never write a file in `benchmarks/results/` or `dashboard/lib/measured/` by hand.** The scripts do that.
- **Label numbers** as measured, modelled or taken from a source. For a new benchmark, write the protocol first ([BENCHMARKS.md](BENCHMARKS.md)).
- **Do not call something new** without looking for prior art.
- Prefer deleting code to adding abstraction. A new dependency needs a reason in the changelog.
- Keep `uv.lock` in step with `pyproject.toml`.
- Write plainly, without em dashes.
