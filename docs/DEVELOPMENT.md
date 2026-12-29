# Development rules for PageForge 2.0

The spec is [PAGEFORGE_2_PLAN.md](PAGEFORGE_2_PLAN.md). Read it before changing code. If evidence contradicts it, update the spec in the same pull request and say why.

## Where work happens
- **Cloud (no GPU):** Rust core, simulator, host-compiled kernels, NVRTC compilation, tests.
- **RTX 4070 machine:** everything that executes CUDA. A person runs it and commits the results.

## Honesty rules
- A test that needs a GPU and did not run is **not run**. Never report it as passed.
- Never write, edit or estimate a file in `benchmarks/results/` or `dashboard/lib/measured/` without a real run on the GPU. CPU runs must not overwrite them.
- Label every number as measured, modelled or taken from a source.
- Do not call something novel without a prior-art check. Section 2 of the spec lists what is already known.

## Working method
- Reproduce a defect with a failing test before fixing it.
- Work one phase at a time, in the order the spec gives. Do not wait for a GPU session unless the next step depends on its result. Keep an undecided part behind an interface that fits either outcome, and list in the spec what the GPU has not confirmed.
- Combine waiting GPU work into as few runs as possible: protocol first, then one script started by one command.
- A gate that fails is a result. Record it and take the fallback the spec names.
- Keep commits small, one concern each. No force pushes, no direct commits to `main`. No co-author or tool attribution lines in commits or pull requests.
- Keep one draft pull request open to `main`: CI runs only on pull requests and `main`.
- Keep slow checks fast by splitting them into independent parts that run in parallel. Never skip or shorten a check that is needed for a reliable answer.

## Tooling
- Python 3.12 through `uv` only. Commit `uv.lock`. Never install into the system Python.
- Cloud installs use the CPU build of PyTorch. The CUDA build belongs in a separate extra.
- Before pushing: `uv run ruff check .`, `uv run ruff format --check .`, `uv run pytest`, and in `pageforge-rs/`: `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo clippy --features python -- -D warnings`, `cargo test`.
- After changing the allocator, also: `cargo run --release -p pageforge-sim -- --steps 10000000` (half a minute), `cargo mutants -j 3` (6 minutes; a mutant that is "missed" is a failure, one that times out was noticed) and `cargo kani -p pageforge-rs -j 4 --output-format terse` (about 10 minutes). CI runs all three.
- `uv sync --extra cpu` (no GPU) or `uv sync --extra cu13` (RTX 4070) first; the two extras cannot be combined.
- Before handing over a GPU session, also run the whole suite with the CUDA build of torch, which works without a GPU: `UV_PROJECT_ENVIRONMENT=<another folder> uv run --extra cu13 pytest`. That adds `tests/test_cuda_trace.py`.
- A test double replaces the library or the driver, never our own code. Session 2 lost a run to a bug in a method that the rehearsal had replaced.

## Style
- Direct, technically dense prose. No em dashes in code comments, docs or commit messages.
- Prefer deleting code to adding abstraction. New dependencies need a reason in the pull request.
