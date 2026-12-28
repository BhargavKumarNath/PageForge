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
- Work one phase at a time, in the order the spec gives. Stop at each GPU session and hand over one command to run.
- Keep commits small, one concern each. No force pushes, no direct commits to `main`.
- Keep slow checks fast by splitting them into independent parts that run in parallel. Never skip or shorten a check that is needed for a reliable answer.

## Tooling
- Python 3.12 through `uv` only. Commit `uv.lock`. Never install into the system Python.
- Cloud installs use the CPU build of PyTorch. The CUDA build belongs in a separate extra.
- Before pushing: `uv run ruff check .`, `uv run ruff format --check .`, `uv run pytest`, and in `pageforge-rs/`: `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test`.
- After changing the allocator, also: `cargo run --release -p pageforge-sim -- --steps 10000000` (half a minute), `cargo mutants` (2 minutes) and `cargo kani -p pageforge-rs -j 4 --output-format terse` (about 10 minutes). CI runs all three.
- `uv sync --extra cpu` (no GPU) or `uv sync --extra cu13` (RTX 4070) first; the two extras cannot be combined.

## Style
- Direct, technically dense prose. No em dashes in code comments, docs or commit messages.
- Prefer deleting code to adding abstraction. New dependencies need a reason in the pull request.
