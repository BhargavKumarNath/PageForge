"""GPU session 5: how fast could a step with prefix packing be at best?

    uv run --locked --extra cu13 python benchmarks/gpu_session_5.py

Questions, methods and decision rules were fixed in advance in GPU_SESSION_5_PROTOCOL.md.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import gpu_session_1 as s1  # noqa: E402
import gpu_session_2 as s2  # noqa: E402


def shared_pages(engine, batch: int, pages: int) -> int:
    """How many of the first ``pages`` table entries name the same page in every row of the running batch."""
    view = engine.backend.view
    rows = view["rows"][:batch].cpu().long()
    tables = view["tables"].cpu().view(engine.backend.slots, -1, 2)[rows, :pages, 0]
    return int((tables == tables[:1]).all(0).sum())


def section_ceiling(rounds=10, batch=32, prefix=1024, own=128, steps=16, profiled=8) -> dict:
    """Steps that share a prefix, next to steps that read only the bytes which packing would still have to read.

    As in session 2's ``packing``, all wall times come before the profiler.
    """
    s1.release_memory()
    model = s1.load(s2.QWEN3, torch.bfloat16)
    spare = steps + profiled + batch
    # tokens of a request's own. The prefix once and 32 x 128 tokens are as many bytes as 32 x 160 tokens.
    sizes = {"shared": own, "same_bytes": own + prefix // batch, "own_only": own}
    pages = (prefix + 2 * batch * sum(n + spare for n in sizes.values())) // 16
    engine = s2.make_engine(s2.Timed, model, pages, slots=batch, max_tokens=prefix + own + 2 * spare)
    engine.warm_up()
    (common,) = s2.random_prompts(engine.model, [prefix], seed=1000)
    prompts = {}
    for i, (name, size) in enumerate(sizes.items()):
        tails = s2.random_prompts(engine.model, [size - batch // 2 - steps // 2] * batch, seed=1001 + i)
        prompts[name] = [common + p for p in tails] if name == "shared" else tails
    raw: dict[str, dict[str, list[float]]] = {m: {name: [] for name in sizes} for m in ("step_ms", "kernel_ms")}
    seen: dict[str, set[int]] = {name: set() for name in sizes}

    def in_batch(name, measure) -> float:
        ids = s2.start_batch(engine, prompts[name], spare)
        value = measure(ids)
        seen[name].add(shared_pages(engine, batch, prefix // 16 if name == "shared" else 1))
        for request in ids:
            engine.cancel(request)
        return value

    for i in range(rounds):
        for name in s1.rotated(list(sizes), i):
            ms = in_batch(name, lambda ids: s1.median([s2.timed_step(engine, ids) for _ in range(steps)]))
            raw["step_ms"][name].append(ms)
    engine.graphs = False
    for i in range(rounds):
        for name in s1.rotated(list(sizes), i):
            run = in_batch(
                name,
                lambda ids: s2.kernel_ms(lambda: [s2.timed_step(engine, ids) for _ in range(profiled)], "paged_decode"),
            )
            raw["kernel_ms"][name].append(run / profiled)

    def ceiling(name) -> dict:
        return s2.gate([a / b for a, b in zip(raw["step_ms"]["shared"], raw["step_ms"][name])], at_least=1.5)

    valid = seen == {"shared": {prefix // 16}, "same_bytes": {0}, "own_only": {0}}
    answer = ceiling("same_bytes")
    if not valid:
        answer["verdict"] = "void"
    return {
        "setup": {"rounds": rounds, "steps": steps, "own_tokens": sizes},
        "valid": valid,
        "shared_pages": {name: sorted(x) for name, x in seen.items()},
        "answer": answer,
        "if_the_prefix_were_free": s2.estimate(
            [a / b for a, b in zip(raw["step_ms"]["shared"], raw["step_ms"]["own_only"])]
        ),
        "median_ms": {m: {name: s1.median(x) for name, x in values.items()} for m, values in raw.items()},
        "raw": raw,
        "peak_mb": s1.peak_mb(),
    }


def headline(name: str, attempt: dict) -> str:
    if attempt["status"] == "failed":
        return "FAILED: " + attempt["error"].strip().splitlines()[-1]
    a = attempt["result"]["answer"]
    return f"at most {a['median']:.2f}x [{a['low']:.2f}, {a['high']:.2f}], at least 1.5x: {a['verdict']}"


SECTIONS = {"ceiling": section_ceiling}

if __name__ == "__main__":
    raise SystemExit(s2.main(number=5, sections=SECTIONS, headline=headline, about=__doc__))
