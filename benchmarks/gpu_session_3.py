"""GPU session 3: what limits the decode kernel on TinyLlama's shape?

    uv run --locked --extra cu13 python benchmarks/gpu_session_3.py

Questions, methods and decision rules were fixed in advance in GPU_SESSION_3_PROTOCOL.md.
"""

from __future__ import annotations

import functools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import gpu_session_1 as s1  # noqa: E402
import gpu_session_2 as s2  # noqa: E402

from pageforge import backend  # noqa: E402

HEADS, DIM = 4, 64  # TinyLlama's
PATCHES = {  # what an ablation leaves out: text in paged.cu, and what replaces it
    "one_score": (
        "for (int g = 0; g < G; g++)\n                        for (int i = 0; i < 8; i++) s[g][i] = fmaf(",
        "for (int g = 0; g < 1; g++)\n                        for (int i = 0; i < 8; i++) s[g][i] = fmaf(",
    ),
    "one_weight": (
        "for (int g = 0; g < G; g++) score[t * G + g] = expneg(",
        "for (int g = 0; g < 1; g++) score[t * G + g] = expneg(",
    ),
    "one_sum": (
        "for (int g = 0; g < G; g++) {\n                    const float w = score[",
        "for (int g = 0; g < 1; g++) {\n                    const float w = score[",
    ),
}
ABLATIONS = {
    "one_score": ("one_score",),
    "one_sum": ("one_weight", "one_sum"),
    "one_both": ("one_score", "one_weight", "one_sum"),
}


def ablated(bench: s2.AttentionBench, patches: tuple[str, ...]) -> backend.Backend:
    """Our kernel without part of its arithmetic, on the pages and tables of ``bench``."""
    text = backend.source()
    for name in patches:
        old, new = PATCHES[name]
        assert text.count(old) == 1, f"paged.cu has changed: {name}"
        text = text.replace(old, new)
    ours = bench.ours["paged"]
    with s1.patched(backend, source=lambda: text):
        b = s2.BACKEND(ours.geometry, ours.slots, ours.max_pages)
    b.pool, b.state, b.view = ours.pool, ours.state, ours.view
    return b


def compare(cases: dict[str, tuple[int, int, int]], variants: dict, rounds: int, passes: int, ablations=()) -> dict:
    """Milliseconds per layer of every variant in every case: (query heads per KV head, batch, tokens)."""
    s1.release_memory()
    benches, graphs = {}, {}
    for case, (group, batch, tokens) in cases.items():
        bench = benches[case] = s2.AttentionBench(HEADS, group, DIM, batch, tokens, variants=variants)
        for name in ablations:
            bench.ours[name] = ablated(bench, ABLATIONS[name])
        for name in (*bench.ours, "flash"):
            graphs[f"{case} {name}"] = s2.capture(functools.partial(bench.steps, name, passes))
    raw = s2.replay_times({name: graph for name, (graph, _) in graphs.items()}, rounds, passes * bench.layers)
    errors = {}
    for case, bench in benches.items():
        for name in (*variants, "flash"):
            errors[f"{case} {name}"] = bench.worst_error(name, graphs[f"{case} {name}"][1])
    faults = max(b.view["faults"].max().item() for bench in benches.values() for b in bench.ours.values())
    return {
        "valid": not faults and max(errors.values()) <= 0.01,
        "worst_error": errors,
        "median_ms_per_layer": {name: s1.median(x) for name, x in raw.items()},
        "raw_ms_per_layer": raw,
        "peak_mb": s1.peak_mb(),
    }


def ratio(out: dict, a: str, b: str) -> list[float]:
    return [x / y for x, y in zip(out["raw_ms_per_layer"][a], out["raw_ms_per_layer"][b])]


def answer(out: dict, a: str, b: str, limit: float) -> dict:
    g = s2.gate(ratio(out, a, b), at_least=limit)
    verdict = {"met": "yes", "failed": "no", "undecided": "not shown"}[g["verdict"]]
    return g | {"verdict": verdict if out["valid"] else "void"}


def section_arithmetic(rounds=20, passes=10, batch=32, tokens=2048, groups=(1, 2, 4, 8)) -> dict:
    cases = {f"G={g}": (g, batch, tokens) for g in groups}
    out = compare(cases, {"paged": {}}, rounds, passes)
    first, last = list(cases)[0], list(cases)[-1]
    out["answer"] = answer(out, f"{last} paged", f"{first} paged", 1.5)
    out["flash_growth"] = s2.estimate(ratio(out, f"{last} flash", f"{first} flash"))
    out["paged_over_flash"] = {c: s2.estimate(ratio(out, f"{c} paged", f"{c} flash")) for c in cases}
    return out


def section_blocks(rounds=20, passes=10, shapes=((32, 2048), (16, 4096), (8, 8192))) -> dict:
    cases = {f"{b}x{t}": (1, b, t) for b, t in shapes}
    out = compare(cases, {"paged": {}}, rounds, passes)
    most, fewest = list(cases)[0], list(cases)[-1]
    out["answer"] = answer(out, f"{fewest} paged", f"{most} paged", 1.25)
    out["flash_growth"] = s2.estimate(ratio(out, f"{fewest} flash", f"{most} flash"))
    out["paged_over_flash"] = {c: s2.estimate(ratio(out, f"{c} paged", f"{c} flash")) for c in cases}
    return out


def section_parts(rounds=20, passes=10, batch=32, tokens=2048, group=8) -> dict:
    out = compare({"G": (group, batch, tokens)}, {"paged": {}, "fast": {"fast": True}}, rounds, passes, list(ABLATIONS))
    names = ("fast", *ABLATIONS, "flash")
    return out | {"share_of_paged": {name: s2.estimate(ratio(out, f"G {name}", "G paged")) for name in names}}


SECTIONS = {"arithmetic": section_arithmetic, "blocks": section_blocks, "parts": section_parts}


def headline(name: str, attempt: dict) -> str:
    if attempt["status"] == "failed":
        return "FAILED: " + attempt["error"].strip().splitlines()[-1]
    r = attempt["result"]
    if name == "parts":
        return ", ".join(f"{n}: {e['median']:.2f}" for n, e in r["share_of_paged"].items()) + f" (valid: {r['valid']})"
    return f"{r['answer']['verdict']}: {r['answer']['median']:.2f}x"


if __name__ == "__main__":
    raise SystemExit(s2.main(number=3, sections=SECTIONS, headline=headline, about=__doc__))
