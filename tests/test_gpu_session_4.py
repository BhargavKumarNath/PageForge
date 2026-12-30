"""Rehearse what GPU session 4 changes against session 2: the variants of the decode kernel. No number is a result."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("_pageforge")

from tests.test_gpu_session_2 import on_cpu  # noqa: E402, F401 (an autouse fixture)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

import gpu_session_2 as s2  # noqa: E402
import gpu_session_4 as session  # noqa: E402

pytestmark = pytest.mark.cxx


@pytest.mark.parametrize(
    ("ms", "verdicts"),
    [
        ({"paged": 1.0, "exact": 1.0, "no_tags": 1.0, "flash": 1.0}, {"B": "met", "C": "met", "F": "met"}),
        ({"paged": 1.2, "exact": 2.0, "no_tags": 1.0, "flash": 1.0}, {"B": "failed", "C": "failed", "F": "failed"}),
    ],
)
def test_attention_section(monkeypatch, ms, verdicts):
    real = s2.replay_times

    def times(graphs, rounds, layers):
        return {name: [ms[name]] * len(x) for name, x in real(graphs, rounds, layers).items()}

    monkeypatch.setattr(s2, "replay_times", times)
    out = session.SECTIONS["attention"](
        rounds=2, passes=1, geometries={"tiny": (2, 2, 64)}, cases={(3, 512): True, (1, 256): False}
    )
    json.dumps(out)
    assert out["gates"] == verdicts
    assert max(out["cases"]["tiny 3x512"]["worst_error"].values()) < 0.01


def test_the_variants_are_the_builds_they_are_named_after():
    bench = s2.AttentionBench(2, 2, 64, 2, 256, variants=session.VARIANTS)
    builds = {name: (b.defines["FAST"], b.defines["TAGS"]) for name, b in bench.ours.items()}
    assert builds == {"paged": (1, 1), "no_tags": (1, 0), "exact": (0, 1)}


def test_the_other_sections_are_those_of_session_2():
    others = {name: s2.SECTIONS[name] for name in ("engine", "pressure", "packing")}
    assert session.SECTIONS == {"attention": session.SECTIONS["attention"]} | others
