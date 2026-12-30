"""Rehearse GPU session 5 on the CPU. This checks the script, not the GPU: no number produced here means anything."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("_pageforge")

from tests.test_gpu_session_2 import on_cpu  # noqa: E402, F401 (an autouse fixture)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

import gpu_session_2 as s2  # noqa: E402
import gpu_session_5 as session  # noqa: E402

pytestmark = pytest.mark.cxx
SIZES = {"rounds": 2, "batch": 4, "prefix": 64, "own": 40, "steps": 3, "profiled": 2}


def _by_length(monkeypatch, shared_ms):
    """Steps over sequences with the prefix take ``shared_ms``, all others 1 ms."""
    calls = []

    def timed_step(engine, ids, real=s2.timed_step):
        real(engine, ids)
        calls.append(engine.graphs)
        view = engine.backend.view
        return shared_ms if int(view["lens"][view["rows"][0]]) > 80 else 1.0

    monkeypatch.setattr(s2, "timed_step", timed_step)
    monkeypatch.setattr(s2, "kernel_ms", lambda run, name: sum(run()) / 2)
    return calls


@pytest.mark.parametrize(("shared_ms", "verdict"), [(1.4, "failed"), (1.6, "met")])
def test_ceiling_section(monkeypatch, shared_ms, verdict):
    calls = _by_length(monkeypatch, shared_ms)
    out = session.section_ceiling(**SIZES)
    json.dumps(out)
    assert out["valid"] and out["shared_pages"] == {"shared": [4], "same_bytes": [0], "own_only": [0]}
    assert out["answer"]["verdict"] == verdict and out["answer"]["median"] == pytest.approx(shared_ms)
    assert out["setup"]["own_tokens"] == {"shared": 40, "same_bytes": 56, "own_only": 40}
    assert calls == [True] * 18 + [False] * 12, "all wall times come before the profiler"


def test_it_is_void_if_the_prefix_is_not_shared(monkeypatch):
    _by_length(monkeypatch, 1.4)
    monkeypatch.setattr(session, "shared_pages", lambda engine, batch, pages: 0)
    assert session.section_ceiling(**SIZES)["answer"]["verdict"] == "void"
