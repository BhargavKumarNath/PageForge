"""Rehearse GPU session 3 on the CPU. This checks the script, not the GPU: no number produced here means anything."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("_pageforge")

from tests import fake_cupy  # noqa: E402
from tests.test_gpu_session_1 import HostEvent  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

import gpu_session_1 as s1  # noqa: E402
import gpu_session_2 as s2  # noqa: E402
import gpu_session_3 as session  # noqa: E402

pytestmark = pytest.mark.cxx


@pytest.fixture(autouse=True)
def on_cpu(monkeypatch):
    fake_cupy.install(monkeypatch)
    for name, value in {
        "DEVICE": "cpu",
        "make_event": HostEvent,
        "synchronize": lambda: None,
        "release_memory": lambda: None,
        "peak_mb": lambda: 0.0,
    }.items():
        monkeypatch.setattr(s1, name, value)
    monkeypatch.setattr(s2, "BACKEND", fake_cupy.FakeCudaBackend)


def _times(monkeypatch, **ms):
    """Every graph runs, and then takes the time given for the first name that it contains."""
    real = s2.replay_times

    def fake(graphs, rounds, layers):
        raw = real(graphs, rounds, layers)
        return {name: [next((v for k, v in ms.items() if k in name), 1.0)] * len(x) for name, x in raw.items()}

    monkeypatch.setattr(s2, "replay_times", fake)


@pytest.mark.parametrize(("slow", "verdict"), [(2.0, "yes"), (1.2, "no")])
def test_arithmetic_section(monkeypatch, slow, verdict):
    _times(monkeypatch, **{"G=4 paged": slow})
    out = session.section_arithmetic(rounds=2, passes=1, batch=2, tokens=256, groups=(1, 4))
    json.dumps(out)
    assert out["valid"] and out["answer"]["verdict"] == verdict
    assert out["paged_over_flash"]["G=4"]["median"] == slow and out["flash_growth"]["median"] == 1


def test_blocks_section(monkeypatch):
    _times(monkeypatch, **{"2x512 paged": 1.5})
    out = session.section_blocks(rounds=2, passes=1, shapes=((4, 256), (2, 512)))
    json.dumps(out)
    assert out["valid"] and out["answer"]["verdict"] == "yes" and out["answer"]["median"] == 1.5
    monkeypatch.setattr(fake_cupy, "flash_error", 0.05)
    assert session.section_blocks(rounds=1, passes=1, shapes=((4, 256), (2, 512)))["answer"]["verdict"] == "void"


def test_parts_section_leaves_out_what_it_says():
    out = session.section_parts(rounds=2, passes=1, batch=2, tokens=256, group=3)
    json.dumps(out)
    assert out["valid"] and set(out["share_of_paged"]) == {"fast", *session.ABLATIONS, "flash"}
    bench = s2.AttentionBench(4, 3, 64, 2, 256, variants={"paged": {}})
    whole = bench.step("paged")[0].view(2, 4, 3, 64)
    for name, patches in session.ABLATIONS.items():
        bench.ours[name] = session.ablated(bench, patches)
        out = bench.step(name)[0].view(2, 4, 3, 64)
        assert out[:, :, 0].equal(whole[:, :, 0]) and not out[:, :, 1:].equal(whole[:, :, 1:]), name
