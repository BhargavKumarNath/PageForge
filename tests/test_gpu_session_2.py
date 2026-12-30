"""Rehearse GPU session 2 on the CPU, with tiny models, the host kernels and fake CUDA graphs.

This checks the script, not the GPU: that every section runs, and that each verdict follows from its data. No number
produced here means anything and nothing is written to the results folder.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

pytest.importorskip("_pageforge")

from tests import cpu_kernels, fake_cupy  # noqa: E402
from tests.fake_cupy import FakeCudaBackend  # noqa: E402
from tests.test_gpu_session_1 import HostEvent, _tiny_model  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

import flash  # noqa: E402
import gpu_record  # noqa: E402
import gpu_session_1 as s1  # noqa: E402
import gpu_session_2 as session  # noqa: E402


@pytest.fixture(autouse=True)
def on_cpu(monkeypatch):
    cpu_kernels.install(monkeypatch)
    fake_cupy.install(monkeypatch)
    for name, value in {
        "DEVICE": "cpu",
        "make_event": HostEvent,
        "synchronize": lambda: None,
        "release_memory": lambda: None,
        "peak_mb": lambda: 0.0,
        "load": _tiny_model,
    }.items():
        monkeypatch.setattr(s1, name, value)
    monkeypatch.setattr(session, "BACKEND", FakeCudaBackend)


def test_verdicts():
    assert session.gate([1.0, 1.01, 1.02, 1.01], at_most=1.05)["verdict"] == "met"
    assert session.gate([1.1, 1.2, 1.2, 1.1], at_most=1.05)["verdict"] == "failed"
    assert session.gate([1.0, 1.1, 1.0, 1.1], at_most=1.05)["verdict"] == "undecided"
    assert session.gate([0.8, 0.9], at_least=0.7)["verdict"] == "met"
    assert session.gate([0.5, 0.6], at_least=0.7)["verdict"] == "failed"
    assert session.gate([0.5, 0.9], at_least=0.7)["verdict"] == "undecided"
    assert [session.together(v) for v in (["met"] * 2, ["met", "undecided"], ["failed", "undecided", "met"])] == [
        "met",
        "undecided",
        "failed",
    ]


@pytest.mark.cxx
def test_attention_section(monkeypatch):
    sizes = {"rounds": 3, "passes": 2, "geometries": {"tiny": (2, 2, 64)}, "cases": {(3, 512): True, (1, 256): False}}
    out = session.section_attention(**sizes)
    json.dumps(out)
    assert set(out["gates"]) == {"B", "C", "F"} and "void" not in out["gates"].values()
    case = out["cases"]["tiny 3x512"]
    assert case["faults"] == 0 and max(case["worst_error"].values()) < 0.01
    assert [len(x) for x in case["raw_ms_per_layer"].values()] == [3] * 4

    monkeypatch.setattr(fake_cupy, "flash_error", 0.05)
    gates = session.section_attention(**sizes)["gates"]
    assert gates["B"] == "void" and gates["C"] != "void"


def test_flash_attention_does_not_start_without_a_raised_limit(monkeypatch):
    """Run 2 of GPU session 2. Its kernels need more shared memory than CUDA gives by default."""
    monkeypatch.setattr(sys.modules["cupy_backends.cuda.api"].driver, "funcSetAttribute", lambda *_: None)
    b = flash.FlashDecode(1, 2, 2, 64, 2, "cpu")
    q, new = torch.zeros((2, 4, 64), dtype=torch.bfloat16), torch.zeros((2, 2, 64), dtype=torch.bfloat16)
    tables, lens = torch.tensor([[0], [1]], dtype=torch.int32), torch.zeros(2, dtype=torch.int32)
    with pytest.raises(RuntimeError, match="shared memory"):
        b.decode(0, q, new, new, tables, lens, 0.125)


def test_gap_section(monkeypatch):
    out = session.section_gap(trials=2, warmup=1, steps=3)
    json.dumps(out)
    assert out[s1.GPT2]["valid"] and len(out[s1.TINYLLAMA]["raw"]["paged"]) == 2

    # What went unnoticed in session 1: the fused kernel declines, and the cache falls back.
    monkeypatch.setattr(s1.cache_module, "scatter_kv_layers_fused", lambda *_: False)
    assert not session.section_gap(trials=1, warmup=1, steps=2)[s1.TINYLLAMA]["valid"]


@pytest.mark.cxx
def test_engine_section():
    out = session.section_engine(rounds=2, steps=8, batches=(1, 4), mean_tokens=64)
    json.dumps(out)
    assert set(out["gates"]) == {"D"}
    steps = out[s1.QWEN3]["steps"]
    assert set(steps) == {"1", "4"}
    for case in steps.values():
        assert 63 <= case["mean_length"] <= 66
        assert [len(t) for t in case["raw"]["graphs"] + case["raw"]["eager"]] == [4] * 4


@pytest.mark.cxx
@pytest.mark.parametrize(("share", "verdict"), [(0.9, "met"), (0.1, "failed")])
def test_packing_section(monkeypatch, share, verdict):
    calls = []

    def timed_step(engine, ids, real=session.timed_step):
        calls.append(engine.graphs)
        real(engine, ids)
        return 1.0

    monkeypatch.setattr(session, "timed_step", timed_step)
    monkeypatch.setattr(session, "kernel_ms", lambda run, name: share * sum(run()))
    out = session.section_packing(rounds=2, batch=4, prefix=64, own=40, steps=3, profiled=2)
    json.dumps(out)
    assert out["saved_share_modelled"] == pytest.approx(1 - (64 + 160) / 416)
    assert out["gates"] == {"E": verdict}
    assert calls == [True] * 6 + [False] * 4, "all wall times come before the profiler"


def test_weights_that_a_step_reads():
    tied, untied = _tiny_model(s1.GPT2, torch.bfloat16), _tiny_model(s1.QWEN3, torch.bfloat16)
    assert session.weight_bytes(tied) == 2 * sum(p.numel() for p in tied.parameters())
    assert session.weight_bytes(untied) == 2 * (sum(p.numel() for p in untied.parameters()) - 97 * 32)


@pytest.mark.cxx
def test_traffic_section(monkeypatch):
    from transformers.generation.continuous_batching import cache, continuous_api, requests

    for module in (cache, continuous_api, requests):
        if hasattr(module, "get_device_and_memory_breakdown"):
            fake = lambda: (torch.device("cpu"), 1 << 33, 0, 0)  # noqa: E731
            monkeypatch.setattr(module, "get_device_and_memory_breakdown", fake)
    monkeypatch.setattr(session, "KV_BYTES", 1e6)
    out = session.section_traffic(trials=1, scale=16)
    json.dumps(out)
    for name in ("random", "shared"):
        assert out[name]["valid"], out[name]["same_first_token"]
        assert set(out[name]["runs"]) == {"pageforge", "transformers_256", "transformers_32"}


@pytest.mark.cxx
def test_pressure_section(monkeypatch):
    sizes = {"trials": 1, "requests": 8, "slots": 4, "scale": 4}
    out = session.section_pressure(**sizes)
    json.dumps(out)
    assert out["gates"] == {"G": "met"}, out["runs"]
    assert out["runs"]["swap"][0]["counters"]["swapped_in"]
    assert out["runs"]["recompute"][0]["logit_rows"] > 100

    real, calls = session.Hashed._choose, []

    def flip(engine, logits, sampled):
        calls.append(0)
        if len(calls) == 400:
            logits = logits.clone()
            logits[0, 0] += 1
        return real(engine, logits, sampled)

    monkeypatch.setattr(session.Hashed, "_choose", flip)
    monkeypatch.setattr(
        session, "make_engine", lambda c, m, p, **o: c(m, p, backend=FakeCudaBackend, graphs=False, **o)
    )
    assert session.section_pressure(**sizes)["gates"] == {"G": "failed"}


def test_the_run_is_saved_after_each_section(monkeypatch, tmp_path):
    saved = []

    def save(name, report):
        assert name.startswith("gpu_session_2/")
        saved.append(json.loads(json.dumps(report)))
        return tmp_path / Path(name).name

    monkeypatch.setattr(gpu_record, "has_gpu", lambda: True)
    monkeypatch.setattr(gpu_record, "environment", lambda: {"files_sha256": "0" * 64, "vram_bytes": 8e9})
    monkeypatch.setattr(gpu_record, "not_ready", lambda: None)
    monkeypatch.setattr(gpu_record, "save", save)
    monkeypatch.setattr(gpu_record, "ROOT", tmp_path)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda _: None)

    def broken():
        raise RuntimeError("boom")

    monkeypatch.setitem(session.SECTIONS, "attention", broken)
    monkeypatch.setitem(session.SECTIONS, "engine", lambda: {"gates": {"D": "met"}})
    assert session.main(["--only", "attention,engine"]) == 1
    assert [list(r["sections"]) for r in saved] == [["attention"], ["attention", "engine"]]
    assert "boom" in saved[-1]["sections"]["attention"]["attempts"][0]["error"]


def test_a_session_does_not_start_on_battery_or_next_to_another_program(monkeypatch, capsys):
    monkeypatch.setattr(gpu_record, "has_gpu", lambda: True)
    monkeypatch.setattr(gpu_record, "environment", lambda: {"files_sha256": "0" * 64, "vram_bytes": 8e9})
    monkeypatch.setattr(gpu_record, "not_ready", lambda: "the laptop is not on mains power")
    monkeypatch.setattr(gpu_record, "save", lambda *_: pytest.fail("wrote a result"))
    assert session.main([]) == 2 and "mains power" in capsys.readouterr().err


def test_impossible_power_samples():
    assert session.watts({"power.draw": "589.99"}) > session.PLAUSIBLE_WATTS
    assert session.watts({"power.draw": "[N/A]"}) == 0


def test_without_a_gpu_it_runs_nothing_and_writes_nothing(monkeypatch):
    monkeypatch.setattr(gpu_record, "has_gpu", lambda: False)
    monkeypatch.setattr(gpu_record, "save", lambda *_: pytest.fail("wrote a result"))
    assert session.main([]) == 2
