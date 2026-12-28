"""Rehearse GPU session 1 on the CPU, with tiny models and fake CUDA pieces.

This checks the script, not the GPU: that every section runs, that each verdict follows from its data, and that the
layout kernels compute attention. No number produced here means anything and nothing is written to the results folder.
"""

from __future__ import annotations

import contextlib
import json
import sys
import time
import types
from pathlib import Path

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

pytest.importorskip("_pageforge")

from tests import cpu_kernels, host_kernels  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

import gpu_record  # noqa: E402
import gpu_session_1 as session  # noqa: E402

TINY = {"layers": 2, "heads": 2, "group": 2, "dim": 32, "page_size": 4, "pages": 24}
CASES = ((8, 8), (8, 11), (1, 40))

needs_cxx = pytest.mark.skipif(host_kernels.CXX is None, reason="not run: no host C++ compiler")


class HostEvent:
    def record(self):
        self.t = time.perf_counter()

    def elapsed_time(self, other):
        return (other.t - self.t) * 1e3


def _tiny_model(name, dtype):
    from transformers import GPT2Config, GPT2LMHeadModel, LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    if name == session.GPT2:
        config = GPT2Config(vocab_size=97, n_positions=256, n_embd=32, n_layer=2, n_head=4)
        return GPT2LMHeadModel(config).to(dtype).eval()
    config = LlamaConfig(
        vocab_size=97,
        hidden_size=32,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=8192,
    )
    return LlamaForCausalLM(config).to(dtype).eval()


@pytest.fixture(autouse=True)
def on_cpu(monkeypatch, tmp_path):
    cpu_kernels.install(monkeypatch)
    for name, value in {
        "DEVICE": "cpu",
        "make_event": HostEvent,
        "synchronize": lambda: None,
        "release_memory": lambda: None,
        "peak_mb": lambda: 0.0,
        "load": _tiny_model,
        "gather_kv": cpu_kernels.gather_kv,
        "scatter_kv_layers_fused": cpu_kernels.scatter_kv_layers_fused,
        "gpu_events": lambda *_: [("matmul", 0.0, 10.0), ("copy", 5.0, 12.0), ("matmul", 20.0, 30.0)],
    }.items():
        monkeypatch.setattr(session, name, value)
    monkeypatch.setattr(
        session.LayoutBench,
        "launch",
        lambda bench, name, max_len, batch, args: host_kernels.launch(bench, tmp_path, name, max_len, batch, args),
    )


def test_profile_section():
    out = session.section_profile(trials=2, warmup=1, steps=3, profile_steps=2)
    llama = out[session.TINYLLAMA]
    assert set(llama["share_of_gap_removed"]) == {"cached_table", "no_gather", "contiguous_cat", "no_scatter"}
    assert {"table_upload", "gather", "scatter", "cache_update"} == set(llama["host_ms_per_step"])
    assert llama["host_ms_per_step"]["cache_update"] > llama["host_ms_per_step"]["table_upload"] > 0
    assert len(llama["raw"]["fused"]) == 2 and len(llama["raw"]["fused"][0]["gpu_ms"]) == 3


def test_ablations_are_undone():
    before = (session.cache_module.gather_kv, session.PagedPool.page_table, torch.cat)
    for name in ("cached_table", "no_gather", "contiguous_cat", "no_scatter"):
        with session.ablation(name):
            pass
    assert before == (session.cache_module.gather_kv, session.PagedPool.page_table, torch.cat)


def test_gpu_event_summary_separates_busy_from_idle():
    out = session.summarise_gpu_events([("a", 0, 10), ("b", 5, 12), ("a", 20, 30)], steps=2)
    assert out["launches_per_step"] == 1.5
    assert out["gpu_busy_ms_per_step"] == pytest.approx(22 / 2 / 1e3)
    assert out["gpu_idle_ms_per_step"] == pytest.approx(8 / 2 / 1e3)
    assert list(out["by_name"]) == ["a", "b"]


def test_contexts_section():
    out = session.section_contexts(trials=1, warmup=1, steps=2, parity_steps=3)
    assert set(out[session.QWEN3]) == {"weights_mb", "1024", "2048", "4096"}
    assert all(out[session.QWEN3][c]["bit_identical"] for c in ("1024", "4096"))


@needs_cxx
def test_layout_kernels_match_fp64_attention_and_each_other():
    out = session.section_layouts(rounds=2, reps=1, geometry=TINY, cases=CASES)
    assert out["outputs_valid"], out["outputs"]
    assert out["decision"] in ("slab", "token_major")
    assert len(out["raw_ms"]["slab"]["8x8"]) == 2


@needs_cxx
def test_layout_section_voids_the_decision_when_outputs_differ(monkeypatch):
    real = session.LayoutBench.read

    def corrupt(bench, batch, length, q, out):
        real(bench, batch, length, q, out)
        if bench.slab:
            out.view(-1)[0] += 1.0

    monkeypatch.setattr(session.LayoutBench, "read", corrupt)
    out = session.section_layouts(rounds=1, reps=1, geometry=TINY, cases=CASES)
    assert not out["outputs_valid"] and out["decision"].startswith("void")


@needs_cxx
@pytest.mark.parametrize("slab", [False, True])
def test_append_kernel_writes_the_last_token_only(slab):
    bench = session.LayoutBench(slab, TINY)
    before, batch, length = bench.pool.clone(), 3, 7
    src = torch.arange(3 * 2 * 2 * 32, dtype=torch.float32).view(3, 2, 2, 32).to(torch.bfloat16) + 5
    bench.append(batch, length, src)
    page, slot = bench.order.view(-1)[[1, 3, 5]].long(), 2  # token 6 sits in each sequence's second page
    for layer in range(TINY["layers"]):
        for kv in range(2):
            for h in range(TINY["heads"]):
                at = (layer, page, kv, h, slot) if slab else (kv, page, slot, layer * TINY["heads"] + h)
                assert torch.equal(bench.pool[at], src[:, h, kv])
                before[at] = src[:, h, kv]
    assert torch.equal(bench.pool, before)


# -- a fake torch.cuda.graph: records torch ops and kernel launches, and replays them into the same tensors ----------


class _Recorder(TorchDispatchMode):
    def __init__(self, tape):
        super().__init__()
        self.tape = tape

    def __torch_dispatch__(self, func, types_, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        in_place = func._schema.name.endswith("_") or func.is_view

        def again():
            fresh = func(*args, **kwargs)
            if not in_place and isinstance(out, torch.Tensor):
                out.copy_(fresh)

        self.tape.append(again)
        return out


def _fake_cuda(monkeypatch, *, broken: bool = False):
    recording: list = []

    class Graph:
        def __init__(self):
            self.tape = []

        def replay(self):
            for op in self.tape:
                op()

    @contextlib.contextmanager
    def graph(g):
        recording.append(g.tape)
        try:
            with _Recorder(g.tape):
                yield
        finally:
            recording.pop()

    def add_at(_grid, _block, args):
        if broken and recording:
            raise RuntimeError("operation not permitted when stream is capturing")
        src, dst, offset, by_value, n = args

        def run():
            at = by_value if by_value >= 0 else int(offset[0])
            dst[at : at + n] = src + 1

        with torch.utils._python_dispatch._disable_current_modes():
            run()
        if recording:
            recording[-1].append(run)

    stream = types.SimpleNamespace(from_external=lambda _: contextlib.nullcontext())
    cupy = types.ModuleType("cupy")
    cupy.RawKernel = lambda *_: add_at
    cupy.from_dlpack = lambda t: t
    cupy.int32 = int
    cupy.cuda = types.SimpleNamespace(Stream=stream)
    monkeypatch.setitem(sys.modules, "cupy", cupy)
    for name, value in {
        "CUDAGraph": Graph,
        "graph": graph,
        "current_stream": lambda: None,
        "set_stream": lambda _: None,
    }.items():
        monkeypatch.setattr(torch.cuda, name, value)


def test_graph_section(monkeypatch):
    _fake_cuda(monkeypatch)
    out = session.section_graph(n=16, launches=3)
    failed = {k: v for k, v in out.items() if isinstance(v, dict) and not v["ok"]}
    assert not failed, failed
    assert out["device_offset"]["written_slots"] == [[1], [2], [3]]
    assert out["value_offset"]["written_slots"] == [[0], [0], [0]]
    assert out["decision"] == "CuPy in torch graphs"


def test_graph_section_reports_a_failed_capture_as_the_answer(monkeypatch):
    _fake_cuda(monkeypatch, broken=True)
    out = session.section_graph(n=16, launches=3)
    assert out["decision"] == "cuda.core"
    assert "not permitted" in out["device_offset"]["error"]


# -- the runner -----------------------------------------------------------------------------------------------------


def _samples(*reasons):
    return [{"clocks_event_reasons.active": r} for r in reasons]


def test_throttled_fraction():
    assert session.throttled_fraction(_samples("0x0000000000000004", "0x0000000000000020")) == 0.5
    assert session.throttled_fraction(_samples("N/A")) is None


def test_a_throttled_section_is_repeated_once_and_both_attempts_are_kept():
    telemetry = types.SimpleNamespace(samples=[])

    def section():
        telemetry.samples += _samples("0x40")
        return {}

    assert len(session.run_section(section, telemetry, pause=0)["attempts"]) == 2


def test_one_failing_section_does_not_lose_the_others(monkeypatch, tmp_path):
    env = {"commit": "0" * 40, "dirty_files": [], "vram_bytes": 8e9}

    def fake_save(name, report, **_):
        path = tmp_path / Path(name).name
        path.write_text(json.dumps(report))
        return path

    monkeypatch.setattr(gpu_record, "has_gpu", lambda: True)
    monkeypatch.setattr(gpu_record, "environment", lambda: env)
    monkeypatch.setattr(gpu_record, "save", fake_save)
    monkeypatch.setattr(gpu_record, "ROOT", tmp_path)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda _: None)

    def broken():
        raise RuntimeError("boom")

    monkeypatch.setitem(session.SECTIONS, "profile", broken)
    monkeypatch.setitem(session.SECTIONS, "graph", lambda: {"decision": "x", "probe": {"ok": True}})
    assert session.main(["--only", "profile,graph"]) == 1
    report = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert "boom" in report["sections"]["profile"]["attempts"][0]["error"]
    assert report["sections"]["graph"]["attempts"][0]["status"] == "completed"
    assert report["env"]["commit"] == "0" * 40 and "driver_version" not in report


def test_without_a_gpu_it_runs_nothing_and_writes_nothing(monkeypatch):
    monkeypatch.setattr(gpu_record, "has_gpu", lambda: False)
    monkeypatch.setattr(gpu_record, "save", lambda *_: pytest.fail("wrote a result"))
    assert session.main([]) == 2
