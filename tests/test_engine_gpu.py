"""The engine on the GPU, with tiny random models: graphs replay what eager execution computes, requests do not affect
each other, and failures stay where they happen."""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.gpu

from tests.test_cache_cpu import N_LAYERS  # noqa: E402
from tests.test_engine import LENGTHS, MODELS, RECOMPUTE, SWAP, Recorder, _drain, _prompts  # noqa: E402

DEVICE = "cuda"


@pytest.fixture(scope="module", params=MODELS)
def model(request):
    torch.manual_seed(0)
    return MODELS[request.param]().to(DEVICE, torch.bfloat16).eval()


def _engine(model, pages=200, make=Recorder, **options):
    options = {"slots": 6, "max_tokens": 96, "chunk": 16, "page_size": 4, "poison": True} | options
    return make(model, pages, **options)


class Kept(Recorder):
    """Also keeps logits of replayed steps, which do not pass through Python."""

    def _choose(self, logits, sampled):
        self.captured = logits
        return super()._choose(logits, sampled)

    def _run_decode(self, size, sampled):
        super()._run_decode(size, sampled)
        if self.graphs:
            self.of_graph = getattr(self, "of_graph", {})
            self.of_graph.setdefault((size, sampled), self.captured)
            for (request, position), row in zip(getattr(self, "_rows", ()), self.of_graph[size, sampled]):
                self.logits.setdefault(request, {})[position] = [row.float().clone()]


def test_replayed_graphs_give_the_bits_of_eager_execution(model):
    prompts = _prompts(*LENGTHS)
    eager, graphs = (_engine(model, make=Kept, graphs=g) for g in (False, True))
    want, got = (e.generate(prompts, 25) for e in (eager, graphs))
    assert graphs.backend.work["replays"] > 50 and eager.backend.work["replays"] == 0
    assert got == want
    for request, rows in eager.logits.items():
        for position, (row,) in rows.items():
            assert torch.equal(graphs.logits[request][position][0], row), (request, position)
    _drain(graphs)


@pytest.mark.parametrize("pressure", [RECOMPUTE, SWAP], ids=["recompute", "swap"])
def test_twice_oversubscribed_and_still_the_same_tokens(model, pressure):
    prompts = _prompts(*LENGTHS)
    alone = [_engine(model, exact=True).generate([p], 25)[0].tokens for p in prompts]
    engine = _engine(model, 38, exact=True, **pressure)
    done = engine.generate(prompts, 25)
    assert [c.tokens for c in done] == alone and not any(c.failed for c in done)
    counters = engine.scheduler.counters()
    assert counters["swapped_out" if pressure is SWAP else "recomputed"] >= 2
    _drain(engine)


def test_a_stale_entry_is_seen_by_a_replayed_graph(model):
    prompts = _prompts(10, 30)
    want = _engine(model).generate(prompts, 20)
    engine = _engine(model)
    ids, done = [engine.add(p, 20) for p in prompts], {}
    while engine.backend.work["replays"] < 8:
        done |= {c.request: c for c in engine.step()}
    assert not done
    page = engine.backend.view["tables"][0].item()
    engine.backend.update({engine.backend.offset["gens"] + page: 12345})
    while len(done) < 2:
        done |= {c.request: c for c in engine.step()}
    assert done[ids[0]].failed and len(done[ids[0]].tokens) < 20
    assert not done[ids[1]].failed and done[ids[1]].tokens == want[1].tokens


def test_running_out_of_memory_mid_forward_changes_nothing(model, monkeypatch):
    prompts = _prompts(5, 25, 38)
    want = [c.tokens for c in _engine(model).generate(prompts, 10)]
    engine = _engine(model, graphs=False)
    real, calls = engine._attend, [0]

    def attend(*args):
        calls[0] += 1
        if calls[0] % (3 * N_LAYERS + 1) == 0:
            torch.empty(2**50, device=DEVICE)  # a real out-of-memory error from the allocator
        return real(*args)

    monkeypatch.setattr(engine, "_attend", attend)
    ids, done, failures = [engine.add(p, 10) for p in prompts], {}, 0
    while len(done) < 3:
        try:
            done |= {c.request: c.tokens for c in engine.step()}
        except torch.OutOfMemoryError:
            failures += 1
    assert failures > 2 and [done[i] for i in ids] == want
    _drain(engine)


@pytest.mark.parametrize("invalid", [False, True], ids=["python error", "capture made invalid"])
def test_a_capture_that_fails_is_forgotten(model, monkeypatch, invalid):
    prompts = _prompts(5, 25, 38)
    want = [c.tokens for c in _engine(model).generate(prompts, 10)]
    engine, home = _engine(model), torch.cuda.current_stream()
    real, failures = engine._attend, []

    def attend(layer, *args):
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing and layer == 1 and len(failures) < 3:
            failures.append(layer)
            if invalid:
                torch.cuda.synchronize()  # not allowed here, so CUDA gives up the capture
            raise torch.OutOfMemoryError("injected")
        return real(layer, *args)

    monkeypatch.setattr(engine, "_attend", attend)
    ids, done, raised = [engine.add(p, 10) for p in prompts], {}, 0
    while len(done) < 3:
        try:
            done |= {c.request: c.tokens for c in engine.step()}
        except RuntimeError:
            raised += 1
            assert not engine._graphs
        assert torch.cuda.current_stream() == home
    assert raised == len(failures) == 3, "a failed capture may cost its own step and no other"
    assert [done[i] for i in ids] == want and engine.backend.work["replays"] > 5
    _drain(engine)


def test_warm_up_and_calibration(model):
    want = _engine(model).generate(_prompts(20), 8)
    engine = _engine(model, swap_bytes=1 << 20)
    engine.warm_up()
    engine.warm_up(sampled=True)
    captured = len(engine._graphs)
    assert captured == 2 * len(engine._sizes) and all(x > 0 for x in engine.calibrate())
    assert engine.generate(_prompts(20), 8) == want
    assert len(engine._graphs) == captured
    _drain(engine)
