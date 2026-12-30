"""The engine on the CPU: the real scheduler and kernels, tiny randomly initialised models.

A model's own matmuls may round differently when the batch or the pieces change, so "the same bits" is claimed only for
``exact`` engines, and only because the tests here show it for this machine's matmuls. Otherwise results are compared
with a full-precision run of the same model.
"""

from __future__ import annotations

import functools

import pytest
import torch

pytest.importorskip("_pageforge")

from pageforge.backend import HostBackend  # noqa: E402
from pageforge.engine import GREEDY, MAX_TOP_K, Engine, Sampling  # noqa: E402
from tests import fake_cupy, fake_graph  # noqa: E402
from tests.test_cache_cpu import MODELS as SMALL_MODELS  # noqa: E402
from tests.test_cache_cpu import N_LAYERS  # noqa: E402

pytestmark = pytest.mark.cxx

VOCAB = 97


def _wide():
    """8 query heads per KV head of dim 64, as in TinyLlama. The only one here that the fast kernel build takes."""
    from transformers import LlamaConfig, LlamaForCausalLM

    return LlamaForCausalLM(
        LlamaConfig(
            vocab_size=VOCAB,
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=N_LAYERS,
            num_attention_heads=8,
            num_key_value_heads=1,
            head_dim=64,
            max_position_embeddings=128,
        )
    )


MODELS = SMALL_MODELS | {"wide": _wide}


@functools.cache
def _model(name: str, dtype=torch.bfloat16):
    torch.manual_seed(0)
    return MODELS[name]().to(dtype).eval()


def _prompts(*lengths, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return [torch.randint(0, VOCAB, (n,), generator=generator).tolist() for n in lengths]


class Recorder(Engine):
    """Keeps the logits behind every token: ``logits[request][position]``."""

    def __init__(self, *args, **kwargs):
        self.logits = {}
        super().__init__(*args, **kwargs)

    def _decode(self, work, changes):
        self._rows = [(r[0], r[2] + r[3]) for r in work.rows]
        return super()._decode(work, changes)

    def _prefill(self, work, changes):
        self._rows = [(r[0], r[2] + r[3]) for r in work.rows]
        return super()._prefill(work, changes)

    def _choose(self, logits, sampled):
        for (request, position), row in zip(getattr(self, "_rows", ()), logits):
            seen = self.logits.setdefault(request, {})
            # A request that was preempted computes some positions again.
            seen.setdefault(position, []).append(row.float().clone())
        return super()._choose(logits, sampled)


def _engine(name="llama", pages=64, make=Recorder, **options):
    options = {"slots": 4, "max_tokens": 96, "chunk": 16, "page_size": 4, "poison": True} | options
    return make(_model(name), pages, **options)


def _drain(engine):
    """Every page comes back, and nothing is left of any request."""
    engine.scheduler.check_invariants()
    engine.scheduler.drop_cache()
    assert engine.scheduler.free_pages() == engine.geometry.pages
    assert engine.scheduler.queue() == (0, 0)
    assert not engine._sampling and not engine._copies


# -- right answers ----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", MODELS)
def test_logits_match_a_full_precision_run(name):
    """Prefill in chunks, decode in batches, shared prefixes and copies on write: all of it against plain SDPA."""
    prompts = _prompts(1, 4, 15, 16, 17, 40)
    prompts += [prompts[5], prompts[5][:30] + [1, 2, 3]]
    engine = _engine(name)
    done = engine.generate(prompts, 20)
    assert engine.scheduler.counters()["shared_tokens"] > 30 and engine.backend.work["page_copies"] > 0
    reference = MODELS[name]().eval()  # fp32
    reference.load_state_dict({k: v.float() for k, v in _model(name).state_dict().items()})
    for request, (prompt, completion) in enumerate(zip(prompts, done)):
        assert len(completion.tokens) == 20 and not completion.failed
        with torch.no_grad():
            want = reference(torch.tensor([prompt + completion.tokens])).logits[0]
        for position in range(len(prompt), len(prompt) + 20):
            (got,) = engine.logits[request][position]
            assert torch.allclose(got, want[position - 1], atol=0.03 * want.std().item() * 5, rtol=0), position
            assert completion.tokens[position - len(prompt)] == got.argmax()
    _drain(engine)


@pytest.mark.parametrize("name", MODELS)
def test_a_captured_decode_step_replays_for_other_requests(monkeypatch, name):
    """Lengths, tables, tokens and sampling all change between replays. Whatever was not read from a buffer is stale."""
    fake_cupy.install(monkeypatch)
    prompts = _prompts(1, 5, 16, 17, 40, 33, 50, 8)
    hot = Sampling(temperature=3.0, seed=1)
    outputs = []
    for graphs in (False, True):
        engine = _engine(name, 60, backend=fake_cupy.FakeCudaBackend, graphs=graphs)
        ids = [engine.add(p, 12 + i, sampling=hot if i % 3 == 0 else GREEDY) for i, p in enumerate(prompts)]
        done = {}
        while len(done) < len(ids):
            done |= {c.request: c for c in engine.step()}
        outputs.append([done[i].tokens for i in ids])
        assert not any(c.failed for c in done.values())
        _drain(engine)
    assert outputs[0] == outputs[1]
    assert engine.backend.work["replays"] > 20 and 2 <= len(engine._graphs) <= 6


@pytest.mark.parametrize("invalid", [False, True], ids=["python error", "capture made invalid"])
def test_a_capture_that_fails_is_forgotten(monkeypatch, invalid):
    """Torch is back on its own stream, the unfinished graph is gone, and the engine goes on, with graphs."""
    fake_cupy.install(monkeypatch)
    prompts = _prompts(5, 25, 38)
    want = [c.tokens for c in _engine().generate(prompts, 10)]
    engine = _engine(backend=fake_cupy.FakeCudaBackend, graphs=True)
    real, failures = engine._attend, []

    def attend(layer, *args):
        if fake_graph.capturing() and layer == 1 and len(failures) < 3:
            failures.append(layer)
            if invalid:
                fake_graph.forbidden("injected")
            raise torch.OutOfMemoryError("CUDA out of memory (injected)")
        return real(layer, *args)

    monkeypatch.setattr(engine, "_attend", attend)
    ids, done, raised = [engine.add(p, 10) for p in prompts], {}, 0
    while len(done) < 3:
        try:
            done |= {c.request: c.tokens for c in engine.step()}
        except RuntimeError:  # an OutOfMemoryError is one too
            raised += 1
            assert not engine._graphs
        assert torch.cuda.current_stream() is fake_graph.HOME
        engine.scheduler.check_invariants()
    assert raised == len(failures) == 3 and [done[i] for i in ids] == want
    assert engine.backend.work["replays"] > 5
    _drain(engine)


def test_the_fake_gpu_refuses_what_cuda_refuses_during_a_capture(monkeypatch):
    """Run 1 of GPU session 2: tensors were converted for CuPy while its stream was not torch's."""
    fake_cupy.install(monkeypatch)
    engine = _engine(backend=fake_cupy.FakeCudaBackend, graphs=True)
    monkeypatch.setattr(fake_cupy.Stream, "from_external", staticmethod(lambda _: fake_cupy._on(None)))
    with pytest.raises(RuntimeError, match="previous error during capture"):
        engine.generate(_prompts(5), 5)


def test_only_exact_engines_use_the_exact_kernel():
    assert [_engine("wide", exact=e).backend.defines["FAST"] for e in (False, True)] == [1, 0]
    assert _engine("llama").backend.defines["FAST"] == 0, "its head_dim is 8, which the fast build cannot read"


def test_a_decode_step_reads_pages_in_place():
    """Exact work counts: no gather, no concatenation, one launch per layer, one upload."""
    engine = _engine(slots=8)
    for prompt in _prompts(9, 21, 30):
        engine.add(prompt, 40)
    while len(engine.logits.get(2, {})) < 3:
        engine.step()  # until all three are past their prompts
    engine.backend.work.clear()
    for _ in range(4):
        engine.step()
    work = engine.backend.work
    assert (work["launches"], work["uploads"], work["copy_bytes"], work["page_copies"]) == (4 * N_LAYERS, 4, 0, 0)
    # A token and a length for each of 3 rows, and at most a new page for each.
    assert work["upload_bytes"] <= 4 * 8 * (3 * 2 + 3 * 3)


def test_prefill_copies_each_chunk_in_and_its_past_out():
    engine = _engine()
    engine.generate(_prompts(40), 1)
    g = engine.geometry
    token_bytes = 2 * 2 * g.heads * g.dim * g.layers
    assert engine.backend.work["copy_bytes"] == token_bytes * (40 + 16 + 32)
    assert engine._k.numel() == g.heads * 96 * g.dim, "scratch for one layer of one sequence"


def test_equal_prompts_share_pages_and_part_at_the_first_new_token():
    prompt = _prompts(30)[0]
    engine = _engine(slots=3, pages=30)
    ids = [engine.add(prompt, 12, sampling=Sampling(temperature=5.0, seed=s)) for s in range(3)]
    while engine.scheduler.queue() != (3, 0):
        engine.step()
    used = engine.geometry.pages - engine.scheduler.free_pages()
    assert used == 7 + 3, "7 full pages for all of them, and a tail for each"
    done = {}
    while len(done) < 3:
        done |= {c.request: c.tokens for c in engine.step()}
    assert len({tuple(done[i]) for i in ids}) == 3
    assert engine.scheduler.counters()["shared_tokens"] == 2 * 29
    _drain(engine)


def test_stop_tokens():
    engine = _engine()
    (free,) = engine.generate(_prompts(6), 30)
    stop = free.tokens[7]
    (stopped,) = _engine().generate(_prompts(6), 30, stop=[stop])
    assert stopped.tokens == free.tokens[: free.tokens.index(stop) + 1]


# -- sampling ---------------------------------------------------------------------------------------------------------


def test_sampling_follows_the_distribution():
    engine = _engine(slots=1)
    logits = torch.tensor([[2.0, 0.5, -1.0, 1.0] + [-3.0] * 8])
    view = engine.backend.view
    for temperature, top_k in ((1.0, 12), (0.5, 12), (3.0, 3)):
        want = (logits[0].topk(top_k).values / temperature).softmax(-1)
        view["temperature"].view(torch.float32)[0] = temperature
        view["top_k"][0] = top_k
        seen = torch.zeros(12)
        for i in range(2000):  # an even grid gives each token its share exactly, up to one step of the grid
            view["uniform"].view(torch.float32)[0] = i / 2000
            seen[engine._choose(logits, True)] += 1 / 2000
        assert torch.allclose(seen[logits[0].topk(top_k).indices], want, atol=1.1e-3)
    view["temperature"].view(torch.float32)[0] = 0
    assert engine._choose(logits, True) == 0


def test_sampled_tokens_depend_on_the_seed_and_not_on_the_neighbours():
    prompts = _prompts(7, 12, 20)
    hot = Sampling(temperature=2.0, seed=3)
    alone = [_engine(exact=True).generate([p], 15, sampling=hot)[0].tokens for p in prompts]
    engine = _engine(exact=True)
    ids = [engine.add(p, 15, sampling=hot) for p in prompts]
    engine.add(prompts[0], 25)  # greedy, in the same batches
    done = {}
    while engine.scheduler.queue() != (0, 0):
        done |= {c.request: c.tokens for c in engine.step()}
    assert [done[i] for i in ids] == alone
    other = _engine().generate(prompts[:1], 15, sampling=Sampling(temperature=2.0, seed=4))
    assert other[0].tokens != alone[0]
    one = _engine().generate(prompts[:1], 15, sampling=Sampling(temperature=2.0, top_k=1))
    assert one[0].tokens == _engine().generate(prompts[:1], 15)[0].tokens


def test_uniform_numbers_are_even_and_below_one():
    u = torch.tensor([Sampling(seed=s).uniform(i) for s in range(20) for i in range(500)])
    assert 0 <= u.min() and u.max() < 1 and len(u.unique()) > 9_900
    counts = torch.histc(u, 10, 0, 1)
    assert ((counts - 1000) ** 2 / 1000).sum() < 30  # chi-square with 9 degrees of freedom: p < 0.001 above 27.9


# -- when things go wrong ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["decode", "prefill"])
@pytest.mark.parametrize("layer", range(N_LAYERS))
def test_a_step_that_dies_leaves_no_trace(monkeypatch, kind, layer):
    prompts = _prompts(5, 25, 38)
    want = [c.tokens for c in _engine().generate(prompts, 10)]
    engine = _engine()
    real, calls, failures = engine._attend, [0], [0]

    def attend(at, *args):
        if at == layer and (engine._prefilling is None) == (kind == "decode"):
            calls[0] += 1
            if calls[0] % 3 == 0:
                failures[0] += 1
                raise torch.OutOfMemoryError("CUDA out of memory (injected)")
        return real(at, *args)

    monkeypatch.setattr(engine, "_attend", attend)
    ids, done = [engine.add(p, 10) for p in prompts], {}
    while len(done) < 3:
        try:
            done |= {c.request: c.tokens for c in engine.step()}
        except torch.OutOfMemoryError:
            engine.scheduler.check_invariants()
    assert failures[0] > 1 and [done[i] for i in ids] == want
    _drain(engine)


@pytest.mark.parametrize("kind", ["decode", "prefill"])
def test_a_stale_table_entry_fails_its_request_and_no_other(kind):
    prompts = _prompts(10, 30)
    want = _engine().generate(prompts, 12)
    engine = _engine()
    ids, done, broken = [engine.add(p, 12) for p in prompts], {}, False
    while len(done) < 2:
        if not broken and (kind == "prefill" or engine.scheduler.queue() == (2, 0)):
            work = engine.backend.work["launches"]
            if work > (0 if kind == "prefill" else 8):
                slot = 1 if kind == "prefill" else 0
                entry = engine.backend.offset["tables"] + slot * engine.backend.max_pages * 2
                page = engine.backend.state[entry].item()
                if page >= 0:  # its page now belongs to somebody else, says the device
                    engine.backend.update({engine.backend.offset["gens"] + page: 12345})
                    broken = True
        done |= {c.request: c for c in engine.step()}
    victim, other = (1, 0) if kind == "prefill" else (0, 1)
    assert done[ids[victim]].failed and not done[ids[other]].failed
    assert done[ids[other]].tokens == want[other].tokens
    n = len(done[ids[victim]].tokens)
    assert n < 12 and done[ids[victim]].tokens == want[victim].tokens[:n]


def test_a_slot_works_again_after_each_fault():
    engine = _engine(slots=1)
    (want,) = engine.generate(_prompts(9), 5)
    for _ in range(3):
        engine.scheduler.drop_cache()
        engine.add(_prompts(9)[0], 5)
        engine.step()
        engine.backend.update({engine.backend.offset["tables"]: -1})
        assert engine.step()[0].failed
        engine.scheduler.drop_cache()
        assert engine.generate(_prompts(9), 5)[0].tokens == want.tokens
    _drain(engine)


def test_cancelling():
    engine = _engine()
    ids = [engine.add(p, 30) for p in _prompts(5, 6, 7, 8, 9)]
    for _ in range(12):
        engine.step()
    assert all(engine.cancel(i) for i in ids) and not engine.cancel(ids[0])
    assert engine.step() == []
    _drain(engine)


def test_limits():
    with pytest.raises(ValueError, match="stops at 128"):
        _engine(max_tokens=256)
    engine = _engine()
    with pytest.raises(ValueError, match="limit is 96"):
        engine.add([1] * 90, 7)
    with pytest.raises(ValueError, match="empty"):
        engine.add([], 7)
    for bad in ({"temperature": -1.0}, {"top_k": 0}, {"top_k": MAX_TOP_K + 1}, {"temperature": float("nan")}):
        with pytest.raises(ValueError):
            Sampling(**bad)
    with pytest.raises(RuntimeError, match="belongs to a PageForge engine"):
        engine.model(torch.tensor([[1, 2]]))


def test_calibration_and_warm_up_leave_nothing_behind():
    engine = _engine(swap_bytes=1 << 20)  # calibrates
    want = _engine().generate(_prompts(20), 8)[0].tokens
    assert engine.generate(_prompts(20), 8)[0].tokens == want
    assert all(x > 0 for x in engine.calibrate())
    engine.warm_up()
    assert engine.generate(_prompts(20), 8)[0].tokens == want
    _drain(engine)
    engine.add([1], 2)
    with pytest.raises(RuntimeError, match="no request"):
        engine.calibrate()


def test_thread_order_does_not_matter():
    class Shuffled(HostBackend):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, order_seed=7, **kwargs)

    prompts = _prompts(5, 25, 38)
    want = _engine().generate(prompts, 10)
    assert _engine(backend=Shuffled).generate(prompts, 10) == want


# -- more requests than fit -------------------------------------------------------------------------------------------

LENGTHS = (3, 5, 16, 17, 40, 33, 50, 8)
RECOMPUTE, SWAP = {"cost": (1, 1, 1)}, {"cost": (1, 99, 99), "swap_bytes": 1 << 30}


@functools.cache
def _uncontended(name):
    """Tokens and logits of each request when it has an engine to itself."""
    tokens, logits = [], []
    for prompt in _prompts(*LENGTHS):
        engine = _engine(name, exact=True, slots=6)
        tokens.append(engine.generate([prompt], 25)[0].tokens)
        logits.append(engine.logits[0])
    return tokens, logits


@pytest.mark.parametrize("pressure", [RECOMPUTE, SWAP], ids=["recompute", "swap"])
@pytest.mark.parametrize("name", MODELS)
def test_twice_oversubscribed_and_still_the_same_bits(name, pressure):
    """Acceptance for Phase 4: every request completes, and no logit differs in any bit from an uncontended run."""
    need = sorted((-(-(n + 24) // 4) for n in LENGTHS), reverse=True)[:6]
    pages = sum(need) // 2  # half of what the six largest hold at their ends
    engine = _engine(name, pages, exact=True, slots=6, **pressure)
    done = engine.generate(_prompts(*LENGTHS), 25)
    tokens, logits = _uncontended(name)
    assert [c.tokens for c in done] == tokens and not any(c.failed for c in done)
    for request, want in enumerate(logits):
        got = engine.logits[request]
        assert got.keys() == want.keys()
        for position, (row,) in want.items():
            assert all(torch.equal(again, row) for again in got[position]), (request, position)
    counters = engine.scheduler.counters()
    kind, other = ("swapped_out", "recomputed") if pressure is SWAP else ("recomputed", "swapped_out")
    assert counters[kind] >= 2 and counters[other] == 0
    assert counters["swapped_in"] == counters["swapped_out"]
    _drain(engine)


@pytest.mark.parametrize("call", ["read_pages", "write_pages"])
def test_a_swap_that_dies_loses_nothing(monkeypatch, call):
    engine = _engine(pages=26, exact=True, slots=6, **SWAP)
    real, calls = getattr(engine.backend, call), [0]

    def flaky(*args):
        calls[0] += 1
        if calls[0] % 2:
            raise torch.OutOfMemoryError("injected")
        return real(*args)

    monkeypatch.setattr(engine.backend, call, flaky)
    ids, done = [engine.add(p, 25) for p in _prompts(*LENGTHS)], {}
    while len(done) < len(ids):
        try:
            done |= {c.request: c.tokens for c in engine.step()}
        except torch.OutOfMemoryError:
            engine.scheduler.check_invariants()
    assert calls[0] >= 2 and [done[i] for i in ids] == _uncontended("llama")[0]
    _drain(engine)


def test_cancelling_a_swapped_request_frees_its_copy():
    engine = _engine(pages=36, slots=6, **SWAP)
    ids = [engine.add(p, 25) for p in _prompts(*LENGTHS)]
    while not engine._copies:
        engine.step()
    for request in ids:
        engine.cancel(request)
    _drain(engine)
