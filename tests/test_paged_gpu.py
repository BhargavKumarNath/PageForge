"""The PageForge 2.0 kernels on the GPU: the same bits as the CPU build, faults caught, and replay inside a graph."""

from __future__ import annotations

import json

import pytest
import torch

pytestmark = pytest.mark.gpu

from pageforge import verify  # noqa: E402
from pageforge.backend import CudaBackend  # noqa: E402
from pageforge.verify import CASES, Case  # noqa: E402


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_bits_equal_the_cpu_build(case):
    golden = json.loads(verify.GOLDEN.read_text("utf-8"))
    assert verify.hashes(CudaBackend, case) == golden[case.name]


@pytest.mark.parametrize("model", verify.MODELS)
def test_bits_do_not_depend_on_placement_or_page_size(model):
    golden, case = json.loads(verify.GOLDEN.read_text("utf-8")), Case(model, "plain")
    for change in ({"placement": 77}, {"page_size": 1}, {"page_size": 64}, {"page_size": 256}):
        got = verify.run_case(CudaBackend, case, out32=False, **change)
        assert verify.digest(got) == golden[case.name]["half"], change


FAST_CASES = [c for c in CASES if verify.MODELS[c.model].dim % 64 == 0]
builds = pytest.mark.parametrize(
    ("model", "fast"),
    [("qwen3", False), ("qwen3", True), ("tinyllama", True)],
    ids=["exact", "fast G=2", "fast G=8"],
)


@pytest.mark.parametrize("case", FAST_CASES, ids=lambda c: c.name)
def test_the_fast_build_is_within_its_error_bound_of_fp64(case):
    """Its bits are the GPU's own, so the CPU cannot vouch for them. Placement and page size must not change them."""
    batch, got = verify.make_batch(case), verify.run_case(CudaBackend, case, out32=True, fast=True)
    for row, length in enumerate(verify.LENGTHS):
        want, bound = verify.reference(batch, row, fast=True)
        assert ((got[row].double() - want).abs() <= bound).all(), f"length {length}"
        if case.kind == "plain":
            assert ((got[row].double() - want).norm() / want.norm()).item() < 5e-6
    for change in ({"placement": 77}, {"page_size": 1}, {"page_size": 256}):
        assert verify.digest(verify.run_case(CudaBackend, case, out32=True, fast=True, **change)) == verify.digest(got)


def _loaded(lengths, model="qwen3", **variant):
    batch = verify.make_batch(Case(model, "plain"), lengths)
    b = CudaBackend(batch.geometry, slots=len(lengths), max_pages=100, **variant)
    verify.load(b, batch)
    return b, batch


@builds
def test_every_stale_mapping_is_caught(model, fast):
    lengths = (17, 130, 700)
    b, batch = _loaded(lengths, model, fast=fast)
    want, clean = verify.decode(b, batch), b.state.clone()
    for slot, n in enumerate(lengths):
        for index in range(-(-n // 16)):
            entry = b.offset["tables"] + (slot * b.max_pages + index) * 2
            page, gen = clean[entry].item(), clean[entry + 1].item()
            for change in ({b.offset["gens"] + page: gen + 1}, {entry: b.geometry.pages}, {entry: -1}):
                b.update(change)
                got = verify.decode(b, batch)
                assert got[slot].isnan().all()
                assert b.view["faults"].tolist() == [index + 1 if s == slot else 0 for s in range(3)]
                others = [s for s in range(3) if s != slot]
                assert torch.equal(got[others], want[others])
                b.state.copy_(clean)


@builds
def test_a_captured_graph_follows_new_lengths_tables_and_inputs(model, fast):
    """What Phase 3 relies on: everything a step changes sits in fixed buffers, so replay sees it."""
    b, batch = _loaded((17, 130, 700), model, fast=fast)
    q, k, v = (x.contiguous().cuda() for x in (batch.q, batch.new_k, batch.new_v))
    verify.decode(b, batch)  # compiles the kernel outside the capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = b.decode(0, q, k, v, verify.scale_of(b.geometry))
    for shift in range(3):
        b.update({b.offset["lens"] + s: n - 1 - shift for s, n in enumerate((17, 130, 700))})
        b.update({b.offset["rows"] + r: (r + shift) % 3 for r in range(3)})
        q.copy_(batch.q.roll(shift, 0))
        graph.replay()
        replayed = out.clone()
        assert torch.equal(replayed, b.decode(0, q, k, v, verify.scale_of(b.geometry)))


def test_copy_round_trip():
    b, _ = _loaded((600,))
    g = b.geometry
    for start, n in ((0, 1), (3, 13), (5, 300), (511, 2)):
        k, v = (verify.values("plain", "k", s, (g.heads, n, g.dim), g.dtype).cuda() for s in (1, 2))
        b.copy(0, 0, start, k, v, to_pool=True)
        got_k, got_v = torch.empty_like(k), torch.empty_like(v)
        b.copy(0, 0, start, got_k, got_v, to_pool=False)
        assert torch.equal(got_k, k) and torch.equal(got_v, v) and not b.view["faults"].any()
