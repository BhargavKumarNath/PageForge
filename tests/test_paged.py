"""The PageForge 2.0 kernels (kernels/paged.cu), run on the CPU from the source the GPU compiles.

Marked ``sanitize`` as a whole: ``test_sanitizers_are_clean`` runs this file again under ASan and UBSan.
"""

from __future__ import annotations

import ctypes
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch

from pageforge import backend as backend_module
from pageforge import verify
from pageforge.backend import CudaBackend, Geometry, HostBackend, source
from pageforge.verify import CASES, LENGTHS, MODELS, Case, digest, run_case
from tests import nvrtc

SANITIZED = "PAGEFORGE_HOST_CXXFLAGS" in os.environ
pytestmark = pytest.mark.cxx
case_ids = pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
FAST_CASES = [c for c in CASES if MODELS[c.model].dim % 64 == 0]
PLAIN = [Case(m, "plain") for m in MODELS]
# The exact build, and the one for the tensor cores with an emulated tensor core.
builds = pytest.mark.parametrize(
    ("case", "fast"),
    [(Case("small", "plain"), False), (Case("tinyllama", "plain"), True), (Case("qwen3", "plain"), True)],
    ids=["exact", "fast G=8", "fast G=2"],
)
plain_ids = pytest.mark.parametrize("case", PLAIN, ids=lambda c: c.model)


def _library(g: Geometry):
    return backend_module.host_library(tuple(g.defines().items()))


def _ptr(x: np.ndarray):
    return x.ctypes.data_as(ctypes.c_void_p)


# -- numbers ---------------------------------------------------------------------------------------------------------


def test_expneg_is_accurate_to_about_one_ulp():
    x = -np.abs(np.concatenate([np.linspace(0, 87, 2_000_001), np.geomspace(1e-30, 87, 500_001)])).astype(np.float32)
    y = np.empty_like(x)
    _library(MODELS["small"]).expneg(_ptr(x), _ptr(y), len(x))
    want = np.exp(x.astype(np.float64))
    ulp = np.spacing(want.astype(np.float32)).astype(np.float64)
    assert (np.abs(y - want) / ulp).max() < 1.1
    assert (np.abs(y - want) / want).max() < 2 * 2.0**-24 * 1.1  # what verify.reference assumes


def test_expneg_special_values():
    x = np.float32([0.0, -0.0, -87.00001, -1000, -np.inf, np.nan])
    y = np.empty_like(x)
    _library(MODELS["small"]).expneg(_ptr(x), _ptr(y), len(x))
    assert y[:5].tolist() == [1, 1, 0, 0, 0] and np.isnan(y[5])


@pytest.mark.parametrize("model", ["qwen3", "gpt2"])
def test_half_conversions_match_torch_for_every_value(model):
    """All 65,536 halves, and for each the fp32 values around it and around the midpoint to its neighbour."""
    g = MODELS[model]
    half = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(g.dtype).float()
    x = [half]
    for step in (0, 1, -1):
        bits = half.view(torch.int32) + step
        x += [bits.view(torch.float32), (bits + (1 << (15 if model == "qwen3" else 12))).view(torch.float32)]
    x = torch.cat(x)
    x = x[~x.isnan()]
    got, back = np.empty(len(x), np.int16), np.empty(len(x), np.float32)
    _library(g).half(_ptr(x.numpy()), _ptr(got), _ptr(back), len(x))
    want = x.to(g.dtype)
    assert torch.equal(torch.from_numpy(got), want.view(torch.int16))
    assert torch.equal(torch.from_numpy(back).view(torch.int32), want.float().view(torch.int32))


@pytest.mark.parametrize("model", ["qwen3", "gpt2"])
def test_every_nan_is_stored_as_one_pattern(model):
    x = np.array([0x7FC00000, 0xFFC00000, 0x7F800001, 0x7FFFFFFF], np.uint32).view(np.float32).copy()
    got, back = np.empty(4, np.uint16), np.empty(4, np.float32)
    _library(MODELS[model]).half(_ptr(x), _ptr(got), _ptr(back), 4)
    assert set(got.tolist()) == {0x7FC0 if model == "qwen3" else 0x7E00}


@pytest.mark.skipif(SANITIZED, reason="checked in the normal build")
def test_threads_can_build_the_same_library_at_once(monkeypatch, tmp_path):
    """Windows does not let the second one replace a library that the first one has loaded."""
    monkeypatch.setenv("PAGEFORGE_CACHE", str(tmp_path))
    defines = tuple(MODELS["small"].defines().items())
    with ThreadPoolExecutor(4) as pool:
        libraries = list(pool.map(backend_module.host_library.__wrapped__, [defines] * 4))
    assert all(hasattr(x, "paged_decode") for x in libraries)
    assert len(list(tmp_path.iterdir())) == 1, "one library, and nothing left of the others"


# -- decode against the reference, and its bits ----------------------------------------------------------------------


@case_ids
def test_decode_is_within_the_error_bound_of_fp64(case):
    batch, got = verify.make_batch(case), run_case(HostBackend, case, out32=True).double()
    for row in range(len(LENGTHS)):
        want, bound = verify.reference(batch, row)
        assert ((got[row] - want).abs() <= bound).all(), f"length {LENGTHS[row]}"
        if case.kind == "plain":  # the bound is a worst case; ordinary data must be far better
            assert ((got[row] - want).norm() / want.norm()).item() < 2e-6


@pytest.mark.parametrize("case", FAST_CASES, ids=lambda c: c.name)
def test_the_fast_build_is_within_its_error_bound_of_fp64(case):
    """What this machine computes. The GPU has other bits, and tests/test_paged_gpu.py checks them in the same way."""
    batch, got = verify.make_batch(case), run_case(HostBackend, case, out32=True, fast=True).double()
    for row in range(len(LENGTHS)):
        want, bound = verify.reference(batch, row, fast=True)
        assert ((got[row] - want).abs() <= bound).all(), f"length {LENGTHS[row]}"
        if case.kind == "plain":
            assert ((got[row] - want).norm() / want.norm()).item() < 5e-6


def test_the_fast_build_is_only_for_dims_it_can_read():
    assert [MODELS[m].defines(fast=True)["FAST"] for m in ("gpt2", "tinyllama", "qwen3", "small")] == [1, 1, 1, 0]
    small = Case("small", "plain")
    assert digest(run_case(HostBackend, small, out32=True, fast=True)) == digest(
        run_case(HostBackend, small, out32=True)
    )


@pytest.mark.skipif(SANITIZED, reason="hashes are checked in the normal build")
def test_golden_hashes():
    """Any change of a bit in any case shows here. If it is intended: python -m pageforge.verify --write"""
    result = verify.check(HostBackend)
    assert result["ok"], result["wrong"]


@pytest.mark.skipif(shutil.which("clang++") is None or SANITIZED, reason="not run: no clang++")
def test_a_second_compiler_gives_the_same_bits(monkeypatch):
    monkeypatch.setenv("CXX", "clang++")
    backend_module.host_library.cache_clear()
    try:
        assert not verify.check(HostBackend)["wrong"]
    finally:
        backend_module.host_library.cache_clear()


@case_ids
def test_bits_do_not_depend_on_thread_or_block_order(case):
    want = digest(run_case(HostBackend, case, out32=True))
    assert all(
        digest(run_case(HostBackend, case, out32=True, order_seed=s)) == want
        for s in ((1,) if SANITIZED else (1, 2, 3))
    )


def test_shuffling_catches_a_planted_order_dependence(monkeypatch):
    """The running maximum moved into the phase that computes the scores: right in natural order, a race on the GPU."""
    good = source()
    broken = good.replace(
        "for (int g = 0; g < G; g++) best[g * THREADS + tid] = m[g];\n        END_PHASE\n#endif\n\n"
        "        // Weights: e^(score - running maximum). What is summed so far shrinks to match a new maximum.\n"
        "        PHASE\n",
        "for (int g = 0; g < G; g++) best[g * THREADS + tid] = m[g];\n            if (tid == THREADS - 1)"
        " for (int tid = 0; tid < G; tid++)\n#endif\n",
    )
    assert broken != good
    case = Case("small", "plain")
    want = digest(run_case(HostBackend, case, out32=True))
    monkeypatch.setattr(backend_module, "source", lambda: broken)
    backend_module.host_library.cache_clear()
    try:
        assert digest(run_case(HostBackend, case, out32=True)) == want
        assert digest(run_case(HostBackend, case, out32=True, order_seed=1)) != want
    finally:
        backend_module.host_library.cache_clear()


@pytest.mark.parametrize("case", [Case("gpt2", "plain"), Case("tinyllama", "extremes"), Case("qwen3", "plain")],
                         ids=lambda c: c.name)  # fmt: skip
def test_bits_of_the_fast_build_do_not_depend_on_thread_or_block_order(case):
    want = digest(run_case(HostBackend, case, out32=True, fast=True))
    for seed in (1,) if SANITIZED else (1, 2, 3):
        assert digest(run_case(HostBackend, case, out32=True, fast=True, order_seed=seed)) == want


@pytest.mark.parametrize("fast", [False, True], ids=["exact", "fast"])
@plain_ids
def test_bits_do_not_depend_on_placement_or_page_size(case, fast):
    want = digest(run_case(HostBackend, case, out32=False, fast=fast))
    assert digest(run_case(HostBackend, case, out32=False, fast=fast, placement=77)) == want
    for page_size in (1, 8, 64, 256):
        assert digest(run_case(HostBackend, case, out32=False, fast=fast, page_size=page_size)) == want


def _loaded(case=Case("small", "plain"), lengths=LENGTHS, **kwargs) -> tuple[HostBackend, verify.Batch]:
    batch = verify.make_batch(case, lengths)
    b = HostBackend(batch.geometry, slots=len(lengths) + 2, max_pages=100, **kwargs)
    verify.load(b, batch)
    return b, batch


@pytest.mark.parametrize("fast", [False, True], ids=["exact", "fast"])
@plain_ids
def test_bits_do_not_depend_on_the_batch(case, fast):
    """Each row alone, and all rows in reverse order with empty rows between them."""
    b, batch = _loaded(case, fast=fast)
    want, n, rows = verify.decode(b, batch), len(LENGTHS), b.offset["rows"]
    for i in range(n):
        b.update({rows: i})
        alone = b.decode(0, batch.q[i : i + 1], batch.new_k[i : i + 1], batch.new_v[i : i + 1], b.geometry.dim**-0.5)
        assert torch.equal(alone[0], want[i])
    order = [n - 1, -1, *range(n - 2, -1, -1), -1]
    b.update({rows + r: s for r, s in enumerate(order)})
    pick = torch.tensor(order).clamp_min(0)
    got = b.decode(0, batch.q[pick], batch.new_k[pick], batch.new_v[pick], b.geometry.dim**-0.5)
    for r, s in enumerate(order):
        assert torch.equal(got[r], want[s] if s >= 0 else torch.zeros_like(got[r]))


@builds
def test_bits_do_not_depend_on_sharing_or_a_page_move(case, fast):
    b, batch = _loaded(case, (65, 65, 700), fast=fast)
    want, tables = verify.decode(b, batch), b.offset["tables"]
    # Sequence 1 gets sequence 0's full pages and its own copy of the tail: same history, so same output.
    first = b.view["tables"].view(b.slots, 100, 2)[0].clone()
    spare = sorted(set(range(256)) - set(b.view["tables"].view(-1, 2)[:, 0].tolist()))[:50]
    entry = tables + 100 * 2
    b.copy_pages([int(first[4, 0])], [spare[0]])
    changes = {entry + 2 * i + j: int(first[i, j]) for i in range(4) for j in range(2)}
    changes |= {entry + 8: spare[0], entry + 9: int(b.view["gens"][spare[0]])}
    # Sequence 2 moves to other pages, by way of host memory, as after a swap.
    old = b.view["tables"].view(b.slots, 100, 2)[2, :44, 0].tolist()
    saved, new = b.pool[:, old].clone(), spare[1:45]
    b.poison(old)
    b.pool[:, new] = saved
    for i, page in enumerate(new):
        changes |= {tables + (200 + i) * 2: page, tables + (200 + i) * 2 + 1: int(b.view["gens"][page])}
    b.update(changes)
    q, k, v = (x[torch.tensor([0, 0, 2])] for x in (batch.q, batch.new_k, batch.new_v))
    got = b.decode(0, q, k, v, b.geometry.dim**-0.5)
    assert torch.equal(got, want[torch.tensor([0, 0, 2])]) and not b.view["faults"].any()


@builds
def test_decode_stores_the_new_token_and_nothing_else(case, fast):
    b, batch = _loaded(case, fast=fast)
    before = b.pool.clone()
    verify.decode(b, batch)
    after, table = b.pool.clone(), b.view["tables"].view(b.slots, 100, 2)
    for slot, n in enumerate(LENGTHS):
        page, at = int(table[slot, (n - 1) // 16, 0]), (n - 1) % 16
        assert torch.equal(after[0, page, 0, :, at], batch.k[slot][:, -1])
        assert torch.equal(after[0, page, 1, :, at], batch.v[slot][:, -1])
        before[0, page, :, :, at] = after[0, page, :, :, at]
    assert torch.equal(before.view(torch.int16), after.view(torch.int16))


# -- generations (N1) ------------------------------------------------------------------------------------------------


def _stale_mappings(b: HostBackend, slot: int, index: int) -> dict[str, dict[int, int]]:
    entry = b.offset["tables"] + (slot * b.max_pages + index) * 2
    page, gen = b.state[entry].item(), b.state[entry + 1].item()
    return {
        "page reused since": {b.offset["gens"] + page: gen + 1},
        "old generation in the entry": {entry + 1: gen - 1},
        "another sequence's page": {entry: (page + 1) % b.geometry.pages},
        "page out of range": {entry: b.geometry.pages},
        "never mapped": {entry: -1, entry + 1: -1},
    }


@pytest.mark.parametrize("kind", ["page reused since", "old generation in the entry", "another sequence's page",
                                  "page out of range", "never mapped"])  # fmt: skip
@builds
def test_every_stale_mapping_is_caught(case, fast, kind):
    """100% of the injected faults: every table entry of three sequences. Other rows keep their bits."""
    lengths = (17, 130, 700)
    b, batch = _loaded(case, lengths, fast=fast)
    want, clean = verify.decode(b, batch), b.state.clone()
    pool = b.pool.clone()
    caught = injected = 0
    for slot, n in enumerate(lengths):
        for index in range(-(-n // 16)):
            b.update(_stale_mappings(b, slot, index)[kind])
            b.pool.fill_(0) if index == (n - 1) // 16 else None  # to see that nothing goes through a stale tail entry
            got = verify.decode(b, batch)
            injected += 1
            caught += bool(got[slot].isnan().all()) and b.view["faults"].tolist() == [
                index + 1 if s == slot else 0 for s in range(b.slots)
            ]
            if index == (n - 1) // 16:
                assert not b.pool[0, int(clean[b.offset["tables"] + (slot * 100 + index) * 2])].any()
                b.pool.copy_(pool)
            else:
                others = [s for s in range(3) if s != slot]
                assert torch.equal(got[others], want[others])
            b.state.copy_(clean)
    assert (caught, injected) == (2 + 9 + 44, 55)


def test_copy_reports_stale_entries_and_writes_nothing_through_them():
    b, batch = _loaded(lengths=(40,))
    g, before = b.geometry, b.pool.clone()
    b.update(_stale_mappings(b, 0, 1)["page reused since"])
    k, v = torch.ones(g.heads, 40, g.dim, dtype=g.dtype), torch.ones(g.heads, 40, g.dim, dtype=g.dtype)
    b.copy(0, 0, 0, k, v, to_pool=False)
    assert k[:, 16:32].isnan().all() and v[:, 16:32].isnan().all()
    assert not k[:, :16].isnan().any() and not v[:, 32:].isnan().any()
    assert b.view["faults"].tolist() == [2, 0, 0]
    b.copy(0, 0, 16, torch.full_like(k[:, :16], 5), torch.full_like(v[:, :16], 5), to_pool=True)
    assert torch.equal(b.pool, before)


@builds
def test_the_first_of_several_stale_entries_is_reported(case, fast):
    b, batch = _loaded(case, (1300, 1300), fast=fast)
    for index in (70, 41, 9, 33):  # in three chunks, checked by different threads
        b.update(_stale_mappings(b, 1, index)["old generation in the entry"])
    got = verify.decode(b, batch)
    assert got[1].isnan().all() and not got[0].isnan().any() and b.view["faults"].tolist() == [0, 10, 0, 0]


@builds
def test_poisoned_pages_make_a_stale_read_loud(case, fast):
    b, batch = _loaded(case, (40, 40), fast=fast)
    b.poison([int(b.view["tables"][2])])  # sequence 0's second page, still mapped with a valid generation
    got = verify.decode(b, batch)
    assert got[0].isnan().all() and not got[1].isnan().any()


# -- copies, state and accounting --------------------------------------------------------------------------------------


@pytest.mark.parametrize("start,n", [(0, 1), (0, 16), (3, 13), (15, 2), (5, 300), (511, 2)])
@pytest.mark.parametrize("transposed", [False, True])
def test_copy_round_trip(start, n, transposed):
    b, _ = _loaded(lengths=(600,), order_seed=5)
    g, before = b.geometry, b.pool.clone()

    def tensor(seed):
        if transposed:  # (1, T, H, D) seen as (H, T, D), as a transformers layer produces it
            return verify.values("plain", "k", seed, (n, g.heads, g.dim), g.dtype).transpose(0, 1)
        return verify.values("plain", "k", seed, (g.heads, n, g.dim), g.dtype)

    k, v = tensor(1), tensor(2)
    b.copy(0, 0, start, k, v, to_pool=True)
    got_k, got_v = torch.empty(g.heads, n, g.dim, dtype=g.dtype), torch.empty(g.heads, n, g.dim, dtype=g.dtype)
    b.copy(0, 0, start, got_k, got_v, to_pool=False)
    assert torch.equal(got_k, k) and torch.equal(got_v, v)
    table = b.view["tables"].view(b.slots, 100, 2)[0, :, 0].long()
    at = torch.arange(start, start + n)
    before[0, table[at // 16], :, :, at % 16] = b.pool[0, table[at // 16], :, :, at % 16]
    assert torch.equal(before, b.pool) and not b.view["faults"].any()


def test_work_is_counted_exactly():
    b, batch = _loaded(lengths=(40, 700))
    g = b.geometry
    # verify.load: one upload of generations, rows, lengths and 3 + 44 table entries, then one copy per sequence.
    assert b.work == {"uploads": 1, "upload_bytes": 8 * (g.pages + 2 * 2 + 2 * 47), "launches": 2,
                      "copy_bytes": 4 * g.heads * g.dim * (39 + 699)}  # fmt: skip
    b.work.clear()
    verify.decode(b, batch)
    assert b.work == {"launches": 1}


def test_bad_shapes_are_refused():
    b, batch = _loaded(lengths=(40,))
    q, k, v = batch.q, batch.new_k, batch.new_v
    for bad in ((q[:, 1:], k, v), (q.half(), k, v), (q, k[:, :, :8], v), (q, k, v.expand(2, -1, -1))):
        with pytest.raises(ValueError):
            b.decode(0, *bad, 1.0)
    with pytest.raises(ValueError):
        b.copy(0, 0, 1599, torch.zeros(3, 2, 32, dtype=k.dtype), torch.zeros(3, 2, 32, dtype=k.dtype), to_pool=False)
    for bad in ({"page_size": 3}, {"page_size": 1024}, {"dim": 20}, {"dtype": torch.float32}):
        with pytest.raises(ValueError):
            Geometry(**({"layers": 1, "heads": 1, "group": 1, "dim": 64, "page_size": 16, "pages": 4} | bad))


# -- compilers -------------------------------------------------------------------------------------------------------


def _ptx(model: str, *options: str, **variant: bool) -> str:
    defines = MODELS[model].defines(**variant)
    return nvrtc.compile_ptx(source(), ("-std=c++17", *options, *(f"-D{k}={v}" for k, v in defines.items())))


@pytest.mark.skipif(nvrtc.library() is None or SANITIZED, reason="not run: NVRTC is not installed")
def test_nvrtc_compiles_the_variants_that_price_the_guarantees():
    checked, unchecked, fast = _ptx("qwen3"), _ptx("qwen3", tags=False), _ptx("qwen3", fast=True)
    assert len(unchecked) < len(checked) and "ex2.approx" in fast and "ex2.approx" not in checked
    assert "mma." not in checked


@pytest.mark.skipif(nvrtc.library() is None or SANITIZED, reason="not run: NVRTC is not installed")
@pytest.mark.parametrize(("model", "half"), [("gpt2", "f16"), ("tinyllama", "f16"), ("qwen3", "bf16")])
def test_nvrtc_compiles_the_fast_build_for_the_tensor_cores(model, half):
    ptx = _ptx(model, fast=True)
    assert f"mma.sync.aligned.m16n8k16.row.col.f32.{half}.{half}.f32" in ptx
    assert not re.search(r"\b(ld|st)\.local", ptx), "a per-thread array left the registers"


@pytest.mark.skipif(nvrtc.library() is None or SANITIZED, reason="not run: NVRTC is not installed")
@pytest.mark.parametrize("out32", [False, True])
@pytest.mark.parametrize("model", MODELS)
def test_nvrtc_compiles_for_the_4070_and_keeps_the_numerics_contract(model, out32):
    ptx = _ptx(model, *CudaBackend.OPTIONS, out32=out32)
    assert ".entry paged_decode" in ptx and ".entry paged_copy" in ptx
    ops = set(re.findall(r"^\s*(?:@\S+\s+)?([a-z]\w*(?:\.\w+)*)\s", ptx, re.M))
    float_ops = {op for op in ops if ".f32" in op and op.split(".")[0] not in ("ld", "st", "mov", "setp", "selp")}
    # An add or mul without .rn could be fused by ptxas. Anything else here would not be correctly rounded.
    allowed = {"fma.rn.f32", "add.rn.f32", "sub.rn.f32", "mul.rn.f32", "div.rn.f32", "neg.f32", "cvt.f32.f16",
               "cvt.rn.f16.f32"}  # fmt: skip
    assert "fma.rn.f32" in float_ops and float_ops <= allowed, float_ops - allowed
    assert ".ftz" not in ptx
    assert not re.search(r"\b(ld|st)\.local", ptx), "a per-thread array left the registers"


@pytest.mark.skipif(nvrtc.library() is None or SANITIZED, reason="not run: NVRTC is not installed")
@pytest.mark.parametrize("fast", [False, True], ids=["exact", "fast"])
@pytest.mark.parametrize(("heads", "group", "dim"), [(4, 8, 64), (2, 8, 128), (8, 4, 128)])
def test_shared_memory_stays_below_the_limit_of_a_launch(heads, group, dim, fast):
    """CUDA refuses more than 48 KB, unless the launcher raises the limit. 2 KV heads, 8 and 128 is Qwen2.5-3B."""
    defines = Geometry(1, heads, group, dim, 16, 4).defines(fast=fast)
    ptx = nvrtc.compile_ptx(source(), ("-std=c++17", *(f"-D{k}={v}" for k, v in defines.items())))
    size = sum(int(n) for n in re.findall(r"^\s*\.shared \.align \d+ \.b8 \S+\[(\d+)\]", ptx, re.M))
    assert 1024 < size <= 48 * 1024


def _libasan() -> str:
    asan = subprocess.run(["g++", "-print-file-name=libasan.so"], capture_output=True, text=True).stdout.strip()
    if not os.path.isabs(asan):
        pytest.skip("not run: g++ has no libasan")
    return asan


@pytest.mark.skipif(SANITIZED, reason="this is the sanitized run")
def test_sanitizers_are_clean():
    """This file again, with the kernels built with address and undefined-behaviour checks."""
    asan = _libasan()
    env = os.environ | {
        "PAGEFORGE_HOST_CXXFLAGS": "-O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all",
        "LD_PRELOAD": asan,
        "ASAN_OPTIONS": "detect_leaks=0",  # the interpreter leaks by design
    }
    env.pop("PAGEFORGE_STATUS_JSON", None)
    cmd = [sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", __file__, "-k"]
    shards = ("order", "not order and bits", "not order and not bits")  # every test is in exactly one
    pipes = {"env": env, "stdout": subprocess.PIPE, "stderr": subprocess.STDOUT, "text": True}
    runs = [subprocess.Popen([*cmd, shard], **pipes) for shard in shards]
    for run in runs:
        output, _ = run.communicate(timeout=600)
        assert run.returncode == 0, output[-4000:]


@pytest.mark.skipif(SANITIZED, reason="this is the sanitized run")
def test_the_sanitizer_run_would_notice(tmp_path):
    """One token too many in a chunk must abort the process."""
    asan = _libasan()
    script = tmp_path / "overflow.py"
    script.write_text(
        "from pageforge import backend, verify\n"
        "text = backend.source().replace('t < n; t += THREADS', 't < n + THREADS; t += THREADS')\n"
        "backend.source = lambda: text\n"
        "verify.run_case(backend.HostBackend, verify.Case('small', 'plain'), out32=True)\n"
    )
    env = os.environ | {
        "PAGEFORGE_HOST_CXXFLAGS": "-O1 -fsanitize=address,undefined -fno-sanitize-recover=all",
        "LD_PRELOAD": asan,
        "ASAN_OPTIONS": "detect_leaks=0",
    }
    done = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True)
    assert done.returncode != 0 and "out of bounds" in done.stderr
