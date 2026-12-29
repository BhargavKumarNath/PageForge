"""The Rust core through its Python bindings (no GPU needed). The core's own rules are tested in Rust."""

from __future__ import annotations

import random

import pytest

_pageforge = pytest.importorskip("_pageforge")
PageForge = _pageforge.PageForge


def _append(pf, seq, n_tokens):
    step = pf.reserve([(seq, n_tokens)]).step
    pf.submit(step)
    pf.commit(step)


def test_a_new_pool_is_all_free():
    pf = PageForge(32, 16)
    assert (pf.free_pages(), pf.used_pages(), pf.quarantined_pages()) == (32, 0, 0)
    assert (pf.total_pages(), pf.page_size, pf.num_sequences(), pf.issued_fence()) == (32, 16, 0, 0)
    assert "total_pages=32" in repr(pf)


def test_a_step_reaches_python_whole():
    pf = PageForge(8, 4)
    a, b = pf.create_seq(), pf.create_seq()
    plan = pf.reserve([(a, 6), (b, 1)])
    assert plan.seqs == [(a, 0, 6, [0, 1]), (b, 0, 1, [2])]
    assert pf.pages_for(a) == [] and pf.seq_len(a) == 0  # nothing changes until commit
    assert pf.submit(plan.step) == pf.issued_fence() == 1
    pf.commit(plan.step)
    assert pf.pages_for(a) == [0, 1] and pf.seq_len(a) == 6
    assert pf.reserve([(a, 3)]).seqs == [(a, 6, 3, [0, 1, 3])]


def test_abort_leaves_no_trace():
    pf = PageForge(4, 4)
    seq = pf.create_seq()
    _append(pf, seq, 5)
    step = pf.reserve([(seq, 8)]).step
    assert pf.free_pages() == 0
    pf.abort(step)
    assert (pf.seq_len(seq), pf.pages_for(seq), pf.free_pages()) == (5, [0, 1], 2)


def test_freed_pages_wait_for_their_fence():
    pf = PageForge(2, 4)
    seq = pf.create_seq()
    _append(pf, seq, 8)
    assert pf.free_seq(seq) == [0, 1]
    assert (pf.free_pages(), pf.quarantined_pages(), pf.used_pages()) == (0, 2, 0)
    with pytest.raises(MemoryError, match="2 waiting for a fence"):
        pf.reserve([(pf.create_seq(), 1)])
    pf.retire(pf.issued_fence())
    assert (pf.free_pages(), pf.quarantined_pages()) == (2, 0)


def test_fork_shares_pages_and_copies_a_tail_before_writing_it():
    pf = PageForge(8, 4)
    parent = pf.create_seq()
    _append(pf, parent, 9)
    child = pf.fork_prefix(parent, 8)
    assert pf.pages_for(child) == [0, 1] and pf.used_pages() == 3
    assert pf.reserve([(child, 1)]).copies == []
    sample = pf.fork_prefix(parent, 9)
    plan = pf.reserve([(sample, 1)])
    assert plan.copies == [(2, 4)] and plan.seqs[0][3] == [0, 1, 4]
    with pytest.raises(ValueError, match="only 9 are committed"):
        pf.fork_prefix(parent, 10)


def test_errors_map_to_python_exceptions():
    pf = PageForge(2, 4)
    seq = pf.create_seq()
    with pytest.raises(MemoryError):
        pf.reserve([(seq, 9)])
    step = pf.reserve([(seq, 1)]).step
    with pytest.raises(RuntimeError, match="already in an open step"):
        pf.reserve([(seq, 1)])
    with pytest.raises(RuntimeError, match="was not submitted"):
        pf.commit(step)
    pf.submit(step)
    with pytest.raises(RuntimeError, match="already submitted"):
        pf.submit(step)
    with pytest.raises(ValueError, match="never issued"):
        pf.retire(2)
    pf.commit(step)
    with pytest.raises(KeyError):
        pf.abort(step)
    pf.free_seq(seq)
    for call in (lambda: pf.free_seq(seq), lambda: pf.fork_prefix(seq, 0), lambda: pf.reserve([(seq, 1)])):
        with pytest.raises(KeyError):
            call()
    assert pf.pages_for(seq) == [] and pf.seq_len(seq) is None
    pf.check_invariants()


@pytest.mark.parametrize("n_pages,page_size", [(0, 16), (8, 0)])
def test_invalid_configuration_is_rejected(n_pages, page_size):
    with pytest.raises(ValueError):
        PageForge(n_pages, page_size)


@pytest.mark.parametrize("tokens,pages", [(0, 0), (1, 1), (15, 1), (16, 1), (17, 2), (59, 4), (64, 4), (65, 5)])
def test_pages_needed(tokens, pages):
    assert PageForge(8, 16).pages_needed(tokens) == pages


def test_random_workload_matches_page_arithmetic():
    rng = random.Random(1234)
    pf = PageForge(64, 16)
    live: dict[int, int] = {}
    for _ in range(5000):
        if len(live) < 20 and rng.random() < 0.3:
            live[pf.create_seq()] = 0
        elif live:
            seq = rng.choice(list(live))
            if rng.random() < 0.2:
                assert len(pf.free_seq(seq)) == pf.pages_needed(live.pop(seq))
            else:
                n = rng.randrange(40)
                try:
                    _append(pf, seq, n)
                    live[seq] += n
                except MemoryError:
                    assert pf.pages_needed(live[seq] + n) - pf.pages_needed(live[seq]) > pf.free_pages()
        pf.retire(rng.randint(0, pf.issued_fence()))
        assert pf.used_pages() == sum(pf.pages_needed(n) for n in live.values())
        pf.check_invariants()
