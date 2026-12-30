"""PagedPool's fences, with a stand-in for the CUDA stream (no GPU needed)."""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("_pageforge")

from pageforge.pool import KVGeometry, PagedPool  # noqa: E402


class _Stream:
    """Work finishes only when somebody waits for it, or when the test says so."""

    def __init__(self):
        self.events, self.waits = [], 0

    def record_event(self):
        event = types.SimpleNamespace(done=False)
        event.query = lambda: event.done
        event.synchronize = lambda: self._wait(event)
        self.events.append(event)
        return event

    def _wait(self, event):
        self.waits += 1
        for e in self.events[: self.events.index(event) + 1]:
            e.done = True


@pytest.fixture
def gpu(monkeypatch):
    stream = _Stream()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: stream)
    pool = PagedPool(4, 4, KVGeometry(1, 1, 2), device="cpu")
    pool.device = torch.device("cuda", 0)  # only the fence logic looks at this from here on
    return pool, stream


def _step(pool, seq, n, commit=True):
    pages = pool.reserve(seq, n)
    pool.close_step(seq, commit)
    return pages


def test_freed_pages_are_not_reused_while_the_gpu_may_read_them(gpu):
    pool, stream = gpu
    a, b = pool.new_seq_id(), pool.new_seq_id()
    old = _step(pool, a, 8)
    pool.free_seq(a)
    assert pool.quarantined_pages() == 2 and pool.free_pages() == 4
    assert not set(_step(pool, b, 8)) & set(old)
    assert stream.waits == 0  # there was room, so no need to stall


def test_a_full_pool_waits_for_the_oldest_step_only(gpu):
    pool, stream = gpu
    a, b, c = (pool.new_seq_id() for _ in range(3))
    old = _step(pool, a, 8)
    pool.free_seq(a)
    _step(pool, b, 8)
    pool.free_seq(b)
    assert _step(pool, c, 8) == old
    assert stream.waits == 1 and pool.quarantined_pages() == 2


def test_finished_work_is_noticed_without_waiting(gpu):
    pool, stream = gpu
    a, b = pool.new_seq_id(), pool.new_seq_id()
    _step(pool, a, 16)
    pool.free_seq(a)
    stream.events[0].done = True
    _step(pool, b, 16)
    assert stream.waits == 0


def test_a_hopeless_request_raises_and_changes_nothing(gpu):
    pool, _ = gpu
    a, b = pool.new_seq_id(), pool.new_seq_id()
    held = _step(pool, a, 16)
    with pytest.raises(MemoryError):
        pool.reserve(b, 1)
    pool.close_step(b, commit=True)  # nothing is open: no effect
    assert pool.page_ids(a) == held and pool.page_ids(b) == []


def test_pages_of_an_aborted_step_wait_too(gpu):
    pool, stream = gpu
    a = pool.new_seq_id()
    _step(pool, a, 16, commit=False)
    assert pool.quarantined_pages() == 4 and pool.used_pages() == 0
    pool.reserve(a, 1)
    assert stream.waits == 1


def test_freeing_a_sequence_mid_step_drops_the_step(gpu):
    pool, _ = gpu
    a = pool.new_seq_id()
    pool.reserve(a, 5)
    assert pool.free_seq(a) == []  # nothing was committed
    assert pool.used_pages() == 0 and pool.quarantined_pages() == 2
    pool.allocator.check_invariants()
