"""``torch.cuda.graph`` for the CPU: records torch ops and kernel launches, and replays them into the same tensors.

Like the real one, a replay runs no Python and sees no value that Python computed during the capture other than as a
constant. So code that only works because it is run again fails here too.
"""

from __future__ import annotations

import contextlib

import torch
from torch.utils._python_dispatch import TorchDispatchMode, _disable_current_modes

recording: list[list] = []  # tapes of the captures that are open
_current = {"stream": "torch default"}


class _Recorder(TorchDispatchMode):
    def __init__(self, tape):
        super().__init__()
        self.tape = tape

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        kept = _tensors(out)

        def again():
            for old, new in zip(kept, _tensors(func(*args, **kwargs)), strict=True):
                # Views and in-place ops give the same memory again.
                if old.untyped_storage().data_ptr() != new.untyped_storage().data_ptr():
                    old.copy_(new)

        self.tape.append(again)
        return out


def _tensors(out) -> list[torch.Tensor]:
    return [x for x in (out if isinstance(out, (tuple, list)) else [out]) if isinstance(x, torch.Tensor)]


class Graph:
    def __init__(self):
        self.tape = []

    def replay(self):
        for op in self.tape:
            op()


@contextlib.contextmanager
def graph(g, pool=None):
    before, _current["stream"] = _current["stream"], "capture"
    recording.append(g.tape)
    try:
        with _Recorder(g.tape):
            yield
    except Exception as e:  # torch then fails again in capture_end, and leaves its capture stream current
        raise RuntimeError("operation failed due to a previous error during capture") from e
    finally:
        recording.pop()
    _current["stream"] = before


def launch(run) -> None:
    """A kernel launch: torch does not see what it does, and a capture records it."""
    with _disable_current_modes():
        run()
    if recording:
        recording[-1].append(run)


def install(monkeypatch) -> None:
    monkeypatch.setitem(_current, "stream", "torch default")
    for name, value in {
        "CUDAGraph": Graph,
        "graph": graph,
        "graph_pool_handle": lambda: None,
        "current_stream": lambda *_: _current["stream"],
        "set_stream": lambda stream: _current.update(stream=stream),
    }.items():
        monkeypatch.setattr(torch.cuda, name, value)
