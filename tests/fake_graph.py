"""``torch.cuda`` streams and graphs for the CPU: records torch ops and kernel launches, and replays them into the same
tensors.

Like the real ones:

* a replay runs no Python and sees no value that Python computed during the capture other than as a constant. So code
  that only works because it is run again fails here too;
* a kernel that is launched on another stream than the one that captures is not part of the graph;
* a capture can be made invalid. Then leaving it raises, and torch stays on the capture stream.
"""

from __future__ import annotations

import torch
from torch.utils._python_dispatch import TorchDispatchMode, _disable_current_modes


class Stream:
    pass


HOME, CAPTURE = Stream(), Stream()
_stream = HOME
_open: list[graph] = []  # captures that have begun and not ended


def current_stream(device=None) -> Stream:
    return _stream


def set_stream(stream: Stream) -> None:
    global _stream
    _stream = stream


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
        self.tape, self.ended = [], False

    def replay(self):
        assert self.ended, "this graph was never finished"
        for op in self.tape:
            op()


class graph:
    def __init__(self, g, pool=None):
        self.graph, self.invalid, self.recorder = g, False, _Recorder(g.tape)

    def __enter__(self):
        self.before = current_stream()
        set_stream(CAPTURE)
        _open.append(self)
        self.recorder.__enter__()

    def __exit__(self, *error):
        self.recorder.__exit__(*error)
        _open.remove(self)
        if self.invalid:  # torch raises here before it puts its stream back
            raise RuntimeError("CUDA error: operation failed due to a previous error during capture")
        self.graph.ended = True
        set_stream(self.before)


def capturing() -> bool:
    return bool(_open)


def forbidden(what: str):
    """Something that CUDA does not allow during a capture."""
    _open[-1].invalid = True
    raise RuntimeError(f"CUDA error 906 (cudaErrorStreamCaptureImplicit): {what}")


def launch(run, stream: Stream) -> None:
    """A kernel launch on ``stream``. Torch does not see what it does, and a capture of that stream records it."""
    with _disable_current_modes():
        run()
    if capturing() and stream is CAPTURE:
        _open[-1].graph.tape.append(run)


def install(monkeypatch) -> None:
    set_stream(HOME)
    _open.clear()
    for name, value in {
        "CUDAGraph": Graph,
        "graph": graph,
        "graph_pool_handle": lambda: None,
        "current_stream": current_stream,
        "set_stream": set_stream,
    }.items():
        monkeypatch.setattr(torch.cuda, name, value)
