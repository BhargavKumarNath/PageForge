"""The part of CuPy that ``CudaBackend`` uses, on top of the CPU build of the kernels.

With it the tests run ``CudaBackend`` itself: how it passes arguments, and on which stream it launches. Like CuPy, it
starts on a stream of its own. The DLPack exchange fails here where CUDA made it fail in GPU session 2: importing a
tensor makes CuPy's stream wait for torch's, which is not allowed while torch's stream is being captured.
"""

from __future__ import annotations

import contextlib
import ctypes
import os
import sys
import types

import numpy as np
import torch

from pageforge import backend
from tests import fake_graph

C_TYPES = {np.uint64: ctypes.c_void_p, np.int32: ctypes.c_int, np.float32: ctypes.c_float}  # by size, as in CuPy
_stream = ["cupy default"]


class Stream:
    @staticmethod
    @contextlib.contextmanager
    def from_external(stream):
        _stream.append(stream)
        try:
            yield
        finally:
            _stream.pop()


class RawKernel:
    def __init__(self, source, name, options):
        assert source == backend.source()
        defines = dict(o[2:].split("=") for o in options if o.startswith("-D"))
        self.run = getattr(backend.host_library(tuple((k, int(v)) for k, v in defines.items())), name)

    def __call__(self, grid, block, args):
        assert _stream[-1] == torch.cuda.current_stream(), "launched on another stream than torch's"
        assert block == (128,)
        raw = [C_TYPES[type(a)](a.item()) for a in args]
        workers = min(4, os.cpu_count() or 1)
        fake_graph.launch(lambda: self.run(*grid, workers, ctypes.c_ulonglong(0), *raw))


def from_dlpack(x):
    if fake_graph.recording and _stream[-1] != torch.cuda.current_stream():
        raise RuntimeError("CUDA error: operation would make the legacy stream depend on a capturing blocking stream")
    return np.uint64(x.data_ptr())


def install(monkeypatch) -> None:
    cp = types.ModuleType("cupy")
    cp.RawKernel, cp.from_dlpack, cp.ndarray = RawKernel, from_dlpack, np.ndarray
    cp.int32, cp.float32, cp.uint64 = np.int32, np.float32, np.uint64
    cp.cuda = types.SimpleNamespace(Stream=Stream, Device=lambda _: contextlib.nullcontext())
    monkeypatch.setitem(sys.modules, "cupy", cp)
    monkeypatch.setattr("pageforge.kernels.kv_cache.cp", cp)


class CudaBackendOnCpu(backend.CudaBackend):
    """The real class. Only what needs a CUDA driver is replaced: pinned memory and synchronize."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, device="cpu", **kwargs)

    _to_device = backend.Backend._to_device
    _to_host = backend.Backend._to_host
    wait = backend.Backend.wait
