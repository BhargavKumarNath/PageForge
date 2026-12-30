"""The part of CuPy that PageForge launches kernels with, for the CPU. ``CudaBackend`` and ``FlashDecode`` run on it
unchanged, so their arguments, streams and limits are tested without a GPU.

It refuses what CuPy and CUDA refuse. Kernels of paged.cu run as their CPU build. FlashAttention's kernels run as a
reference implementation that reads the parameter struct through its pointers and strides.
"""

from __future__ import annotations

import contextlib
import ctypes
import re
import sys
import types

import numpy as np
import torch

from pageforge import backend
from pageforge.backend import CudaBackend, Geometry
from tests import fake_graph

SHARED_MEMORY = 49152  # what a kernel gets unless its limit is raised
flash_error = 0.0  # relative error of FlashAttention's outputs, to see that a wrong kernel is noticed
_streams = [None]  # CuPy's default stream is not torch's


class Array:
    def __init__(self, x: torch.Tensor) -> None:
        self.tensor = x  # keeps the memory, as a graph's memory pool does


def from_dlpack(x: torch.Tensor) -> Array:
    if x.dtype == torch.bfloat16:
        raise RuntimeError("bfloat16 is not supported by CuPy")
    if fake_graph.capturing() and _streams[-1] is not fake_graph.current_stream():
        fake_graph.forbidden("DLPack made CuPy's stream wait for torch's")
    return Array(x)


@contextlib.contextmanager
def _on(stream):
    _streams.append(stream)
    try:
        yield
    finally:
        _streams.pop()


class Stream:
    from_external = staticmethod(_on)


def _parameters(name: str) -> list[str]:
    """Of a kernel in paged.cu: "pointer", "int" or "float" each."""
    text = re.search(rf"KERNEL\({name}\)\(ARGS(.*?)\)\s*\{{", backend.source(), re.S).group(1)
    parts = re.sub(r"//.*", "", text).split(",")
    return ["pointer" if "*" in p else "float" if "float" in p else "int" for p in parts]


class RawKernel:
    def __init__(self, code: str, name: str, options: tuple[str, ...]) -> None:
        assert code == backend.source()
        defines = dict(o[2:].split("=") for o in options if o.startswith("-D"))
        assert defines.get("FAST") == "1" or set(CudaBackend.OPTIONS) <= set(options), "the numerics contract"
        # Not from the cache in memory, which does not know that a test or an ablation changed the source.
        library = backend.host_library.__wrapped__(tuple((k, int(v)) for k, v in defines.items()))
        self.run = getattr(library, name)
        self.kinds, self.threads = _parameters(name), int(defines["THREADS"])

    def __call__(self, grid, block, args) -> None:
        ((blocks,), (threads,)) = grid, block
        assert threads == self.threads and blocks > 0
        wanted = {"pointer": Array, "int": np.int32, "float": np.float32}
        assert [type(a) for a in args] == [wanted[k] for k in self.kinds]
        make = {
            Array: lambda a: ctypes.c_void_p(a.tensor.data_ptr()),
            np.int32: ctypes.c_int,
            np.float32: ctypes.c_float,
        }
        raw = [make[type(a)](a if isinstance(a, Array) else a.item()) for a in args]
        fake_graph.launch(lambda kept=args: self.run(blocks, 4, ctypes.c_ulonglong(0), *raw), _streams[-1])


# -- FlashAttention's kernels, which come as a binary ----------------------------------------------------------------


class Module:
    def load(self, binary: bytes) -> None:
        assert binary[:4] == b"\x7fELF"

    def get_function(self, name: str) -> Function:
        return Function(name)


class Function:
    limits: dict[int, int] = {}
    parts: dict[int, tuple] = {}  # results of split kernels, until a combine kernel stores them

    def __init__(self, name: str) -> None:
        self.name, self.ptr = name, id(self)
        self.limits.pop(self.ptr, None)

    def __call__(self, grid, block, args, shared=0) -> None:
        if shared > self.limits.get(self.ptr, SHARED_MEMORY):
            raise RuntimeError("CUDA_ERROR_INVALID_VALUE: more shared memory than the kernel may use")
        (params,) = args
        fake_graph.launch(lambda p=params.copy(): self.run(p), _streams[-1])

    def run(self, p) -> None:
        if self.name.startswith("combine"):
            self.store(p, self.parts.pop(int(p["o_ptr"])))
        elif self.name.startswith("decode_split"):
            assert p["num_splits"] > 1 and p["oaccum_ptr"] and p["softmax_lseaccum_ptr"]
            self.parts[int(p["o_ptr"])] = self.attend(p)
        else:
            assert p["num_splits"] == 1
            self.store(p, self.attend(p))

    def attend(self, p) -> np.ndarray:
        b, h, g, d, blocks = (int(p[n]) for n in ("b", "h", "seqlen_q", "d", "block_table_batch_stride"))
        lens, tables = _view(p["cu_seqlens_k"], (b,), np.int32), _view(p["block_table"], (b, blocks), np.int32)
        q, out = _strided(p, "q", (b, h, g, d)), np.empty((b, h, g, d), np.float32)
        for row, n in enumerate(lens):
            page, slot, history = tables[row], int(p["page_block_size"]), {}
            for kv in "kv":
                new = _strided(p, f"{kv}new", (b, h, 1, d))[row, :, 0]
                pool = _strided(p, kv, (int(page.max()) + 1, h, slot, d))
                pool[page[n // slot], :, n % slot] = new
                history[kv] = _floats(pool[page].transpose(1, 0, 2, 3).reshape(h, -1, d)[:, : n + 1])
            score = _floats(q[row]) @ history["k"].transpose(0, 2, 1) * float(p["scale_softmax"])
            weight = np.exp(score - score.max(-1, keepdims=True))
            out[row] = weight / weight.sum(-1, keepdims=True) @ history["v"] * (1 + flash_error)
        return out

    @staticmethod
    def store(p, out: np.ndarray) -> None:
        half = torch.from_numpy(out).to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
        _strided(p, "o", out.shape)[...] = half


def _view(address, shape, dtype) -> np.ndarray:
    count = int(np.prod(shape))
    return np.ctypeslib.as_array(
        ctypes.cast(int(address), ctypes.POINTER(np.ctypeslib.as_ctypes_type(dtype))), (count,)
    ).reshape(shape)


def _strided(p, name: str, shape) -> np.ndarray:
    """A bf16 tensor as (batch or page, head, row, dim), from its pointer and strides."""
    strides = [int(p[f"{name}_{by}_stride"]) for by in ("batch", "head", "row")] + [1]
    size = sum((n - 1) * s for n, s in zip(shape, strides)) + 1
    flat = _view(p[f"{name}_ptr"], (size,), np.uint16)
    return np.lib.stride_tricks.as_strided(flat, shape, [2 * s for s in strides])


def _floats(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


# -- installation ------------------------------------------------------------------------------------------------------


class FakeCudaBackend(CudaBackend):
    """The real backend for the GPU, with its tensors in host memory."""

    def __init__(self, geometry: Geometry, slots: int, max_pages: int, **variant: bool) -> None:
        super().__init__(geometry, slots, max_pages, "cpu", **variant)

    def _to_device(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def _to_host(self, x: torch.Tensor) -> torch.Tensor:
        return x.clone()

    def wait(self) -> None:
        pass


def install(monkeypatch) -> None:
    """Fake CuPy, together with the fake streams and graphs of torch."""
    import pageforge.kernels.kv_cache as kv_cache

    fake_graph.install(monkeypatch)
    cuda = types.SimpleNamespace(Device=lambda _: contextlib.nullcontext(), Stream=Stream, Module=Module)
    cupy = types.ModuleType("cupy")
    cupy.__dict__.update(cuda=cuda, int32=np.int32, float32=np.float32, from_dlpack=from_dlpack, RawKernel=RawKernel)
    driver = types.SimpleNamespace(
        CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES=object(),
        funcSetAttribute=lambda ptr, attribute, value: Function.limits.update({ptr: value}),
    )
    api = types.ModuleType("cupy_backends.cuda.api")
    api.driver = driver
    for name, module in {"cupy": cupy, "cupy_backends.cuda.api": api}.items():
        monkeypatch.setitem(sys.modules, name, module)
    for name in ("cupy_backends", "cupy_backends.cuda"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setattr(kv_cache, "cp", cupy)
