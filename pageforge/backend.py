"""Backends: a slab-layout KV pool, its block tables, and the kernels that read pages in place.

``CudaBackend`` compiles ``kernels/paged.cu`` with NVRTC. ``HostBackend`` compiles the same file with a C++ compiler
and gives the same bits, so the engine and the kernels can be tested without a GPU.

Everything a decode step looks up (lengths, tables, page generations, which sequence each batch row holds, its input
token and how to sample the next one) lives in one int32 tensor, ``state``, at fixed addresses. The host changes it with
small uploads, so a captured CUDA graph always reads current values.
"""

from __future__ import annotations

import abc
import collections
import ctypes
import functools
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import torch

KERNELS = Path(__file__).resolve().parent / "kernels"
CHUNK = 512  # keep equal to CHUNK in paged.cu
SWAP_PAGES = 16  # copied to or from the host in one go


@dataclass(frozen=True)
class Geometry:
    """Shape of a pool. ``group`` is the number of query heads that share a KV head."""

    layers: int
    heads: int
    group: int
    dim: int
    page_size: int
    pages: int
    dtype: torch.dtype = torch.bfloat16

    def __post_init__(self) -> None:
        if self.dtype not in (torch.bfloat16, torch.float16):
            raise ValueError(f"the pool holds 16-bit floats, got {self.dtype}")
        if self.dim % 8 or 128 % (self.dim // 8):
            raise ValueError(f"head_dim must be 8, 16, 32, ... 1024, got {self.dim}")
        if self.page_size < 1 or CHUNK % self.page_size:
            raise ValueError(f"page_size must be a power of two up to {CHUNK}, got {self.page_size}")

    @classmethod
    def for_model(cls, config, pages: int, page_size: int = 16, dtype: torch.dtype = torch.bfloat16) -> Geometry:
        config = config.get_text_config()
        queries = config.num_attention_heads
        heads = getattr(config, "num_key_value_heads", None) or queries
        dim = getattr(config, "head_dim", None) or config.hidden_size // queries
        return cls(config.num_hidden_layers, heads, queries // heads, dim, page_size, pages, dtype)

    @property
    def page_bytes(self) -> int:
        """Bytes of one page over all layers."""
        return 2 * 2 * self.layers * self.heads * self.dim * self.page_size

    def defines(self, *, out32: bool = False, tags: bool = True, fast: bool = False) -> dict[str, int]:
        fast = fast and self.dim % 64 == 0  # its threads read 16 bytes at a time
        return {
            "H": self.heads,
            "G": self.group,
            "D": self.dim,
            "P": self.page_size,
            "NP": self.pages,
            "BF16": int(self.dtype == torch.bfloat16),
            "OUT32": int(out32),
            "TAGS": int(tags),
            "FAST": int(fast),
            "THREADS": 256 if fast else 128,
        }


class Backend(abc.ABC):
    """KV pool, block tables and kernels for up to ``slots`` sequences of up to ``max_pages`` pages each.

    ``work`` counts launches, uploads and bytes exactly, so tests can gate on them instead of on timings.

    ``fast=True`` computes on the tensor cores and gives up the bit contract: the CPU and the GPU no longer give equal
    bits. It needs a head_dim that is a multiple of 64, and is ignored otherwise. ``out32`` returns fp32 outputs.
    ``tags=False`` gives up the generation check, and exists to measure what that costs.
    """

    def __init__(self, geometry: Geometry, slots: int, max_pages: int, device: str, **variant: bool) -> None:
        g = self.geometry = geometry
        self.slots, self.max_pages, self.device = slots, max_pages, torch.device(device)
        self.defines, self.out32 = geometry.defines(**variant), variant.get("out32", False)
        shape = (g.layers, g.pages, 2, g.heads, g.page_size, g.dim)
        self.pool = torch.zeros(shape, dtype=g.dtype, device=self.device)
        sizes = {"rows": slots, "lens": slots, "tables": slots * max_pages * 2, "gens": g.pages, "faults": slots}
        sizes |= {"tokens": slots, "temperature": slots, "uniform": slots, "top_k": slots}  # by batch row
        self.offset: dict[str, int] = {}
        total = 0
        for name, size in sizes.items():
            self.offset[name] = total
            total += -(-size // 4) * 4  # keep every part 16-byte aligned
        self.state = torch.zeros(total, dtype=torch.int32, device=self.device)
        self.view = {n: self.state[o : o + sizes[n]] for n, o in self.offset.items()}
        self.view["tables"].fill_(-1)
        self.view["rows"].fill_(-1)
        self.work: collections.Counter[str] = collections.Counter()

    # -- state ----------------------------------------------------------------------------------------------------

    def update(self, changes: dict[int, int]) -> None:
        """Write ``{offset into state: value}`` with one upload. Runs in order with the kernels around it."""
        if not changes:
            return
        packed = torch.tensor([list(changes), list(changes.values())], dtype=torch.int32)
        packed = self._to_device(packed)
        self.state.index_put_((packed[0].long(),), packed[1])
        self.work["uploads"] += 1
        self.work["upload_bytes"] += packed.numel() * 4

    def _to_device(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def wait(self) -> None:
        """Until everything queued so far is done."""

    # -- kernels --------------------------------------------------------------------------------------------------

    @abc.abstractmethod
    def _launch(self, name: str, blocks: int, args: list) -> None:
        """Run a kernel of paged.cu. Tensors are passed as pointers, ints and floats by value."""

    def decode(self, layer: int, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
        """Store one new token per batch row and attend over all of each row's tokens.

        ``q``: (B, heads * group, dim), ``k`` and ``v``: (B, heads, dim). Returns the shape of ``q``. Row ``i`` belongs
        to the sequence in slot ``rows[i]``; a row of -1 is skipped and returns zeros.
        """
        g, batch = self.geometry, q.shape[0]
        if batch > self.slots or q.shape != (batch, g.heads * g.group, g.dim) or k.shape != (batch, g.heads, g.dim):
            raise ValueError(f"q {tuple(q.shape)} and k {tuple(k.shape)} do not fit {g} with {self.slots} slots")
        if not all(x.dtype == g.dtype and x.is_contiguous() for x in (q, k, v)) or v.shape != k.shape:
            raise ValueError(f"q, k and v must be contiguous {g.dtype}, with k and v of one shape")
        out = torch.empty(q.shape, dtype=torch.float32 if self.out32 else g.dtype, device=self.device)
        s = self.view
        args = [s["rows"], s["lens"], s["tables"], s["gens"], self.pool[layer], q, k, v, out, s["faults"]]
        self._launch("paged_decode", batch * g.heads, [*args, self.max_pages, float(scale)])
        return out

    def copy(self, layer: int, slot: int, start: int, k: torch.Tensor, v: torch.Tensor, *, to_pool: bool) -> None:
        """Copy tokens ``[start, start + n)`` of one sequence between its pages and ``k``, ``v``: (heads, n, dim)."""
        g, n = self.geometry, k.shape[1]
        strides = [(x.stride(0) if g.heads > 1 else 0, x.stride(1) if n > 1 else 0, x.stride(2)) for x in (k, v)]
        stride_h, stride_t, stride_d = strides[0]
        if strides[0] != strides[1] or stride_d != 1 or stride_h % 8 or stride_t % 8 or k.shape != v.shape:
            raise ValueError("k and v must share one shape and strides, with contiguous 16-byte aligned rows")
        if k.shape != (g.heads, n, g.dim) or k.dtype != g.dtype or v.dtype != g.dtype:
            raise ValueError(f"expected {g.dtype} ({g.heads}, n, {g.dim}), got {k.dtype} {tuple(k.shape)}")
        if n == 0:
            return
        if start < 0 or start + n > self.max_pages * g.page_size:
            raise ValueError(f"tokens [{start}, {start + n}) exceed {self.max_pages} pages")
        s, blocks = self.view, min(-(-2 * g.heads * n // self.defines["THREADS"]), 4096)
        args = [s["tables"], s["gens"], self.pool[layer], k, v, s["faults"][slot : slot + 1], self.max_pages, slot]
        self._launch("paged_copy", blocks, [*args, start, n, stride_h // 8, stride_t // 8, int(to_pool)])
        self.work["copy_bytes"] += 2 * 2 * g.heads * n * g.dim

    # -- whole pages, for copy-on-write, swap and debugging ----------------------------------------------------------

    def copy_pages(self, src: list[int], dst: list[int]) -> None:
        if src:
            self.pool[:, self._index(dst)] = self.pool[:, self._index(src)]
            self.work["page_copies"] += len(src)

    def read_pages(self, pages: list[int]) -> list[torch.Tensor]:
        """Host copy of whole pages, a few at a time so that it needs little device memory."""
        self.work["swap_bytes"] += len(pages) * self.geometry.page_bytes
        parts = [pages[i : i + SWAP_PAGES] for i in range(0, len(pages), SWAP_PAGES)]
        return [self._to_host(self.pool[:, self._index(part)]) for part in parts]

    def write_pages(self, pages: list[int], copy: list[torch.Tensor]) -> None:
        self.work["swap_bytes"] += len(pages) * self.geometry.page_bytes
        for i, part in enumerate(copy):
            at = pages[i * SWAP_PAGES : (i + 1) * SWAP_PAGES]
            self.pool[:, self._index(at)] = part.to(self.device, non_blocking=True)

    def _to_host(self, x: torch.Tensor) -> torch.Tensor:
        return x  # already a copy

    def poison(self, pages: list[int]) -> None:
        """Debug mode: fill new pages with NaN, so that reading what was never written is loud."""
        if pages:
            self.pool[:, self._index(pages)] = float("nan")

    def _index(self, pages: list[int]) -> torch.Tensor:
        return self._to_device(torch.tensor(pages, dtype=torch.long))


class CudaBackend(Backend):
    OPTIONS = ("-fmad=false", "-ftz=false", "-prec-div=true")  # part of the numerics contract

    def __init__(self, geometry: Geometry, slots: int, max_pages: int, device: str = "cuda", **variant: bool) -> None:
        super().__init__(geometry, slots, max_pages, device, **variant)
        import cupy as cp

        self._cp = cp
        contract = () if self.defines["FAST"] else self.OPTIONS
        options = ("-std=c++17", *contract, *(f"-D{k}={v}" for k, v in self.defines.items()))
        self._kernel = {n: cp.RawKernel(source(), n, options=options) for n in ("paged_decode", "paged_copy")}

    def _to_device(self, x: torch.Tensor) -> torch.Tensor:
        return x.pin_memory().to(self.device, non_blocking=True)

    def _to_host(self, x: torch.Tensor) -> torch.Tensor:
        return torch.empty(x.shape, dtype=x.dtype, pin_memory=True).copy_(x, non_blocking=True)

    def wait(self) -> None:
        torch.cuda.synchronize(self.device)

    def _launch(self, name: str, blocks: int, args: list) -> None:
        from pageforge.kernels.kv_cache import _as_cupy

        cp = self._cp
        kinds = {int: cp.int32, float: cp.float32}
        with cp.cuda.Device(self.pool.device.index), cp.cuda.Stream.from_external(torch.cuda.current_stream()):
            # Convert on torch's stream. On any other one, DLPack makes the streams wait for each other, and CUDA
            # does not allow that while a graph is captured.
            raw = [_as_cupy(a) if isinstance(a, torch.Tensor) else kinds[type(a)](a) for a in args]
            self._kernel[name]((blocks,), (self.defines["THREADS"],), raw)
        self.work["launches"] += 1


class HostBackend(Backend):
    """The kernels on the CPU. ``order_seed`` shuffles blocks and threads, which must not change any output."""

    def __init__(self, geometry: Geometry, slots: int, max_pages: int, *, order_seed: int = 0, **variant: bool) -> None:
        super().__init__(geometry, slots, max_pages, "cpu", **variant)
        self.order_seed = order_seed
        self._library = host_library(tuple(self.defines.items()))

    def _launch(self, name: str, blocks: int, args: list) -> None:
        kinds = {int: ctypes.c_int, float: ctypes.c_float}
        raw = [ctypes.c_void_p(a.data_ptr()) if isinstance(a, torch.Tensor) else kinds[type(a)](a) for a in args]
        seed = self.order_seed and self.order_seed + self.work["launches"]
        getattr(self._library, name)(blocks, min(4, os.cpu_count() or 1), ctypes.c_ulonglong(seed), *raw)
        self.work["launches"] += 1


@functools.cache
def source() -> str:
    return (KERNELS / "portable.h").read_text("utf-8") + (KERNELS / "paged.cu").read_text("utf-8")


# Exported entry points of the CPU build. ctypes passes every tensor as a pointer.
_HOST_EXPORTS = """
extern "C" {
void paged_decode_host(int blocks, int workers, unsigned long long seed, const int* rows, const int* lens,
    const int* tables, const int* gens, uint4* pool, const uint4* q, const uint4* k, const uint4* v, out_t* out,
    int* fault, int stride, float scale) {
    run_blocks(blocks, workers, seed, [=](int block, Order& order) {
        paged_decode(block, blocks, order, rows, lens, tables, gens, pool, q, k, v, out, fault, stride, scale);
    });
}
void paged_copy_host(int blocks, int workers, unsigned long long seed, const int* tables, const int* gens, uint4* pool,
    uint4* k, uint4* v, int* fault, int stride, int seq, int start, int n, int stride_h, int stride_t, int to_pool) {
    run_blocks(blocks, workers, seed, [=](int block, Order& order) {
        paged_copy(block, blocks, order, tables, gens, pool, k, v, fault, stride, seq, start, n, stride_h, stride_t,
                   to_pool);
    });
}
void expneg_host(const float* x, float* y, int n) { for (int i = 0; i < n; i++) y[i] = expneg(x[i]); }
void half_host(const float* x, unsigned short* half, float* back, int n) {
    for (int i = 0; i < n; i++) back[i] = from_half(half[i] = to_half(x[i]));
}
}
"""


class _Library:
    def __init__(self, path: Path) -> None:
        self._dll = ctypes.CDLL(str(path))

    def __getattr__(self, name: str):
        return getattr(self._dll, f"{name}_host")


@functools.cache
def host_library(defines: tuple[tuple[str, int], ...]) -> _Library:
    """Compile paged.cu for the CPU, or reuse an earlier build of the same source and flags."""
    cxx = shutil.which(os.environ.get("CXX", "g++")) or shutil.which("clang++")
    if cxx is None:
        raise RuntimeError("HostBackend needs g++ 13 or clang++ 15, or newer")
    flags = ["-std=c++20", "-O3", "-ffp-contract=off", "-fno-strict-aliasing", "-shared", "-fPIC", "-pthread"]
    if platform.machine() in ("x86_64", "AMD64"):
        flags.append("-march=x86-64-v3")  # fused multiply-add and half conversions in hardware
    if os.name == "nt":
        flags.append("-static")  # Python on Windows does not look for the compiler's runtime DLLs on PATH
    flags += os.environ.get("PAGEFORGE_HOST_CXXFLAGS", "").split()
    text = "#define PF_HOST 1\n" + "".join(f"#define {k} {v}\n" for k, v in defines) + source() + _HOST_EXPORTS
    key = hashlib.sha256("\0".join([cxx, *flags, text]).encode()).hexdigest()[:20]
    folder = Path(os.environ.get("PAGEFORGE_CACHE", Path(tempfile.gettempdir()) / f"pageforge-{_user()}"))
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    library = folder / f"paged-{key}.so"
    if not library.exists():
        with tempfile.TemporaryDirectory(dir=folder) as work:  # build aside, then rename: safe with parallel tests
            cpp, so = Path(work) / "paged.cpp", Path(work) / "paged.so"
            cpp.write_text(text, encoding="utf-8")
            done = subprocess.run([cxx, *flags, str(cpp), "-o", str(so)], capture_output=True, text=True)
            if done.returncode:
                raise RuntimeError(f"{cxx} failed:\n{done.stderr}")
            try:
                os.replace(so, library)
            except PermissionError:  # on Windows, when another thread or process was first and has loaded its own
                if not library.exists():
                    raise
    return _Library(library)


def _user() -> str:
    return str(os.getuid()) if hasattr(os, "getuid") else "user"
