"""Compile the layout kernels with the host C++ compiler, so their logic is checked before a GPU session."""

from __future__ import annotations

import ctypes
import functools
import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "benchmarks"))

import layout_kernels  # noqa: E402

CXX = shutil.which("g++") or shutil.which("clang++")

_WRAPPERS = """
extern "C" void host_decode_read(int blocks, const uint4* k, const uint4* v, const int* tables, const int* lens,
                                 const float* q, float* out, int stride, int layer) {
    run_blocks(blocks, [=] { decode_read(k, v, tables, lens, q, out, stride, layer); });
}
extern "C" void host_append_token(int blocks, uint4* k, uint4* v, const int* tables, const int* lens,
                                  const uint4* src, int stride, int layer) {
    run_blocks(blocks, [=] { append_token(k, v, tables, lens, src, stride, layer); });
}
"""


@functools.cache
def build(folder: str, flags: tuple[str, ...]) -> ctypes.CDLL:
    stem = Path(folder) / f"kernels_{abs(hash(flags))}"
    source, library = stem.with_suffix(".cpp"), stem.with_suffix(".so")
    # The -D flags become #defines ahead of the shim, which needs THREADS.
    defines = "\n".join("#define " + f[2:].replace("=", " ", 1) for f in flags)
    source.write_text(f'{defines}\n#include "cuda_host_shim.h"\n{layout_kernels.SOURCE}\n{_WRAPPERS}')
    cmd = [CXX, "-std=c++20", "-O1", "-fno-strict-aliasing", "-shared", "-fPIC", "-pthread", f"-I{HERE}"]
    if os.name == "nt":
        cmd.append("-static")  # see host_library in pageforge/backend.py
    subprocess.run([*map(str, cmd), str(source), "-o", str(library)], check=True)
    return ctypes.CDLL(str(library))


def launch(bench, folder, name: str, max_len: int, batch: int, args: list) -> None:
    """Drop-in for ``LayoutBench.launch``."""
    library = build(str(folder), layout_kernels.options(slab=bench.slab, max_len=max_len, **bench.g))
    raw = [ctypes.c_void_p(a.data_ptr()) if isinstance(a, torch.Tensor) else ctypes.c_int(a) for a in args]
    for layer in range(bench.g["layers"]):
        getattr(library, f"host_{name}")(ctypes.c_int(batch * bench.g["heads"]), *raw, ctypes.c_int(layer))
