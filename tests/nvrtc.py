"""Compile kernels for the RTX 4070 (sm_89) with NVRTC, which needs no GPU. Returns the PTX."""

from __future__ import annotations

import ctypes
import functools
import importlib.util
from pathlib import Path


@functools.cache
def library() -> ctypes.CDLL | None:
    spec = importlib.util.find_spec("nvidia")
    for root in spec.submodule_search_locations if spec else ():
        files = [p for p in Path(root).glob("cu13/**/*nvrtc*") if p.name.startswith(("libnvrtc", "nvrtc"))]
        for builtins in (p for p in files if "builtins" in p.name):
            ctypes.CDLL(str(builtins))  # NVRTC opens it by name later, and finds it because it is already loaded
        for path in files:
            # On Windows the wheel also holds an ".alt" build, which needs a DLL that is not in the wheel.
            if path.name.startswith(("libnvrtc.so", "nvrtc64")) and ".alt." not in path.name:
                return ctypes.CDLL(str(path))
    return None


def compile_ptx(source: str, options: tuple[str, ...] = (), arch: str = "sm_89") -> str:
    lib, program = library(), ctypes.c_void_p()
    created = lib.nvrtcCreateProgram(ctypes.byref(program), source.encode(), b"kernels.cu", 0, None, None)
    assert created == 0, f"nvrtcCreateProgram: {created}"
    try:
        flags = [f.encode() for f in (f"--gpu-architecture={arch}", *options)]
        status = lib.nvrtcCompileProgram(program, len(flags), (ctypes.c_char_p * len(flags))(*flags))
        size = ctypes.c_size_t()
        lib.nvrtcGetProgramLogSize(program, ctypes.byref(size))
        log = ctypes.create_string_buffer(size.value)
        lib.nvrtcGetProgramLog(program, log)
        assert status == 0, log.value.decode()
        lib.nvrtcGetPTXSize(program, ctypes.byref(size))
        ptx = ctypes.create_string_buffer(size.value)
        lib.nvrtcGetPTX(program, ptx)
        return ptx.value.decode()
    finally:
        lib.nvrtcDestroyProgram(ctypes.byref(program))
