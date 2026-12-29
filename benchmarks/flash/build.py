"""Build ``flash.cubin.gz``: FlashAttention's paged decode kernels for the RTX 4070, usable without FlashAttention.

    uv run --no-project --with nvidia-cuda-nvcc==13.0.88 --with nvidia-cuda-cccl==13.0.85 \
        --with "nvidia-cuda-runtime==13.0.*" python benchmarks/flash/build.py

FlashAttention publishes no Windows wheel, and building one needs the full CUDA toolkit. Its kernels do not depend on
the platform, so this compiles them on Linux, with the compiler flags of FlashAttention's setup.py, and CuPy loads the
result anywhere. torch's headers are needed for two types that decoding does not use, so small stand-ins replace them.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

VERSION = "2.8.3.post2"
SDIST = f"https://files.pythonhosted.org/packages/source/f/flash-attn/flash_attn-{VERSION}.tar.gz"
SHA256 = "d0f9f0b08a986cdeadbffcf5ec8b3a8f514366c68ad1853d3ab061bc83cc340b"
HERE = Path(__file__).parent
FLAGS = """-O3 -std=c++17 -U__CUDA_NO_HALF_OPERATORS__ -U__CUDA_NO_HALF_CONVERSIONS__ -U__CUDA_NO_HALF2_OPERATORS__
-U__CUDA_NO_BFLOAT16_CONVERSIONS__ --expt-relaxed-constexpr --expt-extended-lambda --use_fast_math""".split()
STAND_INS = {
    "ATen/cuda/CUDAGeneratorImpl.h": """#pragma once
#include <cstdint>
namespace at { struct PhiloxCudaState { uint64_t seed_ = 0, offset_ = 0; }; }
""",
    "ATen/cuda/detail/UnpackRaw.cuh": """#pragma once
#include <utility>
namespace at::cuda::philox {
__device__ inline std::pair<uint64_t, uint64_t> unpack(at::PhiloxCudaState s) { return {s.seed_, s.offset_}; }
}
""",
}


def main() -> None:
    root = next(p for p in map(Path, sys.path) if (p / "nvidia/cu13/bin/nvcc").exists()) / "nvidia/cu13"
    compiler, include, link = f"{root}/bin/nvcc", ["-I", f"{root}/include"], ["-L", f"{root}/lib"]
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name)
        sdist = tmp / "flash_attn.tar.gz"
        if source := os.environ.get("FLASH_ATTN_SDIST"):
            sdist.write_bytes(Path(source).read_bytes())
        else:
            urllib.request.urlretrieve(SDIST, sdist)
        if hashlib.sha256(sdist.read_bytes()).hexdigest() != SHA256:
            raise SystemExit("this is not the source that was reviewed")
        with tarfile.open(sdist) as archive:
            archive.extractall(tmp, filter="data")
        for path, text in STAND_INS.items():
            (tmp / "stand_ins" / path).parent.mkdir(parents=True, exist_ok=True)
            (tmp / "stand_ins" / path).write_text(text)
        csrc = tmp / f"flash_attn-{VERSION}" / "csrc"
        include += ["-I", f"{tmp}/stand_ins", "-I", f"{csrc}/flash_attn/src", "-I", f"{csrc}/cutlass/include"]
        base = [compiler, *FLAGS, *include, str(HERE / "decode.cu"), "-arch=sm_89", "-w"]
        cubin = subprocess.Popen([*base, "-cubin", "-o", f"{tmp}/flash.cubin"])
        subprocess.run([*base, *link, "-o", f"{tmp}/layout"], check=True)
        if cubin.wait():
            raise SystemExit("nvcc failed")
        cubin = (tmp / "flash.cubin").read_bytes()
        layout = json.loads(subprocess.run([f"{tmp}/layout"], check=True, capture_output=True).stdout)
        version = subprocess.run([compiler, "--version"], check=True, capture_output=True, text=True).stdout
        licence = (tmp / f"flash_attn-{VERSION}" / "LICENSE").read_text()
        cutlass = (csrc / "cutlass/include/cute/tensor.hpp").read_text().split("*/")[0]
    cutlass = "\n".join(line.strip(" */") for line in cutlass.splitlines()).strip()
    (HERE / "LICENSE").write_text(
        f"flash.cubin.gz is compiled from FlashAttention {VERSION} and the CUTLASS headers in it.\n\n"
        f"FlashAttention:\n\n{licence.strip()}\n\nCUTLASS:\n\n{cutlass}\n"
    )
    built = {"flash_attn": VERSION, "sdist_sha256": SHA256, "nvcc": version.strip().splitlines()[-1], "flags": FLAGS}
    built["cubin_sha256"] = hashlib.sha256(cubin).hexdigest()
    (HERE / "flash.cubin.gz").write_bytes(gzip.compress(cubin, mtime=0))
    (HERE / "flash.json").write_text(json.dumps(built | layout, indent=2) + "\n")


if __name__ == "__main__":
    main()
