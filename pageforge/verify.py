"""Does a backend compute the right bits? Fixed cases, an fp64 reference with an error bound, and golden hashes.

The golden hashes come from the CPU build of the kernels (``python -m pageforge.verify --write``). A GPU that gives the
same hashes runs the same function as the one the CPU tests and sanitizers checked.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from pageforge.backend import CHUNK, Backend, CudaBackend, Geometry, HostBackend

GOLDEN = Path(__file__).resolve().parent / "kernels" / "golden.json"

MODELS = {  # one layer is enough: a kernel only ever sees one
    "gpt2": Geometry(1, 12, 1, 64, 16, 256, torch.float16),
    "tinyllama": Geometry(1, 4, 8, 64, 16, 256, torch.float16),
    "qwen3": Geometry(1, 8, 2, 128, 16, 256, torch.bfloat16),
    "small": Geometry(1, 3, 4, 32, 16, 256, torch.bfloat16),
}
LENGTHS = (1, 2, 15, 16, 17, 129, 511, 512, 513, 1300)  # after the step: page and chunk boundaries on both sides
KINDS = ("plain", "large_logits", "near_ties", "extremes")


@dataclass(frozen=True)
class Case:
    model: str
    kind: str

    @property
    def name(self) -> str:
        return f"{self.model}/{self.kind}"


CASES = tuple(Case(m, k) for m in MODELS for k in KINDS)


def random_bits(seed: int, n: int) -> np.ndarray:
    """SplitMix64. Written out so that the inputs never depend on a library version or a CPU."""
    with np.errstate(over="ignore"):
        x = np.arange(1, n + 1, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15) + np.uint64(seed * 0x1000003)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return x ^ (x >> np.uint64(31))


def values(kind: str, what: str, seed: int, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    """Test data for ``what`` in q, k, v. Every step up to the final rounding to ``dtype`` is exact."""
    bits = random_bits(seed, math.prod(shape)).reshape(shape)
    bell = sum(((bits >> np.uint64(s)) & np.uint64(4095)).astype(np.float32) for s in (0, 12, 24, 36)) - 8190
    x = bell / np.float32(2048)  # sd about 1.15, at most 4
    if kind == "large_logits" and what != "v":
        x = x * 32  # scores in the thousands: the softmax is close to one-hot
    elif kind == "near_ties" and what == "k":
        x = np.broadcast_to(x[..., :1, :], shape) * (1 + (bits & np.uint64(1)).astype(np.float32) / 512)
    elif kind == "extremes":
        special = np.float32([65504, -65504, 2**-24, -(2**-24), 2**-14, 0.0, -0.0, 1.0])  # fp16: max, subnormal, zero
        pick = (bits >> np.uint64(48)) & np.uint64(31)
        x = np.where(pick < 8, special[(pick & np.uint64(7)).astype(np.int64)], x).astype(np.float32)
        if what == "q":
            x = x / 65536  # keeps scores finite and spread out
    return torch.from_numpy(np.ascontiguousarray(x)).to(dtype)


@dataclass
class Batch:
    """The logical content of one decode step: per sequence, all of K and V, the last token being the new one."""

    geometry: Geometry
    k: list[torch.Tensor]  # (heads, length, dim)
    v: list[torch.Tensor]
    q: torch.Tensor  # (B, heads * group, dim)

    @property
    def new_k(self) -> torch.Tensor:
        return torch.stack([x[:, -1] for x in self.k])

    @property
    def new_v(self) -> torch.Tensor:
        return torch.stack([x[:, -1] for x in self.v])


def make_batch(case: Case, lengths=LENGTHS) -> Batch:
    g = MODELS[case.model]
    seed = 1 + CASES.index(case) * 1000
    k, v = (
        [values(case.kind, what, seed + 2 * n + i, (g.heads, n, g.dim), g.dtype) for n in lengths]
        for i, what in enumerate("kv")
    )
    q = values(case.kind, "q", seed + 999, (len(lengths), g.heads * g.group, g.dim), g.dtype)
    return Batch(g, k, v, q)


def scale_of(g: Geometry) -> float:
    return float(np.float32(g.dim**-0.5))


def load(backend: Backend, batch: Batch, placement: int = 1) -> None:
    """Put the history (all but the new token) into pages in random order, with a random generation each."""
    g = backend.geometry
    order = np.argsort(random_bits(placement, g.pages), kind="stable")
    gens = (random_bits(placement + 1, g.pages) & np.uint64(0xFFFF)).astype(np.int64)
    at, used = backend.offset, 0
    changes = {at["gens"] + p: int(gens[p]) for p in range(g.pages)}
    for slot, k in enumerate(batch.k):
        changes |= {at["rows"] + slot: slot, at["lens"] + slot: k.shape[1] - 1}
        for i in range(-(-k.shape[1] // g.page_size)):
            page, entry = int(order[used]), at["tables"] + (slot * backend.max_pages + i) * 2
            changes |= {entry: page, entry + 1: int(gens[page])}
            used += 1
    backend.update(changes)
    for slot, (k, v) in enumerate(zip(batch.k, batch.v)):
        k, v = (x[:, :-1].contiguous().to(backend.device) for x in (k, v))
        backend.copy(0, slot, 0, k, v, to_pool=True)


def decode(backend: Backend, batch: Batch) -> torch.Tensor:
    q, k, v = (x.contiguous().to(backend.device) for x in (batch.q, batch.new_k, batch.new_v))
    return backend.decode(0, q, k, v, scale_of(backend.geometry)).cpu()


def run_case(make: type[Backend], case: Case, *, out32: bool, lengths=LENGTHS, page_size=None, **kwargs):
    """Output of one case on a fresh backend."""
    batch = make_batch(case, lengths)
    g = batch.geometry if page_size is None else replace(batch.geometry, page_size=page_size, pages=8192 // page_size)
    placement = kwargs.pop("placement", 1)
    backend = make(g, slots=len(lengths), max_pages=-(-max(lengths) // g.page_size), out32=out32, **kwargs)
    load(backend, batch, placement)
    return decode(backend, batch)


def digest(x: torch.Tensor) -> str:
    x = x.contiguous().cpu()
    return hashlib.sha256(x.view(torch.int32 if x.element_size() == 4 else torch.int16).numpy().tobytes()).hexdigest()


def hashes(make: type[Backend], case: Case, **kwargs) -> dict[str, str]:
    return {out: digest(run_case(make, case, out32=out == "f32", **kwargs)) for out in ("f32", "half")}


# -- the fp64 reference ----------------------------------------------------------------------------------------------


def reference(batch: Batch, row: int, *, fast: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact attention for one row in fp64, and a bound on the error the fp32 kernel may make: (heads * group, dim).

    With u = 2^-24 and gamma(n) = n u / (1 - n u):

    * a score is a sum of dim / 8 fused steps, 3 additions and one product, so it is off by at most
      E = gamma(dim / 8 + 4) * scale * sum |q_i k_i|;
    * its weight adds a subtraction (at most 88 u), ``expneg`` (at most 2 u) and one rescale per chunk, so with c chunks
      every weight is off by a factor within exp(+-eta), eta = E + (c + 1) * 92 u, up to a common factor that cancels;
    * numerator and denominator are sums of at most n = length / lanes + lanes + c + 2 rounded steps;
    * weights below e^-87 count as zero.

    The ``fast`` build adds the products one by one, so E = gamma(dim + 1) * ..., and so do the sums over the tokens. It
    rounds a weight to the sum of two 16-bit floats, which is off by at most 64 u in bf16. In fp16 it is off by 2^-25 at
    most, because the second part may be too small for fp16. NVIDIA does not document how the tensor cores round. The
    bound assumes that they are as good as fp32, and the tests check it on the GPU.
    """
    g, u = batch.geometry, 2.0**-24
    k, v = batch.k[row].double(), batch.v[row].double()
    q = batch.q[row].double().view(g.heads, g.group, g.dim)
    length, scale = k.shape[1], scale_of(g)
    p = (q @ k.transpose(1, 2) * scale).softmax(-1)
    want = p @ v

    def gamma(n: int) -> float:
        return n * u / (1 - n * u)

    adds = g.dim + 1 if fast else g.dim // 8 + 4
    error = gamma(adds) * scale * (q.abs() @ k.abs().transpose(1, 2)).amax(-1, keepdim=True)
    chunks, lanes = -(-length // CHUNK), 128 // (g.dim // 8)
    spread = torch.expm1(2 * (error + (chunks + 1) * 92 * u))
    steps = 2 * length + chunks + 8 if fast else length // lanes + 1 + lanes + chunks + 2
    if fast:
        spread = spread + 2 * 64 * u
    bound = (spread + 2 * gamma(steps) * (1 + spread)) * (p @ v.abs())
    lost = 2.0**-25 if fast and g.dtype == torch.float16 else math.exp(-87)
    bound = bound + length * lost * v.abs().amax((1, 2), keepdim=True)
    return want.reshape(-1, g.dim), bound.reshape(-1, g.dim)


# -- golden hashes ---------------------------------------------------------------------------------------------------


def all_hashes(make: type[Backend]) -> dict[str, dict[str, str]]:
    with ThreadPoolExecutor(1 if make is CudaBackend else min(4, os.cpu_count() or 1)) as pool:
        return dict(zip((c.name for c in CASES), pool.map(lambda c: hashes(make, c), CASES)))


def check(make: type[Backend]) -> dict:
    """Compare every case with the stored hashes."""
    golden, got = json.loads(GOLDEN.read_text("utf-8")), all_hashes(make)
    wrong = sorted(n for n in golden.keys() | got.keys() if golden.get(n) != got.get(n))
    return {"cases": len(CASES), "wrong": wrong, "ok": not wrong, "hashes": got}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="store the CPU's hashes as the golden ones")
    parser.add_argument("--gpu", action="store_true", help="check the GPU instead of the CPU")
    args = parser.parse_args()
    if args.write:
        GOLDEN.write_text(json.dumps(all_hashes(HostBackend), indent=1) + "\n", encoding="utf-8")
    result = check(CudaBackend if args.gpu else HostBackend)
    print(f"{result['cases'] - len(result['wrong'])} of {result['cases']} cases match", *result["wrong"])
    raise SystemExit(not result["ok"])


if __name__ == "__main__":
    main()
