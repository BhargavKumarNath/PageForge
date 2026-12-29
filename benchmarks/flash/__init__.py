"""FlashAttention's decode step on a paged cache, without FlashAttention: its own kernels, launched through CuPy.

``FlashDecode`` fills the kernels' parameters and picks ``num_splits`` as ``flash_attn_with_kvcache`` does for one
query token, a block table and new keys and values. Only the Python and C++ layers above the kernels are missing, so
its GPU time is FlashAttention's and its host time is not.
"""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent
BUILD = json.loads((HERE / "flash.json").read_text("utf-8"))
PAGE = 256  # tokens; FlashAttention takes multiples of 256 only

_FLOATS = {"scale_softmax", "scale_softmax_log2", "p_dropout", "rp_dropout", "scale_softmax_rp_dropout"}
_BYTES = {"p_dropout_in_uint8_t", "is_bf16", "seqlenq_ngroups_swapped"}


def _format(name: str) -> str:
    if name in _FLOATS:
        return "<f4"
    if name in _BYTES:
        return "u1"
    wide = name.endswith(("_ptr", "_stride")) or name in ("cu_seqlens_k", "block_table")
    return "<u8" if wide else "<i4"


PARAMS = np.dtype(
    {
        "names": list(BUILD["offsets"]),
        "formats": [_format(n) for n in BUILD["offsets"]],
        "offsets": list(BUILD["offsets"].values()),
        "itemsize": BUILD["size"],
    }
)


def num_splits(heads_in_batch: int, processors: int, length: int, dim: int) -> int:
    """``num_splits_heuristic`` of flash_api.cpp, for one block of query rows and up to 128 splits."""
    if heads_in_batch >= 0.8 * processors:
        return 1
    blocks = -(-length // (256 if dim <= 64 else 128))
    most = min(128, processors, blocks)
    efficiency = {}
    for n in range(1, most + 1):
        if n == 1 or -(-blocks // n) != -(-blocks // (n - 1)):
            waves = heads_in_batch * n / processors
            efficiency[n] = waves / math.ceil(waves)
    best = max(efficiency.values())
    return next(n for n, e in efficiency.items() if e >= 0.85 * best)


class FlashDecode:
    """Decode steps on ``pool``: (layers, K or V, pages, 256, heads, dim), the layout FlashAttention wants."""

    def __init__(self, layers: int, heads: int, group: int, dim: int, pages: int, device: str = "cuda") -> None:
        if str(dim) not in BUILD["threads"]:
            raise ValueError(f"no kernel for head_dim {dim}")
        self.heads, self.group, self.dim, self.device = heads, group, dim, device
        self.pool = torch.zeros((layers, 2, pages, PAGE, heads, dim), dtype=torch.bfloat16, device=device)
        self.processors = 2 * torch.cuda.get_device_properties(0).multi_processor_count if device == "cuda" else 72
        self._kernels: dict = {}
        self._module = None

    def decode(self, layer: int, q, k, v, tables, lens, scale: float) -> torch.Tensor:
        """``q``: (B, heads * group, dim), ``k`` and ``v``: (B, heads, dim), ``lens``: tokens before this one."""
        params, out, keep = self.parameters(layer, q, k, v, tables, lens, scale)
        batch, splits = q.shape[0], int(params["num_splits"])
        shared = BUILD["shared_memory"][str(self.dim)]
        if splits == 1:
            self._launch(f"decode_{self.dim}", (1, batch, self.heads), params, shared)
        else:
            self._launch(f"decode_split_{self.dim}", (1, splits, batch * self.heads), params, shared)
            rows = 4 if self.dim % 128 == 0 else 8
            blocks = -(-batch * self.heads * self.group // rows)
            combine = f"combine_{self.dim}_{max(1, math.ceil(math.log2(splits)))}"
            self._launch(combine, (blocks, 1, 1), params, 0)
        del keep
        return out

    def parameters(self, layer: int, q, k, v, tables, lens, scale: float):
        batch, h, g, d = q.shape[0], self.heads, self.group, self.dim
        assert q.shape == (batch, h * g, d) and k.shape == v.shape == (batch, h, d) and lens.shape == (batch,)
        assert all(x.dtype == torch.bfloat16 and x.is_contiguous() for x in (q, k, v)) and tables.is_contiguous()
        out = torch.empty_like(q)
        length = tables.shape[1] * PAGE
        splits = num_splits(batch * h, self.processors, length, d)
        if splits > 16:
            raise ValueError("flash.cubin.gz has kernels for up to 16 splits")
        keep = [torch.empty((batch, h, g), dtype=torch.float32, device=q.device)]
        p = np.zeros((), PARAMS)
        if splits > 1:
            keep += [
                torch.empty((splits, batch, h, g, *tail), dtype=torch.float32, device=q.device) for tail in ((), (d,))
            ]
            p["softmax_lseaccum_ptr"], p["oaccum_ptr"] = keep[1].data_ptr(), keep[2].data_ptr()
        # The query heads of a group become the query's tokens, as FlashAttention does for one token.
        values = {
            **{"q_ptr": q.data_ptr(), "q_batch_stride": h * g * d, "q_row_stride": d, "q_head_stride": g * d},
            **{"o_ptr": out.data_ptr(), "o_batch_stride": h * g * d, "o_row_stride": d, "o_head_stride": g * d},
            **{"h": h, "h_k": h, "h_h_k_ratio": 1, "b": batch, "d": d, "d_rounded": d},
            **{
                "seqlen_q": g,
                "seqlen_q_rounded": 128,
                "seqlen_k": length,
                "seqlen_k_rounded": length,
                "seqlen_knew": 1,
            },
            **{"scale_softmax": scale, "scale_softmax_log2": scale * math.log2(math.e)},
            **{"p_dropout": 1, "p_dropout_in_uint8_t": 255, "rp_dropout": 1, "scale_softmax_rp_dropout": scale},
            **{"cu_seqlens_k": lens.data_ptr(), "block_table": tables.data_ptr()},
            **{"block_table_batch_stride": tables.shape[1], "page_block_size": PAGE},
            **{"window_size_left": -1, "window_size_right": -1, "is_bf16": 1, "num_splits": splits},
            "softmax_lse_ptr": keep[0].data_ptr(),
        }
        for kv, (name, new) in enumerate((("k", k), ("v", v))):
            values |= {f"{name}_ptr": self.pool[layer, kv].data_ptr(), f"{name}_batch_stride": PAGE * h * d}
            values |= {f"{name}_row_stride": h * d, f"{name}_head_stride": d}
            values |= {f"{name}new_ptr": new.data_ptr(), f"{name}new_batch_stride": h * d}
            values |= {f"{name}new_row_stride": h * d, f"{name}new_head_stride": d}
        for name, value in values.items():
            p[name] = value
        return p, out, keep

    def _launch(self, name: str, grid: tuple[int, int, int], params: np.ndarray, shared: int) -> None:
        """``grid`` counts thread blocks, as CuPy wants it."""
        import cupy as cp
        from cupy_backends.cuda.api import driver

        if self._module is None:
            self._module = cp.cuda.Module()
            self._module.load(gzip.decompress((HERE / "flash.cubin.gz").read_bytes()))
        if name not in self._kernels:
            kernel = self._kernels[name] = self._module.get_function(name)
            if shared:  # CUDA refuses more than 48 KB unless told; FlashAttention raises the limit the same way
                driver.funcSetAttribute(kernel.ptr, driver.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, shared)
        with cp.cuda.Stream.from_external(torch.cuda.current_stream()):
            self._kernels[name](grid, (BUILD["threads"][str(self.dim)],), (params,), shared)
