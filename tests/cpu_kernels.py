"""Pure-torch stand-ins for the CUDA kernels, so cache logic is testable without a GPU.

They follow the documented contract of ``pageforge.kernels.kv_cache`` one row at a time, with plain indexing and no
attempt at speed. They say nothing about the real kernels, which are only covered by tests marked ``gpu``.
"""

from __future__ import annotations

import torch

from pageforge.kernels.kv_cache import fused_strides


def _slots(page_ids, page_size: int, start: int, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    logical = torch.arange(start, start + n)
    pages = torch.as_tensor(page_ids, dtype=torch.long)
    if n and int(logical[-1]) // page_size >= len(pages):
        raise ValueError(f"{len(pages)} pages cannot hold tokens [{start}, {start + n}) at page_size={page_size}")
    return pages[logical // page_size], logical % page_size


def gather_kv(pool: torch.Tensor, page_ids, seq_len: int) -> torch.Tensor:
    page, slot = _slots(page_ids, pool.shape[1], 0, seq_len)
    return pool[page, slot].clone()


def scatter_kv_layer(kv: torch.Tensor, page_ids, pool: torch.Tensor, tok_offset: int, head_offset: int) -> None:
    page, slot = _slots(page_ids, pool.shape[1], tok_offset, kv.shape[0])
    pool[page, slot, head_offset : head_offset + kv.shape[1]] = kv


def scatter_kv_layers_fused(keys, values, page_ids, pool_k, pool_v, tok_offset: int) -> bool:
    if fused_strides(keys, values, pool_k) is None:  # the real kernel's own rule, so fallbacks happen here too
        return False
    n_heads = keys[0].shape[1]
    for layer, (k, v) in enumerate(zip(keys, values)):
        scatter_kv_layer(k[0].transpose(0, 1), page_ids, pool_k, tok_offset, layer * n_heads)
        scatter_kv_layer(v[0].transpose(0, 1), page_ids, pool_v, tok_offset, layer * n_heads)
    return True


def install(monkeypatch) -> None:
    """Point ``pageforge.cache`` at the stand-ins."""
    import pageforge.cache as cache

    for fn in (gather_kv, scatter_kv_layer, scatter_kv_layers_fused):
        monkeypatch.setattr(cache, fn.__name__, fn)
