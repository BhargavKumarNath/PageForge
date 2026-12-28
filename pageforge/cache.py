"""PagedKVCache: a transformers ``DynamicCache`` backed by pool pages.

Drop-in for ``past_key_values``. One instance holds one sequence (batch size
1); many instances share one ``PagedPool``.

Per forward pass (prefill or one decode step) with ``T`` new tokens:

* layer 0's ``update`` opens a step: it reserves pages for ``len + T`` tokens
  (Rust allocator) and, if there is history, gathers every layer's past K and
  V out of the pages: two kernel calls in total, one for K and one for V;
* each layer's ``update`` returns ``cat(past, new)`` exactly as
  ``DynamicCache`` would, so attention sees identical tensors;
* the last layer's ``update`` writes all layers' new tokens into the pages
  with one launch and commits the step. With ``fused_scatter=False`` each
  layer writes its own tokens instead (two kernel calls per layer).

The sequence length advances only when a step commits. If a forward pass dies
between layers, the next one starts from the last committed length.

Between steps the only KV storage the sequence holds is its pages. The
gathered history is a per-step scratch tensor, released when the step ends.
"""

from __future__ import annotations

import contextlib
import weakref
from collections.abc import Iterator
from dataclasses import dataclass, field

import torch
from transformers.cache_utils import Cache, DynamicCache, DynamicLayer

from pageforge.kernels import gather_kv, scatter_kv_layer, scatter_kv_layers_fused
from pageforge.pool import PagedPool


@dataclass
class _Step:
    """One forward pass in progress."""

    past_len: int
    n_new: int
    pages: torch.Tensor
    past_k: torch.Tensor | None = None  # (past_len, n_cols, head_dim)
    past_v: torch.Tensor | None = None
    next_layer: int = 0
    pending: list[tuple[torch.Tensor, torch.Tensor]] = field(default_factory=list)


class PagedLayer(DynamicLayer):
    """One attention layer's view of a PagedKVCache."""

    is_croppable = False

    def __init__(self, owner: PagedKVCache, layer_idx: int) -> None:
        super().__init__()
        # Weak, so that dropping the cache frees it (and its pages) at once rather than at the next GC cycle.
        self._owner = weakref.ref(owner)
        self._layer_idx = layer_idx

    @property
    def _cache(self) -> PagedKVCache:
        owner = self._owner()
        if owner is None:
            raise RuntimeError("the PagedKVCache that owns this layer is gone")
        return owner

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        self.dtype, self.device = key_states.dtype, key_states.device
        self.is_initialized = True

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs):
        # key_states, value_states: (1, n_heads, T, head_dim)
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        return self._cache._layer_update(self._layer_idx, key_states, value_states)

    def get_seq_length(self) -> int:
        return self._cache._length

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        return self.get_seq_length() + query_length, 0

    def crop(self, tokens_to_remove: int) -> None:  # pragma: no cover - explicit unsupported path
        raise NotImplementedError("PagedKVCache does not support crop()")

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:  # pragma: no cover
        raise NotImplementedError("PagedKVCache does not support beam search")

    def reset(self) -> None:  # pragma: no cover
        raise NotImplementedError("use PagedKVCache.free() and a new cache instead")


def _release(pool: PagedPool, seq_id: int) -> list[int]:
    try:
        return pool.free_seq(seq_id)
    except KeyError:  # never allocated (no forward pass ran)
        return []


class PagedKVCache(DynamicCache):
    """KV-cache for one sequence whose storage is pages in a shared pool.

    Either pass an existing ``pool`` (shared across sequences) or ``n_pages``
    plus a model ``config`` to create a private one. The pool assigns the
    sequence id. Pages go back to the pool on ``free()`` or when the cache is
    garbage collected.
    """

    def __init__(
        self,
        pool: PagedPool | None = None,
        *,
        n_pages: int | None = None,
        page_size: int = 16,
        config=None,
        fused_scatter: bool = True,
    ) -> None:
        if pool is None:
            if n_pages is None or config is None:
                raise ValueError("pass a PagedPool, or n_pages and the model config")
            pool = PagedPool.for_model(config, n_pages, page_size)
        self.pool = pool
        self.seq_id = pool.new_seq_id()
        self.fused_scatter = fused_scatter
        self._length = 0  # committed tokens
        self._step: _Step | None = None
        self._hold_commit = False
        self._finalizer = weakref.finalize(self, _release, pool, self.seq_id)
        self._finalizer.atexit = False
        layers = [PagedLayer(self, i) for i in range(pool.geometry.n_layers)]
        Cache.__init__(self, layers=layers)

    # -- steps ----------------------------------------------------------------

    @contextlib.contextmanager
    def step(self) -> Iterator[None]:
        """Make one forward pass all-or-nothing, including the part after the last cache update.

        On its own the cache commits when the last layer updates it, because it cannot see what the model does
        next. A failure after that point (last attention block, final norm, ``lm_head``) would leave the tokens
        committed. Inside ``with cache.step():`` the commit waits for a clean exit, so the pass can be retried.
        """
        self._hold_commit = True
        try:
            yield
        except BaseException:
            self._abort()
            raise
        else:
            self._commit_if_complete()
        finally:
            self._hold_commit = False

    def _begin(self, n_new: int) -> _Step:
        self._commit_if_complete()  # a second forward inside one `with cache.step()`
        self._abort()  # the previous forward died part-way
        past_len = self._length
        self.pool.ensure_capacity(self.seq_id, past_len + n_new)
        pages = torch.tensor(self.pool.page_ids(self.seq_id), dtype=torch.int32, device=self.pool.device)
        step = _Step(past_len, n_new, pages)
        if past_len > 0:
            step.past_k = gather_kv(self.pool.pool_k, pages, past_len)
            step.past_v = gather_kv(self.pool.pool_v, pages, past_len)
        self._step = step
        return step

    def _commit_if_complete(self) -> None:
        step = self._step
        if step is not None and step.next_layer == self.pool.geometry.n_layers:
            self._length = step.past_len + step.n_new
            self._step = None

    def _abort(self) -> None:
        # Tokens an aborted step wrote sit past the committed length, so the next step overwrites them.
        self._step = None

    def _layer_update(
        self, layer_idx: int, key_states: torch.Tensor, value_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._freed:
            raise RuntimeError(f"sequence {self.seq_id} was freed; create a new cache")
        g = self.pool.geometry
        batch, n_heads, n_new, head_dim = key_states.shape
        if batch != 1:
            raise ValueError(f"PagedKVCache holds one sequence; got batch size {batch}")
        if (n_heads, head_dim) != (g.n_heads, g.head_dim) or key_states.dtype != self.pool.dtype:
            raise ValueError(
                f"key_states {tuple(key_states.shape)} {key_states.dtype} do not match the pool "
                f"({g.n_heads} heads x {g.head_dim}, {self.pool.dtype})"
            )

        step = self._begin(n_new) if layer_idx == 0 else self._step
        if step is None or step.next_layer != layer_idx or step.n_new != n_new:
            raise RuntimeError(f"layer {layer_idx} updated out of order; a forward pass must start at layer 0")

        head_offset = layer_idx * g.n_heads
        if self.fused_scatter:
            step.pending.append((key_states, value_states))
            if layer_idx == g.n_layers - 1:
                self._flush(step)
        else:
            self._scatter_layer(step, layer_idx, key_states, value_states)

        keys, values = key_states, value_states
        if step.past_k is not None and step.past_v is not None:
            cols = slice(head_offset, head_offset + g.n_heads)
            # (len, H, D) -> (1, H, len, D)
            keys = torch.cat([step.past_k[:, cols].permute(1, 0, 2).unsqueeze(0), key_states], dim=-2)
            values = torch.cat([step.past_v[:, cols].permute(1, 0, 2).unsqueeze(0), value_states], dim=-2)

        step.next_layer += 1
        if step.next_layer == g.n_layers:
            step.past_k = step.past_v = None  # release the per-step scratch
            if not self._hold_commit:
                self._commit_if_complete()
        return keys, values

    def _scatter_layer(self, step: _Step, layer_idx: int, k: torch.Tensor, v: torch.Tensor) -> None:
        # (1, H, T, D) -> (T, H, D), the pool's row layout for one layer.
        head_offset = layer_idx * self.pool.geometry.n_heads
        for x, pool in ((k, self.pool.pool_k), (v, self.pool.pool_v)):
            scatter_kv_layer(x[0].transpose(0, 1).contiguous(), step.pages, pool, step.past_len, head_offset)

    def _flush(self, step: _Step) -> None:
        """Scatter all layers' new tokens at once, or layer by layer if the fused kernel declines."""
        pending, step.pending = step.pending, []
        keys, values = [k for k, _ in pending], [v for _, v in pending]
        if not scatter_kv_layers_fused(
            keys, values, step.pages, self.pool.pool_k, self.pool.pool_v, step.past_len
        ):
            for layer_idx, (k, v) in enumerate(pending):
                self._scatter_layer(step, layer_idx, k, v)

    # -- lifecycle ------------------------------------------------------------

    @property
    def _freed(self) -> bool:
        return not self._finalizer.alive

    def free(self) -> list[int]:
        """Return this sequence's pages to the pool. Idempotent."""
        self._abort()
        return self._finalizer() or []

    @property
    def page_ids(self) -> list[int]:
        return self.pool.page_ids(self.seq_id)

    @property
    def batch_size(self) -> int:
        return 1
