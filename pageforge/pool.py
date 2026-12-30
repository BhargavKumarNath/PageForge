"""A shared pool of KV-cache pages on the GPU, managed by the Rust allocator.

One pool serves many sequences. Each sequence owns a list of page ids (its
block table, kept in Rust); its tokens live in those pages, which need not be
contiguous or in order.

Tensors, one for K and one for V:

    pool_k, pool_v: (n_pages, page_size, n_layers * n_heads, head_dim)

All layers of a token sit in one row, so a decode step gathers every layer's
history with one kernel call per tensor instead of one per layer.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import torch

try:
    import _pageforge
except ImportError as exc:  # pragma: no cover - exercised only without the extension
    raise ImportError("Rust extension _pageforge is not built. Run: uv sync --extra cpu, or --extra cu13") from exc


@dataclass(frozen=True)
class KVGeometry:
    """Attention shape of the model the pool serves."""

    n_layers: int
    n_heads: int
    head_dim: int

    @classmethod
    def from_config(cls, config) -> KVGeometry:
        """Read geometry from a transformers config (GPT-2 or Llama-style names)."""
        text = config.get_text_config(decoder=True) if hasattr(config, "get_text_config") else config
        n_layers = getattr(text, "num_hidden_layers", None) or text.n_layer
        n_query_heads = getattr(text, "num_attention_heads", None) or text.n_head
        # Grouped-query attention caches only the KV heads.
        n_kv_heads = getattr(text, "num_key_value_heads", None) or n_query_heads
        hidden = getattr(text, "hidden_size", None) or text.n_embd
        head_dim = getattr(text, "head_dim", None) or hidden // n_query_heads
        return cls(int(n_layers), int(n_kv_heads), int(head_dim))

    @property
    def n_cols(self) -> int:
        return self.n_layers * self.n_heads


GPT2_SMALL = KVGeometry(n_layers=12, n_heads=12, head_dim=64)


class PagedPool:
    """Fixed-size page pool plus allocator. Memory is reserved once, up front."""

    def __init__(
        self,
        n_pages: int,
        page_size: int = 16,
        geometry: KVGeometry = GPT2_SMALL,
        dtype: torch.dtype = torch.float16,
        device: torch.device | str = "cuda",
    ) -> None:
        self.geometry = geometry
        self.page_size = page_size
        self.dtype = dtype
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.allocator = _pageforge.PageForge(n_pages, page_size)
        shape = (n_pages, page_size, geometry.n_cols, geometry.head_dim)
        self.pool_k = torch.empty(shape, dtype=dtype, device=self.device)
        self.pool_v = torch.empty(shape, dtype=dtype, device=self.device)
        self._open_steps: dict[int, int] = {}  # sequence -> step
        self._in_flight: deque[tuple[int, torch.cuda.Event]] = deque()  # fences the GPU may not have passed

    @classmethod
    def for_model(cls, config, n_pages: int, page_size: int = 16, **kwargs) -> PagedPool:
        return cls(n_pages, page_size, KVGeometry.from_config(config), **kwargs)

    # -- sequences and steps ------------------------------------------------
    #
    # The core also supports queueing a step before the previous one finishes. Here each step is submitted and closed
    # in one go, once its forward pass has queued all its work. All work must be on torch's current stream: a fence is
    # an event recorded there.

    def new_seq_id(self) -> int:
        return self.allocator.create_seq()

    def reserve(self, seq_id: int, n_new: int) -> list[int]:
        """Open a step that adds ``n_new`` tokens to ``seq_id``, and return the pages it reads and writes.

        If the pool is full this waits for the GPU to finish with freed pages, and raises MemoryError if that is not
        enough. Nothing changes in that case.
        """
        self._retire()
        while True:
            try:
                plan = self.allocator.reserve([(seq_id, n_new)])
            except MemoryError:
                if not self.quarantined_pages():
                    raise
                self._in_flight[0][1].synchronize()
                self._retire()
            else:
                self._open_steps[seq_id] = plan.step
                return plan.seqs[0][3]

    def close_step(self, seq_id: int, commit: bool) -> None:
        """End the open step of ``seq_id``, if any. Without ``commit`` the sequence is as it was before ``reserve``."""
        step = self._open_steps.pop(seq_id, None)
        if step is None:
            return
        # An aborted step may have queued work too, so it needs a fence as well.
        fence = self.allocator.submit(step)
        if self.device.type == "cuda":
            self._in_flight.append((fence, torch.cuda.current_stream(self.device).record_event()))
        else:
            self.allocator.retire(fence)  # CPU work is finished when the call returns
        (self.allocator.commit if commit else self.allocator.abort)(step)

    def free_seq(self, seq_id: int) -> list[int]:
        """Drop a sequence and return its pages. They are reused once the GPU has finished with them."""
        self.close_step(seq_id, commit=False)
        return self.allocator.free_seq(seq_id)

    def _retire(self) -> None:
        while self._in_flight and self._in_flight[0][1].query():
            self.allocator.retire(self._in_flight.popleft()[0])

    def page_ids(self, seq_id: int) -> list[int]:
        """Pages holding the committed tokens of ``seq_id``."""
        return self.allocator.pages_for(seq_id)

    def page_table(self, pages: list[int]) -> torch.Tensor:
        """``pages`` as the int32 device tensor the kernels index with."""
        return torch.tensor(pages, dtype=torch.int32, device=self.device)

    # -- accounting -------------------------------------------------------

    @property
    def n_pages(self) -> int:
        return self.allocator.total_pages()

    def free_pages(self) -> int:
        """Pages no sequence holds. ``reserve`` can use all of them, if need be after waiting for the GPU."""
        return self.allocator.free_pages() + self.allocator.quarantined_pages()

    def quarantined_pages(self) -> int:
        """Pages no sequence holds that the GPU may still be using."""
        return self.allocator.quarantined_pages()

    def used_pages(self) -> int:
        return self.allocator.used_pages()

    @property
    def bytes_per_page(self) -> int:
        """K + V bytes for one page across all layers."""
        g = self.geometry
        return 2 * self.page_size * g.n_cols * g.head_dim * torch.finfo(self.dtype).bits // 8

    @property
    def reserved_bytes(self) -> int:
        return self.pool_k.numel() * self.pool_k.element_size() * 2

    def used_bytes(self) -> int:
        """Bytes of the pool held by live sequences."""
        return self.used_pages() * self.bytes_per_page

    def __repr__(self) -> str:
        return (
            f"PagedPool(n_pages={self.n_pages}, page_size={self.page_size}, {self.geometry}, "
            f"free={self.free_pages()}, reserved={self.reserved_bytes / 1e6:.1f} MB)"
        )
