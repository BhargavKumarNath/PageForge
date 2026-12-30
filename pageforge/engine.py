"""Continuous batching over a paged KV pool, for transformers models.

The Rust scheduler decides what runs next. This file runs it: decode steps read pages in place through
``Backend.decode``, one CUDA graph per batch size; prompts go through PyTorch's SDPA in chunks, with one layer of dense
scratch. Models are used as they are, through transformers' attention interface.

One thread calls ``step``. Other threads may call ``add`` and ``cancel``: every scheduler call holds the GIL.
"""

from __future__ import annotations

import contextlib
import struct
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from _pageforge import Scheduler
from transformers.modeling_utils import AttentionInterface

from pageforge.backend import Backend, CudaBackend, Geometry, HostBackend

MAX_TOP_K = 64


@dataclass(frozen=True)
class Sampling:
    """Greedy unless ``temperature`` is above 0. The same seed gives the same tokens, whatever else is running."""

    temperature: float = 0.0
    top_k: int = 50
    seed: int = 0

    def __post_init__(self) -> None:
        if not 0 <= self.temperature < float("inf") or not 1 <= self.top_k <= MAX_TOP_K:
            raise ValueError(f"need temperature >= 0 and top_k in 1..{MAX_TOP_K}, got {self}")

    def uniform(self, position: int) -> float:
        """In [0, 1), exact in fp32. SplitMix64 of the seed and the position of the token."""
        x = (self.seed * 0x9E3779B97F4A7C15 + position + 1) * 0xBF58476D1CE4E5B9 % 2**64
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9 % 2**64
        x = (x ^ (x >> 27)) * 0x94D049BB133111EB % 2**64
        return ((x ^ (x >> 31)) >> 40) / 2**24


GREEDY = Sampling()


@dataclass(frozen=True)
class Completion:
    request: int
    tokens: list[int]
    """What was generated, including the stop token."""
    failed: bool = False
    """The kernel found a stale block table entry. ``tokens`` is what was generated before that."""


@dataclass
class _Prefill:
    slot: int
    start: int


_engine: Engine | None = None  # the one whose step is running


def _attention(module, query, key, value, attention_mask, scaling=None, **kwargs):
    if _engine is None:
        raise RuntimeError(
            "this model belongs to a PageForge engine; use model.set_attn_implementation() to get it back"
        )
    return _engine._attend(module.layer_idx, query, key, value, scaling or query.shape[-1] ** -0.5), None


# No mask function goes with it, so transformers passes no mask. Neither path needs one.
AttentionInterface.register("pageforge", _attention)


class Engine:
    """Generates tokens for many requests at once, on ``pages`` pages of KV.

    ``slots``: most requests that hold pages at a time, and the largest decode batch. ``max_tokens``: longest request,
    prompt and output together. ``chunk``: most prompt tokens per step. ``reserve``: free pages to leave per running
    request when another one starts. ``swap_bytes``: host memory for preempted requests.

    ``exact`` makes the result of a request independent of the load: it is always computed in the same pieces and at the
    same batch size, and by the kernel build whose bits the CPU can check. That costs prefix sharing below the size of a
    chunk, speed at small batches, and on models with many query heads per KV head much of the kernel's speed.

    ``cost`` skips the calibration and sets the costs of copying a page, prefilling a token and decoding one.
    ``poison`` fills new pages with NaN.
    """

    def __init__(
        self,
        model,
        pages: int,
        *,
        slots: int = 32,
        max_tokens: int = 2048,
        chunk: int = 512,
        page_size: int = 16,
        reserve: int = 1,
        exact: bool = False,
        swap_bytes: int = 0,
        cost: tuple[int, int, int] | None = None,
        graphs: bool | None = None,
        poison: bool = False,
        backend: type[Backend] | None = None,
    ) -> None:
        limit = getattr(model.config.get_text_config(), "max_position_embeddings", max_tokens)
        if max_tokens > limit:
            raise ValueError(f"max_tokens is {max_tokens}, but the model stops at {limit}")
        self.model = model.eval()
        g = self.geometry = Geometry.for_model(model.config, pages, page_size, model.dtype)
        make = backend or (CudaBackend if model.device.type == "cuda" else HostBackend)
        max_pages = -(-max_tokens // page_size)
        self.backend = make(g, slots, max_pages, fast=not exact)
        self.scheduler = Scheduler(
            pages=pages,
            page_size=page_size,
            slots=slots,
            max_tokens=max_tokens,
            chunk=chunk,
            reserve=reserve,
            exact=exact,
            swap_pages=swap_bytes // g.page_bytes,
        )
        self.exact, self.poison, self.chunk = exact, poison, chunk
        self.graphs = model.device.type == "cuda" if graphs is None else graphs
        self._sizes = [slots] if exact else sorted({min(2**i, slots) for i in range(slots.bit_length() + 1)})
        self._graphs: dict[tuple[int, bool], torch.cuda.CUDAGraph] = {}
        self._graph_memory = torch.cuda.graph_pool_handle() if self.graphs else None
        self._next = torch.zeros(slots, dtype=torch.int32, device=self.backend.device)
        self._k, self._v = torch.zeros(
            (2, g.heads, max_pages * page_size, g.dim), dtype=g.dtype, device=self.backend.device
        )
        self._prefilling: _Prefill | None = None
        self._sampling: dict[int, Sampling] = {}
        self._copies: dict[int, list[torch.Tensor]] = {}  # KV of swapped requests
        self._sent = {self.backend.offset["rows"] + i: -1 for i in range(slots)}  # what `state` holds, where we know it
        self._generation: dict[int, int] = {}  # of each page when it was last handed out
        self._faults: set[int] = set()  # fault words to clear
        model.set_attn_implementation("pageforge")
        if cost is not None or swap_bytes:
            self.scheduler.set_cost(*(cost or self.calibrate()))

    # -- requests -------------------------------------------------------------------------------------------------

    def add(self, prompt, max_new: int, *, stop=(), sampling: Sampling = GREEDY) -> int:
        """Queue a request for up to ``max_new`` tokens, or up to a token in ``stop``. Returns its id."""
        request = self.scheduler.add([int(t) for t in prompt], max_new, [int(t) for t in stop])
        self._sampling[request] = sampling
        return request

    def cancel(self, request: int) -> bool:
        """Forget a request. False if it is not known, or finished."""
        self._sampling.pop(request, None)
        self._copies.pop(request, None)
        return self.scheduler.cancel(request)

    def generate(self, prompts, max_new: int, *, stop=(), sampling: Sampling = GREEDY) -> list[Completion]:
        """Run these prompts to the end. Results come in the order of the prompts."""
        ids = [self.add(p, max_new, stop=stop, sampling=sampling) for p in prompts]
        done: dict[int, Completion] = {}
        while not done.keys() >= set(ids):
            done |= {c.request: c for c in self.step()}
        return [done[i] for i in ids]

    # -- steps ----------------------------------------------------------------------------------------------------

    @torch.inference_mode()
    def step(self) -> list[Completion]:
        """Run one step: a decode batch, a chunk of a prompt, or a swap. Returns the requests that ended with it.

        If it raises, for example because the GPU is out of memory, every request is as it was before the step.
        """
        work = self.scheduler.next()
        if work == "wait":  # for a fence, left behind by a step that failed
            self.backend.wait()
            self.scheduler.retire(self.scheduler.issued_fence())
            work = self.scheduler.next()
        if work is None:
            return []
        if work == "wait":
            raise RuntimeError("the scheduler waits for a step that nobody runs")
        fence = None
        try:
            result = getattr(self, f"_{work.kind}")(work, self._new_entries(work))
            fence = self.scheduler.submit(work.step)
            tokens, faults = ([], []) if result is None else result.view(2, -1).tolist()
        except BaseException:
            if fence is None:  # part of it may be queued, so its pages must wait for that part
                self.scheduler.submit(work.step)
            self.scheduler.abort(work.step)
            self._sent.clear()
            first = self.backend.offset["faults"]
            self._faults.update(range(first, first + self.backend.slots))
            if work.kind in ("swap_out", "swap_in"):  # the scheduler computes the request again
                self._copies.pop(work.rows[0][0], None)
            raise
        if result is None:
            self.backend.wait()
        self.scheduler.retire(fence)
        if work.kind == "swap_in":
            del self._copies[work.rows[0][0]]
        faulted = [i for i, fault in enumerate(faults) if fault]
        ended = self.scheduler.commit(work.step, tokens, faulted)
        for request, *_ in ended:
            del self._sampling[request]
        return [Completion(*e) for e in ended]

    def _new_entries(self, work) -> dict[int, int]:
        """Changes to the block tables. Whole pages are copied here: that does not go through the tables."""
        at, changes = self.backend.offset, {}
        fresh = set()
        for slot, index, page, generation in work.entries:
            entry = at["tables"] + (slot * self.backend.max_pages + index) * 2
            changes |= {entry: page, entry + 1: generation}
            changes[at["gens"] + page] = generation
            if self._generation.get(page) != generation:
                self._generation[page] = generation
                fresh.add(page)
        for word in self._faults:
            changes[word] = 0
            self._sent.pop(word, None)  # the kernel wrote to it
        self._faults.clear()
        if self.poison:
            self.backend.poison(sorted(fresh))
        if work.copies:
            self.backend.copy_pages(*map(list, zip(*work.copies)))
        return changes

    def _send(self, changes: dict[int, int]) -> None:
        """Upload what the device does not know yet."""
        changes = {word: _int32(value) for word, value in changes.items()}
        self.backend.update({word: v for word, v in changes.items() if self._sent.get(word) != v})
        self._sent |= changes

    def _decode(self, work, changes: dict[int, int]) -> torch.Tensor:
        at, n = self.backend.offset, len(work.rows)
        size = next(s for s in self._sizes if s >= n)
        changes |= {at["rows"] + row: -1 for row in range(n, size)}
        sampled = False
        for row, ((request, slot, start, _, _), token) in enumerate(zip(work.rows, work.tokens)):
            changes |= {at["rows"] + row: slot, at["lens"] + slot: start, at["tokens"] + row: token}
            sampled |= self._set_sampling(changes, row, request, start + 1)
        self._send(changes)
        self._run_decode(size, sampled)
        return self._read(n, at["faults"])

    def _prefill(self, work, changes: dict[int, int]) -> torch.Tensor:
        ((request, slot, start, n, sample),) = work.rows
        sampled = sample and self._set_sampling(changes, 0, request, start + n)
        self._send(changes)
        self._run_prefill(slot, start, work.tokens, sampled)
        return self._read(1, self.backend.offset["faults"] + slot)

    def _swap_out(self, work, changes: dict[int, int]) -> None:
        self._send(changes)
        self._copies[work.rows[0][0]] = self.backend.read_pages(work.pages(0))

    def _swap_in(self, work, changes: dict[int, int]) -> None:
        self._send(changes)
        self.backend.write_pages(work.pages(0), self._copies[work.rows[0][0]])

    def _set_sampling(self, changes: dict[int, int], row: int, request: int, position: int) -> bool:
        how, at = self._sampling[request], self.backend.offset
        changes[at["temperature"] + row] = _float_bits(how.temperature)
        if not how.temperature:
            return False
        changes |= {at["uniform"] + row: _float_bits(how.uniform(position)), at["top_k"] + row: how.top_k}
        return True

    def _read(self, n: int, first_fault: int) -> torch.Tensor:
        """Next tokens and fault words of ``n`` rows, in one transfer."""
        result = torch.cat((self._next[:n], self.backend.state[first_fault : first_fault + n])).cpu()
        self._faults.update(first_fault + i for i in range(n) if result[n + i])
        return result

    # -- the model ------------------------------------------------------------------------------------------------

    def _run_decode(self, size: int, sampled: bool) -> None:
        if not self.graphs:
            return self._decode_body(size, sampled)
        graph = self._graphs.get((size, sampled))
        if graph is None:
            self._decode_body(size, sampled)  # compiles kernels and fills caches outside the capture
            graph = self._graphs[size, sampled] = self._capture(size, sampled)
        graph.replay()
        self.backend.work["replays"] += 1

    def _capture(self, size: int, sampled: bool) -> torch.cuda.CUDAGraph:
        graph, stream = torch.cuda.CUDAGraph(), torch.cuda.current_stream()
        try:
            with torch.cuda.graph(graph, pool=self._graph_memory):
                self._decode_body(size, sampled)
        except BaseException:
            # When CUDA has given up the capture, torch raises before it puts its stream back. The error also stays
            # behind for the next kernel launch to report, so launch one that does nothing.
            torch.cuda.set_stream(stream)
            with contextlib.suppress(RuntimeError):
                self._next.add_(0)
            raise
        return graph

    def _decode_body(self, size: int, sampled: bool) -> None:
        view = self.backend.view
        position = view["lens"][view["rows"][:size].clamp(min=0)]
        self._forward(view["tokens"][:size, None], position[:, None], sampled)

    def _run_prefill(self, slot: int, start: int, tokens: list[int], sampled: bool) -> None:
        ids = torch.tensor([tokens, range(start, start + len(tokens))], dtype=torch.int32)
        ids = self.backend._to_device(ids)
        self._prefilling = _Prefill(slot, start)
        try:
            self._forward(ids[:1], ids[1:], sampled)
        finally:
            self._prefilling = None

    def _forward(self, tokens: torch.Tensor, positions: torch.Tensor, sampled: bool) -> None:
        global _engine
        _engine, before = self, _engine
        try:
            out = self.model(input_ids=tokens, position_ids=positions, use_cache=False, logits_to_keep=1)
        finally:
            _engine = before
        self._next[: tokens.shape[0]] = self._choose(out.logits[:, -1], sampled)

    def _choose(self, logits: torch.Tensor, sampled: bool) -> torch.Tensor:
        best = logits.argmax(-1)
        if not sampled:
            return best
        n, view = logits.shape[0], self.backend.view
        temperature, uniform = (view[name][:n].view(torch.float32) for name in ("temperature", "uniform"))
        scores, tokens = logits.float().topk(min(MAX_TOP_K, logits.shape[-1]), dim=-1)
        p = (scores / temperature.clamp(min=1e-5)[:, None]).softmax(-1)
        p = p * (torch.arange(p.shape[-1], device=p.device) < view["top_k"][:n, None])
        total = p.cumsum(-1)
        pick = (total <= uniform[:, None] * total[:, -1:]).sum(-1, keepdim=True).clamp(max=p.shape[-1] - 1)
        return torch.where(temperature > 0, tokens.gather(-1, pick)[:, 0], best)

    def _attend(self, layer: int, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
        """``q``: (batch, query heads, tokens, dim); ``k``, ``v``: with KV heads. Returns (batch, tokens, heads, dim)"""
        if self._prefilling is None:
            q, k, v = (x[:, :, 0].contiguous() for x in (q, k, v))
            return self.backend.decode(layer, q, k, v, scale)[:, None]
        slot, start = self._prefilling.slot, self._prefilling.start
        n = q.shape[2]
        end = start + n
        if start:
            self.backend.copy(layer, slot, 0, self._k[:, :start], self._v[:, :start], to_pool=False)
        self._k[:, start:end], self._v[:, start:end] = k[0], v[0]
        self.backend.copy(layer, slot, start, self._k[:, start:end], self._v[:, start:end], to_pool=True)
        k, v = (x[None, :, :end].repeat_interleave(self.geometry.group, 1) for x in (self._k, self._v))
        mask = torch.ones(n, end, dtype=torch.bool, device=q.device).tril(start) if start else None
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None and n > 1, scale=scale)
        return out.transpose(1, 2)

    # -- start-up -------------------------------------------------------------------------------------------------

    @torch.inference_mode()
    def warm_up(self, *, sampled: bool = False) -> None:
        """Capture the graphs of all batch sizes now rather than when they are first needed."""
        self._need_idle()
        self._send({self.backend.offset["rows"] + row: -1 for row in range(self.backend.slots)})
        for size in reversed(self._sizes):  # the largest first, so that the others fit into its memory
            self._run_decode(size, sampled)
        self.backend.wait()

    @torch.inference_mode()
    def calibrate(self) -> tuple[int, int, int]:
        """Nanoseconds to copy a page to or from the host, to prefill a token and to decode one."""
        self._need_idle()
        self.scheduler.drop_cache()
        g, at = self.geometry, self.backend.offset
        n = min(self.chunk, g.pages * g.page_size, self.backend.max_pages * g.page_size)
        pages = list(range(-(-n // g.page_size)))
        table = {}
        for i in pages:
            entry = at["tables"] + i * 2
            table |= {entry: i, entry + 1: self._generation.get(i, 0)}
        self._send(table | {at["lens"]: n - 1} | {at["rows"] + row: 0 for row in range(self.backend.slots)})

        def seconds(run) -> float:
            times = []
            for _ in range(4):
                self.backend.wait()
                start = time.perf_counter()
                run()
                self.backend.wait()
                times.append(time.perf_counter() - start)
            return sorted(times[1:])[1]  # median, without the first one

        copy = seconds(lambda: self.backend.write_pages(pages, self.backend.read_pages(pages))) / 2 / len(pages)
        prefill = seconds(lambda: self._run_prefill(0, 0, [0] * n, False)) / n
        decode = seconds(lambda: self._run_decode(self._sizes[-1], False)) / self._sizes[-1]
        self._send(dict.fromkeys(table, -1))
        return tuple(max(1, round(s * 1e9)) for s in (copy, prefill, decode))

    def _need_idle(self) -> None:
        if self.scheduler.queue() != (0, 0):
            raise RuntimeError("only while no request is known")


def _int32(x: int) -> int:
    return x - 2**32 if x >= 2**31 else x


def _float_bits(x: float) -> int:
    return struct.unpack("<i", struct.pack("<f", x))[0]
