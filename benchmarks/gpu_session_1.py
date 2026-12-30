"""GPU session 1: the measurements Phase 2 needs from the RTX 4070.

    uv run --locked --extra cu13 python benchmarks/gpu_session_1.py

About 12 minutes and 4.5 GB of device memory (modelled). Questions, methods and decision rules were fixed in advance
in GPU_SESSION_1_PROTOCOL.md. ``--only profile,graph`` runs a subset, into its own file.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import gc
import hashlib
import statistics
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, DynamicCache

sys.path.insert(0, str(Path(__file__).parent))
import gpu_record  # noqa: E402
import layout_kernels  # noqa: E402

import pageforge.cache as cache_module  # noqa: E402
from pageforge.cache import PagedKVCache  # noqa: E402
from pageforge.kernels import gather_kv, scatter_kv_layers_fused  # noqa: E402
from pageforge.pool import PagedPool  # noqa: E402

DEVICE = "cuda"
MEMORY_CAP = 6.5e9
GPT2, TINYLLAMA, QWEN3 = "gpt2", "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "Qwen/Qwen3-0.6B"
THERMAL = 0x08 | 0x20 | 0x40  # HW slowdown, SW thermal slowdown, HW thermal slowdown


# -- environment ----------------------------------------------------------------------------------------------------


class Telemetry:
    """Samples clocks, temperature, power and throttle reasons at a fixed interval through one nvidia-smi process."""

    FIELDS = (
        "clocks.sm",
        "clocks.mem",
        "temperature.gpu",
        "power.draw",
        "utilization.gpu",
        "memory.used",
        "pstate",
        "clocks_event_reasons.active",
    )

    def __init__(self, interval_ms: int = 1000) -> None:
        self.samples: list[dict] = []
        self.start = time.monotonic()
        query = f"--query-gpu={','.join(self.FIELDS)}"
        cmd = ["nvidia-smi", "-i", "0", query, "--format=csv,noheader,nounits", "-lms", str(interval_ms)]
        try:
            self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except OSError:
            self.proc = None
            return
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        assert self.proc is not None and self.proc.stdout is not None
        for line in self.proc.stdout:
            values = [v.strip() for v in line.split(",")]
            if len(values) == len(self.FIELDS):
                self.samples.append({"t": round(time.monotonic() - self.start, 2)} | dict(zip(self.FIELDS, values)))

    def stop(self) -> None:
        if self.proc is not None:
            self.proc.terminate()


def throttled_fraction(samples: list[dict]) -> float | None:
    """Share of samples with a thermal slowdown bit set, or None if the driver does not report reasons."""
    bits = []
    for s in samples:
        with contextlib.suppress(ValueError):
            bits.append(int(s["clocks_event_reasons.active"], 16))
    return sum(bool(b & THERMAL) for b in bits) / len(bits) if bits else None


# -- timing helpers -------------------------------------------------------------------------------------------------


def make_event():
    return torch.cuda.Event(enable_timing=True)


def synchronize() -> None:
    torch.cuda.synchronize()


def release_memory() -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def peak_mb() -> float:
    return torch.cuda.max_memory_allocated() / 1e6


def median(xs: list[float]) -> float:
    return statistics.median(xs)


def load(name: str, dtype: torch.dtype):
    return AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(DEVICE).eval()


def random_prompt(model, n: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(0)
    return torch.randint(0, model.config.vocab_size, (1, n), generator=generator).to(DEVICE)


def make_pool(model, tokens: int) -> PagedPool:
    pages = -(-tokens // 16) + 2
    return PagedPool.for_model(model.config, pages, 16, dtype=model.dtype, device=DEVICE)


def forward(model, x: torch.Tensor, cache) -> torch.Tensor:
    return model(x, past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:, -1]


@torch.no_grad()
def decode_times(model, prompt: torch.Tensor, cache, warmup: int, steps: int) -> dict[str, list[float]]:
    """Prefill, then time each decode step: GPU timeline (CUDA events) and host wall clock up to completion."""
    x = forward(model, prompt, cache).argmax(-1, keepdim=True)
    synchronize()
    gpu, wall = [], []
    for i in range(warmup + steps):
        t0, t1 = make_event(), make_event()
        w0 = time.perf_counter()
        t0.record()
        x = forward(model, x, cache).argmax(-1, keepdim=True)
        t1.record()
        synchronize()
        if i >= warmup:
            wall.append((time.perf_counter() - w0) * 1e3)
            gpu.append(t0.elapsed_time(t1))
    return {"gpu_ms": gpu, "wall_ms": wall}


def rotated(names: list[str], trial: int) -> list[str]:
    return names[trial % len(names) :] + names[: trial % len(names)]


@torch.no_grad()
def max_logit_difference(model, prompt: torch.Tensor, cache, steps: int) -> float:
    """Greedy decode with both caches fed the same tokens. Zero means bit-identical logits."""
    reference, x, worst = DynamicCache(), prompt, 0.0
    for _ in range(steps):
        want, got = forward(model, x, reference), forward(model, x, cache)
        worst = max(worst, (want.float() - got.float()).abs().max().item())
        x = want.argmax(-1, keepdim=True)
    return worst


# -- 1. where the TinyLlama gap goes --------------------------------------------------------------------------------


@contextlib.contextmanager
def patched(target, **replacements):
    old = {name: getattr(target, name) for name in replacements}
    for name, value in replacements.items():
        setattr(target, name, value)
    try:
        yield
    finally:
        for name, value in old.items():
            setattr(target, name, value)


@contextlib.contextmanager
def ablation(name: str):
    """Remove one part of the paged step. ``no_gather`` and ``no_scatter`` make the logits wrong: timing only."""
    if name == "cached_table":
        upload, seen = PagedPool.page_table, {}

        def table(pool, pages):
            key = (id(pool), tuple(pages))
            if key not in seen:
                seen[key] = upload(pool, pages)
            return seen[key]

        with patched(PagedPool, page_table=table):
            yield
    elif name == "no_gather":
        scratch: dict[int, torch.Tensor] = {}

        def fake_gather(pool, pages, n):
            if id(pool) not in scratch:
                scratch[id(pool)] = torch.zeros((512, *pool.shape[2:]), dtype=pool.dtype, device=pool.device)
            return scratch[id(pool)][:n]

        with patched(cache_module, gather_kv=fake_gather):
            yield
    elif name == "contiguous_cat":
        # Hand `cat` a contiguous (1, H, len, D) past instead of a strided view of the all-layer scratch.
        real = torch.cat

        def cat(tensors, dim=0):
            return real([t.contiguous() for t in tensors], dim=dim)

        with patched(cache_module.torch, cat=cat):
            yield
    elif name == "no_scatter":
        with patched(cache_module, scatter_kv_layers_fused=lambda *_: True):
            yield
    else:
        yield


def host_costs(model, prompt, pool, warmup: int, steps: int) -> dict[str, float]:
    """Host milliseconds per step inside each part of the paged update (the parts are inside ``cache_update``)."""
    spent: dict[str, float] = {}

    def timed(name, fn):
        def wrapper(*args, **kwargs):
            t0 = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                spent[name] = spent.get(name, 0.0) + (time.perf_counter() - t0) * 1e3

        return wrapper

    with (
        patched(PagedPool, page_table=timed("table_upload", PagedPool.page_table)),
        patched(PagedKVCache, _layer_update=timed("cache_update", PagedKVCache._layer_update)),
        patched(
            cache_module,
            gather_kv=timed("gather", cache_module.gather_kv),
            scatter_kv_layers_fused=timed("scatter", cache_module.scatter_kv_layers_fused),
        ),
        torch.no_grad(),
    ):
        cache = PagedKVCache(pool)
        x = forward(model, prompt, cache).argmax(-1, keepdim=True)
        for i in range(warmup + steps):
            if i == warmup:
                synchronize()
                spent.clear()
            x = forward(model, x, cache).argmax(-1, keepdim=True)
            synchronize()
        cache.free()
    return {name: ms / steps for name, ms in spent.items()}


def summarise_gpu_events(events: list[tuple[str, float, float]], steps: int) -> dict:
    """``(name, start_us, end_us)`` of GPU activity -> time per kernel, launches and idle time, per step."""
    by_name: dict[str, list[float]] = {}
    for name, start, end in events:
        by_name.setdefault(name, []).append(end - start)
    busy, reach = 0.0, float("-inf")
    for _, start, end in sorted(events, key=lambda e: e[1]):
        busy += max(0.0, end - max(start, reach))
        reach = max(reach, end)
    span = max(e[2] for e in events) - min(e[1] for e in events) if events else 0.0
    top = sorted(by_name.items(), key=lambda kv: -sum(kv[1]))
    return {
        "launches_per_step": len(events) / steps,
        "gpu_busy_ms_per_step": busy / steps / 1e3,
        "gpu_idle_ms_per_step": (span - busy) / steps / 1e3,
        "by_name": {n: {"ms_per_step": sum(d) / steps / 1e3, "per_step": len(d) / steps} for n, d in top},
    }


def gpu_events(model, prompt, cache, warmup: int, steps: int) -> list[tuple[str, float, float]]:
    from torch.profiler import ProfilerActivity, profile

    with torch.no_grad():
        x = forward(model, prompt, cache).argmax(-1, keepdim=True)
        for _ in range(warmup):
            x = forward(model, x, cache).argmax(-1, keepdim=True)
        synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(steps):
                x = forward(model, x, cache).argmax(-1, keepdim=True)
            synchronize()
    return [(e.name, e.time_range.start, e.time_range.end) for e in prof.events() if e.device_type.name == "CUDA"]


def section_profile(trials=6, warmup=10, steps=60, profile_steps=20) -> dict:
    out = {"setup": {"trials": trials, "warmup": warmup, "steps": steps, "prompt_tokens": 12, "batch": 1}}
    ablations = ["cached_table", "no_gather", "contiguous_cat", "no_scatter"]
    for name, variants in ((GPT2, []), (TINYLLAMA, ablations)):
        release_memory()
        model = load(name, torch.float16)
        prompt = random_prompt(model, 12)
        pool = make_pool(model, 12 + warmup + steps + 1)
        raw: dict[str, list] = {v: [] for v in ["dynamic", "fused", *variants]}
        for trial in range(trials):
            for variant in rotated(list(raw), trial):
                cache = DynamicCache() if variant == "dynamic" else PagedKVCache(pool)
                with ablation(variant):
                    raw[variant].append(decode_times(model, prompt, cache, warmup, steps))
                del cache
        p50 = {v: statistics.fmean(median(t["gpu_ms"]) for t in runs) for v, runs in raw.items()}
        gap = p50["fused"] - p50["dynamic"]
        result = {
            "p50_ms_trial_mean": p50,
            "gap_ms": gap,
            "share_of_gap_removed": {v: (p50["fused"] - p50[v]) / gap for v in variants} if gap else {},
            "host_ms_per_step": host_costs(model, prompt, pool, warmup, steps),
            "profiler": {},
            "raw": raw,
        }
        for variant in ("dynamic", "fused"):
            cache = DynamicCache() if variant == "dynamic" else PagedKVCache(pool)
            events = gpu_events(model, prompt, cache, warmup, profile_steps)
            result["profiler"][variant] = summarise_gpu_events(events, profile_steps)
            del cache
        out[name] = result | {"peak_mb": peak_mb()}
        del model, pool
    return out


# -- 2. long contexts -----------------------------------------------------------------------------------------------


def section_contexts(trials=5, warmup=5, steps=30, parity_steps=8) -> dict:
    out: dict = {"setup": {"trials": trials, "warmup": warmup, "steps": steps, "batch": 1}}
    plans = ((QWEN3, torch.bfloat16, (1024, 2048, 4096)), (TINYLLAMA, torch.float16, (1024, 1900)))
    for name, dtype, contexts in plans:
        release_memory()
        model = load(name, dtype)
        out[name] = {"weights_mb": sum(p.numel() * p.element_size() for p in model.parameters()) / 1e6}
        for context in contexts:
            prompt = random_prompt(model, context)
            raw: dict[str, list] = {"dynamic": [], "fused": []}
            peaks = {}
            for trial in range(trials):
                for variant in rotated(list(raw), trial):
                    release_memory()
                    if variant == "dynamic":
                        cache, pool = DynamicCache(), None
                    else:
                        pool = make_pool(model, context + warmup + steps + 1)
                        cache = PagedKVCache(pool)
                    raw[variant].append(decode_times(model, prompt, cache, warmup, steps))
                    peaks[variant] = peak_mb()
                    del cache, pool
            pool = make_pool(model, context + parity_steps + 1)
            difference = max_logit_difference(model, prompt, PagedKVCache(pool), parity_steps)
            p50 = {v: statistics.fmean(median(t["gpu_ms"]) for t in runs) for v, runs in raw.items()}
            out[name][str(context)] = {
                "p50_ms_trial_mean": p50,
                "gap_ms": p50["fused"] - p50["dynamic"],
                "kv_mb": context * pool.bytes_per_page / pool.page_size / 1e6,
                "peak_mb": peaks,
                "max_abs_logit_diff": difference,
                "bit_identical": difference == 0.0,
                "raw": raw,
            }
            del pool
        del model
    return out


# -- 3. layouts -----------------------------------------------------------------------------------------------------

LAYOUT_GEOMETRY = {"layers": 28, "heads": 8, "group": 2, "dim": 128, "page_size": 16, "pages": 2048}
LAYOUT_CASES = ((32, 256), (32, 1024), (8, 4096), (1, 4096))


class LayoutBench:
    """One pool in one layout, filled from logical positions so both layouts hold the same sequences."""

    def __init__(self, slab: bool, geometry: dict) -> None:
        self.slab, self.g = slab, geometry
        g = geometry
        total = g["pages"] * g["page_size"]
        order = torch.randperm(g["pages"], generator=torch.Generator().manual_seed(1))
        self.order = order.to(torch.int32).to(DEVICE)
        shape = (
            (g["layers"], g["pages"], 2, g["heads"], g["page_size"], g["dim"])
            if slab
            else (2, g["pages"], g["page_size"], g["layers"] * g["heads"], g["dim"])
        )
        self.pool = torch.empty(shape, dtype=torch.bfloat16, device=DEVICE)
        self.kernels: dict = {}
        physical = self.order.long()
        for layer in range(g["layers"]):
            for kv in range(2):
                x = self.logical(layer, kv, total)
                x = x.view(g["pages"], g["page_size"], g["heads"], g["dim"])
                if slab:
                    self.pool[layer, physical, kv] = x.transpose(1, 2)
                else:
                    cols = slice(layer * g["heads"], (layer + 1) * g["heads"])
                    self.pool[kv, physical, :, cols] = x

    def logical(self, layer: int, kv: int, n: int) -> torch.Tensor:
        """K or V of one layer in logical token order: (n, heads, dim)."""
        generator = torch.Generator(DEVICE).manual_seed(1000 * layer + kv)
        g = self.g
        x = torch.randn((g["pages"] * g["page_size"], g["heads"], g["dim"]), generator=generator, device=DEVICE)
        return x.to(torch.bfloat16)[:n]

    def views(self) -> tuple[torch.Tensor, torch.Tensor]:
        return (self.pool, self.pool) if self.slab else (self.pool[0], self.pool[1])

    def inputs(self, batch: int, length: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        stride = -(-length // self.g["page_size"])
        tables = self.order[: batch * stride].contiguous()
        return tables, torch.full((batch,), length, dtype=torch.int32, device=DEVICE), stride

    def launch(self, name: str, max_len: int, batch: int, args: list) -> None:
        """Run ``name`` for every layer on torch's current stream."""
        import cupy as cp

        from pageforge.kernels.kv_cache import _as_cupy

        key = (name, max_len)
        if key not in self.kernels:
            flags = layout_kernels.options(slab=self.slab, max_len=max_len, **self.g)
            self.kernels[key] = cp.RawKernel(layout_kernels.SOURCE, name, options=flags)
        arrays = [_as_cupy(a) if isinstance(a, torch.Tensor) else cp.int32(a) for a in args]
        stream = cp.cuda.Stream.from_external(torch.cuda.current_stream())
        with stream:
            for layer in range(self.g["layers"]):
                grid, block = (batch * self.g["heads"],), (layout_kernels.THREADS,)
                self.kernels[key](grid, block, (*arrays, cp.int32(layer)))

    def read(self, batch: int, length: int, q: torch.Tensor, out: torch.Tensor) -> None:
        tables, lens, stride = self.inputs(batch, length)
        self.launch("decode_read", length, batch, [*self.views(), tables, lens, q, out, stride])

    def append(self, batch: int, length: int, src: torch.Tensor) -> None:
        tables, lens, stride = self.inputs(batch, length)
        self.launch("append_token", length, batch, [*self.views(), tables, lens, src, stride])

    def swap_out(self, length: int) -> None:
        """Copy one sequence out of the pool with the production gather kernel."""
        g, table = self.g, self.order[: -(-length // self.g["page_size"])]
        if self.slab:  # a page is contiguous within a layer, so each layer is one "token" per page
            for layer in range(g["layers"]):
                slab = self.pool[layer].view(g["pages"], 1, 2 * g["heads"] * g["page_size"], g["dim"])
                gather_kv(slab, table, table.numel())
        else:
            for kv in range(2):
                gather_kv(self.pool[kv], table, length)


def repeat_timed(fn, reps: int) -> list[float]:
    times = []
    fn()  # compile and warm up
    synchronize()
    for _ in range(reps):
        t0, t1 = make_event(), make_event()
        t0.record()
        fn()
        t1.record()
        synchronize()
        times.append(t0.elapsed_time(t1))
    return times


def reference_error(bench: LayoutBench, batch: int, length: int, q: torch.Tensor, out: torch.Tensor) -> float:
    """Largest relative error of the last layer's output against fp64 attention, over all (sequence, query) rows."""
    g, layer = bench.g, bench.g["layers"] - 1
    stride = -(-length // g["page_size"]) * g["page_size"]
    k, v = (bench.logical(layer, kv, batch * stride) for kv in range(2))
    worst = 0.0
    for b in range(batch):
        kb, vb = (x[b * stride : b * stride + length].double().transpose(0, 1) for x in (k, v))  # (H, L, D)
        w = (q[b].double() @ kb.transpose(1, 2) * g["dim"] ** -0.5).softmax(-1)
        want = w @ vb
        error = (out[b].double() - want).norm(dim=-1) / want.norm(dim=-1)
        worst = max(worst, error.max().item())
    return worst


def section_layouts(rounds=2, reps=20, geometry=None, cases=LAYOUT_CASES) -> dict:
    g = geometry or LAYOUT_GEOMETRY
    release_memory()
    names = {"token_major": False, "slab": True}
    raw = {n: {f"{b}x{length}": [] for b, length in cases} | {"append": [], "swap_out": []} for n in names}
    checks: dict = {n: {} for n in names}
    append_case, swap_length = cases[1], cases[-1][1]

    def measure(name: str, check: bool) -> None:  # a function, so one layout's pool is gone before the next is built
        bench = LayoutBench(names[name], g)
        for batch, length in cases:
            generator = torch.Generator(DEVICE).manual_seed(length)
            q = torch.randn((batch, g["heads"], g["group"], g["dim"]), generator=generator, device=DEVICE)
            out = torch.zeros_like(q)
            read = functools.partial(bench.read, batch, length, q, out)
            raw[name][f"{batch}x{length}"].append(repeat_timed(read, reps))
            if check:
                checks[name][f"{batch}x{length}"] = {
                    "sha256": hashlib.sha256(out.cpu().numpy().tobytes()).hexdigest(),
                    "max_relative_error": reference_error(bench, batch, length, q, out),
                }
        batch, length = append_case
        src = torch.zeros((batch, g["heads"], 2, g["dim"]), dtype=torch.bfloat16, device=DEVICE)
        raw[name]["append"].append(repeat_timed(functools.partial(bench.append, batch, length, src), reps))
        raw[name]["swap_out"].append(repeat_timed(functools.partial(bench.swap_out, swap_length), reps))

    for round_ in range(rounds):
        for name in rotated(list(names), round_):
            measure(name, check=round_ == 0)
            gc.collect()
            torch.cuda.empty_cache()
    p50 = {n: {c: median([x for r in runs for x in r]) for c, runs in raw[n].items()} for n in names}
    ratio = {c: p50["slab"][c] / p50["token_major"][c] for c in p50["slab"]}
    reads = {f"{b}x{length}": (b, length) for b, length in cases}
    bytes_per_token = 4 * g["layers"] * g["heads"] * g["dim"]
    valid = all(
        checks["slab"][c]["sha256"] == checks["token_major"][c]["sha256"]
        and all(checks[n][c]["max_relative_error"] < 1e-3 for n in names)
        for c in reads
    )
    deciding = [ratio[c] for c, (b, _) in reads.items() if b >= 8]
    return {
        "setup": {"geometry": g, "rounds": rounds, "reps": reps, "append_case": append_case, "swap": swap_length},
        "p50_ms": p50,
        "slab_over_token_major": ratio,
        "read_gb_s": {
            n: {c: b * length * bytes_per_token / p50[n][c] / 1e6 for c, (b, length) in reads.items()} for n in names
        },
        "outputs": checks,
        "outputs_valid": valid,
        "decision": ("slab" if max(deciding) <= 1.02 else "token_major") if valid else "void: outputs differ",
        "peak_mb": peak_mb(),
        "raw_ms": raw,
    }


# -- 4. CuPy inside torch.cuda.graph --------------------------------------------------------------------------------

GRAPH_SOURCE = r"""
// dst[offset + i] = src[i] + 1, with the offset read from device memory or passed by value.
extern "C" __global__ void add_at(const float* src, float* dst, const int* offset, const int by_value, const int n) {
    const int i = threadIdx.x + blockIdx.x * blockDim.x;
    const int at = by_value >= 0 ? by_value : offset[0];
    if (i < n) dst[at + i] = src[i] + 1.0f;
}
"""


def section_graph(n=1024, launches=100) -> dict:
    import cupy as cp

    release_memory()
    kernel = cp.RawKernel(GRAPH_SOURCE, "add_at")
    src = torch.zeros(n, device=DEVICE)
    dst = torch.zeros(4 * n, device=DEVICE)
    offset = torch.zeros(1, dtype=torch.int32, device=DEVICE)
    c_src, c_dst, c_offset = (cp.from_dlpack(t) for t in (src, dst, offset))

    def launch(by_value: int = -1) -> None:
        with cp.cuda.Stream.from_external(torch.cuda.current_stream()):
            kernel(((n + 255) // 256,), (256,), (c_src, c_dst, c_offset, cp.int32(by_value), cp.int32(n)))

    launch()  # compile and load the module before any capture
    synchronize()

    def capture(fn):
        graph, before = torch.cuda.CUDAGraph(), torch.cuda.current_stream()
        try:
            with torch.cuda.graph(graph):
                result = fn()
        finally:
            torch.cuda.set_stream(before)  # torch leaves the capture stream current if capture_end fails
        return graph, result

    def replay_moves_with(by_value: bool) -> dict:
        """Capture at offset 0, then change data and offset, replay, and see where the write landed."""
        offset.fill_(0)
        graph, _ = capture(lambda: launch(0 if by_value else -1))
        landed = []
        for trial in range(1, 4):
            src.fill_(float(trial))
            offset.fill_(trial * n)
            dst.zero_()
            graph.replay()
            synchronize()
            landed.append([int(i) // n for i in (dst == trial + 1).nonzero()[:: max(1, n)].flatten()])
        return {"wanted_slots": [[1], [2], [3]], "written_slots": landed}

    def device_offset() -> dict:
        r = replay_moves_with(by_value=False)
        return r | {"ok": r["written_slots"] == r["wanted_slots"]}

    def value_offset() -> dict:
        r = replay_moves_with(by_value=True)
        return r | {"ok": r["written_slots"] == [[0], [0], [0]], "meaning": "ok: the captured offset is replayed"}

    def mixed() -> dict:
        weight = torch.randn((n, n), device=DEVICE, generator=torch.Generator(DEVICE).manual_seed(0))
        x = torch.zeros(n, device=DEVICE)
        offset.fill_(n)

        def work():
            src.copy_(torch.tanh(weight @ x))
            launch()
            return dst[n : 2 * n] * 2

        graph, out = capture(work)
        same = []
        for trial in range(3):
            x.copy_(torch.randn(n, generator=torch.Generator().manual_seed(trial)))
            graph.replay()
            synchronize()
            got = out.clone()
            same.append(torch.equal(got, work()))
        return {"replay_equals_eager": same, "ok": all(same)}

    def production() -> dict:
        layers, heads, dim, pages = 4, 4, 64, [5, 1, 6, 2]
        pool_k, pool_v = (torch.zeros((8, 16, layers * heads, dim), dtype=torch.float16, device=DEVICE) for _ in "kv")
        table = torch.tensor(pages, dtype=torch.int32, device=DEVICE)
        new = [torch.zeros((1, heads, 1, dim), dtype=torch.float16, device=DEVICE) for _ in range(2 * layers)]
        keys, values = new[:layers], new[layers:]
        scatter_kv_layers_fused(keys, values, table, pool_k, pool_v, 40)
        gather_kv(pool_k, table, 41)

        def work():
            fused = scatter_kv_layers_fused(keys, values, table, pool_k, pool_v, 40)
            return fused, gather_kv(pool_k, table, 41), gather_kv(pool_v, table, 41)

        graph, (fused, got_k, got_v) = capture(work)
        for i, x in enumerate(new):
            x.fill_(float(i + 1))
        graph.replay()
        synchronize()
        want = [torch.cat([t[0, :, 0] for t in side]) for side in (keys, values)]
        same = [torch.equal(got_k[40], want[0]), torch.equal(got_v[40], want[1])]
        return {"fused_kernel_used": fused, "replay_follows_new_data": same, "ok": bool(fused) and all(same)}

    def launch_cost() -> dict:
        def many():
            for _ in range(launches):
                launch()

        graph, _ = capture(many)
        times: dict[str, list[float]] = {"eager_host_ms": [], "replay_host_ms": []}
        for _ in range(20):
            for name, fn in (("eager_host_ms", many), ("replay_host_ms", graph.replay)):
                synchronize()
                t0 = time.perf_counter()
                fn()
                times[name].append((time.perf_counter() - t0) * 1e3)
        synchronize()
        return {"kernels": launches, "median": {k: median(v) for k, v in times.items()}, "raw": times, "ok": True}

    out: dict = {}
    for probe in (device_offset, value_offset, mixed, production, launch_cost):
        try:
            out[probe.__name__] = probe()
        except Exception:  # a probe that cannot capture is an answer, not a crash
            out[probe.__name__] = {"ok": False, "error": traceback.format_exc()}
    works = out["device_offset"]["ok"] and out["mixed"]["ok"]
    return out | {"decision": "CuPy in torch graphs" if works else "cuda.core", "peak_mb": peak_mb()}


# -- 0. tests -------------------------------------------------------------------------------------------------------


def section_tests() -> dict:
    """All suites through record_tests.py, which also writes the GPU attestation if every GPU test ran."""
    script = str(Path(__file__).with_name("record_tests.py"))
    proc = subprocess.run([sys.executable, script], cwd=gpu_record.ROOT, stdout=subprocess.PIPE, text=True)
    print(proc.stdout[-1500:])
    state, reason = gpu_record.check()
    return {"exit_code": proc.returncode, "attestation": state, "reason": reason, "output_tail": proc.stdout[-4000:]}


SECTIONS = {
    "tests": section_tests,
    "profile": section_profile,
    "contexts": section_contexts,
    "layouts": section_layouts,
    "graph": section_graph,
}


def run_section(fn, telemetry: Telemetry, pause: float = 60.0) -> dict:
    """Run once, and once more after a pause if the first attempt was thermally throttled."""
    attempts = []
    while True:
        begin, t0 = len(telemetry.samples), time.monotonic()
        try:
            record = {"status": "completed", "result": fn()}
        except Exception:
            record = {"status": "failed", "error": traceback.format_exc()}
        samples = telemetry.samples[begin:]
        share = throttled_fraction(samples)
        attempts.append(record | {"seconds": time.monotonic() - t0, "throttled_share": share, "telemetry": samples})
        if record["status"] == "failed" or not share or share <= 0.05 or len(attempts) == 2:
            return {"attempts": attempts}
        print(f"  thermally throttled in {share:.0%} of samples; repeating after {pause:.0f} s", flush=True)
        time.sleep(pause)


def headline(name: str, attempt: dict) -> str:
    if attempt["status"] == "failed":
        return "FAILED: " + attempt["error"].strip().splitlines()[-1]
    r = attempt["result"]
    if name == "tests":
        return f"exit code {r['exit_code']}, GPU {r['attestation']}"
    if name == "profile":
        return f"gap {r[GPT2]['gap_ms']:.2f} ms on GPT-2, {r[TINYLLAMA]['gap_ms']:.2f} ms on TinyLlama"
    if name == "contexts":
        cells = [(c, v) for m in (QWEN3, TINYLLAMA) for c, v in r[m].items() if isinstance(v, dict)]
        exact = "all bit-identical" if all(v["bit_identical"] for _, v in cells) else "LOGITS DIFFER"
        return ", ".join(f"{c}: +{v['gap_ms']:.1f} ms" for c, v in cells) + f"; {exact}"
    if name == "layouts":
        return f"decision: {r['decision']}"
    return f"decision: {r['decision']}; " + ", ".join(k for k, v in r.items() if isinstance(v, dict) and not v["ok"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", default=",".join(SECTIONS), help="comma-separated sections: " + ", ".join(SECTIONS))
    chosen = parser.parse_args(argv).only.split(",")
    if unknown := set(chosen) - set(SECTIONS):
        parser.error(f"unknown section: {', '.join(sorted(unknown))}")
    if not gpu_record.has_gpu():
        print("GPU session 1 needs a CUDA device. Nothing was run and nothing was written.", file=sys.stderr)
        return 2
    env = gpu_record.environment()
    if env["dirty_files"]:
        print("warning: uncommitted changes; the recorded commit does not fully describe this code", file=sys.stderr)
    torch.cuda.set_per_process_memory_fraction(min(1.0, MEMORY_CAP / env["vram_bytes"]))

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    name = f"gpu_session_1/{stamp}-{env['commit'][:9]}.json"
    static = ("clocks.max.sm", "clocks.max.mem", "power.limit", "vbios_version", "temperature.gpu", "clocks.sm")
    report = {"protocol": "GPU_SESSION_1_PROTOCOL.md", "env": env | {"at_start": gpu_record.nvidia_smi(*static)}}
    report["sections"] = {}
    telemetry, started = Telemetry(), time.monotonic()
    try:
        for section in chosen:
            print(f"[{time.monotonic() - started:5.0f} s] {section} ...", flush=True)
            report["sections"][section] = run_section(SECTIONS[section], telemetry)
            report["seconds"] = time.monotonic() - started
            path = gpu_record.save(name, report)
            print(f"  {headline(section, report['sections'][section]['attempts'][-1])}", flush=True)
    finally:
        telemetry.stop()
    failed = [s for s, r in report["sections"].items() if r["attempts"][-1]["status"] == "failed"]
    print(f"\n{report['seconds'] / 60:.1f} min. Raw results: {path.relative_to(gpu_record.ROOT)}")
    print("Commit that file, together with tests.json and gpu_attestation.json if they changed.")
    if failed:
        print(f"FAILED sections: {', '.join(failed)}. Their errors are in the file.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
