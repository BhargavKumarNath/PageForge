"""GPU session 2: does the 4070 confirm the kernels, the engine and its behaviour under pressure?

    uv run --locked --extra cu13 python benchmarks/gpu_session_2.py

About 23 minutes and 5.5 GB of device memory (modelled). Questions, methods and decision rules were fixed in advance
in GPU_SESSION_2_PROTOCOL.md. ``--only attention,engine`` runs a subset, into its own file.
"""

from __future__ import annotations

import argparse
import functools
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from transformers import ContinuousBatchingConfig, DynamicCache, GenerationConfig

sys.path.insert(0, str(Path(__file__).parent))
import flash  # noqa: E402
import gpu_record  # noqa: E402
import gpu_session_1 as s1  # noqa: E402

from pageforge.backend import Backend, CudaBackend, Geometry  # noqa: E402
from pageforge.cache import PagedKVCache  # noqa: E402
from pageforge.engine import Engine  # noqa: E402

GPT2, TINYLLAMA, QWEN3 = s1.GPT2, s1.TINYLLAMA, s1.QWEN3
BANDWIDTH = 225e9  # bytes per second, a device-to-device copy measured on this laptop in November
KV_BYTES = 2.0e9  # for each engine in `traffic`
PLAUSIBLE_WATTS = 200
BACKEND: type[Backend] = CudaBackend


# -- decision rules -------------------------------------------------------------------------------------------------


def estimate(rounds: list[float]) -> dict:
    """Median over rounds, with a 95% bootstrap interval."""
    x = np.asarray(rounds, dtype=float)
    picks = np.random.default_rng(0).integers(0, len(x), (10_000, len(x)))
    low, high = np.percentile(np.median(x[picks], axis=1), [2.5, 97.5])
    return {"median": float(np.median(x)), "low": float(low), "high": float(high)}


def gate(rounds: list[float], *, at_most: float | None = None, at_least: float | None = None) -> dict:
    e = estimate(rounds)
    if at_most is not None:
        met, failed, rule = e["high"] <= at_most, e["low"] > at_most, f"at most {at_most}"
    else:
        assert at_least is not None
        met, failed, rule = e["low"] >= at_least, e["high"] < at_least, f"at least {at_least}"
    return e | {"limit": rule, "verdict": "met" if met else "failed" if failed else "undecided"}


def together(verdicts: list[str]) -> str:
    for worst in ("void", "failed", "undecided"):
        if worst in verdicts:
            return worst
    return "met"


# -- 1. the decode kernel -------------------------------------------------------------------------------------------

GEOMETRIES = {QWEN3: (8, 2, 128), TINYLLAMA: (4, 8, 64)}  # KV heads, query heads for each, dim
CASES = {(32, 512): True, (32, 2048): True, (8, 2048): True, (1, 2048): False}  # (batch, tokens): does it decide?
OURS: dict[str, dict[str, bool]] = {"paged": {}, "no_tags": {"tags": False}, "fast": {"fast": True}}
ATTENTION_GATES = {"B": ("paged", "flash", 1.10), "C": ("paged", "fast", 1.05), "F": ("paged", "no_tags", 1.01)}


class AttentionBench:
    """The same random KV in our pool and in FlashAttention's, and one decode step per layer on top of it."""

    def __init__(self, heads: int, group: int, dim: int, batch: int, tokens: int, layers=4, variants=OURS) -> None:
        self.batch, self.tokens, self.layers, self.scale = batch, tokens, layers, dim**-0.5
        random = torch.Generator(s1.DEVICE).manual_seed(0)
        shuffle = torch.Generator().manual_seed(0)

        def normal(*shape):
            return torch.randn(shape, dtype=torch.bfloat16, device=s1.DEVICE, generator=random)

        def table(page_size):
            pages = torch.randperm(batch * tokens // page_size, generator=shuffle).view(batch, -1)
            return pages.to(s1.DEVICE)

        self.q, (self.k, self.v) = normal(batch, heads * group, dim), normal(2, batch, heads, dim)
        self.pages, self.flash_pages = table(16), table(flash.PAGE)
        g = Geometry(layers, heads, group, dim, 16, self.pages.numel())
        self.ours: dict[str, Backend] = {}
        for name, variant in variants.items():
            b = self.ours[name] = BACKEND(g, batch, self.pages.shape[1], **variant)
            b.pool = self.ours["paged"].pool
            b.view["rows"][:] = torch.arange(batch)
            b.view["lens"][:] = tokens - 1
            b.view["gens"][:] = 7
            b.view["tables"][:] = torch.stack((self.pages, torch.full_like(self.pages, 7)), -1).flatten()
        self.flash = flash.FlashDecode(layers, heads, group, dim, self.flash_pages.numel(), s1.DEVICE)
        self.flash_tables = self.flash_pages.to(torch.int32)
        self.flash_lens = torch.full((batch,), tokens - 1, dtype=torch.int32, device=s1.DEVICE)
        for layer in range(layers):
            kv = normal(batch, tokens, 2, heads, dim)
            by_page = kv.view(batch, -1, 16, 2, heads, dim).permute(0, 1, 3, 4, 2, 5)
            self.ours["paged"].pool[layer, self.pages] = by_page
            for i in range(2):
                self.flash.pool[layer, i, self.flash_pages] = kv[:, :, i].view(batch, -1, flash.PAGE, heads, dim)

    def step(self, variant: str) -> list[torch.Tensor]:
        """One decode step of every layer."""
        if variant == "flash":
            args = (self.q, self.k, self.v, self.flash_tables, self.flash_lens, self.scale)
            return [self.flash.decode(layer, *args) for layer in range(self.layers)]
        return [self.ours[variant].decode(n, self.q, self.k, self.v, self.scale) for n in range(self.layers)]

    def steps(self, variant: str, count: int) -> list[torch.Tensor]:
        for _ in range(count):
            outputs = self.step(variant)
        return outputs

    def stored(self, variant: str, layer: int, rows: slice) -> tuple[torch.Tensor, torch.Tensor]:
        """K and V of some sequences, (rows, heads, tokens, dim), read back from the pool."""
        if variant == "flash":
            k, v = (self.flash.pool[layer, i, self.flash_pages[rows]].flatten(1, 2).transpose(1, 2) for i in range(2))
            return k, v
        kv = self.ours[variant].pool[layer, self.pages[rows]]  # (rows, pages, 2, heads, 16, dim)
        k, v = kv.permute(2, 0, 3, 1, 4, 5).flatten(3, 4)
        return k, v

    def worst_error(self, variant: str, outputs: list[torch.Tensor]) -> float:
        """Largest relative error of a query head against attention in fp64. Infinite if the new token is not stored."""
        worst = 0.0
        for layer, out in enumerate(outputs):
            for row in range(self.batch):
                rows = slice(row, row + 1)
                k, v = self.stored(variant, layer, rows)
                if not (torch.equal(k[:, :, -1], self.k[rows]) and torch.equal(v[:, :, -1], self.v[rows])):
                    return float("inf")
                q = self.q[rows].double().view(1, k.shape[1], -1, k.shape[-1])
                weight = (q @ k.double().transpose(2, 3) * self.scale).softmax(-1)
                want = (weight @ v.double()).flatten(1, 2)
                error = (out[rows].double() - want).norm(dim=-1) / want.norm(dim=-1)
                worst = max(worst, error.nan_to_num(float("inf")).max().item())
        return worst


def capture(work) -> tuple[torch.cuda.CUDAGraph, list]:
    work()  # compiles what is not compiled yet
    s1.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        kept = work()
    return graph, kept


def replay_times(graphs: dict, rounds: int, layers: int) -> dict[str, list[float]]:
    """Milliseconds per layer of each graph in each round. One more round comes first and is not counted."""
    raw: dict[str, list[float]] = {name: [] for name in graphs}
    for i in range(rounds + 1):
        for name in s1.rotated(list(graphs), i):
            begin, end = s1.make_event(), s1.make_event()
            begin.record()
            graphs[name].replay()
            end.record()
            s1.synchronize()
            if i:
                raw[name].append(begin.elapsed_time(end) / layers)
    return raw


def section_attention(rounds=20, passes=10, geometries=None, cases=None, variants=OURS, gates=ATTENTION_GATES) -> dict:
    out: dict = {"setup": {"rounds": rounds, "passes": passes, "layers": 4}, "cases": {}}
    for model, geometry in (geometries or GEOMETRIES).items():
        for (batch, tokens), decides in (cases or CASES).items():
            s1.release_memory()
            bench = AttentionBench(*geometry, batch, tokens, variants=variants)
            names = [*variants, "flash"]

            graphs = {name: capture(functools.partial(bench.steps, name, passes)) for name in names}
            raw = replay_times({name: graph for name, (graph, _) in graphs.items()}, rounds, passes * bench.layers)
            errors = {name: bench.worst_error(name, graphs[name][1]) for name in names}
            faults = max(b.view["faults"].max().item() for b in bench.ours.values())
            result = {"decides": decides, "worst_error": errors, "faults": faults, "gates": {}}
            for letter, (a, b, limit) in gates.items():
                g = gate([x / y for x, y in zip(raw[a], raw[b])], at_most=limit)
                if faults or max(errors[a], errors[b]) > 0.01:
                    g["verdict"] = "void"
                result["gates"][letter] = g
            result["median_ms_per_layer"] = {name: s1.median(x) for name, x in raw.items()}
            out["cases"][f"{model} {batch}x{tokens}"] = result | {"raw_ms_per_layer": raw, "peak_mb": s1.peak_mb()}
            del bench, graphs
    decide = [c["gates"] for c in out["cases"].values() if c["decides"]]
    return out | {"gates": {letter: together([g[letter]["verdict"] for g in decide]) for letter in gates}}


# -- 2. the gap session 1 could not measure -------------------------------------------------------------------------


def fused_scatters(model, prompt, pool, steps: int) -> list[bool]:
    """Whether the one-launch scatter ran, for each call. False means that the cache fell back to other kernels."""
    real, ran = s1.cache_module.scatter_kv_layers_fused, []

    def counted(*args):
        ran.append(bool(real(*args)))
        return ran[-1]

    with s1.patched(s1.cache_module, scatter_kv_layers_fused=counted):
        s1.decode_times(model, prompt, PagedKVCache(pool), 0, steps)
    return ran


def section_gap(trials=10, warmup=10, steps=60) -> dict:
    out: dict = {"setup": {"trials": trials, "warmup": warmup, "steps": steps, "prompt_tokens": 12, "batch": 1}}
    for name in (GPT2, TINYLLAMA):
        s1.release_memory()
        model = s1.load(name, torch.float16)
        prompt, pool = s1.random_prompt(model, 12), s1.make_pool(model, 12 + warmup + steps + 1)
        raw: dict[str, list] = {"dynamic": [], "paged": []}
        for trial in range(trials):
            for variant in s1.rotated(list(raw), trial):
                cache = DynamicCache() if variant == "dynamic" else PagedKVCache(pool)
                raw[variant].append(s1.decode_times(model, prompt, cache, warmup, steps))
                del cache
        scatters = fused_scatters(model, prompt, pool, steps=5)
        p50 = {v: [s1.median(t["gpu_ms"]) for t in runs] for v, runs in raw.items()}
        out[name] = {
            "valid": len(scatters) >= 5 and all(scatters),
            "fused_scatters": scatters,
            "p50_ms": {v: estimate(x) for v, x in p50.items()},
            "gap_ms": estimate([a - b for a, b in zip(p50["paged"], p50["dynamic"])]),
            "raw": raw,
            "peak_mb": s1.peak_mb(),
        }
        del model, pool
    return out


# -- 3. a batched step against the bandwidth floor ------------------------------------------------------------------


class Timed(Engine):
    """Notes when each token of each request became known to the host."""

    def __init__(self, *args, **kwargs) -> None:
        self.stamps: dict[int, list[float]] = {}
        self._rows: list[tuple] = []
        super().__init__(*args, **kwargs)

    def _decode(self, work, changes):
        self._rows = work.rows
        return super()._decode(work, changes)

    def _prefill(self, work, changes):
        self._rows = work.rows
        return super()._prefill(work, changes)

    def step(self):
        self._rows = []
        done = super().step()
        now = time.perf_counter()
        for request, _, _, _, sampled in self._rows:
            if sampled:
                self.stamps.setdefault(request, []).append(now)
        return done


def make_engine(cls, model, pages: int, **options):
    return cls(model, pages, backend=BACKEND, graphs=True, **options)


def random_prompts(model, lengths: list[int], seed: int) -> list[list[int]]:
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, model.config.vocab_size, (n,), generator=g).tolist() for n in lengths]


def weight_bytes(model) -> int:
    """Of what a decode step reads: all of it, except an input embedding that is not also the output layer."""
    total = sum(p.numel() * p.element_size() for p in model.parameters())
    embedding, head = model.get_input_embeddings().weight, model.get_output_embeddings().weight
    return total - (0 if embedding is head else embedding.numel() * embedding.element_size())


def token_bytes(engine) -> int:
    return engine.geometry.page_bytes // engine.geometry.page_size


def start_batch(engine: Timed, prompts: list[list[int]], spare: int) -> list[int]:
    """Add these requests and run until all of them decode together."""
    ids = [engine.add(p, len(prompts) + spare) for p in prompts]
    while any(i not in engine.stamps for i in ids):
        assert not engine.step(), "a request ended before all had started"
    return ids


def timed_step(engine: Timed, ids: list[int]) -> float:
    began = time.perf_counter()
    done = engine.step()
    ms = (time.perf_counter() - began) * 1e3
    assert not done and [r[0] for r in engine._rows] == ids, "not a decode step of the whole batch"
    return ms


def step_times(engine: Timed, batch: int, rounds: int, steps: int, mean_tokens: int) -> dict:
    prompts = random_prompts(engine.model, [mean_tokens - steps // 2 - batch // 2] * batch, seed=batch)
    raw: dict[str, list] = {"graphs": [], "eager": [], "tokens": []}
    for i in range(rounds):
        ids = start_batch(engine, prompts, steps + 1)
        wall: dict[str, list[float]] = {"graphs": [], "eager": []}
        tokens = []
        for n in range(steps):
            how = "graphs" if (n + i) % 2 else "eager"
            engine.graphs = how == "graphs"
            wall[how].append(timed_step(engine, ids))
            tokens.append(sum(len(p) + len(engine.stamps[r]) - 1 for p, r in zip(prompts, ids)))
        engine.graphs = True
        for request in ids:
            engine.cancel(request)
        raw["tokens"].append(float(np.mean(tokens)))
        for how, times in wall.items():
            raw[how].append(times)
    weights, kv = weight_bytes(engine.model), token_bytes(engine)
    floors = [(weights + kv * t) / BANDWIDTH * 1e3 for t in raw["tokens"]]
    out = {"mean_length": raw["tokens"][0] / batch, "floor_ms_modelled": s1.median(floors), "raw": raw}
    for how in ("graphs", "eager"):
        p50 = [s1.median(t) for t in raw[how]]
        out[how] = {"step_ms": estimate(p50), "efficiency": gate([f / t for f, t in zip(floors, p50)], at_least=0.70)}
    return out


def section_engine(rounds=10, steps=64, batches=(1, 8, 32), mean_tokens=512) -> dict:
    out: dict = {"setup": {"rounds": rounds, "steps": steps}}
    for name, sizes in ((QWEN3, batches), (TINYLLAMA, batches[-1:])):
        s1.release_memory()
        model = s1.load(name, torch.bfloat16)
        most = mean_tokens + 2 * (steps + batches[-1])
        pages = (batches[-1] + 1) * (mean_tokens + steps + batches[-1]) // 16
        engine = make_engine(Timed, model, pages, slots=batches[-1], max_tokens=most)
        engine.warm_up()
        out[name] = {
            "weights_mb": weight_bytes(model) / 1e6,
            "steps": {str(batch): step_times(engine, batch, rounds, steps, mean_tokens) for batch in sizes},
        }
        out[name]["peak_mb"] = s1.peak_mb()
        del model, engine
    decides = out[QWEN3]["steps"][str(batches[-1])]["graphs"]["efficiency"]["verdict"]
    return out | {"gates": {"D": decides}}


# -- 4. traffic, next to transformers -------------------------------------------------------------------------------


def workloads(model, scale: int = 1) -> dict[str, tuple[list[list[int]], list[int]]]:
    """Prompts and output lengths. ``scale`` divides the lengths, for the rehearsal."""
    g = torch.Generator().manual_seed(0)

    def lengths(low, high, n):
        return (torch.randint(low, high + 1, (n,), generator=g) // scale).clamp(min=1).tolist()

    (prefix,) = random_prompts(model, [1024 // scale], seed=1)
    own = random_prompts(model, lengths(16, 128, 64), seed=2)
    return {
        "random": (random_prompts(model, lengths(16, 512, 96), seed=3), lengths(16, 256, 96)),
        "shared": ([prefix + p for p in own], [128 // scale] * 64),
    }


def pageforge_run(model, warm, prompts, outputs, **options) -> tuple[float, list, list]:
    page = Geometry.for_model(model.config, 1, 16, model.dtype).page_bytes
    engine = make_engine(Timed, model, int(KV_BYTES // page), **options)
    engine.warm_up()
    engine.generate(warm, 8)
    began = time.perf_counter()
    ids = [engine.add(p, n) for p, n in zip(prompts, outputs)]
    done: dict = {}
    while len(done) < len(ids):
        done |= {c.request: c.tokens for c in engine.step()}
    return began, [done[i] for i in ids], [engine.stamps[i] for i in ids]


def transformers_run(model, block, warm, prompts, outputs, **options) -> tuple[float, list, list]:
    kv = Geometry.for_model(model.config, 1, 16, model.dtype).page_bytes // 16
    model.set_attn_implementation("sdpa")
    config = ContinuousBatchingConfig(
        block_size=block, num_blocks=int(KV_BYTES // (kv * block)), max_requests_per_batch=32, max_batch_tokens=4096
    )
    greedy = GenerationConfig(do_sample=False, eos_token_id=-1, pad_token_id=0, max_new_tokens=8)

    def finish(manager, prompts, outputs):
        ids = [manager.add_request(p, max_new_tokens=n, record_timestamps=True) for p, n in zip(prompts, outputs)]
        done: dict = {}
        for result in manager:
            if result.is_finished():
                if result.error:
                    raise RuntimeError(result.error)
                done[result.request_id] = result
                if len(done) == len(ids):
                    return [done[i] for i in ids]
        raise RuntimeError("transformers' generation thread stopped early")

    with (
        torch.no_grad(),
        model.continuous_batching_context_manager(greedy, continuous_batching_config=config) as manager,
    ):
        finish(manager, warm, [8] * len(warm))
        began = time.perf_counter()
        results = finish(manager, prompts, outputs)
    return began, [r.generated_tokens for r in results], [r.timestamps for r in results]


def traffic_summary(began: float, tokens: list, stamps: list) -> dict:
    assert [len(t) for t in tokens] == [len(s) for s in stamps]
    first = [s[0] - began for s in stamps]
    between = np.concatenate([np.diff(s) for s in stamps])
    percentiles = {"p50": 50, "p99": 99}
    return {
        "tokens_per_second": sum(map(len, tokens)) / (max(s[-1] for s in stamps) - began),
        "first_token_ms": {n: float(np.percentile(first, p)) * 1e3 for n, p in percentiles.items()},
        "between_tokens_ms": {n: float(np.percentile(between, p)) * 1e3 for n, p in percentiles.items()},
        "peak_mb": s1.peak_mb(),
        # When each token of each request arrived. One string per request keeps the file small.
        "raw_ms": [" ".join(f"{(t - began) * 1e3:.1f}" for t in s) for s in stamps],
    }


def section_traffic(trials=3, scale=1) -> dict:
    s1.release_memory()
    model = s1.load(QWEN3, torch.bfloat16)
    warm = random_prompts(model, [32 // scale] * 8, seed=9)
    engines = {
        "pageforge": lambda *load: pageforge_run(model, warm, *load),
        "transformers_256": lambda *load: transformers_run(model, 256, warm, *load),
        "transformers_32": lambda *load: transformers_run(model, 32, warm, *load),
    }
    out: dict = {"setup": {"trials": trials, "kv_bytes": KV_BYTES}}
    for name, (prompts, outputs) in workloads(model, scale).items():
        runs: dict[str, list] = {e: [] for e in engines}
        tokens = {}
        for trial in range(trials):
            for e in s1.rotated(list(engines), trial):
                s1.release_memory()
                began, tokens[e], stamps = engines[e](prompts, outputs)
                runs[e].append(traffic_summary(began, tokens[e], stamps))
        speed = {e: [r["tokens_per_second"] for r in rs] for e, rs in runs.items()}
        best = max(("transformers_256", "transformers_32"), key=lambda e: s1.median(speed[e]))
        agree = float(np.mean([a[0] == b[0] for a, b in zip(tokens["pageforge"], tokens[best])]))
        same = float(np.mean([a == b for a, b in zip(tokens["pageforge"], tokens[best])]))
        out[name] = {
            "tokens_per_second": {e: estimate(x) for e, x in speed.items()},
            "best_transformers": best,
            "speedup": estimate([a / b for a, b in zip(speed["pageforge"], speed[best])]),
            "same_first_token": agree,
            "same_tokens": same,
            "valid": agree >= 0.9,
            "runs": runs,
        }
    return out


# -- 5. pressure ----------------------------------------------------------------------------------------------------


class Hashed(Timed):
    """Hashes every row of logits on the device, also in replayed graphs."""

    def __init__(self, model, pages, *, slots, **options) -> None:
        g = torch.Generator().manual_seed(0)
        weights = torch.randint(-(2**62), 2**62, (model.config.vocab_size,), generator=g) * 2 + 1
        self._weights = weights.to(model.device)
        self._hash = torch.zeros(slots, dtype=torch.int64, device=model.device)
        self.hashes: dict[int, dict[int, set[int]]] = {}
        super().__init__(model, pages, slots=slots, **options)

    def _choose(self, logits, sampled):
        self._hash[: logits.shape[0]] = (logits.view(torch.int16).long() * self._weights).sum(-1)
        return super()._choose(logits, sampled)

    def step(self):
        done = super().step()
        for (request, _, start, n, _), value in zip(self._rows, self._hash[: len(self._rows)].tolist()):
            self.hashes.setdefault(request, {}).setdefault(start + n, set()).add(value)
        return done


PRESSURE: dict[str, dict] = {
    "recompute": {"cost": (1, 1, 1)},
    "swap": {"cost": (1, 10**6, 10**6), "swap_bytes": 2 * 10**9},
    "calibrated": {"swap_bytes": 2 * 10**9},
}


def pressure_run(engine: Hashed, prompts, outputs) -> dict:
    engine.warm_up()
    s1.synchronize()
    began = time.perf_counter()
    ids = [engine.add(p, n) for p, n in zip(prompts, outputs)]
    done: dict = {}
    while len(done) < len(ids):
        done |= {c.request: c for c in engine.step()}
    seconds = time.perf_counter() - began
    complete = all(not done[i].failed and len(done[i].tokens) == n for i, n in zip(ids, outputs))
    tokens, hashes = [done[i].tokens for i in ids], [engine.hashes[i] for i in ids]
    return {"seconds": seconds, "complete": complete, "tokens": tokens, "hashes": hashes}


def compare(run: dict, reference: dict) -> dict:
    """How far a run is from the uncontended one. Rows computed more than once must agree every time."""
    pairs = [(seen, want.get(at)) for a, want in zip(run["hashes"], reference["hashes"]) for at, seen in a.items()]
    return {
        "seconds": run["seconds"],
        "complete": run["complete"],
        "requests_with_other_tokens": sum(a != b for a, b in zip(run["tokens"], reference["tokens"])),
        "logit_rows": len(pairs),
        "logit_rows_different": sum(seen != want for seen, want in pairs),
    }


def section_pressure(trials=3, requests=24, slots=16, scale=1) -> dict:
    s1.release_memory()
    model = s1.load(QWEN3, torch.bfloat16)
    g = torch.Generator().manual_seed(0)
    lengths = (torch.randint(64, 513, (requests,), generator=g) // scale).tolist()
    outputs = (torch.randint(64, 129, (requests,), generator=g) // scale).tolist()
    prompts = random_prompts(model, lengths, seed=4)
    held = sorted((-(-(a + b) // 16) for a, b in zip(lengths, outputs)), reverse=True)[:slots]
    options = {"slots": slots, "max_tokens": 1024 // scale, "exact": True}

    engine = make_engine(Hashed, model, sum(held), **options)
    alone = [pressure_run(engine, [p], [n]) for p, n in zip(prompts, outputs)]
    reference = {key: [r[key][0] for r in alone] for key in ("tokens", "hashes")}
    out: dict = {
        "setup": {"trials": trials, "requests": requests, "slots": slots, "pages": sum(held) // 2, "wanted": sum(held)},
        "reference_complete": all(r["complete"] for r in alone),
        "runs": {name: [] for name in PRESSURE},
    }
    del engine

    def pressed(**changed) -> dict:
        engine = make_engine(Hashed, model, sum(held) // 2, **(options | changed))
        costs = changed.get("cost") or (engine.calibrate() if "swap_bytes" in changed else None)
        result = compare(pressure_run(engine, prompts, outputs), reference)
        return result | {"counters": dict(engine.scheduler.counters()), "cost_ns": costs}

    for trial in range(trials):
        for name in s1.rotated(list(PRESSURE), trial):
            out["runs"][name].append(pressed(**PRESSURE[name]))
    out["not_exact"] = pressed(**(PRESSURE["calibrated"] | {"exact": False}))
    runs = [r for rs in out["runs"].values() for r in rs]
    same = all(r["complete"] and not r["requests_with_other_tokens"] and not r["logit_rows_different"] for r in runs)
    forced = all(r["counters"]["recomputed"] for r in out["runs"]["recompute"])
    forced &= all(r["counters"]["swapped_out"] for r in out["runs"]["swap"])
    verdict = "void" if not (forced and out["reference_complete"]) else "met" if same else "failed"
    seconds = {name: estimate([r["seconds"] for r in rs]) for name, rs in out["runs"].items()}
    return out | {"seconds": seconds, "gates": {"G": verdict}, "peak_mb": s1.peak_mb()}


# -- 6. is prefix packing worth building? ------------------------------------------------------------------------------


def kernel_ms(run, name: str) -> float:
    """GPU milliseconds in kernels whose name has ``name`` in it, while ``run`` runs."""
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        run()
        s1.synchronize()
    events = [e for e in prof.events() if e.device_type.name == "CUDA" and name in e.name]
    return sum(e.time_range.end - e.time_range.start for e in events) / 1e3


def section_packing(rounds=10, batch=32, prefix=1024, own=128, steps=16, profiled=8) -> dict:
    """The most that reading shared pages once could speed up a step.

    The profiler may stay attached to the process and slow it down. So this section comes last, and it measures all wall
    times before it profiles anything.
    """
    s1.release_memory()
    model = s1.load(QWEN3, torch.bfloat16)
    spare = steps + profiled + batch
    pages = (prefix + 2 * batch * (own + spare)) // 16
    engine = make_engine(Timed, model, pages, slots=batch, max_tokens=prefix + own + 2 * spare)
    engine.warm_up()
    (shared,) = random_prompts(engine.model, [prefix], seed=1000)
    lengths = [own - batch // 2 - steps // 2] * batch
    prompts = [shared + p for p in random_prompts(engine.model, lengths, seed=1001)]
    saved = 1 - (prefix + batch * own) / (batch * (prefix + own))
    raw: dict[str, list[float]] = {"step_ms": [], "kernel_ms": []}

    def in_batch(measure) -> float:
        ids = start_batch(engine, prompts, spare)
        value = measure(ids)
        for request in ids:
            engine.cancel(request)
        return value

    for _ in range(rounds):
        raw["step_ms"].append(in_batch(lambda ids: s1.median([timed_step(engine, ids) for _ in range(steps)])))
    engine.graphs = False
    for _ in range(rounds):
        run = in_batch(
            lambda ids: kernel_ms(lambda: [timed_step(engine, ids) for _ in range(profiled)], "paged_decode")
        )
        raw["kernel_ms"].append(run / profiled)
    bounds = [t / (t - saved * k) for t, k in zip(raw["step_ms"], raw["kernel_ms"])]
    share = estimate([k / t for t, k in zip(raw["step_ms"], raw["kernel_ms"])])
    bound = gate(bounds, at_least=1.5)
    out = {"saved_share_modelled": saved, "kernel_share": share, "bound": bound, "raw": raw}
    return out | {"gates": {"E": bound["verdict"]}, "peak_mb": s1.peak_mb()}


# -- the runner -----------------------------------------------------------------------------------------------------

SECTIONS = {
    "tests": s1.section_tests,
    "attention": section_attention,
    "gap": section_gap,
    "engine": section_engine,
    "traffic": section_traffic,
    "pressure": section_pressure,
    "packing": section_packing,  # last: it uses the profiler
}


def headline(name: str, attempt: dict) -> str:
    if attempt["status"] == "failed":
        return "FAILED: " + attempt["error"].strip().splitlines()[-1]
    r = attempt["result"]
    if name == "tests":
        return f"exit code {r['exit_code']}, GPU {r['attestation']}"
    if name == "gap":
        return ", ".join(f"{m}: +{r[m]['gap_ms']['median']:.2f} ms (valid: {r[m]['valid']})" for m in (GPT2, TINYLLAMA))
    if name == "traffic":
        return ", ".join(
            f"{w}: {r[w]['speedup']['median']:.2f}x (valid: {r[w]['valid']})" for w in ("random", "shared")
        )
    return ", ".join(f"gate {letter}: {verdict}" for letter, verdict in r["gates"].items())


def main(argv: list[str] | None = None, *, number=2, sections=None, headline=headline, about=__doc__) -> int:
    """Run the sections of a session one after another. Later sessions use this too."""
    sections = sections or SECTIONS
    parser = argparse.ArgumentParser(description=about, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", default=",".join(sections), help="comma-separated sections: " + ", ".join(sections))
    chosen = parser.parse_args(argv).only.split(",")
    if unknown := set(chosen) - set(sections):
        parser.error(f"unknown section: {', '.join(sorted(unknown))}")
    if not gpu_record.has_gpu():
        print(f"GPU session {number} needs a CUDA device. Nothing was run and nothing was written.", file=sys.stderr)
        return 2
    env = gpu_record.environment()
    if problem := gpu_record.not_ready():
        print(f"GPU session {number} did not start: {problem}. Nothing was written.", file=sys.stderr)
        return 2
    torch.cuda.set_per_process_memory_fraction(min(1.0, s1.MEMORY_CAP / env["vram_bytes"]))

    # The code under test may not be committed, so the file is named after the hash of what can change GPU behaviour.
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    name = f"gpu_session_{number}/{stamp}-{env['files_sha256'][:9]}.json"
    static = ("clocks.max.sm", "clocks.max.mem", "power.limit", "vbios_version", "temperature.gpu", "clocks.sm")
    report: dict = {
        "protocol": f"GPU_SESSION_{number}_PROTOCOL.md",
        "env": env | {"at_start": gpu_record.nvidia_smi(*static)},
    }
    report["sections"] = {}
    telemetry, started = s1.Telemetry(interval_ms=200), time.monotonic()
    try:
        for section in chosen:
            print(f"[{time.monotonic() - started:5.0f} s] {section} ...", flush=True)
            record = s1.run_section(sections[section], telemetry)
            for sample in (s for a in record["attempts"] for s in a["telemetry"]):
                if watts(sample) > PLAUSIBLE_WATTS:
                    sample["power_error"] = True
            report["sections"][section] = record
            report["seconds"] = time.monotonic() - started
            path = gpu_record.save(name, report)
            print(f"  {headline(section, record['attempts'][-1])}", flush=True)
    finally:
        telemetry.stop()
    failed = [s for s, r in report["sections"].items() if r["attempts"][-1]["status"] == "failed"]
    print(f"\n{report['seconds'] / 60:.1f} min. Raw results: {path.relative_to(gpu_record.ROOT)}")
    print("Commit that file, together with tests.json and gpu_attestation.json if they changed.")
    if failed:
        print(f"FAILED sections: {', '.join(failed)}. Their errors are in the file.")
    return 1 if failed else 0


def watts(sample: dict) -> float:
    try:
        return float(sample["power.draw"])
    except ValueError:
        return 0.0


if __name__ == "__main__":
    raise SystemExit(main())
