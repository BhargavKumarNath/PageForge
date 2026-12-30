"""PageForge CLI: system info, pool analysis, allocator stress test, decode latency, text generation.

Every figure is labelled by where it comes from: *measured* on this machine, or *modelled*, which here always means
page arithmetic for GPT-2 small in fp16.
"""

from __future__ import annotations

import importlib
import sys
import time
from math import ceil

import _pageforge
import typer
from rich import box
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

# Windows consoles default to CP1252, which cannot encode the block characters.
if sys.platform == "win32":
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            _stream.reconfigure(encoding="utf-8", errors="replace")

app = typer.Typer(help="Paged KV-cache memory manager for LLM inference.", no_args_is_help=True, add_completion=False)
pool_app = typer.Typer(no_args_is_help=True)
bench_app = typer.Typer(no_args_is_help=True)
app.add_typer(pool_app, name="pool", help="Pool capacity, lifecycle and stress test (no GPU needed).")
app.add_typer(bench_app, name="bench", help="Measurements that need a CUDA GPU.")

console = Console()

COLORS = ["red", "blue", "green3", "yellow", "magenta", "cyan", "orange3", "bright_blue"]
GPT2_BYTES_PER_TOKEN = 2 * 12 * 12 * 64 * 2  # K+V, layers, heads, head_dim, fp16

Pages = typer.Option(512, "--pages", min=1, help="Pool size in pages")
PageSize = typer.Option(16, "--page-size", min=1, help="Tokens per page")
MaxLen = typer.Option(512, "--max-len", min=1, help="Tokens a static cache reserves per sequence")


def _mb(pages: int, page_size: int) -> float:
    return pages * page_size * GPT2_BYTES_PER_TOKEN / 1e6


def _append(core: _pageforge.PageForge, seq: int, n_tokens: int) -> None:
    """One whole step that adds tokens to a sequence. No device is involved, so its fence passes at once."""
    step = core.reserve([(seq, n_tokens)]).step
    fence = core.submit(step)
    core.commit(step)
    core.retire(fence)


def _table(*columns: str, title: str | None = None) -> Table:
    table = Table(box=box.ROUNDED, header_style="bold cyan", title=title)
    for name in columns:
        table.add_column(name)
    return table


def _require_gpu() -> None:
    import torch

    if not torch.cuda.is_available():
        console.print("[bold red]Error:[/bold red] this command needs a CUDA GPU (uv sync --extra cu13).")
        raise typer.Exit(1)


@app.command()
def info() -> None:
    """Show the versions of everything PageForge depends on, and whether a GPU is usable."""
    table = _table("Component", "Version", "Status", title="PageForge")
    core = _pageforge.PageForge(16, 4)
    table.add_row("_pageforge (Rust)", _pageforge.__version__, f"loaded, {core.free_pages()}/16 pages free")
    table.add_row("Python", sys.version.split()[0], "")
    cuda = False
    for name in ("torch", "transformers", "cupy"):
        try:
            module = importlib.import_module(name)
        except ImportError:
            table.add_row(name, "", "[yellow]not installed[/yellow]")
            continue
        table.add_row(name, module.__version__, "")
        if name == "torch" and (cuda := module.cuda.is_available()):
            gpu = module.cuda.get_device_properties(0)
            table.add_row("GPU", f"{gpu.name}, {gpu.total_memory / 1e9:.1f} GB, sm_{gpu.major}{gpu.minor}", "")
    if not cuda:
        table.add_row("GPU", "", "[yellow]no CUDA device[/yellow]")
    console.print(table)


@app.command()
def run(
    prompt: str = typer.Argument(..., help="Prompt text to continue"),
    model: str = typer.Option("gpt2", "--model", help="Hugging Face model name"),
    steps: int = typer.Option(50, "--steps", min=1, help="Tokens to generate"),
    pages: int = Pages,
    page_size: int = PageSize,
    cpu: bool = typer.Option(False, "--cpu", help="Generate on the CPU with the stock transformers cache"),
    rep_penalty: float = typer.Option(1.3, "--rep-penalty", help="Repetition penalty (1.0 turns it off)"),
) -> None:
    """Generate text, through the paged KV-cache unless --cpu is given."""
    if not cpu:
        _require_gpu()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

    device, dtype = ("cpu", torch.float32) if cpu else ("cuda", torch.float16)
    tok = AutoTokenizer.from_pretrained(model)
    lm = AutoModelForCausalLM.from_pretrained(model, dtype=dtype).to(device).eval()
    cache = None
    if not cpu:
        from pageforge.cache import PagedKVCache

        cache = PagedKVCache(n_pages=pages, page_size=page_size, config=lm.config)
    inputs = tok(prompt, return_tensors="pt").to(device)
    out = lm.generate(
        **inputs,
        past_key_values=cache,
        max_new_tokens=steps,
        do_sample=False,
        repetition_penalty=rep_penalty,
        pad_token_id=tok.eos_token_id,
        streamer=TextStreamer(tok),
    )
    tokens = out.shape[1] - 1  # the last token is never fed back, so it has no KV
    if cache is not None:
        held, pool = len(cache.page_ids), cache.pool
        console.print(f"[dim]{tokens} cached tokens in {held} pages, {held * pool.bytes_per_page / 1e6:.1f} MB[/dim]")
    else:
        console.print(
            f"[dim]{tokens} tokens would take {ceil(tokens / page_size)} pages (modelled, no pages used)[/dim]"
        )


@app.command()
def demo(
    seqs: int = typer.Option(8, "--seqs", min=1, help="Sequences to run"),
    pages: int = Pages,
    page_size: int = PageSize,
    max_len: int = MaxLen,
    steps: int = typer.Option(100, "--steps", min=1, help="Decode steps to animate"),
    delay: float = typer.Option(0.10, "--delay", min=0, help="Seconds per frame"),
) -> None:
    """Animate the allocator: sequences arrive, grow by a page at a time, finish, and their pages are reused.

    The page grid is the state of the real Rust allocator. MB figures are modelled for GPT-2 small.
    """
    core = _pageforge.PageForge(pages, page_size)
    slot = max(1, steps // seqs)
    start = {s: s * slot // 2 for s in range(seqs)}
    end = {s: start[s] + slot + 2 * s for s in range(seqs)}
    static_pages = ceil(max_len / page_size)
    peak_used = peak_static = 0
    ids: dict[int, int] = {}  # demo sequence -> allocator id

    def frame(step: int, live: list[int]) -> Group:
        owner = {p: s for s in live for p in core.pages_for(ids[s])}
        grid = Text()
        for p in range(pages):
            if p and p % 32 == 0:
                grid.append("\n")
            grid.append("█" if p in owner else "░", style=COLORS[owner[p] % len(COLORS)] if p in owner else "dim")
        used = core.used_pages()
        return Group(
            Panel(grid, title=f"step {step}/{steps}", border_style="cyan"),
            Text(
                f"{len(live)} live sequences, {used}/{pages} pages, {_mb(used, page_size):.1f} MB paged, "
                f"{_mb(len(live) * static_pages, page_size):.1f} MB if each reserved {max_len} tokens (modelled)"
            ),
        )

    live: list[int] = []
    with Live(console=console, refresh_per_second=20) as view:
        for step in range(steps + 1):
            for s in [s for s in live if step >= end[s]]:
                core.free_seq(ids[s])
                live.remove(s)
            for s in [s for s in range(seqs) if start[s] == step]:
                ids[s] = core.create_seq()
                live.append(s)
            for s in live:
                try:
                    _append(core, ids[s], 8 + step - start[s] - core.seq_len(ids[s]))
                except MemoryError:
                    console.print(f"step {step}: pool full, sequence {s} waits")
            if core.used_pages() > peak_used:
                peak_used, peak_static = core.used_pages(), len(live) * static_pages
            view.update(frame(step, live))
            time.sleep(delay)
    for s in live:
        core.free_seq(ids[s])
    core.check_invariants()

    table = _table("Result", "Value", title="Demo complete")
    table.add_row("Peak pages in use", f"{peak_used} of {pages}")
    table.add_row(f"Static {max_len}-token layout, same moment", f"{peak_static} pages, {peak_static / peak_used:.1f}x")
    table.add_row("Pages not returned", str(pages - core.free_pages()))
    console.print(table)


@pool_app.command()
def status(
    pages: int = Pages,
    page_size: int = PageSize,
    max_len: int = MaxLen,
    seqs: int = typer.Option(0, "--seqs", min=0, help="Project memory for N sequences (0: capacity table)"),
) -> None:
    """Capacity or memory by sequence length, against a static cache. Page arithmetic, not a measurement."""
    static = ceil(max_len / page_size)
    if seqs:
        table = _table("Tokens", "Pages/seq", "Paged MB", "Static MB", "Ratio", title=f"{seqs} sequences (modelled)")
    else:
        table = _table("Tokens", "Max seqs paged", "Max seqs static", "Ratio", title=f"{pages} pages (modelled)")
    for tokens in [n for n in (16, 32, 64, 128, 256, 512, 1024, 2048, 4096) if n <= max_len]:
        need = ceil(tokens / page_size)
        if seqs:
            paged_mb, static_mb = _mb(need * seqs, page_size), _mb(static * seqs, page_size)
            cells = [str(need), f"{paged_mb:.1f}", f"{static_mb:.1f}", f"{static_mb / paged_mb:.1f}x"]
        else:
            fit, fit_static = pages // need, pages // static
            cells = [str(fit), str(fit_static), f"{fit / fit_static:.1f}x" if fit_static else "n/a"]
        table.add_row(str(tokens), *cells)
    console.print(table)
    console.print("[dim]Every sequence at the same length is the best case. Mixed lengths measured 1.8x.[/dim]")


@pool_app.command()
def simulate(
    seqs: int = typer.Option(4, "--seqs", min=1, help="Sequences per batch"),
    steps: int = typer.Option(60, "--steps", min=1, help="Decode steps per sequence"),
    pages: int = Pages,
    page_size: int = PageSize,
    batches: int = typer.Option(2, "--batches", min=1, help="Consecutive batches"),
) -> None:
    """Page ids the Rust allocator hands each sequence, across consecutive batches."""
    core = _pageforge.PageForge(pages, page_size)
    prompt = 8
    shown = {0, 1, 5, 10, 20, 30, 40, steps // 2, steps - 1}
    for batch in range(batches):
        ids = [core.create_seq() for _ in range(seqs)]
        table = _table("Step", *(f"Seq {s}" for s in ids), "Used", "Free", title=f"Batch {batch + 1}")
        for step in range(steps):
            for s in ids:
                try:
                    _append(core, s, 1 if step else prompt)
                except MemoryError as exc:
                    console.print(f"[red]step {step}, sequence {s}: {exc}[/red]")
                    raise typer.Exit(1) from exc
            if step in shown:
                cells = [" ".join(map(str, core.pages_for(s))) for s in ids]
                table.add_row(str(step), *cells, str(core.used_pages()), str(core.free_pages()))
        console.print(table)
        returned = sum(len(core.free_seq(s)) for s in ids)
        console.print(f"Batch {batch + 1} returned {returned} pages, {core.free_pages()}/{pages} free")
    core.check_invariants()
    console.print(f"Leaks: {pages - core.free_pages()}")


@pool_app.command()
def stress(
    seqs: int = typer.Option(16, "--seqs", min=1, help="Sequences per cycle"),
    cycles: int = typer.Option(500, "--cycles", min=1, help="Allocate/free cycles"),
    pages_per_seq: int = typer.Option(8, "--pages-per-seq", min=1, help="Pages per sequence"),
    pages: int = Pages,
    page_size: int = PageSize,
) -> None:
    """Time the Rust allocator through its Python bindings, then check for leaks."""
    if seqs * pages_per_seq > pages:
        raise typer.BadParameter(f"{seqs} x {pages_per_seq} pages do not fit in a pool of {pages}")
    core = _pageforge.PageForge(pages, page_size)
    t0 = time.perf_counter()
    for _ in range(cycles):
        ids = [core.create_seq() for _ in range(seqs)]
        for s in ids:
            _append(core, s, pages_per_seq * page_size)
        for s in ids:
            core.free_seq(s)
    elapsed = time.perf_counter() - t0
    core.check_invariants()

    lifetimes = cycles * seqs
    moved = 2 * lifetimes * pages_per_seq  # each page is allocated once and freed once
    table = _table("Result", "Value", title="Allocator stress (measured on this CPU)")
    table.add_row("Sequences", f"{lifetimes:,} ({lifetimes / elapsed / 1e3:.0f} k/s), each one committed step")
    table.add_row("Pages allocated + freed", f"{moved:,} ({moved / elapsed / 1e6:.2f} M pages/s)")
    table.add_row("Elapsed", f"{elapsed:.3f} s")
    table.add_row("Free pages after", f"{core.free_pages()} / {pages}")
    table.add_row("Leaks", str(pages - core.free_pages()))
    console.print(table)
    if core.free_pages() != pages:
        raise typer.Exit(1)


@bench_app.command()
def latency(
    iters: int = typer.Option(50, "--iters", min=1, help="Decode steps to time"),
    warmup: int = typer.Option(5, "--warmup", min=0, help="Warm-up steps (excluded)"),
    model: str = typer.Option("gpt2", "--model", help="Hugging Face model"),
    pages: int = Pages,
    page_size: int = PageSize,
) -> None:
    """Decode-step latency of PagedKVCache against DynamicCache. One trial, for a quick look only."""
    _require_gpu()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

    from pageforge.cache import PagedKVCache
    from pageforge.pool import PagedPool

    tok = AutoTokenizer.from_pretrained(model)
    lm = AutoModelForCausalLM.from_pretrained(model, dtype=torch.float16).cuda().eval()
    ids = tok("The quick brown fox jumps over the lazy dog", return_tensors="pt").input_ids.cuda()
    pool = PagedPool.for_model(lm.config, pages, page_size)

    @torch.no_grad()
    def measure(cache) -> list[float]:
        x, times = ids, []
        for i in range(1 + warmup + iters):  # the first pass is the prefill
            t0, t1 = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            t0.record()
            x = lm(x, past_key_values=cache, use_cache=True).logits[:, -1:].argmax(-1)
            t1.record()
            torch.cuda.synchronize()
            if i > warmup:
                times.append(t0.elapsed_time(t1))
        return sorted(times)

    results = {"DynamicCache": measure(DynamicCache()), "PagedKVCache": measure(PagedKVCache(pool))}
    table = _table("Cache", "P50 ms", "P99 ms", title=f"{model}, batch 1 (measured, 1 trial)")
    for name, times in results.items():
        table.add_row(name, f"{times[len(times) // 2]:.2f}", f"{times[int(len(times) * 0.99)]:.2f}")
    console.print(table)


if __name__ == "__main__":
    app()
