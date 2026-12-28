"""CLI commands that need neither a GPU nor a model download."""

from __future__ import annotations

import re

import pytest
from typer.testing import CliRunner

pytest.importorskip("_pageforge")

from pageforge.cli import app  # noqa: E402


def _run(*args: str) -> str:
    result = CliRunner().invoke(app, list(args))
    assert result.exit_code == 0, result.output
    return result.output


def test_info_reports_the_rust_extension():
    out = _run("info")
    assert "_pageforge (Rust)" in out and "loaded" in out


def test_stress_reports_sequences_and_pages_separately():
    """It used to divide sequence operations by time and call the result pages/sec."""
    out = _run("pool", "stress", "--cycles", "20", "--seqs", "4", "--pages-per-seq", "8")
    seqs, pages = (int(re.search(rf"{label}\D+([\d,]+)", out)[1].replace(",", "")) for label in ("Sequences", "freed"))
    assert seqs == 20 * 4
    assert pages == seqs * 8 * 2
    assert "512 / 512" in out


def test_simulate_recovers_the_pool_between_batches():
    out = _run("pool", "simulate", "--seqs", "2", "--steps", "20", "--pages", "4")  # 4 pages: batch 2 must reuse
    assert "Batch 2 returned 4 pages, 4/4 free" in out
    assert "Leaks: 0" in out


def test_simulate_fails_when_the_pool_is_too_small():
    result = CliRunner().invoke(app, ["pool", "simulate", "--seqs", "4", "--steps", "60", "--pages", "4"])
    assert result.exit_code == 1 and "out of pages" in result.output


def test_status_is_labelled_as_modelled():
    assert "modelled" in _run("pool", "status")
    assert "modelled" in _run("pool", "status", "--seqs", "32")


def test_demo_reports_what_happened_not_literals():
    small = _run("demo", "--steps", "40", "--delay", "0", "--seqs", "2")
    large = _run("demo", "--steps", "40", "--delay", "0", "--seqs", "8", "--max-len", "256")
    peaks = [re.search(r"Peak pages in use\W+(\d+)", out)[1] for out in (small, large)]
    assert peaks[0] != peaks[1]
    assert all(re.search(r"Pages not returned\W+0\b", out) for out in (small, large))
    assert "8-32x" not in small


@pytest.mark.parametrize("command", [["config", "set", "pool.n_pages", "8"], ["bench", "vram"], ["bench", "multi"]])
def test_removed_commands_are_gone(command):
    assert CliRunner().invoke(app, command).exit_code == 2
