"""Shared fixtures and three-valued test status: passed, failed, not run.

A test that needs a GPU and did not get one is *not run*. pytest calls that "skipped"; the summary line printed at the
end, and the JSON written when ``PAGEFORGE_STATUS_JSON`` is set, say what it means.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest
import torch


def _missing_gpu() -> str:
    if not torch.cuda.is_available():
        return "no CUDA device"
    try:
        import cupy  # noqa: F401
    except ImportError:
        return "CuPy not installed"
    return ""


NO_GPU = _missing_gpu()
NO_CXX = "" if shutil.which("g++") or shutil.which("clang++") else "no g++ or clang++ to build the kernels with"
_status: dict[str, dict] = {}


def pytest_collection_modifyitems(items):
    for item in items:
        needs_gpu = "gpu" in item.keywords or "model" in item.keywords
        _status[item.nodeid] = {"status": "not_run", "gpu": needs_gpu}
        if needs_gpu and NO_GPU:
            item.add_marker(pytest.mark.skip(reason=f"GPU test not run: {NO_GPU}"))
        elif "cxx" in item.keywords and NO_CXX:
            item.add_marker(pytest.mark.skip(reason=f"not run: {NO_CXX}"))


def pytest_deselected(items):
    for item in items:
        _status.pop(item.nodeid, None)


def pytest_runtest_logreport(report):
    entry = _status.setdefault(report.nodeid, {"status": "not_run", "gpu": False})
    if report.failed:  # in setup, call or teardown
        entry["status"] = "failed"
    elif report.when == "call" and report.passed and entry["status"] != "failed":
        entry["status"] = "passed"


def pytest_terminal_summary(terminalreporter):
    n = {s: sum(t["status"] == s for t in _status.values()) for s in ("passed", "failed", "not_run")}
    gpu = sum(t["status"] == "not_run" and t["gpu"] for t in _status.values())
    terminalreporter.write_line(
        f"status: {n['passed']} passed, {n['failed']} failed, {n['not_run']} not run ({gpu} need a GPU)"
    )
    if path := os.environ.get("PAGEFORGE_STATUS_JSON"):
        Path(path).write_text(json.dumps(_status, indent=1), encoding="utf-8")


@pytest.fixture(scope="session")
def gpt2():
    """GPT-2 small in fp16 on the GPU, plus its tokenizer."""
    from transformers import AutoTokenizer, GPT2LMHeadModel

    tok = AutoTokenizer.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2").cuda().half().eval()
    return model, tok
