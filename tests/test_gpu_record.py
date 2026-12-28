"""Recorded GPU results cannot be written by a CPU run, and go stale when GPU-relevant code changes."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

import gpu_record  # noqa: E402
import record_tests  # noqa: E402


@pytest.fixture
def repo(tmp_path):
    """A miniature repo with one file of each kind the attestation tracks, plus some it must ignore."""
    for name, text in {
        "pageforge/cache.py": "cache",
        "pageforge/kernels/kv_cache.py": "kernel",
        "pageforge/cli.py": "cli",
        "pageforge-rs/src/lib.rs": "rust",
        "pageforge-rs/Cargo.lock": "lock",
        "pageforge-rs/sim/src/main.rs": "sim",
        "uv.lock": "lock",
        "tests/conftest.py": "conftest",
        "tests/test_kernels.py": "pytestmark = pytest.mark.gpu",
        "tests/test_cli.py": "cpu only",
        "README.md": "readme",
    }.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    return tmp_path


def _attest(repo, **counts):
    files = gpu_record.file_hashes(repo)
    record = {
        "commit": "0123456789abcdef",
        "device": "test device",
        "driver": "1.0",
        "gpu_tests": {"passed": 5, "failed": 0, "not_run": 0} | counts,
        "files_sha256": gpu_record.combined_hash(files),
        "files": files,
    }
    path = repo / gpu_record.ATTESTATION
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(record))


def test_save_refuses_without_a_gpu_and_leaves_the_old_result(repo, monkeypatch):
    monkeypatch.setattr(gpu_record, "has_gpu", lambda: False)
    old = repo / gpu_record.RESULTS / "tests.json"
    old.parent.mkdir(parents=True)
    old.write_text("real GPU result")
    with pytest.raises(gpu_record.NoGpuError):
        gpu_record.save("tests.json", {}, dashboard=True, root=repo)
    assert old.read_text() == "real GPU result"
    assert not (repo / gpu_record.DASHBOARD).exists()


def test_every_benchmark_writes_results_through_save():
    """The guard only works if nothing goes around it."""
    for script in (ROOT / "benchmarks").glob("*.py"):
        if script.name not in ("gpu_record.py", "record_tests.py"):
            assert "write_text" not in script.read_text(encoding="utf-8"), script.name


@pytest.mark.parametrize(
    "counts,has_gpu,dirty,expected",
    [
        ({"passed": 0, "failed": 0, "not_run": 67}, False, "", "no CUDA device"),
        ({"passed": 60, "failed": 0, "not_run": 7}, True, "", "7 GPU tests did not run"),
        ({"passed": 0, "failed": 0, "not_run": 0}, True, "", "0 GPU tests did not run"),
        ({"passed": 67, "failed": 0, "not_run": 0}, True, " M pageforge/cache.py", "not committed"),
    ],
)
def test_incomplete_runs_do_not_attest(counts, has_gpu, dirty, expected):
    assert expected in record_tests.why_not_attest(counts, has_gpu, dirty)


def test_a_complete_gpu_run_attests_even_when_tests_fail():
    """A failure on the GPU is a result. It is recorded, and ``check`` reports it as failed."""
    assert record_tests.why_not_attest({"passed": 66, "failed": 1, "not_run": 0}, True, "") is None


def test_check_reports_verified_then_unverified_after_a_change(repo):
    assert gpu_record.check(repo)[0] == "unverified"  # nothing recorded yet
    _attest(repo)
    assert gpu_record.check(repo)[0] == "verified"
    for harmless in ("README.md", "pageforge/cli.py", "tests/test_cli.py", "pageforge-rs/sim/src/main.rs"):
        (repo / harmless).write_text("changed")
    assert gpu_record.check(repo)[0] == "verified"
    (repo / "pageforge/kernels/kv_cache.py").write_text("changed")
    state, reason = gpu_record.check(repo)
    assert state == "unverified" and "pageforge/kernels/kv_cache.py" in reason and "cache.py," not in reason


@pytest.mark.parametrize("name", ["pageforge/new.py", "tests/test_new.py", "pageforge-rs/src/new.rs"])
def test_a_new_gpu_file_invalidates_the_attestation(repo, name):
    _attest(repo)
    (repo / name).write_text("pytest.mark.gpu")
    assert gpu_record.check(repo)[0] == "unverified"


def test_line_endings_do_not_matter(repo):
    (repo / "uv.lock").write_bytes(b"a\nb\n")
    _attest(repo)
    (repo / "uv.lock").write_bytes(b"a\r\nb\r\n")
    assert gpu_record.check(repo)[0] == "verified"


@pytest.mark.parametrize("counts,state", [({"failed": 1}, "failed"), ({"not_run": 1}, "unverified")])
def test_a_failed_or_partial_run_is_not_verified(repo, counts, state):
    _attest(repo, **counts)
    assert gpu_record.check(repo)[0] == state


def test_not_run_is_counted_apart_from_passed():
    tests = {
        "tests/test_a.py::x": {"status": "passed", "gpu": False},
        "tests/test_a.py::y": {"status": "not_run", "gpu": True},
        "tests/test_b.py::z": {"status": "failed", "gpu": True},
    }
    rust = {"passed": 2, "failed": 0, "not_run": 0, "exit_code": 0}
    out = record_tests.summarise(rust, {"exit_code": 1, "tests": tests})
    assert (out["python"]["passed"], out["python"]["failed"], out["python"]["not_run"]) == (1, 1, 1)
    assert (out["total_passed"], out["total"]) == (3, 5)
    assert out["python"]["by_file"] == {"test_a": 2, "test_b": 1}
    assert record_tests.count(tests, gpu_only=True) == {"passed": 0, "failed": 1, "not_run": 1}
