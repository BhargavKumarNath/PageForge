"""Run every test suite and record each test as passed, failed or not run.

    uv run python benchmarks/record_tests.py

The status always goes to ``build/test-status.json``, which is not committed. On the GPU machine, when every GPU test
ran on committed code, it also updates ``benchmarks/results/tests.json``, the dashboard's copy, and the attestation
(see ``gpu_record.py``). A run without a GPU, or with GPU tests left out, never touches those files.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import gpu_record  # noqa: E402

ROOT = gpu_record.ROOT
STATUS = ROOT / "build" / "test-status.json"


def run_cargo() -> dict:
    proc = subprocess.run(["cargo", "test", "--quiet"], cwd=ROOT / "pageforge-rs", capture_output=True, text=True)
    totals = [0, 0, 0]
    for m in re.finditer(r"test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored", proc.stdout):
        totals = [t + int(n) for t, n in zip(totals, m.groups())]
    return {"passed": totals[0], "failed": totals[1], "not_run": totals[2], "exit_code": proc.returncode}


def run_pytest() -> dict:
    """Run pytest; tests/conftest.py writes one ``{status, gpu}`` entry per test."""
    STATUS.parent.mkdir(exist_ok=True)
    raw = STATUS.with_name("pytest-status.json")
    raw.unlink(missing_ok=True)
    env = os.environ | {"PAGEFORGE_STATUS_JSON": str(raw)}
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], cwd=ROOT, env=env)
    tests = json.loads(raw.read_text()) if raw.exists() else {}
    return {"exit_code": proc.returncode, "tests": tests}


def count(tests: dict[str, dict], *, gpu_only: bool = False) -> dict[str, int]:
    chosen = [t["status"] for t in tests.values() if t["gpu"] or not gpu_only]
    return {s: chosen.count(s) for s in ("passed", "failed", "not_run")}


def summarise(rust: dict, python: dict) -> dict:
    counts = count(python["tests"])
    by_file: dict[str, int] = {}
    for name in python["tests"]:
        stem = Path(name.split("::")[0]).stem
        by_file[stem] = by_file.get(stem, 0) + 1
    return {
        "rust": rust,
        "python": {"collected": len(python["tests"]), **counts, "by_file": by_file, "exit_code": python["exit_code"]},
        "total_passed": rust["passed"] + counts["passed"],
        "total": sum(rust[s] + counts[s] for s in ("passed", "failed", "not_run")),
    }


def why_not_attest(gpu_counts: dict, has_gpu: bool, dirty: str) -> str | None:
    """The reason this run may not replace the recorded GPU results, or None if it may."""
    if not has_gpu:
        return "no CUDA device"
    if gpu_counts["not_run"] or not (gpu_counts["passed"] + gpu_counts["failed"]):
        return f"{gpu_counts['not_run']} GPU tests did not run"
    if dirty:
        return f"GPU-relevant files are not committed:\n{dirty}"
    return None


def main() -> int:
    rust, python = run_cargo(), run_pytest()
    summary = summarise(rust, python)
    gpu_counts = count(python["tests"], gpu_only=True)
    STATUS.write_text(json.dumps(summary | {"gpu_tests": gpu_counts, "tests": python["tests"]}, indent=2) + "\n")

    for label, c in (("rust", rust), ("python", summary["python"]), ("  of which gpu", gpu_counts)):
        print(f"{label:>14}: {c['passed']} passed, {c['failed']} failed, {c['not_run']} not run")

    dirty = gpu_record.git("status", "--porcelain", "--", *gpu_record.gpu_files())
    reason = why_not_attest(gpu_counts, gpu_record.has_gpu(), dirty)
    if reason:
        print(f"recorded GPU results left as they were: {reason}")
    else:
        env = gpu_record.environment()
        files = gpu_record.file_hashes()
        gpu_record.save(
            "tests.json", {"measured_at": env["recorded_at"], "gpu": env["device"]} | summary, dashboard=True
        )
        attestation = env | {"gpu_tests": gpu_counts, "files_sha256": gpu_record.combined_hash(files), "files": files}
        gpu_record.save(gpu_record.ATTESTATION.name, attestation)
        print(f"wrote {gpu_record.ATTESTATION}")
    return 1 if rust["exit_code"] or python["exit_code"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
