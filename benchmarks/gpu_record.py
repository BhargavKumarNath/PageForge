"""Recorded GPU results: who may write them, and whether they still describe the current code.

``benchmarks/results/`` and ``dashboard/lib/measured/`` hold real GPU measurements. Everything that writes there goes
through ``save``, which refuses without a CUDA device. ``gpu_attestation.json`` ties the last GPU test run to a commit,
a device, a driver and a hash of every file that can change GPU behaviour.

    uv run python benchmarks/gpu_record.py             # report: GPU verified, unverified or failed
    uv run python benchmarks/gpu_record.py --require   # exit 1 unless verified (the release gate)
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path("benchmarks/results")
DASHBOARD = Path("dashboard/lib/measured")
ATTESTATION = RESULTS / "gpu_attestation.json"

# Anything that can change what the GPU runs. uv.lock pins torch, CuPy and NVRTC.
_GLOBS = (
    "pageforge/**/*.py",
    "pageforge/kernels/*.*",
    "pageforge-rs/src/**/*.rs",
    "pageforge-rs/Cargo.*",
    "uv.lock",
    "tests/conftest.py",
)
_CPU_ONLY = {"pageforge/cli.py"}


class NoGpuError(RuntimeError):
    """A run without a GPU tried to write a recorded GPU result."""


def gpu_files(root: Path = ROOT) -> list[str]:
    """Repo-relative paths of all GPU-relevant files, including every test file that has ``gpu`` tests."""
    found = {p for g in _GLOBS for p in root.glob(g)}
    found |= {p for p in root.glob("tests/test_*.py") if "pytest.mark.gpu" in p.read_text(encoding="utf-8")}
    return sorted(set(p.relative_to(root).as_posix() for p in found) - _CPU_ONLY)


def file_hashes(root: Path = ROOT) -> dict[str, str]:
    return {f: _hash(root / f) for f in gpu_files(root)}


def _hash(path: Path) -> str:
    # Line endings are normalised so a Windows checkout hashes the same as a Linux one.
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def combined_hash(files: dict[str, str]) -> str:
    return hashlib.sha256("".join(f"{h}  {f}\n" for f, h in sorted(files.items())).encode()).hexdigest()


def git(*args: str, root: Path = ROOT) -> str:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True).stdout.strip()


def has_gpu() -> bool:
    import torch

    return torch.cuda.is_available()


def nvidia_smi(*fields: str) -> dict[str, str]:
    """Query fields from nvidia-smi. A field the driver does not expose (common under WSL2) reads "unavailable"."""
    out = {}
    for field in fields:
        try:
            cmd = ["nvidia-smi", "-i", "0", f"--query-gpu={field}", "--format=csv,noheader,nounits"]
            value = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=20).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            value = ""
        out[field] = "unavailable" if not value or value.startswith("[") else value
    return out


def not_ready(celsius: int = 50, patience: float = 900) -> str | None:
    """Why a benchmark must not start now, or None. Waits for the GPU to cool down, and keeps the laptop awake."""
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)  # no sleep until this process ends
        status = (ctypes.c_ubyte * 12)()
        ctypes.windll.kernel32.GetSystemPowerStatus(status)
        if status[0] != 1:
            return "the laptop is not on mains power"
    cmd = ["nvidia-smi", "-i", "0", "--query-compute-apps=pid,process_name", "--format=csv,noheader"]
    apps = subprocess.run(cmd, capture_output=True, text=True).stdout.splitlines()
    if others := [a for a in apps if a.split(",")[0].strip() != str(os.getpid())]:
        return f"other programs use the GPU: {'; '.join(others)}"
    deadline = time.monotonic() + patience
    while (now := nvidia_smi("temperature.gpu")["temperature.gpu"]).isdigit() and int(now) > celsius:
        if time.monotonic() > deadline:
            return f"the GPU is still at {now} C"
        time.sleep(5)
    return None


def environment(root: Path = ROOT) -> dict:
    import platform

    import cupy
    import torch
    import transformers

    gpu = torch.cuda.get_device_properties(0)
    scripts = sorted((root / "benchmarks").rglob("*.py")) + [root / "benchmarks/flash/flash.cubin.gz"]
    return {
        "files_sha256": combined_hash(file_hashes(root)),
        "benchmarks": {p.relative_to(root).as_posix(): _hash(p) for p in scripts},
        "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit": git("rev-parse", "HEAD", root=root),
        "dirty_files": git("status", "--porcelain", root=root).splitlines(),
        "device": gpu.name,
        "vram_bytes": gpu.total_memory,
        "sm": f"sm_{gpu.major}{gpu.minor}",
        "driver": nvidia_smi("driver_version")["driver_version"],
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cupy": cupy.__version__,
        "transformers": transformers.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
    }


def save(name: str, result: dict, *, dashboard: bool = False, root: Path = ROOT) -> Path:
    """Write ``benchmarks/results/<name>``, and the dashboard's copy if asked. The only way to write there."""
    if not has_gpu():
        raise NoGpuError(f"refusing to write {RESULTS / name}: no CUDA device, so this is not a GPU result")
    for folder in (RESULTS, DASHBOARD) if dashboard else (RESULTS,):
        path = root / folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        part.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        part.replace(path)  # atomic: a crash cannot leave half a file over an old result
    return root / RESULTS / name


def check(root: Path = ROOT) -> tuple[str, str]:
    """``("verified" | "unverified" | "failed", reason)`` for the code as it stands."""
    path = root / ATTESTATION
    if not path.exists():
        return "unverified", f"{ATTESTATION} does not exist: no attested GPU run yet"
    record = json.loads(path.read_text(encoding="utf-8"))
    now = file_hashes(root)
    if combined_hash(now) != record["files_sha256"]:
        then = record["files"]
        changed = sorted(f for f in now.keys() | then.keys() if now.get(f) != then.get(f))
        return "unverified", f"changed since the GPU run at {record['commit'][:9]}: {', '.join(changed)}"
    counts, where = record["gpu_tests"], f"{record['device']}, driver {record['driver']}, {record['commit'][:9]}"
    summary = f"{counts['passed']} passed, {counts['failed']} failed, {counts['not_run']} not run on {where}"
    if counts["failed"]:
        return "failed", summary
    if counts["not_run"] or not counts["passed"]:
        return "unverified", summary
    return "verified", summary


def main() -> int:
    state, reason = check()
    print(f"GPU {state}: {reason}")
    return 1 if "--require" in sys.argv[1:] and state != "verified" else 0


if __name__ == "__main__":
    raise SystemExit(main())
