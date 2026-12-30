"""The dashboard's copy of the GPU sessions must be what the raw results say."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

import export_dashboard  # noqa: E402
import gpu_record  # noqa: E402


def test_the_dashboard_shows_the_newest_results():
    for folder in (gpu_record.RESULTS, gpu_record.DASHBOARD):
        saved = json.loads((ROOT / folder / export_dashboard.NAME).read_text("utf-8"))
        assert saved == export_dashboard.summary(), "run benchmarks/export_dashboard.py"


def test_a_failed_or_missing_section_does_not_count(tmp_path):
    source = ROOT / gpu_record.RESULTS
    for path in source.glob("gpu_session_[1245]/*.json"):
        copy = tmp_path / path.relative_to(ROOT)
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_bytes(path.read_bytes())
    (tmp_path / gpu_record.RESULTS / "phase4.json").write_bytes((source / "phase4.json").read_bytes())
    (tmp_path / "pyproject.toml").write_bytes((ROOT / "pyproject.toml").read_bytes())
    want = export_dashboard.summary(tmp_path)
    crashed = {"env": {}, "sections": {"engine": {"attempts": [{"status": "failed", "error": "x"}]}}}
    (tmp_path / gpu_record.RESULTS / "gpu_session_4/20991231T000000Z-0.json").write_text(json.dumps(crashed))
    assert export_dashboard.summary(tmp_path) == want
