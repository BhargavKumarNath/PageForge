"""Collect what the dashboard shows of the GPU sessions into one file.

    uv run --locked --extra cu13 python benchmarks/export_dashboard.py

It measures nothing. Every number is copied or derived from the raw results of the sessions, and ``sources`` names their
files. The dashboard deploys from its own folder, so it cannot read ``benchmarks/results/`` itself.
"""

from __future__ import annotations

import json
import sys
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import gpu_record  # noqa: E402

NAME = "sessions.json"
QWEN3, TINYLLAMA = "Qwen/Qwen3-0.6B", "TinyLlama/TinyLlama-1.1B-Chat-v1.0"


def summary(root: Path = gpu_record.ROOT) -> dict:
    results = root / gpu_record.RESULTS
    sources: set[str] = set()

    def section(session: int, name: str) -> dict:
        """The section's last attempt in the newest file that completed it."""
        for path in sorted((results / f"gpu_session_{session}").glob("*.json"), reverse=True):
            record = json.loads(path.read_text("utf-8"))
            done = record["sections"].get(name, {"attempts": [{"status": "not run"}]})["attempts"][-1]
            if done["status"] == "completed":
                sources.add(path.relative_to(results).as_posix())
                stamp = path.name[:8]
                return done["result"] | {"day": f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:]}", "env": record["env"]}
        raise FileNotFoundError(f"no completed {name} section in session {session}")

    old, new = section(2, "attention"), section(4, "attention")
    kernel = []
    for case, now in new["cases"].items():
        ms, before = now["median_ms_per_layer"], old["cases"][case]["gates"]["B"]["median"]
        ratios = {g: now["gates"][g]["median"] for g in "BCF"}
        kernel.append(
            # Medians, except check: the upper end of its 95% interval, because the goal is an upper limit.
            {"case": case, "decides": now["decides"], "ms": ms["paged"], "flash_ms": ms["flash"], "before": before}
            | {"to_flash": ratios["B"], "exact_to_fast": ratios["C"], "check": now["gates"]["F"]["high"]}
        )

    engines = {"before": section(2, "engine"), "now": section(4, "engine")}
    steps = [
        {"model": model, "batch": int(batch)}
        | {
            when: {"step_ms": x["graphs"]["step_ms"]["median"], "of_floor": x["graphs"]["efficiency"]["median"]}
            for when, engine in engines.items()
            for x in [engine[model]["steps"][batch]]
        }
        for model, batch in ((QWEN3, "1"), (QWEN3, "8"), (QWEN3, "32"), (TINYLLAMA, "32"))
    ]

    pressure, packing, ceiling = section(4, "pressure"), section(4, "packing"), section(5, "ceiling")
    runs = [r for rs in pressure["runs"].values() for r in rs]
    gap, traffic = section(2, "gap"), section(2, "traffic")
    launch = section(1, "graph")["launch_cost"]
    sweep = json.loads((results / "phase4.json").read_text("utf-8"))["sweeps"]
    sources.add("phase4.json")
    fixed = sweep["static_512_sequences_in_budget"]
    return {
        "version": tomllib.loads((root / "pyproject.toml").read_text("utf-8"))["project"]["version"],
        "measured_on": new["day"],
        "driver": new["env"]["driver"],
        "gates": {
            **new["gates"],
            "D": engines["now"]["gates"]["D"],
            "E": packing["gates"]["E"],
            "G": pressure["gates"]["G"],
        },
        "kernel": kernel,
        "steps": steps,
        "pressure": {
            "logit_rows": runs[0]["logit_rows"],
            "different": max(r["logit_rows_different"] for r in runs),
            "requests": pressure["setup"]["requests"],
            "other_tokens_if_not_exact": pressure["not_exact"]["requests_with_other_tokens"],
        },
        "packing": {"by_formula": packing["bound"]["median"], "at_most": ceiling["answer"]["median"], "goal": 1.5},
        "cache": {
            model: {
                "dynamic_ms": gap[model]["p50_ms"]["dynamic"]["median"],
                "paged_ms": gap[model]["p50_ms"]["paged"]["median"],
                "gap_ms": gap[model]["gap_ms"]["median"],  # of trials in pairs, so not the difference of the two
            }
            for model in ("gpt2", TINYLLAMA)
        },
        "traffic": {
            "measured_on": traffic["day"],
            **{
                load: {
                    "pageforge": traffic[load]["tokens_per_second"]["pageforge"]["median"],
                    "transformers": traffic[load]["tokens_per_second"][traffic[load]["best_transformers"]]["median"],
                    "speedup": traffic[load]["speedup"]["median"],
                }
                for load in ("random", "shared")
            },
        },
        "launch": {"kernels": launch["kernels"]} | launch["median"],
        "mixed_lengths": {
            "sequences": sweep["page_size"]["16"]["capacity_mean"],
            "static": fixed,
            "ratio": sweep["page_size"]["16"]["capacity_vs_static_x"],
            "tokens": sweep["seq_len_range"],
        },
        "sources": sorted(sources),
    }


if __name__ == "__main__":
    path = gpu_record.save(NAME, summary(), dashboard=True)
    print(f"wrote {path.relative_to(gpu_record.ROOT)} and the dashboard's copy")
