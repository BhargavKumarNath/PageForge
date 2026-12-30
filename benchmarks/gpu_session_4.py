"""GPU session 4: gates B, C, D, E, F and G again, with the fast kernel build as the engine's default.

    uv run --locked --extra cu13 python benchmarks/gpu_session_4.py

Questions, methods and decision rules were fixed in advance in GPU_SESSION_4_PROTOCOL.md. The sections are those of
session 2. Only the meaning of the variants of the decode kernel is new.
"""

from __future__ import annotations

import functools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import gpu_session_2 as s2  # noqa: E402

VARIANTS = {"paged": {"fast": True}, "no_tags": {"fast": True, "tags": False}, "exact": {}}
GATES = {"B": ("paged", "flash", 1.10), "C": ("exact", "paged", 1.05), "F": ("paged", "no_tags", 1.01)}

SECTIONS = {
    "attention": functools.partial(s2.section_attention, variants=VARIANTS, gates=GATES),
    "engine": s2.section_engine,
    "pressure": s2.section_pressure,
    "packing": s2.section_packing,  # last: it uses the profiler
}

if __name__ == "__main__":
    raise SystemExit(s2.main(number=4, sections=SECTIONS, about=__doc__))
