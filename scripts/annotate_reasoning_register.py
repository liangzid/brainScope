#!/usr/bin/env python3
"""Annotate the reasoning-register pilot under the v3 protocol (2026-11-11).

Concatenates the five reasoning-register parquets and runs the per-system
DeepSeek annotation (same protocol as the main corpus), checkpointed per
system under benchmark_reasoning/annotated/, then merges to one parquet.

Run inside the off-peak window with DEEPSEEK_API_KEY set (direct API).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

from brainscope.benchmark.annotate_v3 import run_system
from brainscope.benchmark.ontology_v3 import SYSTEMS, ALL_DIMS_V3

REG_DIR = Path.home() / "data_brainScope" / "benchmark_reasoning"
SOURCES = ["gsm8k", "math", "logiqa", "gut-logic", "gut-science", "wiki"]
OUT_DIR = REG_DIR / "annotated"


def load_pilot() -> pd.DataFrame:
    frames = [pd.read_parquet(REG_DIR / f"{s}.parquet")[["unit_id", "text"]]
              for s in SOURCES]
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        sys.exit("DEEPSEEK_API_KEY not set")
    units = load_pilot()
    print(f"reasoning-register pilot: {len(units)} units")
    for system in SYSTEMS:
        run_system(system, units, OUT_DIR, api_key, workers=8)
    merged = units
    for system in SYSTEMS:
        part = pd.read_parquet(OUT_DIR / f"{system}.parquet").drop(
            columns=["error"], errors="ignore")
        merged = merged.merge(part, on="unit_id", how="left")
    complete = int(merged[ALL_DIMS_V3].notna().all(axis=1).sum())
    merged.to_parquet(REG_DIR / "reasoning_register_annotated.parquet")
    print(f"merged {complete}/{len(merged)} complete rows")


if __name__ == "__main__":
    main()
