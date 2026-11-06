#!/usr/bin/env python3
"""Repair v3 system parquets after the 402 error-storm (2026-11-05).

The direct-API balance failure wrote error rows (all dims None) for units
that already had valid scores from earlier phases. Because run_system's
final save uses drop_duplicates(unit_id, keep='last'), late error rows
clobbered earlier successes, and the merged manifest showed only 4,790
complete rows out of 9,388.

Fix, per system parquet:
  1. Prefer rows whose first dim is non-null when deduplicating unit_id.
  2. Count genuine gaps (no non-null row at all) and re-annotate them by
     calling run_system (its resume logic treats null rows as not-done).
  3. Merge all 15 systems and SAVE manifest_annotated_v3.parquet
     (the CLI merge returned the frame without writing it).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

from brainscope.benchmark.annotate_v3 import run_system, V3_DIR, merge_v3
from brainscope.benchmark.ontology_v3 import SYSTEMS

MANIFEST_OUT = V3_DIR.parent / "manifest_annotated_v3.parquet"


def repair_one(system: str) -> int:
    """Dedupe preferring valid rows; return count of genuine gaps."""
    path = V3_DIR / f"{system}.parquet"
    df = pd.read_parquet(path)
    first = SYSTEMS[system]["dims"][0]
    df["_ok"] = df[first].notna()
    # Valid rows first so drop_duplicates keeps them over later error rows
    df = (df.sort_values("_ok", ascending=False)
            .drop_duplicates("unit_id", keep="first")
            .drop(columns=["error"], errors="ignore")
            .drop(columns=["_ok"])
            .sort_values("unit_id"))
    df.to_parquet(path)
    gaps = int(df[first].isna().sum())
    print(f"[{system}] rows={len(df)}, genuine gaps={gaps}")
    return gaps


def main() -> None:
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        sys.exit("DEEPSEEK_API_KEY not set")
    units = pd.read_parquet(V3_DIR.parent / "manifest.parquet")[["unit_id", "text"]]
    total_gaps = 0
    for system in SYSTEMS:
        total_gaps += repair_one(system)
    print(f"total genuine gaps to re-annotate: {total_gaps}")
    if total_gaps:
        for system in SYSTEMS:
            run_system(system, units, V3_DIR, api_key, workers=12)
    merged = merge_v3(V3_DIR, pd.read_parquet(V3_DIR.parent / "manifest.parquet"))
    merged.to_parquet(MANIFEST_OUT)
    print(f"saved {MANIFEST_OUT}, rows={len(merged)}")


if __name__ == "__main__":
    main()
