#!/usr/bin/env python3
"""Register-balance analysis: does the reasoning register give every
ontology system a variance home? (2026-11-11, 团长 balance directive)

Compiles three evidence blocks over the annotated reasoning-register
pilot:
  1. Register fingerprints: per-source mean profile on key systems
     (which register feeds which systems, Cohen's d vs narrative base).
  2. Variance lift: per-dimension SD in base vs base+pilot pooled, and
     the share of each dim's total variance contributed by the pilot.
  3. Balance sheet: per-system max |d| across registers (does ANY
     register elevate it), flagging systems with no variance home.

Usage:
    uv run python scripts/balance_analysis.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from brainscope.benchmark.ontology_v3 import SYSTEMS, ALL_DIMS_V3, SYSTEM_OF_DIM

BASE = Path.home() / "data_brainScope" / "benchmark_full" / "manifest_annotated_v3.parquet"
PILOT = Path.home() / "data_brainScope" / "benchmark_reasoning" / "reasoning_register_annotated.parquet"
SOURCES = ["gsm8k", "math", "logiqa", "gut-logic", "gut-science"]


def system_mean(df: pd.DataFrame) -> pd.Series:
    """Mean score per system (average over its child dimensions)."""
    return pd.Series({s: df[spec["dims"]].mean().mean()
                      for s, spec in SYSTEMS.items()})


def main() -> None:
    base = pd.read_parquet(BASE)
    pilot = pd.read_parquet(PILOT).dropna(subset=ALL_DIMS_V3)
    src = (pilot["source"].astype(str)
           if "source" in pilot else
           pilot["unit_id"].str.split("_").str[0])
    base_sd = base[ALL_DIMS_V3].std()
    base_mean = base[ALL_DIMS_V3].mean()

    print("== 1. Register fingerprints (Cohen's d vs narrative base, "
          "per source) ==")
    d_table = {}
    for source in SOURCES:
        g = pilot[src == source]
        d = (g[ALL_DIMS_V3].mean() - base_mean) / base_sd
        d_table[source] = d
        top = d.map(lambda v: f"{v:+.1f}").sort_values(key=lambda s: s.astype(float),
                                                       ascending=False)[:4]
        print(f"[{source:11s} n={len(g):3d}] " +
              ", ".join(f"{k} {v}" for k, v in top.items()))
    d_tab = pd.DataFrame(d_table)

    print("\n== 2. Variance lift per dimension (base SD -> pooled SD, "
          "pilot variance share) ==")
    pooled = pd.concat([base[ALL_DIMS_V3], pilot[ALL_DIMS_V3]], ignore_index=True)
    pooled_sd = pooled.std()
    lift = (pooled_sd / base_sd - 1).sort_values(ascending=False)
    print("largest SD lifts:")
    print((lift.head(10) * 100).round(1).to_string())
    print("SD ratio < 1 (dilution):")
    print((lift[lift < 0] * 100).round(1).head(5).to_string())

    print("\n== 3. Balance sheet: does every system have a register that "
          "elevates it? ==")
    rows = []
    for system, spec in SYSTEMS.items():
        sys_d = d_tab.loc[spec["dims"]].max(axis=0)
        best = sys_d.idxmax()
        rows.append({"system": system, "best_register": best,
                     "max_d": round(float(sys_d.max()), 2),
                     "home": "YES" if sys_d.max() > 0.5 else "thin"})
    bal = pd.DataFrame(rows)
    print(bal.to_string(index=False))
    n_home = int((bal["home"] == "YES").sum())
    print(f"\nsystems with a strong register home (max d > 0.5): "
          f"{n_home}/15")
    bal.to_csv(Path.home() / "data_brainScope/benchmark_reasoning/balance_sheet.csv",
               index=False)
    print("balance sheet saved")


if __name__ == "__main__":
    main()
