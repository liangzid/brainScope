#!/usr/bin/env python3
"""Descriptive statistics of the v3 Fever Fantasy dataset (2026-11-06).

Outputs (console + CSVs under ~/data_brainScope/benchmark_full/v3_stats/):
  1. corpus composition (main 9,388 + strata pilots)
  2. per-dimension distribution stats (mean, SD, span, skew)
  3. per-system / per-cluster aggregates
  4. dominant-dimension assignment distribution (the atlas analysis grid)
  5. level-factor (PC1) loading profile
  6. strata targeting check: for each pilot stratum, which dims shift
     most versus the base corpus, and whether the intended target dims
     of the stratum actually deliver (mean shift + Cohen's d)

Review keypoints (for 团长):
  * STRATA_TARGETS encodes the design intent of each stratum from
    records/Ontology-V3-Draft.org; the check compares design vs data.
  * Dominant assignment uses argmax over all 68 dims per unit, matching
    the v1 'dominant child dimension' analysis grid of the atlas.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import skew

from brainscope.benchmark.ontology_v3 import (
    SYSTEMS, CLUSTERS, ALL_DIMS_V3, SYSTEM_OF_DIM, check_ontology,
)

MAIN = Path.home() / "data_brainScope" / "benchmark_full" / "manifest_annotated_v3.parquet"
STRATA_DIR = Path.home() / "data_brainScope" / "benchmark_strata" / "annotated"
OUT = Path.home() / "data_brainScope" / "benchmark_full" / "v3_stats"

STRATA_TARGETS = {
    "modernist": ["narrative_order", "focalization", "free_indirect_discourse",
                  "pacing", "defamiliarization"],
    "detective": ["suspense", "threat_salience", "logical_reasoning",
                  "narrator_reliability"],
    "adventure": ["physical_action", "spatial_layout_navigation",
                  "tool_object_use", "stakes_pressure"],
    "fairytale": ["conventionality", "realism_fantasy", "moral"],
    "humor": ["humor", "figurative_language", "formality"],
}


def corpus_composition(main: pd.DataFrame, strata: pd.DataFrame) -> None:
    print("== 1. Corpus composition ==")
    src = main["source"].astype(str).str.split("/").str[0]
    print(main.assign(src=src).groupby("src").agg(
        units=("unit_id", "count"), mean_words=("word_count", "mean")).round(0)
        .to_string())
    print(f"main total: {len(main)} units, "
          f"words mean={main['word_count'].mean():.0f} SD={main['word_count'].std():.0f} "
          f"range=[{main['word_count'].min()},{main['word_count'].max()}]")
    for stratum, g in strata.groupby("stratum"):
        print(f"stratum {stratum}: {len(g)} units, words mean={g['word_count'].mean():.0f}")


def dim_stats(main: pd.DataFrame) -> pd.DataFrame:
    print("\n== 2. Per-dimension distribution (n=9,388) ==")
    X = main[ALL_DIMS_V3]
    tab = pd.DataFrame({
        "system": [SYSTEM_OF_DIM[d] for d in ALL_DIMS_V3],
        "mean": X.mean().round(1),
        "SD": X.std().round(1),
        "span": (X.max() - X.min()).astype(int),
        "skew": X.apply(skew, nan_policy="omit").round(2),
    }).sort_values("SD")
    print("lowest-variance dims (SD):")
    print(tab.head(12).to_string())
    print("highest-variance dims (SD):")
    print(tab.tail(6).to_string())
    return tab


def system_profile(main: pd.DataFrame) -> pd.DataFrame:
    print("\n== 3. System / cluster aggregates ==")
    rows = []
    for sys, spec in SYSTEMS.items():
        m = main[spec["dims"]].mean().mean()
        rows.append({"cluster": spec["cluster"], "system": sys,
                     "n_dims": len(spec["dims"]), "mean_score": round(m, 1)})
    tab = pd.DataFrame(rows)
    print(tab.to_string(index=False))
    return tab


def dominant_assignment(main: pd.DataFrame) -> pd.DataFrame:
    print("\n== 4. Dominant-dimension assignment (atlas grid) ==")
    dom = main[ALL_DIMS_V3].idxmax(axis=1)
    dom_sys = dom.map(SYSTEM_OF_DIM)
    sys_share = dom_sys.value_counts(normalize=True).sort_values(ascending=False)
    print("share of units by dominant system:")
    print((sys_share * 100).round(1).to_string())
    dom_share = dom.value_counts(normalize=True)
    print(f"\ntop dominant dims: {dict((dom_share * 100).round(1).head(6))}")
    print(f"dims never dominant: {int((dom_share == 0).sum())}/68")
    return dom_share


def level_factor(main: pd.DataFrame) -> None:
    print("\n== 5. Level factor (PC1) loading profile ==")
    X = main[ALL_DIMS_V3].to_numpy(float)
    Xz = (X - X.mean(0)) / X.std(0)
    _, S, Vt = np.linalg.svd(Xz, full_matrices=False)
    share = (S**2 / (S**2).sum())
    pc1 = pd.Series(Vt[0] * np.sign(Vt[0][0]), index=ALL_DIMS_V3).sort_values()
    print(f"PC1 {share[0]:.1%} | PC2 {share[1]:.1%} | PC3 {share[2]:.1%}")
    print("most negative loadings:")
    print((pc1.head(5)).round(3).to_string())
    print("most positive loadings:")
    print((pc1.tail(5)).round(3).to_string())


def strata_check(main: pd.DataFrame, strata: pd.DataFrame) -> pd.DataFrame:
    print("\n== 6. Strata targeting check (mean shift vs base, Cohen's d) ==")
    base_mean = main[ALL_DIMS_V3].mean()
    base_sd = main[ALL_DIMS_V3].std()
    rows = []
    for stratum, g in strata.groupby("stratum"):
        sm = g[ALL_DIMS_V3].mean()
        d = (sm - base_mean) / base_sd
        top = d.sort_values(ascending=False).head(4)
        print(f"\n[{stratum}] top shifts (Cohen's d): "
              + ", ".join(f"{k} {v:+.2f}" for k, v in top.items()))
        for t in STRATA_TARGETS[stratum]:
            dims = SYSTEMS[t]["dims"] if t in SYSTEMS else [t]
            dd = d[dims].mean()
            hit = "HIT" if dd > 0.3 else "WEAK" if dd > 0.1 else "MISS"
            rows.append({"stratum": stratum, "target": t, "mean_d": round(dd, 2),
                         "verdict": hit})
            print(f"  target {t:28s} d={dd:+.2f}  {hit}")
    return pd.DataFrame(rows)


def main_entry() -> None:
    check_ontology()
    OUT.mkdir(parents=True, exist_ok=True)
    main_df = pd.read_parquet(MAIN)
    frames = []
    for stratum in STRATA_TARGETS:
        merged_file = STRATA_DIR / stratum / "all.parquet"
        if merged_file.exists():
            frames.append(pd.read_parquet(merged_file).assign(stratum=stratum))
        else:
            parts = sorted((STRATA_DIR / stratum).glob("*.parquet"))
            g = pd.read_parquet(f"/home/zi/data_brainScope/benchmark_strata/{stratum}.parquet")
            for p in parts:
                g = g.merge(pd.read_parquet(p).drop(columns=["error"], errors="ignore"),
                            on="unit_id", how="left")
            frames.append(g.assign(stratum=stratum))
    strata_df = pd.concat(frames)

    corpus_composition(main_df, strata_df)
    tab_dim = dim_stats(main_df)
    tab_sys = system_profile(main_df)
    dom_share = dominant_assignment(main_df)
    level_factor(main_df)
    tab_targets = strata_check(main_df, strata_df)

    tab_dim.to_csv(OUT / "dimension_stats.csv")
    tab_sys.to_csv(OUT / "system_profile.csv")
    dom_share.to_csv(OUT / "dominant_share.csv")
    tab_targets.to_csv(OUT / "strata_targeting.csv", index=False)
    print(f"\nCSVs saved to {OUT}")


if __name__ == "__main__":
    main_entry()
