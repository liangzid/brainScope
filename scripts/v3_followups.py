#!/usr/bin/env python3
"""Post-annotation v3 follow-ups (2026-11-05), run after the main v3 job:

  1. Annotate Miao2025 (72 situations) under the v3 per-system protocol
     and correlate social_presence / tom_emotion with human means.
  2. Annotate the five pilot strata and evaluate the variance gate
     (SD >= 8 and span >= 60 on the 0-100 scale per dimension).

Usage:
    DEEPSEEK_API_KEY=... uv run python scripts/v3_followups.py [--skip-strata]
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from brainscope.benchmark.annotate_v3 import run_system
from brainscope.benchmark.ontology_v3 import SYSTEMS, ALL_DIMS_V3

STRATA_DIR = Path.home() / "data_brainScope" / "benchmark_strata"
MIAO_DIR = Path.home() / "data_brainScope" / "benchmark_full" / "miao2025_v3"
MIAO_PARQUET = Path.home() / "data_brainScope" / "benchmark_full" / "miao2025_annotated.parquet"
STRATA_OUT = STRATA_DIR / "annotated"
SD_GATE, SPAN_GATE = 8.0, 60.0


def annotate_miao(api_key: str) -> pd.DataFrame:
    df = pd.read_parquet(MIAO_PARQUET)[["sample_id", "text", "mean_social", "mean_tom"]]
    df = df.rename(columns={"sample_id": "unit_id"})
    for system in SYSTEMS:
        run_system(system, df[["unit_id", "text"]], MIAO_DIR, api_key, workers=15)
    for system in SYSTEMS:  # merge
        part = pd.read_parquet(MIAO_DIR / f"{system}.parquet").drop(
            columns=["error"], errors="ignore")
        df = df.merge(part, on="unit_id", how="left")
    return df


def validate_miao(df: pd.DataFrame) -> None:
    print("\n[Miao2025 v3 validation]")
    for human, llm in (("mean_social", "social_presence"), ("mean_tom", "tom_emotion"),
                       ("mean_tom", "tom_overall")):
        pair = df[[human, llm]].dropna()
        r, p = pearsonr(pair[human], pair[llm])
        print(f"  {llm} vs {human}: r={r:+.3f} (p={p:.2g}, n={len(pair)})")


def annotate_strata(api_key: str) -> pd.DataFrame:
    frames = []
    for stratum in ("modernist", "detective", "adventure", "fairytale", "humor"):
        src = STRATA_DIR / f"{stratum}.parquet"
        if not src.exists():
            print(f"[strata] {stratum}.parquet missing, skipped")
            continue
        df = pd.read_parquet(src)[["unit_id", "text"]]
        out_dir = STRATA_OUT / stratum
        for system in SYSTEMS:
            run_system(system, df, out_dir, api_key, workers=15)
        for system in SYSTEMS:
            part = pd.read_parquet(out_dir / f"{system}.parquet").drop(
                columns=["error"], errors="ignore")
            df = df.merge(part, on="unit_id", how="left")
        frames.append(df.assign(stratum=stratum))
    return pd.concat(frames) if frames else pd.DataFrame()


def variance_gate(df: pd.DataFrame) -> None:
    print("\n[strata variance gate: SD>=8 and span>=60]")
    fail_total = 0
    for stratum, g in df.groupby("stratum"):
        sd = g[ALL_DIMS_V3].std()
        span = g[ALL_DIMS_V3].max() - g[ALL_DIMS_V3].min()
        fails = [d for d in ALL_DIMS_V3 if sd[d] < SD_GATE or span[d] < SPAN_GATE]
        fail_total += len(fails)
        print(f"  [{stratum}] n={len(g)}, dims failing gate: {len(fails)}/68")
        if fails:
            print(f"    {fails}")
    print(f"  total gate failures across strata: {fail_total}")


def protocol_consistency_audit(api_key: str, n_sample: int = 300, seed: int = 11) -> None:
    """Re-annotate a sample of units whose scores may predate the final
    gateway/protocol (direct-API + OR-thinking phases) and compare.

    The v3 run mixed three phases before settling on OpenRouter with
    reasoning disabled: direct api.deepseek.com (no thinking), OR with
    hidden reasoning tokens, and OR with reasoning disabled. This audit
    re-annotates a random sample under the final protocol and reports
    per-system mean absolute score differences. If differences are
    material, the affected systems get a full clean re-annotation.
    """
    from brainscope.benchmark.annotate_v3 import V3_DIR
    manifest = pd.read_parquet(Path.home() / "data_brainScope/benchmark_full/manifest.parquet")
    rng = np.random.default_rng(seed)
    sample = manifest.sample(n_sample, random_state=seed)[["unit_id", "text"]]
    audit_dir = V3_DIR.parent / "v3_audit"
    for system in SYSTEMS:
        run_system(system, sample, audit_dir, api_key, workers=12)
    print("\n[protocol consistency audit, final protocol vs banked scores]")
    for system in SYSTEMS:
        fresh = pd.read_parquet(audit_dir / f"{system}.parquet").drop(
            columns=["error"], errors="ignore")
        banked = pd.read_parquet(V3_DIR / f"{system}.parquet").drop(
            columns=["error"], errors="ignore")
        merged = fresh.merge(banked, on="unit_id", suffixes=("_new", "_old"))
        for dim in SYSTEMS[system]["dims"]:
            pair = merged[[f"{dim}_new", f"{dim}_old"]].dropna()
            if len(pair) < 30:
                continue
            mad = (pair[f"{dim}_new"] - pair[f"{dim}_old"]).abs().mean()
            r = np.corrcoef(pair[f"{dim}_new"], pair[f"{dim}_old"])[0, 1]
            flag = " <-- REVIEW" if (mad > 5 or r < 0.9) else ""
            print(f"  {dim:26s} MAD={mad:5.2f} r={r:+.3f} n={len(pair)}{flag}")


def main() -> None:
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        sys.exit("DEEPSEEK_API_KEY not set")
    miao = annotate_miao(api_key)
    miao.to_parquet(MIAO_DIR / "miao2025_v3_annotated.parquet")
    validate_miao(miao)
    if "--skip-strata" not in sys.argv:
        strata = annotate_strata(api_key)
        if not strata.empty:
            strata.to_parquet(STRATA_OUT / "strata_v3_annotated.parquet")
            variance_gate(strata)
    if "--audit" in sys.argv:
        protocol_consistency_audit(api_key)


if __name__ == "__main__":
    main()
