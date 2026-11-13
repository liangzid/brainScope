#!/usr/bin/env python3
"""Cross-model replication: routing indicators x 68 corpus dimensions.

Tier A item 3. For each architecture (Qwen3.6-35B-A3B, Gemma-4-26B-A4B,
gpt-oss-20b) and each of the 9,388 benchmark units (all of which belong
to the frozen manifest_final_v3 corpus), per-unit routing summary
indicators are computed from the token-level routing parquets:

  entropy_mean   mean routing entropy over token x layer slots
  entropy_std    standard deviation of routing entropy
  margin_mean    mean top1-top2 routing margin

Each indicator is then correlated (Spearman) with all 68 continuous
annotation dimensions of the final corpus, and the cross-model
replication is summarized as sign agreement and joint significance
against the primary model (Qwen3.6-35B-A3B).

Output: ~/data_brainScope/atlas/indicator_dims68_crossarch.json
plus a compact printed table.

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROUTING_BASE = Path.home() / "data_brainScope" / "routing"
MANIFEST = Path.home() / "data_brainScope" / "benchmark_full" / "manifest_final_v3.parquet"
OUT = Path.home() / "data_brainScope" / "atlas" / "indicator_dims68_crossarch.json"

MODELS = {
    "qwen": "Qwen3.6-35B-A3B_benchmark_full",
    "gemma4": "Gemma-4-26B-A4B_benchmark_full",
    "gptoss20b": "gpt-oss-20b_benchmark_full",
}


def unit_indicator_table(routing_dir: Path) -> pd.DataFrame:
    """Per-unit mean/std entropy and mean margin from routing parquets."""
    rows = []
    for path in sorted(routing_dir.glob("*.routing.parquet")):
        df = pd.read_parquet(
            path, columns=["routing_entropy", "routing_margin"])
        rows.append({
            "unit_id": path.name.replace(".routing.parquet", ""),
            "entropy_mean": float(df.routing_entropy.mean()),
            "entropy_std": float(df.routing_entropy.std()),
            "margin_mean": float(df.routing_margin.mean()),
        })
    return pd.DataFrame(rows).set_index("unit_id")


def main() -> None:
    manifest = pd.read_parquet(MANIFEST)
    dim_cols = [c for c in manifest.columns
                if c != "unit_id"
                and pd.api.types.is_numeric_dtype(manifest[c])
                and manifest[c].notna().sum() > 100]
    print(f"{len(dim_cols)} numeric dimensions in final manifest")

    results = {}
    tables = {}
    for key, sub in MODELS.items():
        table = unit_indicator_table(ROUTING_BASE / sub)
        tables[key] = table
        joined = manifest.set_index("unit_id").loc[
            manifest.set_index("unit_id").index.intersection(table.index)]
        y = joined[dim_cols]
        x = table.loc[y.index]
        results[key] = {}
        for ind in ["entropy_mean", "entropy_std", "margin_mean"]:
            rs, ps = {}, {}
            for dim in dim_cols:
                r, p = spearmanr(x[ind], y[dim])
                rs[dim], ps[dim] = float(r), float(p)
            results[key][ind] = {"r": rs, "p": ps}
        print(f"{key}: {len(table)} units, indicators done")

    # Replication summary against Qwen per indicator.
    summary = {}
    for ind in ["entropy_mean", "entropy_std", "margin_mean"]:
        q = results["qwen"][ind]
        for model in ["gemma4", "gptoss20b"]:
            m = results[model][ind]
            dims = sorted(set(q["r"]) & set(m["r"]))
            qr = np.array([q["r"][d] for d in dims])
            mr = np.array([m["r"][d] for d in dims])
            both_sig = sum(
                1 for d in dims
                if q["p"][d] < 0.05 and m["p"][d] < 0.05)
            sig_sign_agree = sum(
                1 for d in dims
                if q["p"][d] < 0.05 and m["p"][d] < 0.05
                and np.sign(q["r"][d]) == np.sign(m["r"][d]))
            summary[f"{ind}/{model}"] = {
                "n_dims": len(dims),
                "qwen_sig": int(sum(1 for d in dims if q["p"][d] < 0.05)),
                "model_sig": int(sum(1 for d in dims if m["p"][d] < 0.05)),
                "both_sig": both_sig,
                "both_sig_sign_agree": sig_sign_agree,
                "profile_pearson": float(np.corrcoef(qr, mr)[0, 1]),
            }
    print(json.dumps(summary, indent=2))
    OUT.write_text(json.dumps(
        {"per_model": results, "replication": summary}, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
