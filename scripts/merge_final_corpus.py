#!/usr/bin/env python3
"""Merge the final Final Fantasy corpus (2026-11-12).

Composition per 团长-approved plan:
  narrative base   9,388 units (gutenberg/fanfiction/reddit)
  narrative strata   900 units (modernist 100, detective 500, adventure
                     100, fairytale 100, humor 100)
  reasoning register 1,850 units (gsm8k/math/logiqa/gut-logic/gut-science)
  expository          300 units (wiki)

Output: benchmark_full/manifest_final_v3.parquet with unit_id, source,
text, word_count and all 68 v3 dimension scores, complete rows only.

Run after the 18:02 annotation chain completes.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from brainscope.benchmark.ontology_v3 import ALL_DIMS_V3

FULL = Path.home() / "data_brainScope" / "benchmark_full"
STRATA = Path.home() / "data_brainScope" / "benchmark_strata"
REASONING = Path.home() / "data_brainScope" / "benchmark_reasoning"
STRATA_NAMES = ["modernist", "detective", "adventure", "fairytale", "humor"]


def load(base_text: pd.DataFrame, scored: pd.DataFrame, label: str) -> pd.DataFrame:
    """Attach scores to text rows; report dropped (unscored) units."""
    merged = base_text.merge(
        scored[["unit_id"] + ALL_DIMS_V3], on="unit_id", how="inner")
    dropped = len(base_text) - len(merged)
    if dropped:
        print(f"[{label}] WARNING: {dropped} units without scores dropped")
    return merged.assign(register=label)


def main() -> None:
    parts = []
    base = pd.read_parquet(FULL / "manifest_annotated_v3.parquet")
    parts.append(load(base[["unit_id", "source", "text", "word_count"]],
                      base, "narrative_base"))

    for name in STRATA_NAMES:
        text_df = pd.read_parquet(STRATA / f"{name}.parquet")
        scored = pd.read_parquet(STRATA / "annotated" / name / "social.parquet")
        # strata scores live per-system; merge the full set via the saved
        # combined file if present, else merge systems here
        combined = STRATA / "annotated" / "strata_v3_annotated.parquet"
        if combined.exists():
            all_scores = pd.read_parquet(combined)
            all_scores = all_scores[all_scores["stratum"] == name]
        else:
            all_scores = None
        if all_scores is None:
            raise SystemExit(f"missing combined strata scores for {name}")
        parts.append(load(text_df[["unit_id", "source", "text", "word_count"]],
                          all_scores, f"strata_{name}"))

    for name in ["gsm8k", "math", "logiqa", "gut-logic", "gut-science", "wiki"]:
        text_df = pd.read_parquet(REASONING / f"{name}.parquet")
        scored = pd.read_parquet(REASONING / "reasoning_register_annotated.parquet")
        parts.append(load(text_df[["unit_id", "source", "text", "word_count"]],
                          scored, f"register_{name}"))

    final = pd.concat(parts, ignore_index=True)
    complete = int(final[ALL_DIMS_V3].notna().all(axis=1).sum())
    final = final[final[ALL_DIMS_V3].notna().all(axis=1)]
    out = FULL / "manifest_final_v3.parquet"
    final.to_parquet(out)
    print(f"final corpus: {len(final)} units ({complete} complete), "
          f"{len(ALL_DIMS_V3)} dims")
    print(final.groupby("register").size().to_string())


if __name__ == "__main__":
    main()
