#!/usr/bin/env python3
"""Objective quote-fraction check of the dialogue-ratio dimension.

Header
------
Purpose : (1) give an annotation-free validation of one more dimension:
          the LLM-assigned dialogue_ratio score should track the
          objective fraction of unit characters inside quotation marks;
          (2) test whether the most selective dialogue experts are
          surface quote detectors, by reporting their selectivity for
          the annotation after partialling out the quote fraction.
Input   : manifest_final_v3.parquet (text, source, dialogue_ratio),
          atlas/final_v3/qwen/unit_freq_cache.npy,
          atlas/final_v3/qwen/selectivity_maps_full.npz
Output  : atlas/final_v3/qwen/stratum_control/dialogue_quote_control.json

REVIEW POINT (团长): quoted spans are straight double quotes or curly
double quotes, matched open-to-close with at most 2,000 characters per
span. Single quotes are ignored because they collide with apostrophes.
Partial correlation is Spearman-based: ranks of the annotation and of
the expert frequency are each residualized on the rank of the quote
fraction, then correlated.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

BASE = Path.home() / "data_brainScope"
QWEN = BASE / "atlas" / "final_v3" / "qwen"
MANIFEST = BASE / "benchmark_full" / "manifest_final_v3.parquet"
OUT = QWEN / "stratum_control" / "dialogue_quote_control.json"
QUOTED_SPAN = re.compile(r'"[^"\n]{0,2000}?"|“[^”]{0,2000}?”')
N_TOP = 20


def quoted_character_fraction(text: str) -> float:
    """Characters inside paired double quotes divided by all characters."""
    total = len(text.strip())
    if total == 0:
        return 0.0
    return min(sum(len(m.group(0)) for m in QUOTED_SPAN.finditer(text)) / total, 1.0)


def residualize_rank(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Residual of rank(y) after least-squares regression on rank(x)."""
    ry, rx = rankdata(y), rankdata(x)
    rx_c = rx - rx.mean()
    beta = (rx_c @ (ry - ry.mean())) / (rx_c @ rx_c)
    return ry - ry.mean() - beta * rx_c


def top_dialogue_cells(n_top: int) -> np.ndarray:
    """Flat indices of the n_top cells with largest |r| for dialogue_ratio."""
    r = np.nan_to_num(np.load(QWEN / "selectivity_maps_full.npz")["dialogue_ratio"].ravel())
    return np.argsort(-np.abs(r))[:n_top]


def load_cells(cells: np.ndarray) -> np.ndarray:
    """Activation frequency of the selected flat cells for every unit."""
    meta = json.loads((QWEN / "unit_freq_cache.meta.json").read_text())
    freq = np.memmap(str(QWEN / "unit_freq_cache.npy"), dtype=np.float16, mode="r",
                     shape=(meta["n_units"], meta["n_layers"] * meta["n_experts"]))
    return np.asarray(freq[:, cells], dtype=np.float64)


def within_source_spearman(a: np.ndarray, b: np.ndarray, src: np.ndarray) -> dict:
    """Spearman of a and b inside every source with at least 50 units."""
    out = {}
    for s in np.unique(src):
        m = src == s
        if m.sum() >= 50 and np.std(a[m]) > 0 and np.std(b[m]) > 0:
            out[s] = float(spearmanr(a[m], b[m])[0])
    return out


def main() -> None:
    manifest = pd.read_parquet(MANIFEST, columns=["text", "source", "dialogue_ratio"])
    quote = manifest["text"].map(quoted_character_fraction).to_numpy()
    annot = manifest["dialogue_ratio"].to_numpy(dtype=np.float64)
    src = manifest["source"].to_numpy()
    cells = top_dialogue_cells(N_TOP)
    acts = load_cells(cells)

    annot_resid = residualize_rank(annot, quote)
    per_cell = []
    for k, cell in enumerate(cells):
        a = acts[:, k]
        per_cell.append({
            "layer": int(cell // 256), "expert": int(cell % 256),
            "r_annotation": float(spearmanr(a, annot)[0]),
            "r_quote_fraction": float(spearmanr(a, quote)[0]),
            "partial_r_annotation_given_quote": float(
                np.corrcoef(residualize_rank(a, quote), annot_resid)[0, 1]),
        })
    df = pd.DataFrame(per_cell)
    result = {
        "annotation_vs_quote_spearman": float(spearmanr(annot, quote)[0]),
        "annotation_vs_quote_within_source": within_source_spearman(annot, quote, src),
        "quote_fraction_mean_by_source": pd.Series(quote).groupby(src).mean().to_dict(),
        "top_cells": per_cell,
        "median_r_annotation": float(df.r_annotation.median()),
        "median_r_quote_fraction": float(df.r_quote_fraction.median()),
        "median_partial_r": float(df.partial_r_annotation_given_quote.median()),
    }
    OUT.write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "top_cells"}, indent=1))
    print(df.round(3).to_string())


if __name__ == "__main__":
    main()
