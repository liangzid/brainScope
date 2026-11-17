#!/usr/bin/env python3
"""Cross-model pathway-prediction replication for gpt-oss-20b (Fig 2a).

Repeats the Table-1 pathway protocol (top-20 cells by in-sample |r|,
Ridge, nested 5-fold/3-fold CV) on gpt-oss-20b features extracted by
act1_granularity_extract_gptoss.py, for the SAME 37 human-rated dimensions
of Social Chemistry 101, MFTC, and GoEmotions:

  - expert family: gate probability per (layer, expert), 768 cells,
  - residual family: residual-stream dimension values, 69,120 cells,
    with the pool-matched control (candidate pool cut to the gpt-oss
    expert-grid size 768) so expert vs residual is compared at equal
    selection pool, mirroring the Qwen analysis.

Qwen3.6 expert pathway results are read from granularity_results.json,
Gemma-4 results from gemma_granularity_results.json.
Output: ~/data_brainScope/act1/gptoss_granularity_results.json plus a
printed cross-model summary.

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr, wilcoxon
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from brainscope.act1.datasets import (  # noqa: E402
    load_social_chem, load_mftc, load_goemotions,
)

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "granularity_compare", HERE / "act1_granularity_compare.py")
_gc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_gc)  # reuse standardize/correlation/CV verbatim

DATA_BASE = Path.home() / "data_brainScope" / "act1"
N_ITEMS = 1000
K_TOP = 20
QWEN_RESULTS = DATA_BASE / "granularity_results.json"
GEMMA_RESULTS = DATA_BASE / "gemma_granularity_results.json"

DATASET_CONFIG = {
    "social_chem": {"loader": load_social_chem, "label_suffix": "",
                    "dims": ["care", "fairness", "loyalty", "authority", "sanctity"]},
    "mftc": {"loader": load_mftc, "label_suffix": "_continuous",
             "dims": ["care", "fairness", "loyalty", "authority", "sanctity"]},
    "goemotions": {"loader": load_goemotions, "label_suffix": "",
                   "dims": None},
}


def build_model_tables(npz_path: Path) -> dict[str, tuple[np.ndarray, list[str]]]:
    """Expert and residual cell tables from the Gemma granularity npz."""
    d = np.load(npz_path)
    n, n_layers, top_k = d["top_expert_ids"].shape
    n_experts = int(d["top_expert_ids"].max()) + 1

    gating = np.zeros((n, n_layers, n_experts), dtype=np.float32)
    ids, probs = d["top_expert_ids"], d["top_expert_probs"]
    for l in range(n_layers):
        for k in range(top_k):
            gating[np.arange(n), l, ids[:, l, k]] = probs[:, l, k]
    expert = (gating.reshape(n, -1),
              [f"L{l:02d}E{e:03d}" for l in range(n_layers)
               for e in range(n_experts)])

    hs = d["hidden_last"]
    residual = (hs.reshape(n, -1).astype(np.float32),
                [f"L{l:02d}D{dim:04d}" for l in range(n_layers)
                 for dim in range(hs.shape[2])])
    return {"expert": expert, "residual": residual}


def pathway_pool_matched(X: np.ndarray, y: np.ndarray,
                         pool_size: int, k_top: int = K_TOP) -> float:
    """Selection pool cut to pool_size random cells before top-k (control)."""
    Xz, valid_cols = _gc.standardize_cells(X)
    rng = np.random.RandomState(0)
    pool = rng.choice(np.flatnonzero(valid_cols), size=pool_size,
                      replace=False)
    r_pool = _gc.cell_correlations(Xz[:, pool], y)
    top_idx = pool[np.argsort(np.abs(r_pool))[::-1][:k_top]]
    cv_r, _p, _a = _gc.nested_cv_pathway(
        Xz[:, top_idx].astype(np.float64), y)
    return float(cv_r)


def main() -> None:
    qwen = json.load(open(QWEN_RESULTS))["per_dimension"]
    gemma = json.load(open(GEMMA_RESULTS))["per_dimension"]
    results = {}
    for ds_name, cfg in DATASET_CONFIG.items():
        npz = DATA_BASE / ds_name / "features_granularity_gptoss.npz"
        if not npz.exists():
            print(f"skipping {ds_name}: {npz} missing")
            continue
        tables = build_model_tables(npz)
        ds = cfg["loader"]()
        dims = cfg["dims"]
        if dims is None:
            dims = sorted(k for k in ds.labels
                          if ds.label_types.get(k) == "binary" and k != "neutral")
        for dim in dims:
            label_key = dim + cfg["label_suffix"]
            if label_key not in ds.labels:
                continue
            y_all = ds.labels[label_key][:N_ITEMS]
            valid_rows = np.isfinite(y_all)
            y = y_all[valid_rows].astype(np.float64)
            if len(y) < 100 or np.std(y) < 1e-9:
                continue
            entry = {}
            for gname, (X, names) in tables.items():
                Xz, valid_cols = _gc.standardize_cells(X)
                r_all = _gc.cell_correlations(
                    Xz[valid_rows][:, valid_cols], y)
                order = np.argsort(np.abs(r_all))[::-1][:K_TOP]
                top_idx = np.flatnonzero(valid_cols)[order]
                cv_r, cv_p, _ = _gc.nested_cv_pathway(
                    Xz[valid_rows][:, top_idx].astype(np.float64), y)
                entry[gname] = {
                    "cv_r": float(cv_r), "cv_p": float(cv_p),
                    "top_cells": [names[i] for i in top_idx],
                }
                if gname == "residual":
                    n_expert_cells = tables["expert"][0].shape[1]
                    entry[gname]["pool_matched_cv_r"] = pathway_pool_matched(
                        X[valid_rows], y, pool_size=n_expert_cells)
            qkey = f"{ds_name}/{dim}/expert"
            entry["qwen_expert_cv_r"] = (
                qwen[qkey]["pathway"]["cv_r"] if qkey in qwen else None)
            gkey = f"{ds_name}/{dim}"
            entry["gemma_expert_cv_r"] = (
                gemma[gkey]["expert"]["cv_r"] if gkey in gemma else None)
            results[f"{ds_name}/{dim}"] = entry
            print(f"{ds_name}/{dim}: qwen {entry['qwen_expert_cv_r']:+.3f} "
                  f"gemma {entry['gemma_expert_cv_r']:+.3f} "
                  f"gptoss_expert {entry['expert']['cv_r']:+.3f} "
                  f"gptoss_residual {entry['residual']['cv_r']:+.3f}")

    # Cross-model summary over dimensions with both models present.
    pairs = [(k, v) for k, v in results.items() if v["qwen_expert_cv_r"] is not None]
    q = np.array([v["qwen_expert_cv_r"] for _, v in pairs])
    ge = np.array([v["gemma_expert_cv_r"] for _, v in pairs])
    oe = np.array([v["expert"]["cv_r"] for _, v in pairs])
    orr = np.array([v["residual"]["cv_r"] for _, v in pairs])
    orp = np.array([v["residual"]["pool_matched_cv_r"] for _, v in pairs])
    summary = {
        "n_dims": len(pairs),
        "qwen_vs_gptoss_expert_pearson": float(pearsonr(q, oe)[0]),
        "qwen_vs_gptoss_expert_spearman": float(spearmanr(q, oe)[0]),
        "gemma_vs_gptoss_expert_pearson": float(pearsonr(ge, oe)[0]),
        "gptoss_expert_positive": int((oe > 0).sum()),
        "gptoss_expert_p_lt_05": int(sum(1 for _, v in pairs
                                          if v["expert"]["cv_p"] < 0.05)),
        "gptoss_expert_median": float(np.median(oe)),
        "gptoss_residual_median": float(np.median(orr)),
        "gptoss_residual_pool_matched_median": float(np.median(orp)),
        "wilcoxon_expert_vs_residual_poolmatched_p": float(
            wilcoxon(oe, orp)[1]),
    }
    print(json.dumps(summary, indent=2))
    out = {"per_dimension": results, "summary": summary}
    (DATA_BASE / "gptoss_granularity_results.json").write_text(
        json.dumps(out, indent=2))
    print(f"wrote {DATA_BASE / 'gptoss_granularity_results.json'}")


if __name__ == "__main__":
    main()
