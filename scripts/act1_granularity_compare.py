#!/usr/bin/env python3
"""Granularity comparison: expert cells vs attention heads vs neurons
at predicting human cognitive labels under one matched protocol.

======================================================================
GRANULARITY COMPARISON

1. For the first 1,000 units of Social Chemistry 101, MFTC, and
   GoEmotions (the exact units of Table 1), five unit-granularity cell
   tables are compared:
     expert   gate probability per (layer, expert)          10,240 cells
     head     output norm per (layer, attention head)        1,120 cells
     head_attn  attention entropy per full-attn head          160 cells
     neuron   activation per shared-expert FFN neuron       20,480 cells
     residual residual-stream dimension value               81,920 cells
2. Three measures per dataset x dimension x granularity:
     - single-unit r: best cell in-sample, and split-half
       out-of-sample (select on one half, evaluate on the other,
       symmetrized);
     - pathway r: the Table 1 pipeline verbatim, top-20 cells by
       in-sample |r|, Ridge, nested 5-fold/3-fold cross-validation,
       reported out-of-sample with p-value, plus in-sample r;
     - stability: Jaccard overlap of the top-20 cell sets chosen on
       the two halves.
3. Paired Wilcoxon signed-rank tests of expert against every other
   granularity across all analysed dimensions.
4. Output: ~/data_brainScope/act1/granularity_results.json

Design pre-registered in
../paper_brainScope/records/Granularity-Justification.org

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
    Copyright © 2026, Zi Liang, all rights reserved.
    Created: 3 November 2026
======================================================================
"""

from __future__ import annotations

import argparse
import json
import sys
import os
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr, wilcoxon
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from brainscope.act1.config import DATA_DIR, N_LAYERS, TOP_K  # noqa: E402
from brainscope.act1.datasets import (  # noqa: E402
    load_social_chem, load_mftc, load_goemotions,
)

N_ITEMS = 1000
K_TOP = 20
N_EXPERTS = 256
SPLIT_SEED = 0

DATASET_CONFIG = {
    "social_chem": {
        "loader": load_social_chem,
        "label_suffix": "",
        "dims": ["care", "fairness", "loyalty", "authority", "sanctity"],
    },
    "mftc": {
        "loader": load_mftc,
        "label_suffix": "_continuous",
        "dims": ["care", "fairness", "loyalty", "authority", "sanctity"],
    },
    "goemotions": {
        "loader": load_goemotions,
        "label_suffix": "",
        "dims": None,  # all binary emotion dims, filled at runtime
    },
}

GRANULARITIES = ["expert", "head", "head_attn", "neuron", "residual"]


# ── Cell table construction ─────────────────────────────────────────


def build_cell_tables(npz_path: Path, meta_path: Path):
    """Build the five granularity cell tables from one npz.

    Returns:
        dict granularity -> (X float32 (n_items, n_cells), cell_names).
    """
    d = np.load(npz_path)
    meta = json.load(open(meta_path))
    layer_types = meta["layer_types"]
    n = d["head_norm"].shape[0]

    tables = {}

    # expert: scatter top-k gate probabilities on the layer-expert grid
    gating = np.zeros((n, N_LAYERS, N_EXPERTS), dtype=np.float32)
    ids = d["top_expert_ids"]
    probs = d["top_expert_probs"]
    for l in range(N_LAYERS):
        for k in range(TOP_K):
            gating[np.arange(n), l, ids[:, l, k]] = probs[:, l, k]
    names = [f"L{l:02d}E{e:03d}" for l in range(N_LAYERS)
             for e in range(N_EXPERTS)]
    tables["expert"] = (gating.reshape(n, -1), names)

    # head: output norms; full-attn layers contribute 16 heads,
    # linear-attention layers contribute 32 value heads
    cols, names = [], []
    hn = d["head_norm"]
    for l, ltype in enumerate(layer_types):
        h_count = 16 if ltype == "full_attention" else 32
        cols.append(hn[:, l, :h_count])
        names += [f"L{l:02d}H{h:02d}" for h in range(h_count)]
    tables["head"] = (np.concatenate(cols, axis=1), names)

    # head_attn: attention entropy, full-attention layers only
    cols, names = [], []
    he = d["head_entropy"]
    for l, ltype in enumerate(layer_types):
        if ltype == "full_attention":
            cols.append(he[:, l])
            names += [f"L{l:02d}H{h:02d}" for h in range(16)]
    tables["head_attn"] = (np.concatenate(cols, axis=1), names)

    # neuron: shared-expert FFN activations
    sn = d["shared_neuron_act"]
    names = [f"L{l:02d}N{j:03d}" for l in range(N_LAYERS)
             for j in range(sn.shape[2])]
    tables["neuron"] = (sn.reshape(n, -1).astype(np.float32), names)

    # residual: residual-stream dimension values
    hs = d["hidden_last"]
    names = [f"L{l:02d}D{dim:04d}" for l in range(N_LAYERS)
             for dim in range(hs.shape[2])]
    tables["residual"] = (hs.reshape(n, -1).astype(np.float32), names)

    return tables


def standardize_cells(X: np.ndarray):
    """Column-standardize a cell table; constant cells become zero.

    Returns:
        (Xz float32, valid_mask bool array over columns).
    """
    X = X.astype(np.float32, copy=True)
    mean = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0)
    valid = sd > 1e-9
    X -= mean
    X[:, valid] /= sd[valid]
    X[:, ~valid] = 0.0
    return X, valid


# ── Metrics ─────────────────────────────────────────────────────────


def cell_correlations(Xz: np.ndarray, y: np.ndarray,
                      rows: np.ndarray | None = None) -> np.ndarray:
    """Vectorized Pearson r of every column against y on given rows."""
    if rows is None:
        rows = np.arange(Xz.shape[0])
    x = Xz[rows]
    yy = y[rows].astype(np.float64)
    yc = yy - yy.mean()
    yc /= (yc.std() + 1e-12)
    r = x.T.astype(np.float64) @ yc / len(rows)
    return r


def nested_cv_pathway(X_top: np.ndarray, y: np.ndarray):
    """Table 1 pipeline verbatim: nested 5-fold/3-fold Ridge CV.

    Returns:
        (out-of-sample r, p-value, list of alphas chosen per fold).
    """
    outer = KFold(n_splits=5, shuffle=True, random_state=42)
    preds = np.full(len(y), np.nan)
    alphas_used = []
    for train_idx, test_idx in outer.split(X_top):
        X_train, X_test = X_top[train_idx], X_top[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        best_alpha, best_inner_r = 1.0, -np.inf
        inner = KFold(n_splits=3, shuffle=True, random_state=43)
        for alpha in [0.1, 1.0, 10.0, 100.0]:
            inner_rs = []
            for itr, ite in inner.split(X_train):
                sc = StandardScaler()
                x_it = sc.fit_transform(X_train[itr])
                x_ie = sc.transform(X_train[ite])
                m = Ridge(alpha=alpha).fit(x_it, y_train[itr])
                yp = m.predict(x_ie)
                r, _ = pearsonr(y_train[ite], yp)
                inner_rs.append(float(r) if not np.isnan(r) else 0.0)
            mean_r = float(np.mean(inner_rs))
            if mean_r > best_inner_r:
                best_inner_r, best_alpha = mean_r, alpha
        alphas_used.append(best_alpha)
        sc = StandardScaler()
        x_train = sc.fit_transform(X_train)
        x_test = sc.transform(X_test)
        m = Ridge(alpha=best_alpha).fit(x_train, y_train)
        preds[test_idx] = m.predict(x_test)
    ok = ~np.isnan(preds)
    cv_r, cv_p = pearsonr(y[ok], preds[ok])
    return float(cv_r), float(cv_p), alphas_used


def analyze_dimension(Xz: np.ndarray, valid: np.ndarray,
                      cell_names: list[str], y: np.ndarray,
                      k_top: int = K_TOP):
    """All pre-registered measures for one dimension and one granularity.

    Returns:
        dict with single-unit, pathway, stability, pool-matched
        pathway, and information-curve metrics.
    """
    n = len(y)
    yz = y - y.mean()
    yz = yz / (yz.std() + 1e-12)

    # full-sample per-cell correlations
    r_full = cell_correlations(Xz, y)
    r_full[~valid] = 0.0

    # split halves for out-of-sample single unit and stability
    rng = np.random.default_rng(SPLIT_SEED)
    perm = rng.permutation(n)
    half = n // 2
    A, B = perm[:half], perm[half:]
    r_A = cell_correlations(Xz, y, A)
    r_B = cell_correlations(Xz, y, B)
    r_A[~valid], r_B[~valid] = 0.0, 0.0

    # single-unit: in-sample best and symmetrized out-of-sample.
    # A cell that is degenerate (zero variance) on its evaluation half
    # contributes 0, i.e. no transfer, rather than NaN.
    best_full = int(np.argmax(np.abs(r_full)))
    sel_A, sel_B = int(np.argmax(np.abs(r_A))), int(np.argmax(np.abs(r_B)))

    def _safe_r(rows: np.ndarray, col: int) -> float:
        x = Xz[rows, col]
        if x.std() < 1e-12:
            return 0.0
        val = float(pearsonr(x, y[rows])[0])
        return val if np.isfinite(val) else 0.0

    single = {
        "insample_r": float(r_full[best_full]),
        "insample_cell": cell_names[best_full],
        "oos_r": float((_safe_r(B, sel_A) + _safe_r(A, sel_B)) / 2.0),
        "oos_cell_A": cell_names[sel_A],
        "oos_cell_B": cell_names[sel_B],
    }

    # pathway: top-k cells by in-sample |r| over the full sample
    top_idx = np.argsort(-np.abs(r_full))[:k_top]
    X_top = Xz[:, top_idx].astype(np.float64)
    cv_r, cv_p, alphas = nested_cv_pathway(X_top, y)
    sc = StandardScaler()
    Xs = sc.fit_transform(X_top)
    m = Ridge(alpha=1.0).fit(Xs, y)
    in_r = float(pearsonr(y, m.predict(Xs))[0])
    pathway = {
        "cv_r": cv_r,
        "cv_p": cv_p,
        "insample_r": in_r,
        "top_cells": [cell_names[i] for i in top_idx],
        "alphas_used": alphas,
    }

    # stability: Jaccard of the two halves' top-k cell sets, plus
    # rank stability of the full cell-association vector across halves
    top_A = set(np.argsort(-np.abs(r_A))[:k_top].tolist())
    top_B = set(np.argsort(-np.abs(r_B))[:k_top].tolist())
    vec_r, vec_p = spearmanr(r_A[valid], r_B[valid])
    stability = {
        "jaccard": len(top_A & top_B) / len(top_A | top_B),
        "vector_spearman": float(vec_r) if np.isfinite(vec_r) else 0.0,
    }

    # replicated-selective cells: association found on one half that
    # survives sign and threshold on the other half, symmetrized
    thr_find, thr_confirm = 0.15, 0.05
    rep = int(
        ((np.abs(r_A) > thr_find) & (r_B * r_A > 0)
         & (np.abs(r_B) > thr_confirm))[valid].sum()
        + ((np.abs(r_B) > thr_find) & (r_A * r_B > 0)
           & (np.abs(r_A) > thr_confirm))[valid].sum()
    )

    # information curve: pathway cv r as a function of k
    curve = {}
    for k in (5, 10, 20, 40, 80):
        idx = np.argsort(-np.abs(r_full))[:k]
        rk, pk, _ = nested_cv_pathway(
            Xz[:, idx].astype(np.float64), y
        )
        curve[str(k)] = rk

    return {
        "single": single,
        "pathway": pathway,
        "stability": stability,
        "replicated_selective_cells": rep,
        "n_valid_cells": int(valid.sum()),
        "k_curve": curve,
    }


def pathway_pool_matched(Xz: np.ndarray, valid: np.ndarray, y: np.ndarray,
                         pool_size: int, k_top: int = K_TOP,
                         n_draws: int = 5) -> float:
    """Pathway cv r with the candidate pool randomly cut to pool_size.

    Controls for selection-search width: granularities differ in cell
    count (160 to 81,920), and top-k selection from a wider pool has
    more chances to pick noise. Averaged over n_draws random pools.

    Returns:
        mean pathway cv r over the draws.
    """
    valid_idx = np.flatnonzero(valid)
    rs = []
    for draw in range(n_draws):
        rng = np.random.default_rng(100 + draw)
        keep = rng.choice(valid_idx, size=min(pool_size, len(valid_idx)),
                          replace=False)
        r_sub = cell_correlations(Xz[:, keep], y)
        top = keep[np.argsort(-np.abs(r_sub))[:k_top]]
        cv_r, _, _ = nested_cv_pathway(
            Xz[:, top].astype(np.float64), y
        )
        rs.append(cv_r)
    return float(np.mean(rs))


# ── Main ────────────────────────────────────────────────────────────


def _json_safe(obj):
    """Recursively convert numpy types for json dumping."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj) if np.isfinite(obj) else None
    return obj


def main():
    parser = argparse.ArgumentParser(
        description="Granularity comparison analysis"
    )
    parser.add_argument("--datasets", default="all")
    parser.add_argument(
        "--prefix", default="features_granularity",
        help="feature file prefix (without .npz)",
    )
    parser.add_argument(
        "--out", default=str(DATA_DIR / "granularity_results.json")
    )
    args = parser.parse_args()

    datasets = (
        list(DATASET_CONFIG) if args.datasets == "all"
        else args.datasets.split(",")
    )

    results = {}
    all_dims = {g: [] for g in GRANULARITIES}   # for paired tests

    for ds_name in datasets:
        cfg = DATASET_CONFIG[ds_name]
        npz_path = DATA_DIR / ds_name / f"{args.prefix}.npz"
        meta_path = DATA_DIR / ds_name / f"{args.prefix}_meta.json"
        print(f"\n{'=' * 70}\n{ds_name}: building cell tables")
        tables = build_cell_tables(npz_path, meta_path)
        for g, (X, names) in tables.items():
            print(f"  {g:10s} {X.shape[1]:>7d} cells")

        standardized = {}
        for g, (X, names) in tables.items():
            standardized[g] = standardize_cells(X) + (names,)
            del X

        ds = cfg["loader"]()
        dims = cfg["dims"]
        if dims is None:
            dims = sorted([
                k for k in ds.labels
                if ds.label_types.get(k) == "binary" and k != "neutral"
            ])
        print(f"  dimensions: {len(dims)}")

        for dim in dims:
            label_key = dim + cfg["label_suffix"]
            if label_key not in ds.labels:
                continue
            y_all = ds.labels[label_key][:N_ITEMS]
            valid_rows = np.isfinite(y_all)
            y = y_all[valid_rows].astype(np.float64)
            if len(y) < 100 or np.std(y) < 1e-9:
                continue
            for g in GRANULARITIES:
                Xz, valid_cols, names = standardized[g]
                res = analyze_dimension(
                    Xz[valid_rows], valid_cols, names, y
                )
                # pool-matched control for granularities whose natural
                # candidate pool is wider than the expert grid: cut the
                # pool to the expert grid size (10,240) at random
                if g in ("neuron", "residual"):
                    res["pathway"]["pool_matched_cv_r"] = (
                        pathway_pool_matched(
                            Xz[valid_rows], valid_cols, y,
                            pool_size=N_EXPERTS * N_LAYERS,
                        )
                    )
                results[f"{ds_name}/{dim}/{g}"] = res
                all_dims[g].append((f"{ds_name}/{dim}", res))

    # paired tests of expert against every other granularity
    summary = {}
    for metric_path, key in [
        ("pathway.cv_r", "pathway_cv_r"),
        ("pathway.pool_matched_cv_r", "pathway_pool_matched_cv_r"),
        ("single.oos_r", "single_oos_r"),
        ("stability.jaccard", "stability_jaccard"),
        ("stability.vector_spearman", "stability_vector_spearman"),
    ]:
        part1, part2 = metric_path.split(".")
        medians, tests = {}, {}
        for g in GRANULARITIES:
            vals = [r[part1][part2] for _, r in all_dims[g]
                    if part2 in r[part1]]
            if not vals:
                continue
            medians[g] = float(np.median(vals))
        for g, med in medians.items():
            if g == "expert":
                continue
            a = np.array([r[part1][part2] for _, r in all_dims["expert"]
                          if part2 in r[part1]])
            b = np.array([r[part1][part2] for _, r in all_dims[g]
                          if part2 in r[part1]])
            if len(a) != len(b) or len(a) < 5:
                continue
            try:
                stat, p = wilcoxon(a, b)
            except ValueError:
                stat, p = float("nan"), float("nan")
            tests[g] = {
                "wilcoxon_stat": float(stat),
                "p": float(p),
                "expert_median": medians["expert"],
                "other_median": med,
                "expert_wins": int((a > b).sum()),
                "n_dims": int(len(a)),
            }
        if tests:
            summary[key] = {"medians": medians, "expert_vs": tests}

    out = {"per_dimension": results, "summary": summary,
           "config": {"k_top": K_TOP, "split_seed": SPLIT_SEED,
                      "n_items": N_ITEMS}}
    with open(args.out, "w") as f:
        json.dump(_json_safe(out), f, indent=2)

    print(f"\n{'=' * 70}\nSaved {len(results)} entries to {args.out}")
    for key, block in summary.items():
        print(f"\n{key}: medians "
              + "  ".join(f"{g}={v:+.3f}"
                          for g, v in block["medians"].items()))
        for g, t in block["expert_vs"].items():
            print(f"  expert vs {g:10s} p={t['p']:.2e} "
                  f"expert wins {t['expert_wins']}/{t['n_dims']}")


if __name__ == "__main__":
    main()
