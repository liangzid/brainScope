#!/usr/bin/env python3
"""Stage-0 audit: Act 1 trajectory feature-selection leakage check.

======================================================================
AUDIT GOAL
----------------------------------------------------------------------
`act1_trajectory.py` selects the top-20 experts by |Pearson r| between
expert gating and the target label computed over the FULL dataset
(before any CV split), then runs nested CV only over the Ridge alpha.
The paper text claims predictions are "computed on text units held out
from both expert selection and model training". This script quantifies
the inflation caused by that global expert selection.

DESIGN
----------------------------------------------------------------------
For every (dataset, dimension) it runs TWO pipelines that are
byte-identical in data preparation, CV seeds (outer KFold(5, rs=42),
inner KFold(3, rs=43)), alpha grid {0.1, 1, 10, 100}, scaler, and
final Pearson computation. The ONLY difference is where the top-20
experts are chosen:

  GLOBAL  : top-20 by |r(label)| on all samples  (replicates the
            original script; sanity anchor vs trajectory_results.json)
  INFOLD  : top-20 re-selected by |r(label)| on each outer TRAINING
            fold only, then applied unchanged to the test fold
            (leakage-free control)

REVIEW POINT (团长)
----------------------------------------------------------------------
- If INFOLD r survives (same significance pattern), the paper claim
  needs only a caption/wording fix and Case C framing is safe.
- If INFOLD r collapses, Table tab:trajectory_prediction needs a
  re-run and results1 prose must be revised.

Outputs: ~/data_brainScope/act1/trajectory_infold_audit.json

Usage:
    uv run python scripts/act1_trajectory_infold_audit.py --dataset all
    uv run python scripts/act1_trajectory_infold_audit.py --dataset social_chem

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
    Copyright © 2026, Zi Liang, all rights reserved.
    Created: 6 October 2026
======================================================================
"""
import sys, os, json, argparse
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
from scipy.stats import pearsonr
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from brainscope.act1.config import DATA_DIR
from brainscope.act1.features import load_features
from brainscope.act1.datasets import (
    load_social_chem, load_mftc, load_goemotions,
)

K_TOP = 20
ALPHAS = [0.1, 1.0, 10.0, 100.0]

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
        "dims": None,  # all binary emotion dims (resolved in main)
    },
}


def build_gating(features, valid):
    """Dense (n_valid, n_layers*256) gating matrix from top-k routing.

    Equivalent to the original triple loop because expert ids within a
    (sample, layer) pair are unique top-k picks, so accumulate == write.
    np.add.at is used to be robust to any accidental duplicate id.
    """
    top_ids = features.top_expert_ids[valid]      # (n, L, k)
    top_probs = features.top_expert_probs[valid]  # (n, L, k)
    n_valid, n_layers, top_k = top_ids.shape
    gating = np.zeros((n_valid, n_layers, 256), dtype=np.float32)
    rows = np.repeat(np.arange(n_valid), n_layers * top_k)
    layers = np.tile(np.repeat(np.arange(n_layers), top_k), n_valid)
    np.add.at(gating, (rows, layers, top_ids.ravel()), top_probs.ravel())
    return gating.reshape(n_valid, n_layers * 256)


def expert_corr_matrix(gating, y):
    """Per-expert Pearson r with label y; zero where gate is constant.

    Vectorized via column standardization; matches scipy pearsonr up to
    float precision for non-constant columns.
    """
    g = gating.astype(np.float64)
    gm = g - g.mean(axis=0, keepdims=True)
    gs = np.sqrt((gm ** 2).sum(axis=0))
    ym = y - y.mean()
    ys = np.sqrt((ym ** 2).sum())
    denom = gs * ys
    corr = np.where(denom > 0, (gm.T @ ym) / np.where(denom > 0, denom, 1.0), 0.0)
    return corr


def nested_cv_r(gating, yv, select_globally, k_top=K_TOP):
    """Nested-CV out-of-sample r. If select_globally, top-k experts come
    from the full-data correlation (original behaviour); otherwise they
    are re-selected inside each outer training fold (leakage-free)."""
    n_valid = gating.shape[0]
    if select_globally:
        full_corr = expert_corr_matrix(gating, yv)
        top = np.argsort(-np.abs(full_corr))[:k_top]
        gating = gating[:, top]

    outer = KFold(n_splits=5, shuffle=True, random_state=42)
    preds = np.full(n_valid, np.nan)
    for train_idx, test_idx in outer.split(gating):
        X_train, X_test = gating[train_idx], gating[test_idx]
        y_train = yv[train_idx]
        if not select_globally:
            fold_corr = expert_corr_matrix(X_train, y_train)
            top = np.argsort(-np.abs(fold_corr))[:k_top]
            X_train, X_test = X_train[:, top], X_test[:, top]

        best_alpha, best_inner_r = 1.0, -np.inf
        inner = KFold(n_splits=3, shuffle=True, random_state=43)
        for alpha in ALPHAS:
            inner_rs = []
            for itr, ite in inner.split(X_train):
                sc = StandardScaler()
                X_it_s = sc.fit_transform(X_train[itr])
                X_ie_s = sc.transform(X_train[ite])
                m = Ridge(alpha=alpha).fit(X_it_s, y_train[itr])
                yp = m.predict(X_ie_s)
                r, _ = pearsonr(y_train[ite], yp)
                inner_rs.append(float(r) if not np.isnan(r) else 0.0)
            mean_r = float(np.mean(inner_rs))
            if mean_r > best_inner_r:
                best_inner_r, best_alpha = mean_r, alpha

        sc = StandardScaler()
        X_train_s = sc.fit_transform(X_train)
        X_test_s = sc.transform(X_test)
        m = Ridge(alpha=best_alpha).fit(X_train_s, y_train)
        preds[test_idx] = m.predict(X_test_s)

    r, p = pearsonr(yv, preds)
    return float(r), float(p)


def audit_dimension(features, ds, n, dim, label_key):
    """Run GLOBAL vs INFOLD pipelines for one dimension."""
    if label_key not in ds.labels:
        return None
    y = ds.labels[label_key][:n]
    valid = np.isfinite(y)
    if valid.sum() < 10:
        return None
    yv = y[valid].astype(np.float64)
    gating = build_gating(features, valid)

    r_glob, p_glob = nested_cv_r(gating, yv, select_globally=True)
    r_fold, p_fold = nested_cv_r(gating, yv, select_globally=False)
    return {
        "n_valid": int(valid.sum()),
        "global_r": r_glob, "global_p": p_glob,
        "infold_r": r_fold, "infold_p": p_fold,
        "delta_r": r_fold - r_glob,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="all",
                        choices=["social_chem", "mftc", "goemotions", "all"])
    parser.add_argument("--prefix", default="features_test")
    args = parser.parse_args()

    datasets_to_run = list(DATASET_CONFIG) if args.dataset == "all" else [args.dataset]
    out_path = DATA_DIR / "trajectory_infold_audit.json"

    all_results = {}
    if out_path.exists():
        with open(out_path) as f:
            all_results = json.load(f)

    for ds_name in datasets_to_run:
        cfg = DATASET_CONFIG[ds_name]
        print(f"\n{'=' * 72}\nDataset: {ds_name}")
        features = load_features(DATA_DIR / ds_name, prefix=args.prefix)
        ds = cfg["loader"]()
        n = features.n_items

        dims = cfg["dims"]
        if dims is None:
            dims = sorted([k for k in ds.labels
                           if ds.label_types.get(k) == "binary" and k != "neutral"])

        for dim in dims:
            key = f"{ds_name}/{dim}"
            res = audit_dimension(features, ds, n, dim,
                                  dim + cfg["label_suffix"])
            if res is None:
                continue
            all_results[key] = res
            print(f"  {dim:16s} global r={res['global_r']:+.4f}  "
                  f"infold r={res['infold_r']:+.4f}  "
                  f"delta={res['delta_r']:+.4f}")

    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved {len(all_results)} entries to {out_path}")

    n_sig_global = sum(1 for v in all_results.values() if v["global_p"] < 0.05)
    n_sig_infold = sum(1 for v in all_results.values() if v["infold_p"] < 0.05)
    print(f"\nSummary: {n_sig_global}/{len(all_results)} significant under "
          f"GLOBAL selection; {n_sig_infold}/{len(all_results)} survive INFOLD.")


if __name__ == "__main__":
    main()
