#!/usr/bin/env python3
"""Complete expert routing trajectory analysis for all Act 1 datasets.

Saves to ~/data_brainScope/act1/trajectory_results.json

Usage:
    uv run python scripts/act1_trajectory.py --dataset social_chem
    uv run python scripts/act1_trajectory.py --dataset all
"""
import sys, os, json, time, argparse
from pathlib import Path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
from scipy.stats import pearsonr
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from brainscope.act1.config import DATA_DIR
from brainscope.act1.features import load_features
from brainscope.act1.datasets import (
    load_social_chem, load_mftc, load_goemotions,
)

K_TOP = 20  # top experts for trajectory features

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
        "dims": None,  # all binary emotion dims
    },
}


def _to_json_safe(obj):
    """Recursively convert numpy types to native Python."""
    if isinstance(obj, dict):
        return {k: _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def analyze_dimension(features, ds, n, dim, label_key, k_top=K_TOP):
    """Run trajectory analysis for one dimension. Returns result dict or None."""
    if label_key not in ds.labels:
        return None

    y = ds.labels[label_key][:n]
    valid = np.isfinite(y)
    yv = y[valid]
    n_valid = int(valid.sum())

    if n_valid < 10:
        return None

    # Build dense gating: (n_valid, n_layers, 256)
    top_ids = features.top_expert_ids[valid]
    top_probs = features.top_expert_probs[valid]
    n_valid, n_layers, top_k_experts = top_ids.shape

    gating = np.zeros((n_valid, n_layers, 256), dtype=np.float32)
    for i in range(n_valid):
        for l in range(n_layers):
            for k in range(top_k_experts):
                eid = int(top_ids[i, l, k])
                gating[i, l, eid] = float(top_probs[i, l, k])

    # Per-expert gate-label correlation
    all_corrs = np.zeros((n_layers, 256))
    best_single_r = 0.0
    best_info = None

    for l in range(n_layers):
        for e in range(256):
            g_e = gating[:, l, e]
            if g_e.std() < 1e-12:
                continue
            r, _ = pearsonr(g_e, yv)
            all_corrs[l, e] = r
            if abs(r) > abs(best_single_r):
                best_single_r = r
                best_info = {
                    "layer": int(l), "expert": int(e), "r": float(r),
                }

    # Top-K experts globally
    flat_corrs = all_corrs.ravel()
    top_indices = np.argsort(-np.abs(flat_corrs))[:k_top]

    X = np.zeros((n_valid, k_top), dtype=np.float64)
    top_experts = []
    for j, fidx in enumerate(top_indices):
        l = int(fidx) // 256
        e = int(fidx) % 256
        top_experts.append({
            "rank": j + 1,
            "layer": l,
            "expert": e,
            "r": float(all_corrs[l, e]),
        })
        X[:, j] = gating[:, l, e]

    # Nested CV: outer 5-fold, inner 3-fold alpha selection
    outer = KFold(n_splits=5, shuffle=True, random_state=42)
    preds = np.full(n_valid, np.nan)
    alphas_used = []

    for train_idx, test_idx in outer.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = yv[train_idx], yv[test_idx]

        best_alpha = 1.0
        best_inner_r = -np.inf
        inner = KFold(n_splits=3, shuffle=True, random_state=43)
        for alpha in [0.1, 1.0, 10.0, 100.0]:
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
                best_inner_r = mean_r
                best_alpha = alpha
        alphas_used.append(best_alpha)

        sc = StandardScaler()
        X_train_s = sc.fit_transform(X_train)
        X_test_s = sc.transform(X_test)
        m = Ridge(alpha=best_alpha).fit(X_train_s, y_train)
        preds[test_idx] = m.predict(X_test_s)

    valid_pred = ~np.isnan(preds)
    if valid_pred.sum() < 10:
        return None

    cv_r, cv_p = pearsonr(yv[valid_pred], preds[valid_pred])

    return {
        "n_valid": n_valid,
        "best_single_expert": best_info,
        "top_k_experts": top_experts,
        "trajectory_cv_r": float(cv_r),
        "trajectory_cv_p": float(cv_p),
        "alphas_used": alphas_used,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="all")
    parser.add_argument("--prefix", default="features_test")
    parser.add_argument("--k-top", type=int, default=K_TOP)
    args = parser.parse_args()

    k_top = args.k_top
    datasets_to_run = (
        list(DATASET_CONFIG) if args.dataset == "all" else [args.dataset]
    )

    # Load existing results if any
    out_path = DATA_DIR / "trajectory_results.json"
    all_results = {}
    if out_path.exists():
        with open(out_path) as f:
            all_results = json.load(f)

    for ds_name in datasets_to_run:
        cfg = DATASET_CONFIG[ds_name]
        print(f"\n{'=' * 60}")
        print(f"Dataset: {ds_name}")

        features = load_features(DATA_DIR / ds_name, prefix=args.prefix)
        ds = cfg["loader"]()
        n = features.n_items

        dims = cfg["dims"]
        if dims is None:
            # All binary dims for GoEmotions
            dims = sorted([
                k for k in ds.labels
                if ds.label_types.get(k) == "binary" and k != "neutral"
            ])
        print(f"Dims: {dims}")

        for dim in tqdm(dims, desc=ds_name):
            key = f"{ds_name}/{dim}"
            label_key = dim + cfg["label_suffix"]

            r = analyze_dimension(
                features, ds, n, dim, label_key, k_top=k_top,
            )
            if r is not None:
                all_results[key] = r
                sig = " ***" if r["trajectory_cv_p"] < 0.001 else (
                    " **" if r["trajectory_cv_p"] < 0.01 else (
                        " *" if r["trajectory_cv_p"] < 0.05 else ""))
                print(f"  {dim}: single={r['best_single_expert']['r']:+.4f} "
                      f"traj_r={r['trajectory_cv_r']:.4f} "
                      f"p={r['trajectory_cv_p']:.6f}{sig}")

    # Save
    all_results = _to_json_safe(all_results)
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved {len(all_results)} entries to {out_path}")

    # Summary table
    print(f"\n{'=' * 70}")
    print(f"Expert Routing Trajectory → Human Label")
    print(f"{'Dataset':20s} {'Dim':15s} {'Single r':>9s} {'Traj r':>8s} {'p':>10s}")
    print("-" * 65)
    for key in sorted(all_results):
        r = all_results[key]
        ds_part, dim = key.split("/", 1)
        sig = " ***" if r["trajectory_cv_p"] < 0.001 else (
            " **" if r["trajectory_cv_p"] < 0.01 else (
                " *" if r["trajectory_cv_p"] < 0.05 else ""))
        print(f"{ds_part:20s} {dim:15s} "
              f"{r['best_single_expert']['r']:>+9.4f} "
              f"{r['trajectory_cv_r']:>8.4f} "
              f"{r['trajectory_cv_p']:>10.6f}{sig}")


if __name__ == "__main__":
    main()
