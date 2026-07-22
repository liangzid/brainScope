#!/usr/bin/env python3
"""Full attribution + cross-validation on social_chem (all dims, full N).

Usage:
    uv run python scripts/act1_run_attr.py --dataset social_chem --dims fairness
    uv run python scripts/act1_run_attr.py --dataset social_chem
"""
import sys
import os
import json
import time
import argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import torch

from brainscope.act1.features import load_features, load_model
from brainscope.act1.attribution import attribute_experts_from_probe
from brainscope.act1.probing import probe_layer
from brainscope.act1.cross_validate import load_selectivity_maps, cross_validate_ranking
from brainscope.act1.config import DATA_DIR, DIMENSION_MAP

DATASETS = {
    "social_chem": ("social_chem", ["care", "fairness", "loyalty", "authority",
                                     "sanctity"]),
    "mftc": ("mftc", ["care", "fairness", "loyalty", "authority", "sanctity"]),
}


def run_dimension(model, tokenizer, device, ds_name, dim, features, labels,
                  selectivity_maps):
    """Run probing + attribution + CV for one dimension."""
    ds_dir = DATA_DIR / ds_name
    with open(ds_dir / "probe_results.json") as f:
        probe_results = json.load(f)

    if dim not in probe_results:
        print(f"  {dim}: not in probe_results — skip")
        return None

    pr = probe_results[dim]
    best_layer = pr["best_layer"]
    best_r = pr["best_r"]
    print(f"  {dim}: L{best_layer:02d} best_r={best_r:.4f}")

    # Filter valid items
    y = labels[dim]
    valid = np.isfinite(y)
    hs_valid = features.hidden_states[valid]
    hs_layer = hs_valid[:, best_layer, :].astype(np.float64)
    y_valid = y[valid]
    valid_texts = [features.texts[i] for i in range(len(y)) if valid[i]]

    if len(valid_texts) < 10:
        print(f"    too few valid items ({len(valid_texts)}) — skip")
        return None

    # Compute probing weights at best layer
    result = probe_layer(hs_layer, y_valid, classification=False)
    pw = result.weights
    n_valid = len(valid_texts)
    print(f"    n={n_valid}, probe_r={result.r:.4f}")

    # Attribution
    t0 = time.time()
    attr = attribute_experts_from_probe(
        model, tokenizer,
        texts=valid_texts,
        probing_weights=pw,
        layer=best_layer,
        device=device,
        n_experts=256,
        max_length=128,
    )
    elapsed = time.time() - t0
    print(f"    attribution: {elapsed:.1f}s ({elapsed / n_valid:.2f}s/item)")

    # Cross-validation
    taxonomy_dim = DIMENSION_MAP.get(ds_name, {}).get(dim, dim)
    sel_map = selectivity_maps.get(taxonomy_dim)
    cv_result = None

    if sel_map is not None:
        cv = cross_validate_ranking(
            probing_ranking=attr.ranking,
            selectivity_map=sel_map,
            probing_layer=best_layer,
            n_top=50,
        )
        cv_result = {
            "taxonomy_dim": cv.taxonomy_dim,
            "rank_corr": float(cv.rank_corr),
            "p_value": float(cv.p_value),
            "top_n_overlap": cv.top_n_overlap,
            "top_n_jaccard": float(cv.top_n_jaccard),
        }
        print(f"    CV: rank_corr={cv.rank_corr:+.4f} p={cv.p_value:.4f} "
              f"overlap={cv.top_n_overlap}/50")

    # Top-5 experts
    top5 = attr.ranking[:5]
    for rank, e in enumerate(top5):
        print(f"      {rank + 1}. E{e}: {attr.contributions[e]:+.6f}")

    return {
        "best_layer": best_layer,
        "best_r": float(best_r),
        "n_valid": n_valid,
        "probe_r_sample": float(result.r),
        "attribution_elapsed": elapsed,
        "top_experts": [int(e) for e in attr.ranking[:50].tolist()],
        "contributions": attr.contributions.tolist(),
        "cv": cv_result,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="social_chem",
                        choices=["social_chem", "mftc"])
    parser.add_argument("--dims", nargs="*", default=None,
                        help="Dimensions to run (default: all for dataset)")
    parser.add_argument("--prefix", default="features_test",
                        help="Feature file prefix")
    args = parser.parse_args()

    ds_name, all_dims = DATASETS[args.dataset]
    dims_to_run = args.dims if args.dims else all_dims
    ds_dir = DATA_DIR / ds_name

    print(f"Dataset: {ds_name}, dims: {dims_to_run}")

    # Load features and labels
    features = load_features(ds_dir, prefix=args.prefix)
    print(f"Features: {features.hidden_states.shape}, "
          f"texts={'yes' if features.texts else 'no'}")
    if features.texts is None:
        print("ERROR: no texts — abort")
        return

    # Load labels based on dataset
    if ds_name == "social_chem":
        from brainscope.act1.datasets import load_social_chem
        ds = load_social_chem()
    else:
        from brainscope.act1.datasets import load_mftc
        ds = load_mftc()

    n = features.n_items
    labels = {}
    for dim in all_dims:
        if dim in ds.labels:
            y = ds.labels[dim][:n]
            if np.isfinite(y).sum() >= 10:
                labels[dim] = y

    # For MFTC, use binary versions
    if ds_name == "mftc":
        binary_labels = {}
        for dim in all_dims:
            bk = f"{dim}_binary"
            if bk in ds.labels:
                y = ds.labels[bk][:n]
                if np.isfinite(y).sum() >= 10:
                    binary_labels[dim] = y
        labels = binary_labels

    print(f"Label dims loaded: {list(labels.keys())}")

    # Load model
    print("Loading model...")
    tokenizer, model = load_model()
    device = next(model.parameters()).device
    print(f"Model on {device}")

    # Load selectivity maps
    selectivity_maps = load_selectivity_maps()

    # Run each dimension
    results = {}
    for dim in dims_to_run:
        print(f"\n--- {dim} ---")
        r = run_dimension(
            model, tokenizer, device, ds_name, dim, features,
            labels, selectivity_maps,
        )
        if r is not None:
            results[dim] = r

    # Save
    out_path = ds_dir / "attr_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {out_path}")

    # Summary
    print(f"\n{'='*70}")
    print(f"SUMMARY: {ds_name}")
    print(f"{'Dim':15s} {'L':>3s} {'Probe r':>8s} {'N':>5s} "
          f"{'Rank corr':>10s} {'p':>8s} {'Overlap':>7s}")
    print("-" * 60)
    for dim, r in results.items():
        cv = r.get("cv") or {}
        print(f"{dim:15s} {r['best_layer']:>3d} "
              f"{r['best_r']:>8.4f} {r['n_valid']:>5d} "
              f"{cv.get('rank_corr', float('nan')):>+10.4f} "
              f"{cv.get('p_value', float('nan')):>8.4f} "
              f"{cv.get('top_n_overlap', 0):>4d}/50")


if __name__ == "__main__":
    main()
