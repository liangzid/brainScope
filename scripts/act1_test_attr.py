#!/usr/bin/env python3
"""End-to-end test: attribute_experts_from_probe + cross-validation with selectivity.

Usage:
    uv run python scripts/act1_test_attr.py
"""
import sys
import os
import json
import time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import torch

from brainscope.act1.features import load_features, load_model
from brainscope.act1.attribution import attribute_experts_from_probe
from brainscope.act1.cross_validate import load_selectivity_maps, cross_validate_ranking
from brainscope.act1.config import DATA_DIR, DIMENSION_MAP

DS_DIR = DATA_DIR / "social_chem"
DIM = "fairness"
N_SAMPLE = 100


def main():
    # Load probing results
    with open(DS_DIR / "probe_results.json") as f:
        probe_results = json.load(f)

    pr = probe_results[DIM]
    best_layer = pr["best_layer"]
    print(f"{DIM}: best_layer=L{best_layer:02d}, best_r={pr['best_r']:.4f}")

    # Load features and labels
    features = load_features(DS_DIR, prefix="features_test")
    from brainscope.act1.probing import probe_layer
    from brainscope.act1.datasets import load_social_chem

    ds = load_social_chem()
    n = features.n_items
    y = ds.labels[DIM][:n]
    valid = np.isfinite(y)
    valid_texts = [features.texts[i] for i in range(n) if valid[i]]
    y_valid = y[valid]
    hs_valid = features.hidden_states[valid]

    # Subsample
    rng = np.random.default_rng(42)
    idx = rng.choice(len(y_valid), size=N_SAMPLE, replace=False)
    y_sample = y_valid[idx]
    hs_sample = hs_valid[idx, best_layer, :]
    texts_sample = [valid_texts[i] for i in idx]

    # Compute probing weights
    result = probe_layer(
        hs_sample.astype(np.float64), y_sample, classification=False,
    )
    pw = result.weights
    print(f"Probe r on {N_SAMPLE}-item sample: {result.r:.4f}")

    # Load model and run attribution
    print("Loading model...")
    tokenizer, model = load_model()
    device = next(model.parameters()).device

    t0 = time.time()
    attr = attribute_experts_from_probe(
        model, tokenizer,
        texts=texts_sample,
        probing_weights=pw,
        layer=best_layer,
        device=device,
        n_experts=256,
        max_length=128,
    )
    elapsed = time.time() - t0
    print(f"Attribution: {elapsed:.1f}s ({elapsed / N_SAMPLE:.2f}s/item)")

    # Cross-validate with selectivity maps
    print("\nCross-validation with selectivity maps...")
    selectivity_maps = load_selectivity_maps()
    taxonomy_dim = DIMENSION_MAP.get("social_chem", {}).get(DIM, "fairness")
    sel_map = selectivity_maps.get(taxonomy_dim)

    if sel_map is None:
        available = sorted(selectivity_maps.keys())
        print(f"  '{taxonomy_dim}' not in selectivity maps. Available: {available[:10]}...")
        best_guess = [k for k in available if taxonomy_dim in k]
        sel_map = selectivity_maps.get(best_guess[0]) if best_guess else None

    if sel_map is not None:
        cv = cross_validate_ranking(
            probing_ranking=attr.ranking,
            selectivity_map=sel_map,
            probing_layer=best_layer,
            n_top=50,
        )
        print(f"  Taxonomy dim: {cv.taxonomy_dim}")
        print(f"  Rank correlation: {cv.rank_corr:+.4f} (p={cv.p_value:.4f})")
        print(f"  Top-50 overlap: {cv.top_n_overlap}/50 "
              f"(Jaccard={cv.top_n_jaccard:.3f})")
    else:
        print("  No matching selectivity map found — skip CV")

    # Top-15 experts by probing contribution
    top15 = attr.ranking[:15]
    print(f"\nTop-15 experts by |probing contribution|:")
    print(f"{'Rank':5s} {'Expert':7s} {'Contrib':>12s} {'Std':>10s}")
    print("-" * 40)
    for rank, e in enumerate(top15):
        print(f"{rank + 1:4d}. {'E' + str(e):6s} "
              f"{attr.contributions[e]:+12.6f} "
              f"{attr.contributions_std[e]:10.6f}")


if __name__ == "__main__":
    main()
