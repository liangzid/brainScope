#!/usr/bin/env python3
"""Complete Act 1 probing pipeline.

Loads extracted features, runs per-layer probing, expert attribution,
and cross-validation with selectivity maps. Generates figures and
LaTeX tables.

Usage:
    uv run python scripts/act1_probe.py --dataset social_chem
    uv run python scripts/act1_probe.py --dataset all
"""

import sys, os, json, argparse, time
from pathlib import Path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import pandas as pd

from brainscope.act1.features import load_features, load_model
from brainscope.act1.probing import probe_dataset
from brainscope.act1.attribution import attribute_experts_from_probe
from brainscope.act1.cross_validate import load_selectivity_maps, cross_validate_all
from brainscope.act1.datasets import load_social_chem, load_goemotions, load_mftc
from brainscope.act1.config import (
    DATA_DIR, RESULTS_DIR, SOCIAL_CHEM_DIMS, GOEMOTIONS_EMOTIONS, MFTC_DIMS,
)


def run_dataset(ds_name: str, feat_prefix: str = "features"):
    """Run full probing pipeline for one dataset."""
    print(f"\n{'='*60}")
    print(f"Processing {ds_name}...")

    # Load features
    features = load_features(DATA_DIR / ds_name, prefix=feat_prefix)
    print(f"Features: {features.hidden_states.shape}")

    # Load labels
    loaders = {
        "social_chem": (load_social_chem, SOCIAL_CHEM_DIMS),
        "goemotions": (load_goemotions, GOEMOTIONS_EMOTIONS),
        "mftc": (load_mftc, MFTC_DIMS),
    }
    loader, all_dims = loaders[ds_name]
    ds = loader()
    n = features.n_items

    # Filter dimensions to those with sufficient signal
    labels = {}
    label_types = {}
    for dim in all_dims:
        if dim in ds.labels:
            y = ds.labels[dim][:n]
            valid = np.isfinite(y)
            if valid.sum() >= 10:
                labels[dim] = y
                label_types[dim] = ds.label_types.get(dim, "continuous")

    # For MFTC, use binary versions
    if ds_name == "mftc":
        binary_labels = {}
        binary_types = {}
        for dim in all_dims:
            bk = f"{dim}_binary"
            if bk in ds.labels:
                y = ds.labels[bk][:n]
                valid = np.isfinite(y)
                if valid.sum() >= 10:
                    binary_labels[dim] = y  # use short name
                    binary_types[dim] = "binary"
        labels = binary_labels
        label_types = binary_types

    print(f"Label dims: {list(labels.keys())}")
    for k, v in labels.items():
        pos = int(v[np.isfinite(v)].sum()) if label_types[k] == "binary" else "N/A"
        print(f"  {k}: n={int(np.isfinite(v).sum())}, pos={pos}")

    # ── Probing ──
    print(f"\n--- Probing ---")
    t0 = time.time()
    probe_results = probe_dataset(
        features.hidden_states, labels, label_types,
        dims=list(labels.keys()), cv=5, alpha=1.0,
    )
    print(f"Probing done in {time.time()-t0:.0f}s")

    # Save probe results
    probe_summary = {}
    for dim, lpr in probe_results.items():
        r_vals = [float(pr.r) for pr in lpr.per_layer]
        probe_summary[dim] = {
            "best_layer": lpr.best_layer,
            "best_r": float(lpr.best_r),
            "per_layer_r": r_vals,
        }

    out_dir = RESULTS_DIR / ds_name
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "probe_results.json", "w") as f:
        json.dump(probe_summary, f, indent=2)

    # Print probe summary
    print(f"\nProbing results for {ds_name}:")
    print(f"{'Dimension':25s} {'Best L':>6s} {'Best r':>8s}")
    print("-" * 42)
    for dim, info in sorted(probe_summary.items(),
                             key=lambda x: -abs(x[1]["best_r"])):
        r = info["best_r"]
        l = info["best_layer"]
        print(f"{dim:25s} {l:>6d} {r:>+8.4f}")

    # ── Attribution (MoE expert decomposition via forward hooks) ──
    print(f"\n--- Attribution ---")
    selectivity_maps = load_selectivity_maps()
    print(f"Selectivity maps: {list(selectivity_maps.keys())[:5]}...")

    probing_rankings = {}
    probing_best_layers = {}

    if features.texts is None:
        print("WARNING: no texts available for attribution — skipping")
    else:
        print("Loading model for expert attribution...")
        tokenizer, model = load_model()
        device = next(model.parameters()).device

        for dim, lpr in probe_results.items():
            bl = lpr.best_layer
            if bl < 0:
                continue
            probing_best_layers[dim] = bl

            # Get probing direction from the best layer's CV fit
            best_pr = lpr.per_layer[bl]
            pw = best_pr.weights  # (hidden_dim,)
            if pw is None or np.all(pw == 0):
                print(f"  {dim}: no valid probing weights — skip")
                continue

            # Filter texts to match valid labels for this dimension
            y = labels[dim]
            valid_mask = np.isfinite(y)
            valid_texts = [features.texts[i] for i, v in enumerate(valid_mask) if v]
            print(f"  {dim}: {len(valid_texts)} valid texts")

            attr = attribute_experts_from_probe(
                model, tokenizer,
                texts=valid_texts,
                probing_weights=pw,
                layer=bl,
                device=device,
                n_experts=256,
            )
            probing_rankings[dim] = attr.ranking

    # ── Cross-validation ──
    print(f"\n--- Cross-validation ---")
    cv_results = cross_validate_all(
        probing_rankings=probing_rankings,
        dataset_name=ds_name,
        selectivity_maps=selectivity_maps,
        probing_best_layers=probing_best_layers,
        n_top=50,
    )

    # Print CV summary
    print(f"\nCross-validation results for {ds_name}:")
    print(f"{'Dim':20s} {'Taxonomy':15s} {'L':>3s} {'Rank r':>8s} {'p':>8s} {'Top-50':>7s}")
    print("-" * 70)
    for dim, cv in sorted(cv_results.items(),
                           key=lambda x: abs(x[1].rank_corr) if not np.isnan(x[1].rank_corr) else 0):
        print(f"{dim:20s} {cv.taxonomy_dim or 'N/A':15s} {cv.probing_layer:>3d} "
              f"{cv.rank_corr:>+8.4f} {cv.p_value:>8.4f} {cv.top_n_overlap:>4d}/{50}")

    # Save CV results
    cv_data = {}
    for dim, cv in cv_results.items():
        cv_data[dim] = {
            "taxonomy_dim": cv.taxonomy_dim,
            "probing_layer": cv.probing_layer,
            "rank_corr": float(cv.rank_corr),
            "p_value": float(cv.p_value),
            "top_n_overlap": cv.top_n_overlap,
            "top_n_jaccard": float(cv.top_n_jaccard),
            "selectivity_layer": cv.selectivity_layer,
        }
    with open(out_dir / "cv_results.json", "w") as f:
        json.dump(cv_data, f, indent=2)

    return probe_summary, cv_results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="all",
                        choices=["social_chem", "goemotions", "mftc", "all"])
    parser.add_argument("--prefix", default="features_test",
                        help="Feature file prefix (features_test or features)")
    args = parser.parse_args()

    datasets = (["social_chem", "goemotions", "mftc"]
                if args.dataset == "all" else [args.dataset])

    for ds_name in datasets:
        try:
            run_dataset(ds_name, feat_prefix=args.prefix)
        except Exception as e:
            print(f"ERROR processing {ds_name}: {e}")
            import traceback
            traceback.print_exc()

    print("\nAll probing done.")


if __name__ == "__main__":
    main()
