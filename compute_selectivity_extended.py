"""Compute selectivity maps for the 15 remaining cognitive dimensions.

Extends the existing 16-dim selectivity_maps.npz to cover all 31 dimensions.
Reuses the unit_freq_cache.npy pipeline pattern exactly.
"""
import os, json, numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import spearmanr
from tqdm import tqdm

CACHE    = Path(os.path.expanduser("~/data_brainScope/atlas/unit_freq_cache.npy"))
META     = Path(os.path.expanduser("~/data_brainScope/atlas/unit_freq_cache.meta.json"))
MANIFEST = Path(os.path.expanduser("~/data_brainScope/benchmark_full/manifest_annotated.parquet"))
OUT      = Path(os.path.expanduser("~/data_brainScope/atlas"))
OUT_FULL = OUT / "selectivity_maps_full.npz"
EXISTING = OUT / "selectivity_maps.npz"

# Existing dimensions (already computed)
EXISTING_DIMS = [
    "tom_overall", "tom_emotion", "tom_deception",
    "social_presence", "conflict", "cooperation",
    "fear", "anger", "sadness", "joy",
    "care_harm", "fairness",
    "causality", "narrative_complexity",
    "factual_density", "uncertainty",
]

# All 31 cognitive dimensions in the manifest
ALL_DIMS = [
    "social_presence", "social_hierarchy", "cooperation", "conflict", "ingroup_outgroup",
    "tom_overall", "tom_emotion", "tom_deception",
    "valence", "arousal",
    "fear", "anger", "joy", "sadness", "disgust", "surprise",
    "care_harm", "fairness", "loyalty", "authority", "sanctity", "liberty",
    "narrative_complexity", "temporal_structure", "dialogue_ratio", "character_density", "causality",
    "factual_density", "logical_reasoning", "uncertainty", "planning",
]

NEW_DIMS = [d for d in ALL_DIMS if d not in EXISTING_DIMS]
print(f"Existing: {len(EXISTING_DIMS)} dims")
print(f"New to compute: {len(NEW_DIMS)} dims: {NEW_DIMS}")

# Load existing maps
existing_maps = dict(np.load(EXISTING))

# Load data
with open(META) as f:
    meta = json.load(f)
n_layers, n_experts = meta["n_layers"], meta["n_experts"]
freq = np.memmap(str(CACHE), dtype=np.float16, mode="r", shape=(meta["n_units"], n_layers, n_experts))
manifest = pd.read_parquet(MANIFEST)

print(f"\nData shape: {freq.shape}, Computing {len(NEW_DIMS)} new dimensions...")

for dim in tqdm(NEW_DIMS):
    if dim not in manifest.columns:
        print(f"  SKIP: {dim} not in manifest")
        existing_maps[dim] = np.full((n_layers, n_experts), np.nan, dtype=np.float32)
        continue

    scores = manifest[dim].values[:meta["n_units"]].astype(np.float64)
    valid = ~np.isnan(scores)
    if valid.sum() < 10:
        print(f"  SKIP: {dim} has only {valid.sum()} valid scores")
        existing_maps[dim] = np.full((n_layers, n_experts), np.nan, dtype=np.float32)
        continue

    freq_valid = freq[valid].astype(np.float32)
    scores_valid = scores[valid]

    r_map = np.full((n_layers, n_experts), np.nan, dtype=np.float32)
    for l in range(n_layers):
        for e in range(n_experts):
            activations = freq_valid[:, l, e]
            if activations.std() == 0:
                continue
            r, _ = spearmanr(activations, scores_valid)
            r_map[l, e] = r

    existing_maps[dim] = r_map

    # Print top-3 per new dim
    abs_r = np.abs(r_map.flatten())
    top_idx = np.argsort(abs_r)[::-1][:3]
    top_strs = []
    for idx in top_idx:
        l = idx // n_experts
        e = idx % n_experts
        top_strs.append(f"L{l:02d}/E{e:03d}:{r_map[l,e]:+.4f}")
    print(f"  {dim}: {' | '.join(top_strs)}")

# Save full maps
np.savez_compressed(OUT_FULL, **existing_maps)
print(f"\nSaved full selectivity maps ({len(existing_maps)} dims) to {OUT_FULL}")

# Quick summary
print("\n=== DIMENSION COVERAGE ===")
for dim in ALL_DIMS:
    if dim in existing_maps:
        n_nan = np.isnan(existing_maps[dim]).sum()
        n_valid = n_layers * n_experts - n_nan
        max_abs = np.nanmax(np.abs(existing_maps[dim]))
        print(f"  {dim:25s}: {n_valid:5d} valid cells, max|r|={max_abs:.4f}")
    else:
        print(f"  {dim:25s}: MISSING")
