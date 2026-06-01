"""Compute selectivity maps from frequency cache and generate reports."""
import os, json, numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import spearmanr
from tqdm import tqdm

CACHE    = Path(os.path.expanduser("~/data_brainScope/atlas/unit_freq_cache.npy"))
META     = Path(os.path.expanduser("~/data_brainScope/atlas/unit_freq_cache.meta.json"))
MANIFEST = Path(os.path.expanduser("~/data_brainScope/benchmark_full/manifest_annotated.parquet"))
OUT      = Path(os.path.expanduser("~/data_brainScope/atlas"))
OUT.mkdir(parents=True, exist_ok=True)

with open(META) as f:
    meta = json.load(f)

# Load frequency matrix (memmap for efficiency)
freq = np.memmap(str(CACHE), dtype=np.float16, mode="r", shape=(meta["n_units"], meta["n_layers"], meta["n_experts"]))
manifest = pd.read_parquet(MANIFEST)
n_layers, n_experts = meta["n_layers"], meta["n_experts"]

# Key dimensions to analyze
DIMS = [
    "tom_overall", "tom_emotion", "tom_deception",
    "social_presence", "conflict", "cooperation",
    "fear", "anger", "sadness", "joy",
    "care_harm", "fairness",
    "causality", "narrative_complexity",
    "factual_density", "uncertainty",
]

print(f"Computing selectivity for {len(DIMS)} dimensions...")
print(f"Data shape: {freq.shape}")

selectivity = {}
for dim in tqdm(DIMS):
    scores = manifest[dim].values[:meta["n_units"]].astype(np.float64)
    valid = ~np.isnan(scores)
    freq_valid = freq[valid].astype(np.float32)
    scores_valid = scores[valid]
    n_valid = valid.sum()

    r_map = np.full((n_layers, n_experts), np.nan, dtype=np.float32)
    for l in range(n_layers):
        for e in range(n_experts):
            activations = freq_valid[:, l, e]
            if activations.std() == 0:
                continue
            r, _ = spearmanr(activations, scores_valid)
            r_map[l, e] = r

    selectivity[dim] = r_map

    # Print top-10 (layer, expert) by abs(r)
    abs_r = np.abs(r_map.flatten())
    top_idx = np.argsort(abs_r)[::-1][:10]
    print(f"\n--- {dim} (n={n_valid}) ---")
    for idx in top_idx:
        l = idx // n_experts
        e = idx % n_experts
        r = r_map[l, e]
        print(f"  L{l:02d} E{e:03d}: r={r:+.4f}")

# Save all selectivity maps
np.savez_compressed(OUT / "selectivity_maps.npz", **selectivity)
print(f"\nSaved selectivity maps to {OUT / 'selectivity_maps.npz'}")

# Summary: per-dim max |r|
print("\n" + "=" * 60)
print("PER-DIMENSION MAX |r| SUMMARY")
print("=" * 60)
for dim in DIMS:
    r_vals = selectivity[dim][~np.isnan(selectivity[dim])]
    max_abs = np.max(np.abs(r_vals))
    max_idx = np.argmax(np.abs(r_vals.flatten()))
    l = max_idx // n_experts
    e = max_idx % n_experts
    sign = "+" if selectivity[dim][l, e] > 0 else "-"
    print(f"  {dim:25s}: max|r|={max_abs:.4f}  ({sign}, L{l:02d} E{e:03d})")
