"""B & C: Token-level trajectory traces and layer-wise selectivity analysis."""
import os, json, numpy as np, pandas as pd
from pathlib import Path
from collections import defaultdict

OUT      = Path(os.path.expanduser("~/data_brainScope/atlas"))
CACHE    = Path(os.path.expanduser("~/data_brainScope/atlas/unit_freq_cache.npy"))
META     = Path(os.path.expanduser("~/data_brainScope/atlas/unit_freq_cache.meta.json"))
SEL_MAPS = OUT / "selectivity_maps.npz"
MANIFEST = Path(os.path.expanduser("~/data_brainScope/benchmark_full/manifest_annotated.parquet"))
ROUTING  = Path(os.path.expanduser("~/data_brainScope/routing/Qwen3.6-35B-A3B_benchmark_full"))

with open(META) as f:
    meta = json.load(f)
n_layers, n_experts = meta["n_layers"], meta["n_experts"]

sel = np.load(SEL_MAPS)
manifest = pd.read_parquet(MANIFEST)

# ============================================================
# B: Token-level expert trajectory traces
# ============================================================
print("=" * 60)
print("B: TOKEN-LEVEL EXPERT TRAJECTORIES")
print("=" * 60)

KEY_DIMS = ["social_presence", "tom_emotion", "conflict", "factual_density"]

for dim in KEY_DIMS:
    # Find the top-scoring unit for this dimension
    top_idx = manifest[dim].idxmax()
    top_unit = manifest.loc[top_idx]
    unit_id = top_unit["unit_id"]
    score = top_unit[dim]

    print(f"\n--- {dim} (score={score:.0f}) ---")
    print(f"  Unit: {unit_id} | Source: {top_unit['source']} | Words: {top_unit['word_count']}")

    # Read routing and trace first 40 tokens
    fpath = ROUTING / f"{unit_id}.routing.parquet"
    df = pd.read_parquet(fpath, columns=["layer", "token_index", "top_expert_ids"])

    # Show first 30 tokens' top-1 expert trajectory (most likely expert per layer)
    n_show = min(30, df["token_index"].nunique())
    print(f"\n  First {n_show} tokens — top-1 expert per layer (read: layer ↓, token →):")
    print(f"  {'Layer':>5s}", end="")
    for t in range(n_show):
        print(f" T{t:02d}", end="")
    print()

    for l in range(0, n_layers, 2):  # show every 2nd layer to save space
        layer_df = df[df["layer"] == l].sort_values("token_index")
        print(f"  L{l:02d}  ", end="")
        for t in range(n_show):
            if t < len(layer_df):
                row = layer_df.iloc[t]
                top1 = row.top_expert_ids[0]  # most probable expert
                print(f" {top1:03d}", end="")
            else:
                print(f" ---", end="")
        print()

    # Also trace one specific expert across tokens
    # Find the most selective expert for this dimension
    r_map = sel[dim]
    best_idx = np.nanargmax(r_map.flatten())
    best_l, best_e = best_idx // n_experts, best_idx % n_experts
    print(f"\n  Most selective expert for {dim}: L{best_l:02d} E{best_e:03d} (r={r_map[best_l,best_e]:+.4f})")

    # Show this expert's activation across all tokens for this unit
    layer_df = df[df["layer"] == best_l].sort_values("token_index")
    n_tokens = min(80, len(layer_df))
    activations = []
    for t in range(n_tokens):
        row = layer_df.iloc[t]
        activations.append("■" if best_e in row.top_expert_ids else "·")
    print(f"  Expert {best_e} activation at layer {best_l} across {n_tokens} tokens:")
    print(f"  {''.join(activations)}")

# ============================================================
# C: Layer-wise selectivity — intervention targets
# ============================================================
print("\n" + "=" * 60)
print("C: LAYER-WISE SELECTIVITY FOR CAUSAL INTERVENTION")
print("=" * 60)

# For each layer, compute mean absolute selectivity across all experts and dims
layer_strength = np.zeros((n_layers, len(KEY_DIMS)))
for i, dim in enumerate(KEY_DIMS):
    r_map = sel[dim]
    layer_strength[:, i] = np.nanmean(np.abs(r_map), axis=1)

print("\nLayer × Dimension |mean r| matrix (top layers highlighted):")
header = f"{'Layer':>5s}" + "".join(f" {d[:8]:>8s}" for d in KEY_DIMS) + f" {'MEAN':>8s}"
print(header)
print("-" * len(header))

layer_means = layer_strength.mean(axis=1)
top_layers = np.argsort(layer_means)[::-1]

for rank, l in enumerate(top_layers):
    marker = " ←" if rank < 10 else ""
    vals = "".join(f" {layer_strength[l,i]:8.4f}" for i in range(len(KEY_DIMS)))
    print(f"  L{l:02d}  {vals}  {layer_means[l]:8.4f}{marker}")

# Top intervention layers
print("\nTop-10 layers for causal intervention (highest mean |r|):")
for rank, l in enumerate(top_layers[:10]):
    print(f"  #{rank+1}: Layer {l:02d} (mean|r|={layer_means[l]:.4f})")

# Expert-level intervention candidates per dimension
print("\nTop intervention candidates per dimension (layer, expert):")
for dim in KEY_DIMS:
    r_map = sel[dim]
    abs_r = np.abs(r_map)
    top5_idx = np.argsort(abs_r.flatten())[::-1][:5]
    print(f"\n  {dim}:")
    for rank, idx in enumerate(top5_idx):
        l = idx // n_experts
        e = idx % n_experts
        r = r_map[l, e]
        print(f"    #{rank+1}: L{l:02d} E{e:03d}  r={r:+.4f}")

# Cross-dimension expert sharing
print("\n" + "=" * 60)
print("CROSS-DIMENSION EXPERT OVERLAP (top-20 per dimension)")
print("=" * 60)

top_experts_per_dim = {}
for dim in KEY_DIMS:
    r_map = sel[dim]
    abs_r = np.abs(r_map).flatten()
    top20_idx = np.argsort(abs_r)[::-1][:20]
    top_experts_per_dim[dim] = {(idx // n_experts, idx % n_experts) for idx in top20_idx}

for i, dim1 in enumerate(KEY_DIMS):
    for dim2 in KEY_DIMS[i+1:]:
        overlap = top_experts_per_dim[dim1] & top_experts_per_dim[dim2]
        print(f"  {dim1:20s} ∩ {dim2:20s}: {len(overlap)} shared experts")

print("\nDone.")
