#!/usr/bin/env python3
"""Convert Gemma-4 selectivity_maps_full.npz -> refined-like NPZ.

Gemma maps_full stores one (n_layers, n_experts) float32 r-map per dim key.
Qwen selectivity_refined.npz uses stacked arrays:
  dim_names (D,), r_map (D,L,E), p_map (D,L,E), p_fdr_map (D,L,E)

Gemma has no p/p_fdr. We synthesize:
  p_map     = 2 * (1 - |r|) clipped to [1e-6, 1]   (monotonic soft proxy)
  p_fdr_map = same as p_map
so load_dim_top_experts can prefer "significant" entries; ranking is still |r|.

Output: ~/data_brainScope/atlas/gemma4/selectivity_refined.npz
"""
from __future__ import annotations

from pathlib import Path
import numpy as np

SRC = Path.home() / "data_brainScope/atlas/gemma4/selectivity_maps_full.npz"
DST = Path.home() / "data_brainScope/atlas/gemma4/selectivity_refined.npz"

# Match Qwen dim order where possible for readability
PREFERRED_ORDER = [
    "tom_overall", "tom_emotion", "tom_deception", "social_presence",
    "conflict", "cooperation", "fear", "anger", "sadness", "joy",
    "care_harm", "fairness", "causality", "narrative_complexity",
    "factual_density", "uncertainty", "social_hierarchy", "ingroup_outgroup",
    "valence", "arousal", "disgust", "surprise", "loyalty", "authority",
    "sanctity", "liberty", "temporal_structure", "dialogue_ratio",
    "character_density", "logical_reasoning", "planning",
]


def main():
    src = np.load(SRC, allow_pickle=True)
    dims_present = sorted(src.keys())
    ordered = [d for d in PREFERRED_ORDER if d in dims_present]
    for d in dims_present:
        if d not in ordered:
            ordered.append(d)
    maps = [np.asarray(src[d], dtype=np.float32) for d in ordered]
    r_map = np.stack(maps, axis=0)  # (D, L, E)
    # soft p proxy from |r| (no real null available)
    abs_r = np.abs(r_map)
    p_map = np.clip(2.0 * (1.0 - abs_r), 1e-6, 1.0).astype(np.float32)
    p_fdr_map = p_map.astype(np.float64)
    dim_names = np.array(ordered, dtype=object)
    DST.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        DST,
        dim_names=dim_names,
        r_map=r_map,
        p_map=p_map,
        p_fdr_map=p_fdr_map,
    )
    print(f"wrote {DST}")
    print(f"  dims={len(ordered)} shape={r_map.shape}")
    print(f"  dims={ordered}")
    # sanity: top care_harm
    d_idx = ordered.index("care_harm")
    flat = [(l, e, float(r_map[d_idx, l, e]))
            for l in range(r_map.shape[1]) for e in range(r_map.shape[2])]
    flat.sort(key=lambda t: -abs(t[2]))
    print("  care_harm top5:", flat[:5])
    flat_j = [(l, e, float(r_map[ordered.index("joy"), l, e]))
              for l in range(r_map.shape[1]) for e in range(r_map.shape[2])]
    flat_j.sort(key=lambda t: -abs(t[2]))
    print("  joy top5:", flat_j[:5])


if __name__ == "__main__":
    main()
