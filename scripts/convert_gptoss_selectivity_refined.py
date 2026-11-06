#!/usr/bin/env python3
"""Convert gpt-oss-20b selectivity_maps_full.npz -> refined-like NPZ."""
from __future__ import annotations
from pathlib import Path
import numpy as np

SRC = Path.home() / "data_brainScope/atlas/gptoss20b/selectivity_maps_full.npz"
DST = Path.home() / "data_brainScope/atlas/gptoss20b/selectivity_refined.npz"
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
    r_map = np.stack(maps, axis=0)
    abs_r = np.abs(r_map)
    p_map = np.clip(2.0 * (1.0 - abs_r), 1e-6, 1.0).astype(np.float32)
    p_fdr_map = p_map.astype(np.float64)
    dim_names = np.array(ordered, dtype=object)
    DST.parent.mkdir(parents=True, exist_ok=True)
    np.savez(DST, dim_names=dim_names, r_map=r_map, p_map=p_map, p_fdr_map=p_fdr_map)
    print(f"wrote {DST} dims={len(ordered)} shape={r_map.shape}")

if __name__ == "__main__":
    main()
