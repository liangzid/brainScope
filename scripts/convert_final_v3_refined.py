#!/usr/bin/env python3
"""Convert final_v3 selectivity_maps_full.npz -> refined-like NPZ per model.

Same conversion as convert_gptoss_selectivity_refined.py, parameterized
over the three final_v3 atlas dirs and reading the dim order from
dims_v3.txt so the refined stack matches the corpus ontology order.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

BASE = Path.home() / "data_brainScope" / "atlas" / "final_v3"
MODELS = ["qwen", "gemma4", "gptoss20b"]


def main() -> None:
    ordered_dims = [line.strip() for line in (BASE / "dims_v3.txt").read_text().splitlines()
                    if line.strip()]
    for mk in MODELS:
        src = np.load(BASE / mk / "selectivity_maps_full.npz")
        dims_present = sorted(src.files)
        ordered = [d for d in ordered_dims if d in dims_present]
        for d in dims_present:
            if d not in ordered:
                ordered.append(d)
        maps = [np.asarray(src[d], dtype=np.float32) for d in ordered]
        r_map = np.stack(maps, axis=0)
        abs_r = np.abs(r_map)
        # Soft monotonic p proxy, same convention as the secondary-model
        # refined files; ranking downstream is by |r|.
        p_map = np.clip(2.0 * (1.0 - abs_r), 1e-6, 1.0).astype(np.float32)
        dim_names = np.array(ordered, dtype=object)
        dst = BASE / mk / "selectivity_refined.npz"
        np.savez(dst, dim_names=dim_names, r_map=r_map, p_map=p_map,
                 p_fdr_map=p_map.astype(np.float64))
        print(f"{mk}: wrote {dst} dims={len(ordered)} shape={r_map.shape}")


if __name__ == "__main__":
    main()
