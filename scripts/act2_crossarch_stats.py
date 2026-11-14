#!/usr/bin/env python3
"""Cross-architecture statistics for the BrainScope replication (Tier A).

Computes, for each architecture (Qwen3.6-35B-A3B, Gemma-4-26B-A4B,
gpt-oss-20b), from the per-dimension Spearman selectivity maps:

1. Per-dimension FDR survival: real two-sided Spearman p-values (t
   approximation, n = corpus units), Benjamini-Hochberg within each
   dimension across all layer x expert instances; reports the surviving
   expert count per dimension.
2. Six-system correspondence (count-free): for each cognitive system
   (category of dimensions), the distribution of per-expert peak
   |selectivity| is compared across architectures via the per-dimension
   max |r| profile (31-dim vector) and Spearman correlation of profiles
   between model pairs. No claim about equal area counts is made.
3. Anchor contrast: the top dialogue_ratio expert selectivity per
   architecture, checking that the dialogue anchor recurs across families.

Inputs: ~/data_brainScope/atlas/<key>/selectivity_maps_full.npz
Output: printed table + JSON at ~/data_brainScope/atlas/crossarch_stats.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ATLAS = Path.home() / "data_brainScope" / "atlas"
N_UNITS_DEFAULT = 9388  # old benchmark corpus (kept for back-compat)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--atlas-subdir", default=None,
                   help="e.g. final_v3 to read maps from atlas/final_v3/<model>.")
    p.add_argument("--n-units", type=int, default=None,
                   help="Corpus size for p-values. Default: 9388 (old benchmark).")
    return p.parse_args()

# Dimension -> cognitive system grouping, mirroring the paper's six systems.
SYSTEM_OF_DIM = {
    "social_presence": "social", "social_hierarchy": "social",
    "cooperation": "social", "conflict": "social", "ingroup_outgroup": "social",
    "tom_overall": "theory_of_mind", "tom_emotion": "theory_of_mind",
    "tom_deception": "theory_of_mind",
    "valence": "emotion", "arousal": "emotion",
    "fear": "emotion", "anger": "emotion", "joy": "emotion",
    "sadness": "emotion", "disgust": "emotion", "surprise": "emotion",
    "care_harm": "moral", "fairness": "moral", "loyalty": "moral",
    "authority": "moral", "sanctity": "moral", "liberty": "moral",
    "narrative_complexity": "structure", "temporal_structure": "structure",
    "dialogue_ratio": "structure", "character_density": "structure",
    "causality": "structure",
    "factual_density": "deliberative", "logical_reasoning": "deliberative",
    "uncertainty": "deliberative", "planning": "deliberative",
}


def bh_fdr(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p, dtype=np.float64)
    n = p.size
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(ranked, 0, 1)
    return out


ARGS_GLOBAL = None  # set in main; N_UNITS read from here by helpers


def spearman_p(r: float, n: int) -> float:
    """Two-sided p-value for Spearman r via the t approximation."""
    r = np.clip(abs(r), 0, 1 - 1e-12)
    t = r * np.sqrt((n - 2) / (1 - r * r))
    # survival of Student-t with n-2 dof; scipy's t is fine at this scale
    from scipy.stats import t as tdist
    return float(2 * tdist.sf(t, n - 2))


def load_maps_at(path: Path) -> dict[str, np.ndarray]:
    npz = np.load(path)
    return {k: np.asarray(npz[k]) for k in npz.files}


def per_model_stats(maps: dict[str, np.ndarray]) -> dict:
    n_units = ARGS_GLOBAL.n_units if ARGS_GLOBAL and ARGS_GLOBAL.n_units else N_UNITS_DEFAULT
    stats = {"fdr_survivors": {}, "dim_max_abs_r": {}, "anchor": None}
    for dim, r_map in maps.items():
        flat = r_map.flatten()
        valid = ~np.isnan(flat)
        p = np.array([spearman_p(r, n_units) for r in flat[valid]])
        q = bh_fdr(p)
        stats["fdr_survivors"][dim] = int((q < 0.05).sum())
        stats["dim_max_abs_r"][dim] = float(np.nanmax(np.abs(r_map)))
    if "dialogue_ratio" in maps:
        r_map = maps["dialogue_ratio"]
        l, e = np.unravel_index(int(np.nanargmax(np.abs(r_map))), r_map.shape)
        stats["anchor"] = {"dim": "dialogue_ratio", "layer": int(l),
                           "expert": int(e), "r": float(r_map[l, e])}
    return stats


def profile_correlation(a: dict, b: dict) -> float:
    """Spearman of the 31-dim max|r| profiles between two architectures."""
    dims = sorted(set(a["dim_max_abs_r"]) & set(b["dim_max_abs_r"]))
    va = [a["dim_max_abs_r"][d] for d in dims]
    vb = [b["dim_max_abs_r"][d] for d in dims]
    return float(spearmanr(va, vb)[0])


def main() -> None:
    global ARGS_GLOBAL
    args = parse_args()
    ARGS_GLOBAL = args
    if args.atlas_subdir:
        base = ATLAS / args.atlas_subdir
        out_json = base / "crossarch_stats.json"
    else:
        base = ATLAS
        out_json = ATLAS / "crossarch_stats.json"
    map_paths = {
        "qwen": base / "qwen" / "selectivity_maps_full.npz"
                if args.atlas_subdir else base / "selectivity_maps_full.npz",
        "gemma4": base / "gemma4" / "selectivity_maps_full.npz",
        "gptoss20b": base / "gptoss20b" / "selectivity_maps_full.npz",
    }
    models = {k: load_maps_at(p) for k, p in map_paths.items()
              if p.exists()}
    missing = [k for k, p in map_paths.items() if not p.exists()]
    if missing:
        print(f"skipping models without maps yet: {missing}")
    out = {}
    for mk, maps in models.items():
        out[mk] = per_model_stats(maps)
        print(f"== {mk}: FDR survivors per dim ==")
        for dim, n in sorted(out[mk]["fdr_survivors"].items(),
                             key=lambda kv: -kv[1]):
            print(f"  {dim:24s} {n:5d}")
        print(f"  anchor: {out[mk]['anchor']}")
    pairs = [("qwen", "gemma4"), ("qwen", "gptoss20b"),
             ("gemma4", "gptoss20b")]
    for a, b in [(a, b) for a, b in pairs if a in out and b in out]:
        rho = profile_correlation(out[a], out[b])
        print(f"profile spearman {a} vs {b}: {rho:.3f}")
        out.setdefault("profile_spearman", {})[f"{a}_vs_{b}"] = rho
    out_json.write_text(json.dumps(out, indent=2))
    print(f"wrote {out_json}")


if __name__ == "__main__":
    main()
