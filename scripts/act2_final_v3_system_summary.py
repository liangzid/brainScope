#!/usr/bin/env python3
"""System-level cross-architecture profile summary on the final corpus.

Reads atlas/final_v3/crossarch_stats.json (per-dimension peak |r|
profiles per model) and dim_systems.json (68 dims -> 15 systems), builds
per-system mean peak selectivity profiles, and reports pairwise Spearman
correlations across systems and per-dimension, plus the top system per
model. Count-free framing: no area-count claims.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

BASE = Path.home() / "data_brainScope" / "atlas" / "final_v3"


def main() -> None:
    stats = json.load(open(BASE / "crossarch_stats.json"))
    systems = json.load(open(BASE / "dim_systems.json"))
    models = [k for k in stats if k in ("qwen", "gemma4", "gptoss20b")]

    sys_profiles = {}
    for mk in models:
        prof = {}
        for dim, r in stats[mk]["dim_max_abs_r"].items():
            sysname = systems.get(dim)
            if sysname:
                prof.setdefault(sysname, []).append(r)
        sys_profiles[mk] = {k: float(np.mean(v)) for k, v in prof.items()}

    out = {"system_profiles": sys_profiles, "rankings": {}, "pairwise": {}}
    for mk in models:
        ranking = sorted(sys_profiles[mk].items(), key=lambda kv: -kv[1])
        out["rankings"][mk] = [k for k, _ in ranking]
        print(f"{mk} top systems: {ranking[:4]}")
    for a, b in itertools.combinations(models, 2):
        ks = sorted(set(sys_profiles[a]) & set(sys_profiles[b]))
        rho_sys = float(spearmanr([sys_profiles[a][k] for k in ks],
                                  [sys_profiles[b][k] for k in ks])[0])
        dims = sorted(set(stats[a]["dim_max_abs_r"]) &
                      set(stats[b]["dim_max_abs_r"]))
        rho_dim = float(spearmanr(
            [stats[a]["dim_max_abs_r"][d] for d in dims],
            [stats[b]["dim_max_abs_r"][d] for d in dims])[0])
        out["pairwise"][f"{a}_vs_{b}"] = {
            "system_spearman": rho_sys, "dim_spearman": rho_dim,
            "n_systems": len(ks), "n_dims": len(dims),
        }
        print(f"{a} vs {b}: system rho {rho_sys:.3f}, dim rho {rho_dim:.3f}")

    (BASE / "system_summary.json").write_text(json.dumps(out, indent=2))
    print(f"wrote {BASE / 'system_summary.json'}")


if __name__ == "__main__":
    main()
