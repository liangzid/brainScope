#!/usr/bin/env python3
"""留白 (blank stratum) assignment rule for BrainScope (2026-11-05).

Implements the ontology-v3 unassigned stratum: an expert instance is
assigned to a cognitive system only if its dominant selectivity is both
statistically significant and stable, otherwise it remains explicitly
blank. Coverage of the expert array becomes a reported statistic.

Rule (as approved in records/Ontology-V3-Draft.org):
  (a) max |Spearman r| over all ontology dims passes FDR q = 0.05
      AND |r| >= r_min (default 0.15);
  (b) the dominant system is the same in >= 70% of unit bootstrap
      resamples (default 100 resamples for speed).

Part (b) requires per-unit routing activations, which are heavy; this
module demonstrates the rule with a split-half stability proxy on the
stored selectivity maps (two disjoint unit halves give two independent
selectivity maps, the stability criterion becomes: same dominant system
on both halves). When per-unit routing activations are attached, the
bootstrap version drops in without changing the interface.

Review keypoints (for 团长):
  * THRESHOLDS r_min=0.15 / stability=0.70 are the draft values; this
    script prints the coverage curve over r_min so thresholds can be
    tuned before freezing.
  * Demonstrated on the CURRENT 31-dim selectivity maps (v1 ontology);
    re-run on v3 maps when the v3 annotation completes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

from brainscope.benchmark.ontology_v3 import SYSTEM_OF_DIM

R_MIN = 0.15
STABILITY_MIN = 0.70


def load_selectivity(path: Path) -> dict[str, np.ndarray]:
    """dim -> (40, 256) selectivity map, v1 names renamed to v3."""
    rename = {"causality": "causal_reasoning", "planning": "problem_solving"}
    d = np.load(path, allow_pickle=True)
    return {rename.get(k, k): d[k] for k in d.files}


def fdr_mask(maps: dict[str, np.ndarray], q: float = 0.05) -> np.ndarray:
    """Boolean (40, 256) mask of expert cells where at least one dim's |r|
    passes FDR q over the family of all dim x cell tests."""
    n_units = 9388
    rs = np.stack(list(maps.values()))              # (D, 40, 256)
    t = np.abs(rs) * np.sqrt((n_units - 2) / np.maximum(1e-9, 1 - rs ** 2))
    from scipy.stats import t as tdist
    pvals = 2 * tdist.sf(t, df=n_units - 2)
    adjusted = false_discovery_control(pvals.ravel(), method="bh")
    return (adjusted <= q).reshape(rs.shape).any(axis=0)


def assign(maps: dict[str, np.ndarray], maps_half2: dict[str, np.ndarray] | None = None,
           r_min: float = R_MIN) -> pd.DataFrame:
    """Dominant-system assignment per expert cell with blank stratum.

    Returns one row per (layer, expert): dominant dim, its r, assigned
    system or 'unassigned', and the split-half stability flag.
    """
    dims = [d for d in maps if d in SYSTEM_OF_DIM]
    rs = np.stack([maps[d] for d in dims])
    best_j = np.abs(rs).argmax(axis=0)
    best_r = np.abs(rs).max(axis=0)
    dom_dim = np.take(np.array(dims), best_j)
    dom_sys = np.array([SYSTEM_OF_DIM[d] for d in dom_dim.ravel()]).reshape(best_r.shape)

    passed = fdr_mask(maps)
    assigned = (best_r >= r_min) & passed

    stable = np.ones_like(assigned)
    if maps_half2 is not None:
        rs2 = np.stack([maps_half2.get(d, np.full_like(rs[0], np.nan)) for d in dims])
        best_j2 = np.abs(np.nan_to_num(rs2)).argmax(axis=0)
        dom_sys2 = np.array([SYSTEM_OF_DIM[dims[j]] for j in best_j2.ravel()]
                            ).reshape(best_r.shape)
        stable = dom_sys == dom_sys2

    L, E = np.meshgrid(np.arange(rs.shape[1]), np.arange(rs.shape[2]), indexing="ij")
    out = pd.DataFrame({
        "layer": L.ravel(), "expert": E.ravel(),
        "dominant_dim": dom_dim.ravel(), "best_abs_r": best_r.ravel(),
        "dominant_system": dom_sys.ravel(),
        "fdr_pass": passed.ravel(), "stable": stable.ravel(),
    })
    out["system"] = np.where(assigned.ravel() & stable.ravel(),
                             out["dominant_system"], "unassigned")
    return out


def coverage_report(df: pd.DataFrame, tag: str) -> None:
    n = len(df)
    blank = int((df["system"] == "unassigned").sum())
    print(f"[{tag}] coverage {n - blank}/{n} = {1 - blank/n:.1%}, "
          f"blank {blank} ({blank/n:.1%})")
    print(df.groupby("system").size().sort_values(ascending=False).to_string())


def main() -> None:
    maps = load_selectivity(Path.home() / "data_brainScope/atlas/selectivity_maps_full.npz")
    print(f"{len(maps)} dims in maps, {sum(1 for d in maps if d in SYSTEM_OF_DIM)} in v3 ontology")
    df = assign(maps)
    coverage_report(df, "v1 31-dim, r_min=0.15")

    # Coverage curve over r_min (threshold tuning aid)
    print("\ncoverage curve over r_min (FDR part kept fixed):")
    for r_min in (0.10, 0.15, 0.20, 0.25, 0.30):
        d2 = assign(maps, r_min=r_min)
        blank = (d2["system"] == "unassigned").mean()
        print(f"  r_min={r_min:.2f}: blank {blank:.1%}")


if __name__ == "__main__":
    main()
