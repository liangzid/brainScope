#!/usr/bin/env python3
"""Thresholded category-first parcellation on the final corpus (v3).

Input : atlas/final_v3/qwen/selectivity_maps_full.npz (68 dims, 12,438 units)
        atlas/final_v3/dim_systems.json (dim -> one of 15 cognitive systems)
Output: atlas/final_v3/qwen/communities_final_v3.npz
        atlas/final_v3/qwen/communities_final_v3.labels.json

Assignment rule ( 团长 2026-11-18, simplest version ): an expert instance
joins the cognitive system that contains its best dimension iff
max |Spearman r| over all 68 dimensions >= R_MIN. Cells below the
threshold stay unassigned and form the grey no-man's-land stratum of the
atlas. Within each system, assigned cells are split into
SUBS_PER_SYSTEM sub-areas by K-Means on z-scored |r| profiles, as in the
v1 pipeline (src/brainscope/communities.py), except that unassigned
cells never enter any clustering.

Review keypoints (for 团长):
  * R_MIN = 0.30, NOT the 2026-11-05 drafted 0.15: on the 68-dim final
    maps the per-cell order statistic max|r| is strongly inflated
    relative to the 31-dim v1 maps (median 0.432; at 0.15 only 0.6% of
    cells would remain unassigned, at 0.30 the grey stratum is 16.3%).
    0.30 also matches the effect-size convention already used for the
    dominance statistics. Changing the operating point is this one
    constant plus a rerun; the full coverage curve is printed below.
  * SUBS_PER_SYSTEM = 2 keeps the total sub-area count at 15 x 2 = 30,
    the same region count as the previous 6 x 5 = 30 v1 atlas.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans

FINAL_DIR = Path("~/data_brainScope/atlas/final_v3").expanduser()
SEL_FILE = FINAL_DIR / "qwen" / "selectivity_maps_full.npz"
SYS_FILE = FINAL_DIR / "dim_systems.json"
OUT_FILE = FINAL_DIR / "qwen" / "communities_final_v3.npz"

N_LAYERS = 40
N_EXPERTS = 256
N_NODES = N_LAYERS * N_EXPERTS

R_MIN = 0.30
SUBS_PER_SYSTEM = 2
COVERAGE_GRID = [0.10, 0.15, 0.20, 0.25, 0.30]
SEED = 42


def load_inputs() -> tuple[dict[str, np.ndarray], list[str], dict[str, str]]:
    """Load selectivity maps, system map, and the ordered system list."""
    sel = {k: v for k, v in np.load(SEL_FILE).items()}
    with SYS_FILE.open() as f:
        dim_to_sys = json.load(f)
    # Canonical system order: order of first appearance in dim_systems.json.
    systems: list[str] = []
    for dim in sel:
        s = dim_to_sys.get(dim)
        if s is None:
            raise KeyError(f"dimension {dim} missing from dim_systems.json")
        if s not in systems:
            systems.append(s)
    return sel, systems, dim_to_sys


def build_r_matrix(
    sel: dict[str, np.ndarray], systems: list[str], dim_to_sys: dict[str, str]
) -> tuple[np.ndarray, list[str]]:
    """(N_NODES, 68) matrix of |r| values in dim_systems.json order."""
    dims = [d for d in sel if d in dim_to_sys]
    r_matrix = np.zeros((N_NODES, len(dims)), dtype=np.float32)
    n_nan = 0
    for i, dim in enumerate(dims):
        flat = sel[dim].ravel()
        n_nan += int(np.isnan(flat).sum())
        r_matrix[:, i] = np.nan_to_num(np.abs(flat), nan=0.0)
    if n_nan:
        print(f"NaN selectivity entries treated as 0: {n_nan}")
    return r_matrix, dims


def assign_systems(
    r_matrix: np.ndarray, dims: list[str], systems: list[str],
    dim_to_sys: dict[str, str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Thresholded system assignment.

    Returns sys_assignments (-1 = unassigned grey stratum), best_r per
    cell, and the dominant dimension name per cell.
    """
    sys_index = {s: i for i, s in enumerate(systems)}
    best_idx = r_matrix.argmax(axis=1)
    best_r = r_matrix.max(axis=1)
    best_dim = np.array(dims)[best_idx]
    best_sys = np.array([sys_index[dim_to_sys[d]] for d in best_dim])

    sys_assignments = np.where(best_r >= R_MIN, best_sys, -1).astype(np.int32)
    return sys_assignments, best_r, best_dim


def z_score_profiles(r_matrix: np.ndarray) -> np.ndarray:
    """Per-node z-scored |r| profile used for within-system clustering."""
    means = r_matrix.mean(axis=1, keepdims=True)
    stds = r_matrix.std(axis=1, keepdims=True)
    stds[stds == 0] = 1.0
    return (r_matrix - means) / stds


def cluster_within_systems(
    features: np.ndarray, sys_assignments: np.ndarray, systems: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    """K-Means sub-areas within each system, assigned cells only.

    Returns primary_comm (-1 = unassigned) and a soft membership matrix
    of shape (N_NODES, len(systems) * SUBS_PER_SYSTEM) with zeros for
    unassigned cells (same schema as the v1 communities.npz).
    """
    k_total = len(systems) * SUBS_PER_SYSTEM
    memberships = np.zeros((N_NODES, k_total), dtype=np.float32)
    primary_comm = np.full(N_NODES, -1, dtype=np.int32)

    for sys_idx, sys_name in enumerate(systems):
        cells = np.where(sys_assignments == sys_idx)[0]
        k_sub = min(SUBS_PER_SYSTEM, len(cells))
        if k_sub < 1:
            print(f"  {sys_name}: no assigned cells, skipped")
            continue
        km = KMeans(n_clusters=k_sub, random_state=SEED + sys_idx, n_init=5,
                    max_iter=300)
        sub_labels = km.fit_predict(features[cells])
        centers = km.cluster_centers_
        for sub in range(k_sub):
            comm_id = sys_idx * SUBS_PER_SYSTEM + sub
            members = cells[sub_labels == sub]
            primary_comm[members] = comm_id
            dist = ((features[members] - centers[sub]) ** 2).sum(axis=1)
            memberships[members, comm_id] = 1.0 / (1.0 + dist)
    row_sums = memberships.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    memberships /= row_sums
    return primary_comm, memberships


def label_regions(
    memberships: np.ndarray, r_matrix: np.ndarray, dims: list[str],
    systems: list[str], dim_to_sys: dict[str, str],
) -> dict[int, dict]:
    """Label each sub-area by its membership-weighted dominant dimension."""
    labels: dict[int, dict] = {}
    for comm_id in range(memberships.shape[1]):
        sys_idx = comm_id // SUBS_PER_SYSTEM
        sys_name = systems[sys_idx]
        weights = memberships[:, comm_id]
        total = weights.sum()
        dim_scores = (weights[:, None] * r_matrix).sum(axis=0)
        order = np.argsort(dim_scores)[::-1]
        primary = dims[int(order[0])] if total > 0 else "unlabeled"
        labels[comm_id] = {
            "primary_dim": primary,
            "system": sys_name,
            "effective_members": float(total),
            "mean_best_r": float(
                np.average(
                    r_matrix.max(axis=1)[memberships[:, comm_id] > 0],
                    weights=weights[weights > 0],
                )
            ) if total > 0 else 0.0,
        }
    return labels


def main() -> None:
    sel, systems, dim_to_sys = load_inputs()
    r_matrix, dims = build_r_matrix(sel, systems, dim_to_sys)
    print(f"systems ({len(systems)}): {systems}")
    print(f"dims: {len(dims)}  cells: {N_NODES}")

    sys_assignments, best_r, best_dim = assign_systems(
        r_matrix, dims, systems, dim_to_sys
    )
    n_assigned = int((sys_assignments >= 0).sum())
    print(f"\nR_MIN = {R_MIN}")
    print(f"assigned: {n_assigned}/{N_NODES} ({100 * n_assigned / N_NODES:.1f}%)"
          f"  grey stratum: {100 * (1 - n_assigned / N_NODES):.1f}%")
    print("\ncoverage curve (grey share by r_min):")
    for t in COVERAGE_GRID:
        print(f"  r_min={t:.2f} -> grey {100 * (best_r < t).mean():.1f}%")

    print("\nper-system assigned cells:")
    for sys_idx, sys_name in enumerate(systems):
        n = int((sys_assignments == sys_idx).sum())
        dims_here = [d for d in dims if dim_to_sys[d] == sys_name]
        print(f"  {sys_name:22s}: {n:5d} ({100 * n / N_NODES:4.1f}%)"
              f"  [{len(dims_here)} dims]")

    features = z_score_profiles(r_matrix)
    primary_comm, memberships = cluster_within_systems(
        features, sys_assignments, systems
    )
    labels = label_regions(memberships, r_matrix, dims, systems, dim_to_sys)

    print(f"\n{memberships.shape[1]} sub-areas "
          f"({len(systems)} systems x {SUBS_PER_SYSTEM}):")
    for comm_id in sorted(labels, key=lambda c: -labels[c]["effective_members"]):
        info = labels[comm_id]
        print(f"  C{comm_id:02d} {info['system']:22s} {info['primary_dim']:28s}"
              f" eff_members {info['effective_members']:7.0f}")

    dominance = memberships.max(axis=1)
    np.savez_compressed(
        OUT_FILE,
        memberships=memberships,
        primary_comm=primary_comm,
        dominance=dominance,
        sys_assignments=sys_assignments,
        best_r=best_r.astype(np.float32),
        best_dim=best_dim,
        k=memberships.shape[1],
        subs_per_system=SUBS_PER_SYSTEM,
        r_min=R_MIN,
        dims_available=np.array(dims),
        systems=np.array(systems),
    )
    with OUT_FILE.with_suffix(".labels.json").open("w") as f:
        json.dump(
            {
                "r_min": R_MIN,
                "n_assigned": n_assigned,
                "grey_share": 1 - n_assigned / N_NODES,
                "regions": {str(k_): v for k_, v in labels.items()},
            },
            f,
            indent=2,
        )
    print(f"\nSaved: {OUT_FILE}")
    print(f"Saved: {OUT_FILE.with_suffix('.labels.json')}")


if __name__ == "__main__":
    main()
