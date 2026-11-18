#!/usr/bin/env python3
"""Co-routing modularity of the thresholded final-v3 parcellation.

Graph : adjacent-layer expert pairs with standardized co-occurrence
        residual > 5.0 (marginal-frequency null), built from
        final_v3/cooccurrence_final_v3.npz, exactly as the v1 analysis
        of 2026-07-20 (Q = 0.028, z = 93.4).
Q     : weighted Newman modularity of the parcellation on this graph.
Null  : community-size-preserving label permutations (default 1000).

Reported twice: (a) assigned nodes only (grey stratum excluded, the
paper number), (b) grey kept as its own community (robustness).
Both the 15-system level and the 30-sub-area level are printed.

Review keypoints (for 团长):
  * residual_threshold = 5.0 and the permutation null follow the v1
    convention; the v1 run used 100 permutations, here 1000 (the v1
    permutation count was never recorded, flagged in
    records/Methods-Writing-20261102.org open item 2).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from brainscope.act2.cooccurrence import compute_cooccurrence_stats

FINAL_DIR = Path("~/data_brainScope/atlas/final_v3").expanduser()
COOC_FILE = FINAL_DIR / "cooccurrence_final_v3.npz"
COMM_FILE = FINAL_DIR / "qwen" / "communities_final_v3.npz"
OUT_JSON = FINAL_DIR / "modularity_final_v3.json"

N_LAYERS = 40
N_EXPERTS = 256
N_NODES = N_LAYERS * N_EXPERTS
RESIDUAL_THRESHOLD = 5.0
N_PERMS = 1000
SEED = 42


def build_edges(residual: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Undirected edge list (src, dst, w) with residual > threshold.

    Edges only connect consecutive layers, so src < dst by construction
    and each pair appears once.
    """
    srcs, dsts, ws = [], [], []
    for t in range(residual.shape[0]):
        above = np.argwhere(residual[t] > RESIDUAL_THRESHOLD)
        if len(above) == 0:
            continue
        i, j = above[:, 0], above[:, 1]
        srcs.append(t * N_EXPERTS + i)
        dsts.append((t + 1) * N_EXPERTS + j)
        ws.append(residual[t, i, j])
    return (np.concatenate(srcs).astype(np.int64),
            np.concatenate(dsts).astype(np.int64),
            np.concatenate(ws).astype(np.float64))


def newman_q(src: np.ndarray, dst: np.ndarray, w: np.ndarray,
             labels: np.ndarray) -> float:
    """Weighted Newman modularity, edges counted once.

    labels: (N_NODES,) with -1 marking excluded nodes; the caller must
    mask out every edge that touches an excluded node.
    """
    w_total = w.sum()
    if w_total <= 0:
        return 0.0
    k_node = np.zeros(N_NODES)
    np.add.at(k_node, src, w)
    np.add.at(k_node, dst, w)
    within = labels[src] == labels[dst]
    w_in = w[within].sum()
    included = labels >= 0
    k_c = np.bincount(labels[included], weights=k_node[included])
    q = w_in / w_total - ((k_c / (2.0 * w_total)) ** 2).sum()
    return float(q)


def permutation_z(src, dst, w, labels, n_perms: int, rng) -> tuple[float, float]:
    """Null z-score under size-preserving label permutation.

    Only nodes with labels >= 0 participate in the permutation, so the
    excluded (grey) node set stays excluded in every null draw.
    """
    included_idx = np.where(labels >= 0)[0]
    included_labels = labels[included_idx]
    q_observed = newman_q(src, dst, w, labels)
    q_null = np.empty(n_perms)
    for p in range(n_perms):
        perm = labels.copy()
        perm[included_idx] = rng.permutation(included_labels)
        q_null[p] = newman_q(src, dst, w, perm)
    z = (q_observed - q_null.mean()) / (q_null.std() + 1e-12)
    return float(z), float(q_null.mean())


def main() -> None:
    stats = compute_cooccurrence_stats(str(COOC_FILE), dim_keys=["global"])
    residual = stats["global"].residual
    print(f"residual tensor: {residual.shape}")

    src, dst, w = build_edges(residual)
    print(f"edges (residual > {RESIDUAL_THRESHOLD}): {len(w):,}")

    comm = np.load(COMM_FILE, allow_pickle=True)
    sys_assignments = comm["sys_assignments"].astype(np.int64)
    primary_comm = comm["primary_comm"].astype(np.int64)
    rng = np.random.default_rng(SEED)

    results = {}
    for name, labels_all in [("system_15", sys_assignments),
                             ("region_30", primary_comm)]:
        for keep_grey in (False, True):
            if keep_grey:
                lab = labels_all.copy()
                lab[lab < 0] = lab.max() + 1  # grey as its own community
                mask = np.ones(len(w), dtype=bool)
            else:
                lab = labels_all
                mask = (labels_all[src] >= 0) & (labels_all[dst] >= 0)
            s, d, ww = src[mask], dst[mask], w[mask]
            q = newman_q(s, d, ww, lab)
            z, null_mean = permutation_z(s, d, ww, lab, N_PERMS, rng)
            key = f"{name}{'_with_grey' if keep_grey else '_assigned_only'}"
            results[key] = {"Q": round(q, 6), "z": round(z, 2),
                            "null_mean": round(null_mean, 6),
                            "n_edges": int(len(ww))}
            print(f"{key:32s} Q={q:.4f}  z={z:.1f}  (null mean {null_mean:.4f}, "
                  f"{len(ww):,} edges)")

    import json
    with OUT_JSON.open("w") as f:
        json.dump({"residual_threshold": RESIDUAL_THRESHOLD,
                   "n_perms": N_PERMS, "results": results}, f, indent=2)
    print(f"Saved: {OUT_JSON}")


if __name__ == "__main__":
    main()
