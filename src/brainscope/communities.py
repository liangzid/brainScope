"""Community detection via hierarchical category-first clustering.

Phase 1: Assign each expert-node to its dominant cognitive category
         (argmax of mean |r| across category's dimensions).
Phase 2: Within each category, run K-Means on selectivity profiles
         to discover sub-communities (brain sub-regions).
Phase 3: Compute overlapping membership via distance to cluster centers.

Output: communities.npz + communities.labels.json
"""
from __future__ import annotations

import json, os, time
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans

# ── config ──────────────────────────────────────────────────────────
DATA_DIR  = Path(os.path.expanduser("~/data_brainScope/atlas"))
SEL_FILE  = DATA_DIR / "selectivity_maps_full.npz"
OUT_FILE  = DATA_DIR / "communities.npz"

N_LAYERS     = 40
N_EXPERTS    = 256
N_NODES      = N_LAYERS * N_EXPERTS  # 10,240
SUBS_PER_CAT = 5  # sub-communities per category → total ~30 communities

ALL_DIMS = [
    "social_presence", "social_hierarchy", "cooperation", "conflict", "ingroup_outgroup",
    "tom_overall", "tom_emotion", "tom_deception",
    "valence", "arousal",
    "fear", "anger", "joy", "sadness", "disgust", "surprise",
    "care_harm", "fairness", "loyalty", "authority", "sanctity", "liberty",
    "narrative_complexity", "temporal_structure", "dialogue_ratio", "character_density", "causality",
    "factual_density", "logical_reasoning", "uncertainty", "planning",
]

CATEGORY_MAP = {
    "social_cognition": ["social_presence", "social_hierarchy", "cooperation", "conflict", "ingroup_outgroup"],
    "theory_of_mind": ["tom_overall", "tom_emotion", "tom_deception"],
    "emotion": ["fear", "anger", "joy", "sadness", "disgust", "surprise", "valence", "arousal"],
    "moral_judgment": ["care_harm", "fairness", "loyalty", "authority", "sanctity", "liberty"],
    "narrative_structure": ["narrative_complexity", "temporal_structure", "dialogue_ratio", "character_density", "causality"],
    "epistemic": ["factual_density", "logical_reasoning", "uncertainty", "planning"],
}

CATEGORY_COLORS = {
    "social_cognition":    "#E85D47",
    "theory_of_mind":      "#4A90D9",
    "emotion":             "#E8A840",
    "moral_judgment":      "#6BBF59",
    "narrative_structure": "#9B59B6",
    "epistemic":           "#8E8E8E",
}

CATEGORY_ORDER = ["social_cognition", "theory_of_mind", "emotion", "moral_judgment", "narrative_structure", "epistemic"]


def node_id(layer: int, expert: int) -> int:
    return layer * N_EXPERTS + expert


def node_from_id(nid: int) -> tuple[int, int]:
    return nid // N_EXPERTS, nid % N_EXPERTS


def build_selectivity_matrix(selectivity: dict[str, np.ndarray]) -> np.ndarray:
    """Build (N_NODES, N_ALL_DIMS) matrix of |r| values."""
    dims_available = [d for d in ALL_DIMS if d in selectivity]
    n_dims = len(dims_available)
    r_matrix = np.zeros((N_NODES, n_dims), dtype=np.float32)

    for i, dim in enumerate(dims_available):
        r_map = selectivity[dim]
        for L in range(N_LAYERS):
            for e in range(N_EXPERTS):
                r_val = abs(r_map[L, e])
                if not np.isnan(r_val):
                    r_matrix[node_id(L, e), i] = r_val

    return r_matrix, dims_available


def assign_categories(r_matrix: np.ndarray, dims_available: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Assign each node to a cognitive category based on mean |r|.

    Returns:
        cat_assignments: (N_NODES,) int32 — 0..5 for the 6 categories
        cat_scores: (N_NODES, 6) float32 — mean |r| per category per node
    """
    n_nodes = r_matrix.shape[0]
    cat_scores = np.zeros((n_nodes, len(CATEGORY_ORDER)), dtype=np.float32)

    dim_to_idx = {d: i for i, d in enumerate(dims_available)}

    for cat_idx, cat in enumerate(CATEGORY_ORDER):
        cat_dims = CATEGORY_MAP[cat]
        dim_indices = [dim_to_idx[d] for d in cat_dims if d in dim_to_idx]
        if dim_indices:
            # Use MAX: best dimension per category, not mean.
            # This prevents a category with many moderate dims from
            # beating a category with one very strong dim.
            cat_scores[:, cat_idx] = r_matrix[:, dim_indices].max(axis=1)

    cat_assignments = np.argmax(cat_scores, axis=1).astype(np.int32)
    return cat_assignments, cat_scores


def build_per_node_features(r_matrix: np.ndarray, dims_available: list[str]) -> np.ndarray:
    """Build per-node features: z-scored |r| profile (relative preference)."""
    features = r_matrix.copy()
    # Per-node z-score
    row_means = features.mean(axis=1, keepdims=True)
    row_stds = features.std(axis=1, keepdims=True)
    row_stds[row_stds == 0] = 1.0
    features = (features - row_means) / row_stds
    return features


def cluster_within_category(
    features: np.ndarray,
    cat_assignments: np.ndarray,
    cat_scores: np.ndarray,
    subs_per_cat: int,
    seed: int = 42,
) -> np.ndarray:
    """Within each category, run K-Means on z-scored features to get sub-communities.

    Returns:
        memberships: (N_NODES, K) soft membership matrix, where K = 6 * subs_per_cat
    """
    n_cats = len(CATEGORY_ORDER)
    k_total = n_cats * subs_per_cat
    memberships = np.zeros((features.shape[0], k_total), dtype=np.float32)

    for cat_idx in range(n_cats):
        mask = cat_assignments == cat_idx
        n_nodes_cat = mask.sum()
        if n_nodes_cat < subs_per_cat:
            # Too few nodes; assign all to first sub-community
            for sub in range(min(subs_per_cat, 1)):
                comm_id = cat_idx * subs_per_cat + sub
                if sub == 0:
                    memberships[mask, comm_id] = 1.0
            continue

        cat_features = features[mask]  # (n_cat_nodes, n_dims)
        k_sub = min(subs_per_cat, n_nodes_cat)

        km = KMeans(n_clusters=k_sub, random_state=seed + cat_idx, n_init=5, max_iter=300)
        sub_labels = km.fit_predict(cat_features)

        # Soft membership via distance to sub-cluster centers
        centers = km.cluster_centers_  # (k_sub, n_dims)
        for sub_idx in range(k_sub):
            comm_id = cat_idx * subs_per_cat + sub_idx
            # Compute closeness to this center for all nodes in this category
            dist = ((cat_features - centers[sub_idx]) ** 2).sum(axis=1)
            closeness = 1.0 / (1.0 + dist)
            memberships[mask, comm_id] = closeness

    # Normalize rows
    row_sums = memberships.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    memberships /= row_sums

    return memberships


def label_communities(
    memberships: np.ndarray,
    r_matrix: np.ndarray,
    dims_available: list[str],
    subs_per_cat: int,
) -> dict[int, dict]:
    """Label each community by its dominant cognitive dimension."""
    k = memberships.shape[1]
    comm_labels = {}

    for comm_id in range(k):
        cat_idx = comm_id // subs_per_cat
        cat_name = CATEGORY_ORDER[cat_idx] if cat_idx < len(CATEGORY_ORDER) else "unknown"
        weights = memberships[:, comm_id]
        total_weight = weights.sum()

        dim_scores = {}
        for dim_idx, dim in enumerate(dims_available):
            weighted_r = (weights * r_matrix[:, dim_idx]).sum()
            dim_scores[dim] = float(weighted_r / max(total_weight, 1e-6))

        primary_dim = max(dim_scores, key=dim_scores.get) if dim_scores else "unlabeled"

        category_scores = {}
        for cat, cat_dims in CATEGORY_MAP.items():
            scores = [dim_scores.get(d, 0.0) for d in cat_dims if d in dim_scores]
            category_scores[cat] = float(max(scores)) if scores else 0.0

        comm_labels[comm_id] = {
            "primary_dim": primary_dim,
            "primary_category": cat_name,
            "dim_scores": dim_scores,
            "category_scores": category_scores,
            "effective_members": float(total_weight),
            "color": CATEGORY_COLORS.get(cat_name, "#AAAAAA"),
            "category_id": int(cat_idx),
        }

    return comm_labels


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading selectivity maps...")
    sel_data = np.load(SEL_FILE)
    selectivity = {k: sel_data[k] for k in sel_data.keys()}

    # Build r matrix
    print("\n=== BUILDING SELECTIVITY MATRIX ===")
    r_matrix, dims_available = build_selectivity_matrix(selectivity)
    print(f"Shape: {r_matrix.shape}")

    # Assign categories
    print("\n=== CATEGORY ASSIGNMENT ===")
    cat_assignments, cat_scores = assign_categories(r_matrix, dims_available)
    for cat_idx, cat in enumerate(CATEGORY_ORDER):
        n = int((cat_assignments == cat_idx).sum())
        print(f"  {cat:20s}: {n:5d} nodes ({100*n/N_NODES:.1f}%)")

    # Per-node features (z-scored)
    features = build_per_node_features(r_matrix, dims_available)

    # Cluster within categories
    print(f"\n=== SUB-CLUSTERING ({SUBS_PER_CAT} per category → {len(CATEGORY_ORDER)*SUBS_PER_CAT} total) ===")
    memberships = cluster_within_category(features, cat_assignments, cat_scores, SUBS_PER_CAT)

    # Node dominance
    primary_comm = np.argmax(memberships, axis=1).astype(np.int32)
    max_mem = memberships.max(axis=1)
    sum_other = memberships.sum(axis=1) - max_mem
    sum_other[sum_other == 0] = 1e-6
    dominance = (max_mem / (max_mem + sum_other)).astype(np.float32)

    # Label communities
    print("\n=== LABELING ===")
    comm_labels = label_communities(memberships, r_matrix, dims_available, SUBS_PER_CAT)

    # Summary
    k_total = len(CATEGORY_ORDER) * SUBS_PER_CAT
    print(f"\n=== {k_total} BRAIN REGIONS ===\n")
    print(f"{'ID':>4s} {'Category':20s} {'Primary Dim':25s} {'#EffMem':>8s} {'Score':>8s}")
    print("-" * 75)
    for cat_name in CATEGORY_ORDER:
        cat_idx = CATEGORY_ORDER.index(cat_name)
        cat_comms = [c for c in range(k_total) if c // SUBS_PER_CAT == cat_idx]
        for comm_id in sorted(cat_comms, key=lambda c: comm_labels[c]["effective_members"], reverse=True):
            info = comm_labels[comm_id]
            print(f"C{comm_id:02d}  {info['primary_category']:20s} {info['primary_dim']:25s} {info['effective_members']:8.0f}  {info['dim_scores'][info['primary_dim']]:.4f}")
        if cat_idx < len(CATEGORY_ORDER) - 1:
            print()

    # Save
    print(f"\nSaving to {OUT_FILE}...")
    np.savez_compressed(
        OUT_FILE,
        memberships=memberships,
        primary_comm=primary_comm,
        dominance=dominance,
        cat_assignments=cat_assignments,
        k=k_total,
        subs_per_cat=SUBS_PER_CAT,
        dims_available=np.array(dims_available),
    )
    labels_path = OUT_FILE.with_suffix(".labels.json")
    with open(labels_path, "w") as f:
        json.dump(comm_labels, f, indent=2)
    print(f"Saved: {OUT_FILE}")
    print(f"Saved: {labels_path}")


if __name__ == "__main__":
    main()
