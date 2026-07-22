"""Shuffle control v2: test if community-sorted nodes show more within-community
co-occurrence than random ordering. This directly tests whether the community
structure is reflected in the routing topology.
"""
import json, os, time
from pathlib import Path

import numpy as np

DATA_DIR = Path(os.path.expanduser("~/data_brainScope/atlas"))
GRAPH_FILE = DATA_DIR / "brain_graph.json"
COOC_FILE = DATA_DIR / "cooccurrence.npz"
COMM_FILE = DATA_DIR / "communities.npz"

N_LAYERS = 40
N_EXPERTS = 256
N_TRANSITIONS = N_LAYERS - 1


def main():
    print("Loading data...")
    cooc_data = np.load(COOC_FILE)
    global_cooc = cooc_data["global"]
    comm = np.load(COMM_FILE)
    primary_comm = comm["primary_comm"]  # (10240,)

    # Filter to top edges
    all_weights = global_cooc[global_cooc > 0]
    threshold = np.percentile(all_weights, 99.0)

    # Real: fraction of edges connecting same-community nodes
    print("\n=== WITHIN-COMMUNITY EDGE FRACTION ===")
    n_same = 0
    n_total = 0
    for L in range(N_TRANSITIONS):
        mat = global_cooc[L]
        rows, cols = np.where(mat >= threshold)
        for i, j in zip(rows, cols):
            i, j = int(i), int(j)
            nid_from = L * N_EXPERTS + i
            nid_to = (L + 1) * N_EXPERTS + j
            if primary_comm[nid_from] == primary_comm[nid_to]:
                n_same += 1
            n_total += 1

    real_frac = n_same / max(n_total, 1)
    print(f"  Real: {n_same}/{n_total} = {real_frac:.4f}")

    # Shuffled: permute community assignments randomly
    rng = np.random.RandomState(42)
    shuffled_comm = primary_comm.copy()
    shuffled_comm = rng.permutation(shuffled_comm)

    n_same_shuff = 0
    for L in range(N_TRANSITIONS):
        mat = global_cooc[L]
        rows, cols = np.where(mat >= threshold)
        for i, j in zip(rows, cols):
            i, j = int(i), int(j)
            nid_from = L * N_EXPERTS + i
            nid_to = (L + 1) * N_EXPERTS + j
            if shuffled_comm[nid_from] == shuffled_comm[nid_to]:
                n_same_shuff += 1

    shuff_frac = n_same_shuff / max(n_total, 1)
    print(f"  Shuffled: {n_same_shuff}/{n_total} = {shuff_frac:.4f}")
    print(f"  Expected by chance: {1/30:.4f} (1/{len(set(primary_comm))} communities)")

    if real_frac > shuff_frac * 1.5:
        print(f"\n  ✓ PASS: Real communities show {real_frac/shuff_frac:.1f}x more within-community edges")
        print(f"    Community structure is reflected in routing topology.")
    else:
        print(f"\n  ⚠ Real communities show only {real_frac/shuff_frac:.1f}x within-community edges")
        print(f"    Community structure may not be routing-meaningful.")

    # Directional test: for each transition, compute assortativity
    print("\n=== PER-TRANSITION ASSORTATIVITY ===")
    assort_by_layer = []
    for L in range(N_TRANSITIONS):
        mat = global_cooc[L]
        rows, cols = np.where(mat >= threshold)
        n_same_L = 0
        n_total_L = 0
        for i, j in zip(rows, cols):
            i, j = int(i), int(j)
            nid_from = L * N_EXPERTS + i
            nid_to = (L + 1) * N_EXPERTS + j
            if primary_comm[nid_from] == primary_comm[nid_to]:
                n_same_L += 1
            n_total_L += 1
        frac = n_same_L / max(n_total_L, 1)
        assort_by_layer.append(frac)

    print(f"  Mean assortativity: {np.mean(assort_by_layer):.4f}")
    print(f"  Min: {np.min(assort_by_layer):.4f} (L{np.argmin(assort_by_layer):02d})")
    print(f"  Max: {np.max(assort_by_layer):.4f} (L{np.argmax(assort_by_layer):02d})")

    if np.mean(assort_by_layer) > 0.1:
        print(f"  ✓ Communities show meaningful assortativity across layers")
    else:
        print(f"  ⚠ Low assortativity — communities may not capture routing structure")

    print("\nDone.")


if __name__ == "__main__":
    main()
