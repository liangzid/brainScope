"""Export node data as JSON for visualization — vectorized for speed.

Output: brain_graph.json with per-layer node arrays and metadata.
"""
from __future__ import annotations

import json, os, time
from pathlib import Path

import numpy as np

DATA_DIR = Path(os.path.expanduser("~/data_brainScope/atlas"))
SEL_FILE = DATA_DIR / "selectivity_maps_full.npz"
COMM_FILE = DATA_DIR / "communities.npz"
COMM_LABELS_FILE = DATA_DIR / "communities.labels.json"
OUT_FILE = DATA_DIR / "brain_graph.json"

N_LAYERS = 40
N_EXPERTS = 256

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

CATEGORY_ORDER = list(CATEGORY_MAP.keys())


def main():
    t0 = time.time()
    print("Loading data...")
    sel = np.load(SEL_FILE)
    comm = np.load(COMM_FILE)

    memberships = comm["memberships"]  # (10240, 30)
    primary_comm = comm["primary_comm"]  # (10240,)
    dominance = comm["dominance"]  # (10240,)
    k = int(comm["k"])
    subs_per_cat = int(comm["subs_per_cat"])
    cat_assignments = comm["cat_assignments"]  # (10240,)

    # ── Build r-value matrix: (N_LAYERS*N_EXPERTS, N_DIMS) ──────
    print("Building r-matrix...")
    dims_present = [d for d in ALL_DIMS if d in sel]
    n_dims = len(dims_present)
    r_matrix = np.full((N_LAYERS * N_EXPERTS, n_dims), np.nan, dtype=np.float32)
    for i, dim in enumerate(dims_present):
        r_flat = sel[dim].ravel()  # (10240,)
        r_matrix[:, i] = np.where(np.isnan(r_flat), np.nan, r_flat)

    # Per-node dominant dimension (argmax |r|)
    abs_r = np.abs(np.nan_to_num(r_matrix, nan=0.0))
    dominant_dim_idx = np.argmax(abs_r, axis=1)
    dominant_dim = np.array([dims_present[i] for i in dominant_dim_idx])

    # Per-node is_negative flag
    has_negative = np.any(r_matrix < 0, axis=1)

    # ── Build per-layer node arrays ──────────────────────────────
    print("Building node arrays...")
    nodes_per_layer = []
    for L in range(N_LAYERS):
        start = L * N_EXPERTS
        end = start + N_EXPERTS

        # Top-3 community memberships per node
        mem_slice = memberships[start:end]  # (256, 30)
        top3_idx = np.argsort(mem_slice, axis=1)[:, ::-1][:, :3]
        top3_vals = np.take_along_axis(mem_slice, top3_idx, axis=1)

        # Build compact node dicts
        layer_nodes = []
        for e in range(N_EXPERTS):
            idx = start + e
            # r-values: keep only significant ones (>0.05 abs)
            r_row = r_matrix[idx]
            sig_mask = np.abs(np.nan_to_num(r_row, nan=0.0)) > 0.05
            r_dict = {}
            for di in np.where(sig_mask)[0]:
                r_dict[dims_present[di]] = round(float(r_row[di]), 4)

            # Community membership (sparse top-3)
            mem_dict = {}
            for mi in range(3):
                val = float(top3_vals[e, mi])
                if val > 0.05:
                    mem_dict[int(top3_idx[e, mi])] = round(val, 4)

            node = {
                "e": e,
                "r": r_dict,
                "pdim": str(dominant_dim[idx]),
                "pcat": CATEGORY_ORDER[int(cat_assignments[idx])],
                "pcomm": int(primary_comm[idx]),
                "mem": mem_dict,
                "dom": round(float(dominance[idx]), 4),
                "neg": bool(has_negative[idx]),
            }
            layer_nodes.append(node)

        nodes_per_layer.append(layer_nodes)

    # ── Metadata ─────────────────────────────────────────────────
    with open(COMM_LABELS_FILE) as f:
        comm_labels_raw = json.load(f)

    # Top samples (simplified — just unit IDs)
    top_samples = {}
    import pandas as pd
    MANIFEST_PATH = Path(os.path.expanduser("~/data_brainScope/benchmark_full/manifest_annotated.parquet"))
    ROUTING_DIR = Path(os.path.expanduser("~/data_brainScope/routing/Qwen3.6-35B-A3B_benchmark_full"))
    manifest = pd.read_parquet(MANIFEST_PATH)
    for cat, dims in CATEGORY_MAP.items():
        available = [d for d in dims if d in manifest.columns]
        if not available:
            continue
        dim = available[0]
        top_row = manifest.nlargest(1, dim).iloc[0]
        unit_id = str(top_row["unit_id"])
        if (ROUTING_DIR / f"{unit_id}.routing.parquet").exists():
            top_samples[cat] = {
                "uid": unit_id,
                "dim": dim,
                "score": round(float(top_row[dim]), 2),
            }

    metadata = {
        "n_layers": N_LAYERS,
        "n_experts": N_EXPERTS,
        "n_communities": k,
        "subs_per_cat": subs_per_cat,
        "categories": CATEGORY_ORDER,
        "category_colors": CATEGORY_COLORS,
        "category_map": CATEGORY_MAP,
        "dims_available": dims_present,
        "community_labels": comm_labels_raw,
        "top_samples": top_samples,
    }

    graph = {"metadata": metadata, "nodes": nodes_per_layer}

    print(f"Writing {OUT_FILE}...")
    with open(OUT_FILE, "w") as f:
        json.dump(graph, f)

    elapsed = time.time() - t0
    size_mb = OUT_FILE.stat().st_size / 1024 / 1024
    print(f"Done: {size_mb:.2f} MB in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
