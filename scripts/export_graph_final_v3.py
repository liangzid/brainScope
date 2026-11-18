#!/usr/bin/env python3
"""Export the final-v3 thresholded parcellation as brain_graph json.

Output: atlas/final_v3/brain_graph_final_v3.json, same node schema as
src/brainscope/export_graph.py so the atlas figure script can consume it
unchanged apart from its palette/config:

    {"e": expert, "r": {dim: r for |r| > 0.05}, "pdim": dominant dim,
     "pcat": system name or "unassigned", "pcomm": sub-area id or -1,
     "mem": top-3 soft memberships, "dom": dominance, "neg": any r < 0}

Unassigned cells carry pdim = "" and pcomm = -1, which the figure
renders as the grey no-man's-land stratum.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

FINAL_DIR = Path("~/data_brainScope/atlas/final_v3").expanduser()
SEL_FILE = FINAL_DIR / "qwen" / "selectivity_maps_full.npz"
COMM_FILE = FINAL_DIR / "qwen" / "communities_final_v3.npz"
OUT_FILE = FINAL_DIR / "brain_graph_final_v3.json"

N_LAYERS = 40
N_EXPERTS = 256
N_NODES = N_LAYERS * N_EXPERTS
UNASSIGNED = "unassigned"


def main() -> None:
    sel = np.load(SEL_FILE)
    comm = np.load(COMM_FILE, allow_pickle=True)

    dims = [str(d) for d in comm["dims_available"]]
    systems = [str(s) for s in comm["systems"]]
    sys_assignments = comm["sys_assignments"]
    primary_comm = comm["primary_comm"]
    memberships = comm["memberships"]
    dominance = comm["dominance"]
    best_dim = comm["best_dim"]
    r_min = float(comm["r_min"])
    n_assigned = int((sys_assignments >= 0).sum())

    r_matrix = np.stack(
        [np.nan_to_num(sel[d].ravel(), nan=0.0) for d in dims], axis=1
    )

    nodes_per_layer = []
    for layer in range(N_LAYERS):
        layer_nodes = []
        for e in range(N_EXPERTS):
            idx = layer * N_EXPERTS + e
            r_row = r_matrix[idx]
            r_dict = {
                dims[di]: round(float(r_row[di]), 4)
                for di in np.where(np.abs(r_row) > 0.05)[0]
            }
            assigned = sys_assignments[idx] >= 0
            mem_row = memberships[idx]
            top3 = np.argsort(mem_row)[::-1][:3]
            mem_dict = {
                int(c): round(float(mem_row[c]), 4)
                for c in top3
                if mem_row[c] > 0.05
            }
            layer_nodes.append({
                "e": e,
                "r": r_dict,
                "pdim": str(best_dim[idx]) if assigned else "",
                "pcat": systems[int(sys_assignments[idx])] if assigned
                        else UNASSIGNED,
                "pcomm": int(primary_comm[idx]),
                "mem": mem_dict,
                "dom": round(float(dominance[idx]), 4),
                "neg": bool(np.any(r_row < 0)),
            })
        nodes_per_layer.append(layer_nodes)

    graph = {
        "model": "Qwen3.6-35B-A3B",
        "corpus": "manifest_final_v3 (12,438 units)",
        "dims": dims,
        "systems": systems,
        "r_min": r_min,
        "n_assigned": n_assigned,
        "grey_share": 1.0 - n_assigned / N_NODES,
        "nodes": nodes_per_layer,
    }
    with OUT_FILE.open("w") as f:
        json.dump(graph, f)
    grey = 1.0 - n_assigned / N_NODES
    print(f"Saved: {OUT_FILE}")
    print(f"assigned {n_assigned}/{N_NODES} ({100 * (1 - grey):.1f}%), "
          f"grey {100 * grey:.1f}%, r_min {r_min}")


if __name__ == "__main__":
    main()
