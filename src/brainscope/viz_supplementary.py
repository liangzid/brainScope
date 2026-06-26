"""Generate 6 supplementary detail Sankeys — one per cognitive category.

Each shows only that category's experts and their co-occurrence flows,
with sub-dimension detail.
"""
from __future__ import annotations

import json, os
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle

DATA_DIR = Path(os.path.expanduser("~/data_brainScope/atlas"))
GRAPH_FILE = DATA_DIR / "brain_graph.json"
COOC_FILE = DATA_DIR / "cooccurrence.npz"
OUT_DIR = Path("outputs")

N_LAYERS = 40
N_EXPERTS = 256
FIG_W = 180 / 25.4
FIG_H = 120 / 25.4


def hex_to_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i+2], 16) / 255 for i in (0, 2, 4))


def generate_category_sankey(cat, graph, cooc_data):
    meta = graph["metadata"]
    cat_order = meta["categories"]
    cat_colors = meta["category_colors"]
    cat_map = meta["category_map"]
    dims = cat_map.get(cat, [])

    nodes_per_layer = graph["nodes"]
    global_cooc = cooc_data["global"]

    # Filter: only nodes whose primary category matches this one
    filtered_nodes = []
    for L, layer_nodes in enumerate(nodes_per_layer):
        layer_filtered = [n for n in layer_nodes if n["pcat"] == cat]
        # Sort by dominant dimension
        layer_filtered.sort(key=lambda n: n.get("pdim", ""))
        filtered_nodes.append(layer_filtered)

    n_per_layer = [len(ln) for ln in filtered_nodes]
    print(f"  {cat}: {sum(n_per_layer)} nodes, {min(n_per_layer)}-{max(n_per_layer)} per layer")

    if sum(n_per_layer) == 0:
        return

    # Layout
    max_nodes = max(n_per_layer)
    node_ys = []
    expert_to_y = [{} for _ in range(N_LAYERS)]
    for L, layer_nodes in enumerate(filtered_nodes):
        if len(layer_nodes) > 0:
            ys = np.linspace(0.05, 0.95, len(layer_nodes))
        else:
            ys = np.array([])
        node_ys.append(ys)
        for i, node in enumerate(layer_nodes):
            expert_to_y[L][node["e"]] = ys[i]

    # Edges: only between nodes in this category
    all_weights = global_cooc[global_cooc > 0]
    threshold = np.percentile(all_weights, 99.0) if len(all_weights) > 0 else 1
    edges = []
    for L in range(N_LAYERS - 1):
        mat = global_cooc[L]
        rows, cols = np.where(mat >= threshold)
        for i, j in zip(rows, cols):
            i, j = int(i), int(j)
            y0 = expert_to_y[L].get(i)
            y1 = expert_to_y[L + 1].get(j)
            if y0 is not None and y1 is not None:
                edges.append((L, y0, L + 1, y1, float(mat[i, j])))

    # Draw
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0, 1)
    ax.axis("off")

    x_positions = np.linspace(0.08, 0.92, N_LAYERS)

    # Edges
    max_w = max(e[4] for e in edges) if edges else 1.0
    segments = []
    edge_colors_rgba = []
    for L, y0, L1, y1, w in edges:
        x0, x1 = x_positions[L], x_positions[L1]
        cx = (x0 + x1) / 2
        t = np.linspace(0, 1, 15)
        bx = (1-t)**3*x0 + 3*(1-t)**2*t*cx + 3*(1-t)*t**2*cx + t**3*x1
        by = (1-t)**3*y0 + 3*(1-t)**2*t*y0 + 3*(1-t)*t**2*y1 + t**3*y1
        segments.append(np.column_stack([bx, by]))
        a = 0.05 + 0.3 * (np.log1p(w) / np.log1p(max_w))
        rgb = hex_to_rgb(cat_colors.get(cat, "#888888"))
        edge_colors_rgba.append((*rgb, a))

    if segments:
        lc = LineCollection(segments, colors=edge_colors_rgba, linewidths=0.8, alpha=0.5)
        ax.add_collection(lc)

    # Node strips
    node_w = 0.002
    for L, layer_nodes in enumerate(filtered_nodes):
        x = x_positions[L]
        ys = node_ys[L]
        dy = 0.003
        for i, node in enumerate(layer_nodes):
            y = ys[i]
            sub_color = cat_colors.get(node["pcat"], "#888888")
            ax.add_patch(Rectangle((x - node_w, y - dy), node_w * 2, dy * 2,
                                   facecolor=sub_color, edgecolor="none", alpha=0.7))

    # Labels
    ax.set_title(f"{cat.replace('_', ' ').title()} — Expert Routing", fontsize=9, fontweight="bold")
    for L in range(0, N_LAYERS, 5):
        ax.text(x_positions[L], 1.01, f"L{L:02d}", transform=ax.transAxes,
                ha="center", fontsize=5, color="gray")

    # Sub-dimension legend
    legend_y = 0.95
    for i, dim in enumerate(dims[:8]):
        y = legend_y - i * 0.04
        ax.text(1.05, y, dim, transform=ax.transAxes, fontsize=4, va="center", color="gray")

    out_path = OUT_DIR / f"supplementary_{cat}.pdf"
    fig.savefig(out_path, dpi=200, bbox_inches="tight", pad_inches=0.2,
                facecolor="white")
    plt.close(fig)
    print(f"    Saved: {out_path}")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading data...")
    with open(GRAPH_FILE) as f:
        graph = json.load(f)
    cooc_data = np.load(COOC_FILE)

    for cat in graph["metadata"]["categories"]:
        print(f"\nGenerating {cat}...")
        generate_category_sankey(cat, graph, cooc_data)

    print("\nDone. All 6 supplementary Sankeys generated.")


if __name__ == "__main__":
    main()
