"""Static Sankey diagram: MoE brain regions as a full-page PDF.

Renders all 40 layers × 256 experts as community-colored bands,
with co-occurrence flows between consecutive layers.
Exports as vector PDF (Nature Communications format: 180×230mm).
"""
from __future__ import annotations

import json, os, time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle, FancyBboxPatch
import matplotlib.patheffects as pe

DATA_DIR = Path(os.path.expanduser("~/data_brainScope/atlas"))
GRAPH_FILE = DATA_DIR / "brain_graph.json"
COOC_FILE = DATA_DIR / "cooccurrence.npz"
OUT_DIR = Path("outputs")
OUT_PDF = OUT_DIR / "brain_regions_sankey.pdf"

# Nature Communications: 180mm wide
FIG_W = 180 / 25.4  # inches
FIG_H = 230 / 25.4  # inches (~9 inches)

N_LAYERS = 40
N_EXPERTS = 256


def load_data():
    with open(GRAPH_FILE) as f:
        graph = json.load(f)
    cooc_data = np.load(COOC_FILE)
    return graph, cooc_data


def sort_nodes_by_community(nodes_per_layer, cat_order):
    """Sort nodes within each layer: primary by community, secondary by category."""
    sorted_nodes = []
    for L, layer_nodes in enumerate(nodes_per_layer):
        # Sort: first by pcat (category), then by pcomm
        sorted_layer = sorted(layer_nodes, key=lambda n: (
            cat_order.index(n["pcat"]) if n["pcat"] in cat_order else 99,
            n["pcomm"],
        ))
        sorted_nodes.append(sorted_layer)
    return sorted_nodes


def build_sankey(sorted_nodes, global_cooc, cat_order, cat_colors, min_edge_pct=95):
    """Build Sankey layout: node positions and edge bundles.

    Returns:
        node_ys: list of arrays, each shape (256,) — y position of each expert in each layer
        edges: list of (x0, y0, x1, y1, weight, color) tuples
    """
    n_cats = len(cat_order)
    node_ys = []

    # Compute node y-positions (normalized 0-1 within each layer)
    for L, layer_nodes in enumerate(sorted_nodes):
        # Simple: stack nodes evenly
        ys = np.linspace(0.02, 0.98, N_EXPERTS)
        # Invert so layer 0 is at top
        node_ys.append(ys[::-1])

    # Build node position lookup: (layer, expert) → y
    expert_to_y = [{} for _ in range(N_LAYERS)]
    for L, layer_nodes in enumerate(sorted_nodes):
        for i, node in enumerate(layer_nodes):
            expert_to_y[L][node["e"]] = node_ys[L][i]

    # Compute edge threshold
    all_weights = global_cooc[global_cooc > 0]
    threshold = np.percentile(all_weights, min_edge_pct) if len(all_weights) > 0 else 1
    print(f"  Edge threshold (p{min_edge_pct}): {threshold:.0f}")

    # Build edges with colors
    edges = []
    for L in range(N_LAYERS - 1):
        mat = global_cooc[L]
        rows, cols = np.where(mat >= threshold)
        for i, j in zip(rows, cols):
            i, j = int(i), int(j)
            weight = float(mat[i, j])
            y0 = expert_to_y[L].get(i)
            y1 = expert_to_y[L + 1].get(j)
            if y0 is None or y1 is None:
                continue

            # Color: interpolate between source and target node colors
            src_node = sorted_nodes[L][list(expert_to_y[L].values()).index(y0)] if i in expert_to_y[L] else None
            tgt_node = sorted_nodes[L + 1][list(expert_to_y[L + 1].values()).index(y1)] if j in expert_to_y[L + 1] else None
            src_color = cat_colors.get(src_node["pcat"], "#888888") if src_node else "#888888"
            tgt_color = cat_colors.get(tgt_node["pcat"], "#888888") if tgt_node else "#888888"

            edges.append((L, y0, L + 1, y1, weight, src_color))

    return node_ys, edges


def hex_to_rgb(hex_color):
    h = hex_color.lstrip("#")
    return tuple(int(h[i:i+2], 16) / 255.0 for i in (0, 2, 4))


def draw_sankey(ax, sorted_nodes, node_ys, edges, cat_order, cat_colors):
    """Draw the Sankey diagram on the given axes."""
    n_layers = len(sorted_nodes)

    # ── Draw edges first (behind nodes) ──────────────────────────
    print("  Drawing edges...")
    max_weight = max(e[4] for e in edges) if edges else 1.0
    x_positions = np.linspace(0.05, 0.95, n_layers)

    # Sort edges by weight so strongest are drawn last (on top)
    edges_sorted = sorted(edges, key=lambda e: e[4])

    # Draw in batches for performance
    batch_size = 50000
    for batch_start in range(0, len(edges_sorted), batch_size):
        batch = edges_sorted[batch_start:batch_start + batch_size]
        segments = []
        colors = []
        alphas = []

        for L, y0, L1, y1, weight, color in batch:
            x0 = x_positions[L]
            x1 = x_positions[L1]
            # Bezier control points for curved flow
            cx = (x0 + x1) / 2
            # Generate bezier curve
            t = np.linspace(0, 1, 20)
            bx = (1-t)**3 * x0 + 3*(1-t)**2*t * cx + 3*(1-t)*t**2 * cx + t**3 * x1
            by = (1-t)**3 * y0 + 3*(1-t)**2*t * y0 + 3*(1-t)*t**2 * y1 + t**3 * y1
            points = np.column_stack([bx, by])
            segments.append(points)

            rgb = hex_to_rgb(color)
            colors.append(rgb)
            # Alpha: proportional to log(weight), normalized
            alpha = np.log1p(weight) / np.log1p(max_weight)
            alpha = 0.02 + alpha * 0.15  # very subtle
            alphas.append(alpha)

        if segments:
            lc = LineCollection(segments, colors=colors, alpha=0.3, linewidths=0.3)
            ax.add_collection(lc)

    # ── Draw node strips (category-colored bands) ────────────────
    print("  Drawing nodes...")
    node_width = 0.8 * (x_positions[1] - x_positions[0]) / 2 if n_layers > 1 else 0.005

    for L, layer_nodes in enumerate(sorted_nodes):
        x = x_positions[L]
        ys = node_ys[L]
        dy = (ys.max() - ys.min()) / max(len(ys) - 1, 1) * 0.5 if len(ys) > 1 else 0.002

        for i, node in enumerate(layer_nodes):
            y = ys[i]
            cat = node["pcat"]
            color = cat_colors.get(cat, "#888888")

            # Draw tiny rectangle
            rect = Rectangle(
                (x - node_width / 2, y - dy),
                node_width, dy * 2,
                facecolor=color,
                edgecolor="none",
                alpha=0.7,
                linewidth=0,
            )
            ax.add_patch(rect)

            # Negative correlation marker (thin black border)
            if node.get("neg", False):
                rect = Rectangle(
                    (x - node_width / 2, y - dy),
                    node_width, dy * 2,
                    facecolor="none",
                    edgecolor="black",
                    alpha=0.5,
                    linewidth=0.3,
                )
                ax.add_patch(rect)

    # ── Category labels ──────────────────────────────────────────
    # Left side
    for i, cat in enumerate(cat_order):
        y = 0.98 - i * 0.16
        ax.text(
            -0.01, y, cat.replace("_", "\n"),
            transform=ax.transAxes,
            ha="right", va="center",
            fontsize=5, fontweight="bold",
            color=cat_colors[cat],
        )

    # Right side
    for i, cat in enumerate(cat_order):
        y = 0.98 - i * 0.16
        ax.text(
            1.01, y, cat.replace("_", "\n"),
            transform=ax.transAxes,
            ha="left", va="center",
            fontsize=5, fontweight="bold",
            color=cat_colors[cat],
        )

    # ── Layer labels ─────────────────────────────────────────────
    for L in range(0, n_layers, 5):
        x = x_positions[L]
        ax.text(x, 1.01, f"L{L:02d}", transform=ax.transAxes,
                ha="center", va="bottom", fontsize=4, color="gray")

    # ── Legend ───────────────────────────────────────────────────
    legend_y = 0.5
    for i, cat in enumerate(cat_order):
        y = legend_y - i * 0.06
        ax.add_patch(Rectangle(
            (1.05, y - 0.01), 0.02, 0.02,
            transform=ax.transAxes,
            facecolor=cat_colors[cat],
            edgecolor="none",
        ))
        ax.text(1.08, y, cat.replace("_", " "), transform=ax.transAxes,
                fontsize=4, va="center")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    graph, cooc_data = load_data()
    metadata = graph["metadata"]
    nodes_per_layer = graph["nodes"]
    global_cooc = cooc_data["global"]

    cat_order = metadata["categories"]
    cat_colors = metadata["category_colors"]

    # Sort nodes
    print("Sorting nodes...")
    sorted_nodes = sort_nodes_by_community(nodes_per_layer, cat_order)

    # Build Sankey layout
    print("Building Sankey layout...")
    node_ys, edges = build_sankey(
        sorted_nodes, global_cooc, cat_order, cat_colors,
        min_edge_pct=99.0,  # Only show top 1% strongest edges for readability
    )
    print(f"  Edges: {len(edges)}")

    # Draw
    print("Rendering...")
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    ax.set_xlim(-0.02, 1.15)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_aspect("equal")

    draw_sankey(ax, sorted_nodes, node_ys, edges, cat_order, cat_colors)

    # Title
    fig.suptitle(
        "MoE Expert Routing Brain Regions\nQwen3.6-35B-A3B — 40 layers × 256 experts",
        fontsize=8, fontweight="bold", y=0.98,
    )

    # Save
    print(f"Saving {OUT_PDF}...")
    fig.savefig(OUT_PDF, dpi=300, bbox_inches="tight", pad_inches=0.2,
                facecolor="white", edgecolor="none")
    plt.close(fig)

    size_mb = OUT_PDF.stat().st_size / 1024 / 1024
    print(f"Done: {size_mb:.1f} MB")


if __name__ == "__main__":
    main()
