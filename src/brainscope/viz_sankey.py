"""Community-block Sankey diagram — readable, colored, density-visible.

Design:
- Each layer is a row of community blocks (not individual experts)
- Block width = number of experts in that community at that layer
- Flows between blocks = aggregated co-occurrence weight (thick ribbons)
- Flow color = source community color (not gray)
- Density visible via ribbon opacity/thickness
- More vertical gap between layers
"""
from __future__ import annotations

import json, os
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon

# ── Config ──────────────────────────────────────────────────────────
DATA_DIR = Path(os.path.expanduser("~/data_brainScope/atlas"))
GRAPH_FILE = DATA_DIR / "brain_graph.json"
COOC_FILE = DATA_DIR / "cooccurrence.npz"
OUT_DIR = Path("outputs")
OUT_PDF = OUT_DIR / "brain_regions_sankey.pdf"
OUT_PNG = OUT_DIR / "brain_regions_sankey.png"

N_LAYERS = 40
N_EXPERTS = 256
N_TRANSITIONS = N_LAYERS - 1

FIG_W = 297 / 25.4   # A4 width
FIG_H = 420 / 25.4   # tall: fits 40 layers with generous gaps

# 31-dimension color palette: sub-hues within 6 category families
DIM_PALETTE = {
    # social_cognition — warm reds
    "social_presence":    "#E85D47",
    "social_hierarchy":   "#D64045",
    "cooperation":        "#F08B6E",
    "conflict":           "#C4282D",
    "ingroup_outgroup":   "#E07060",
    # theory_of_mind — blues
    "tom_overall":        "#357DED",
    "tom_emotion":        "#5B9CF5",
    "tom_deception":      "#1A5DC7",
    # emotion — amber/golds
    "valence":            "#F0C060",
    "arousal":            "#E8A840",
    "fear":               "#D4882C",
    "anger":              "#E07030",
    "joy":                "#F5D070",
    "sadness":            "#C8A050",
    "disgust":            "#B87828",
    "surprise":           "#F0B850",
    # moral_judgment — greens
    "care_harm":          "#6BBF59",
    "fairness":           "#5B8C5A",
    "loyalty":            "#4A7A49",
    "authority":          "#7EC87A",
    "sanctity":           "#3D6B3C",
    "liberty":            "#8FD48B",
    # narrative_structure — purples
    "narrative_complexity": "#9B6BFF",
    "temporal_structure":   "#8B5CF6",
    "dialogue_ratio":       "#7A4BE5",
    "character_density":    "#A07AF5",
    "causality":            "#6B3CD4",
    # epistemic — slates
    "factual_density":    "#6B7B8D",
    "logical_reasoning":  "#7D8EA0",
    "uncertainty":        "#5A6A7C",
    "planning":           "#8E9FB0",
}

CAT_DIMS = {
    "social_cognition":    ["social_presence","social_hierarchy","cooperation","conflict","ingroup_outgroup"],
    "theory_of_mind":      ["tom_overall","tom_emotion","tom_deception"],
    "emotion":             ["valence","arousal","fear","anger","joy","sadness","disgust","surprise"],
    "moral_judgment":      ["care_harm","fairness","loyalty","authority","sanctity","liberty"],
    "narrative_structure": ["narrative_complexity","temporal_structure","dialogue_ratio","character_density","causality"],
    "epistemic":           ["factual_density","logical_reasoning","uncertainty","planning"],
}

CATS = list(CAT_DIMS.keys())


def fmt_dim(dim: str) -> str:
    """Format dimension name: remove underscores, Title Case."""
    return dim.replace("_", " ").title()

plt.rcParams.update({
    "text.usetex": False,
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman"],
    "font.size": 9,
    "axes.titlesize": 11,
    "figure.dpi": 150,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.3,
    "pdf.fonttype": 42,
    "pdf.use14corefonts": False,
})


def load():
    with open(GRAPH_FILE) as f:
        graph = json.load(f)
    cooc = np.load(COOC_FILE)["global"]
    return graph, cooc


def build_community_blocks(graph):
    """Group experts into community blocks per layer.

    Returns:
        blocks: list of per-layer block dicts [{cat, start_x, end_x, n_experts, color, members}]
        expert_block: (N_LAYERS, N_EXPERTS) int — which block each expert belongs to
    """
    nodes = graph["nodes"]
    blocks_per_layer = []
    expert_block = np.full((N_LAYERS, N_EXPERTS), -1, dtype=np.int32)

    for L, ln in enumerate(nodes):
        # Sort by community
        sl = sorted(ln, key=lambda n: (
            CATS.index(n["pcat"]) if n["pcat"] in CATS else 99,
            n["pcomm"],
        ))
        # Group consecutive experts with same community
        blocks = []
        current_cat = None
        current_comm = None
        start_ei = 0

        for ei, node in enumerate(sl):
            cat = node["pcat"]
            comm = node["pcomm"]
            if cat != current_cat or comm != current_comm:
                if current_cat is not None:
                    pdim = sl[start_ei].get("pdim", current_cat)
                    blocks.append({
                        "cat": current_cat,
                        "comm": current_comm,
                        "pdim": pdim,
                        "start_ei": start_ei,
                        "end_ei": ei,
                        "n": ei - start_ei,
                        "color": DIM_PALETTE.get(pdim, "#888"),
                    })
                current_cat = cat
                current_comm = comm
                start_ei = ei
            expert_block[L, node["e"]] = len(blocks)

        # Last block
        if current_cat is not None:
            pdim = sl[start_ei].get("pdim", current_cat)
            blocks.append({
                "cat": current_cat,
                "comm": current_comm,
                "pdim": pdim,
                "start_ei": start_ei,
                "end_ei": N_EXPERTS,
                "n": N_EXPERTS - start_ei,
                "color": DIM_PALETTE.get(pdim, "#888"),
            })

        # Assign expert_block indices
        for bi, blk in enumerate(blocks):
            for ei in range(blk["start_ei"], blk["end_ei"]):
                eid = sl[ei]["e"]
                expert_block[L, eid] = bi

        blocks_per_layer.append(blocks)

    return blocks_per_layer, expert_block


def compute_block_flows(blocks_per_layer, expert_block, cooc):
    """Compute aggregated flow weights between community blocks.

    Returns:
        flows: list of (L, from_block_idx, to_block_idx, weight, color)
    """
    flows = []
    all_w = cooc[cooc > 0]
    max_w = all_w.max()

    for L in range(N_TRANSITIONS):
        mat = cooc[L]
        n_from = len(blocks_per_layer[L])
        n_to = len(blocks_per_layer[L + 1])

        # Aggregate: flow[from_blk, to_blk] = sum of cooc
        flow_mat = np.zeros((n_from, n_to), dtype=np.float64)
        rows, cols = np.where(mat > 0)
        for idx in range(len(rows)):
            i, j = int(rows[idx]), int(cols[idx])
            fb = expert_block[L, i]
            tb = expert_block[L + 1, j]
            if fb >= 0 and tb >= 0:
                flow_mat[fb, tb] += float(mat[i, j])

        # Convert to normalized weights, filter weak flows
        flow_max = flow_mat.max()
        if flow_max == 0:
            continue
        for fi in range(n_from):
            for ti in range(n_to):
                w = flow_mat[fi, ti]
                if w > flow_max * 0.05:  # filter: at least 5% of max flow in this transition
                    norm_w = np.log1p(w) / np.log1p(max_w)
                    color = blocks_per_layer[L][fi]["color"]
                    flows.append((L, fi, ti, float(norm_w), color))

    return flows


def draw_sankey(fig, ax, blocks_per_layer, flows, graph):
    """Draw community-block Sankey."""
    n_layers = len(blocks_per_layer)
    ew_per_expert = 0.90 / N_EXPERTS  # width per expert in axes coords
    # Wide layer gaps for readability
    y_top = 0.80  # Sankey starts below 6-row legend (legend at 0.835–0.985)
    y_bot = 0.03
    block_height = 0.0025
    layer_gap = (y_top - y_bot - n_layers * block_height) / (n_layers - 1)
    print(f"  gap={layer_gap:.4f}, block_h={block_height:.4f}")

    ys = []
    y = y_top
    for L in range(n_layers):
        ys.append(y)
        y -= block_height + layer_gap
    ys = np.array(ys)

    # ── 1. Draw flows (thick colored ribbons between blocks) ───────
    print(f"  Drawing {len(flows)} block-to-block flows...")
    max_flow = max(f[3] for f in flows) if flows else 1.0

    # Sort by weight so strongest flows draw on top
    flows_sorted = sorted(flows, key=lambda f: f[3])

    for L, fi, ti, weight, color in flows_sorted:
        blk_from = blocks_per_layer[L][fi]
        blk_to = blocks_per_layer[L + 1][ti]

        # Block center X positions
        cx_from = 0.05 + (blk_from["start_ei"] + blk_from["end_ei"]) / 2 * ew_per_expert
        cx_to = 0.05 + (blk_to["start_ei"] + blk_to["end_ei"]) / 2 * ew_per_expert

        # Block widths
        w_from = blk_from["n"] * ew_per_expert
        w_to = blk_to["n"] * ew_per_expert

        y_from = ys[L]
        y_to = ys[L + 1]

        # Normalized weight → ribbon thickness + opacity (热度)
        alpha = 0.03 + weight * 0.25  # very high transparency, density speaks
        # thickness not used — ribbon fills the trapezoid area

        # Smooth bezier ribbon connecting source block → target block
        # Build path: left bezier (top→bottom) then right bezier (bottom→top)
        n_curve_pts = 120  # ultra-smooth bezier curves
        t = np.linspace(0, 1, n_curve_pts)

        # Source block bottom edge, target block top edge
        y_from_bot = y_from - block_height / 2  # bottom of source block
        y_to_top = y_to + block_height / 2      # top of target block

        l0 = cx_from - w_from / 2
        r0 = cx_from + w_from / 2
        l1 = cx_to - w_to / 2
        r1 = cx_to + w_to / 2

        # Control points: bulge outward proportionally to horizontal distance
        cy_mid = (y_from_bot + y_to_top) / 2
        bulge = 0.15 * abs(cx_to - cx_from)  # gentler curve, less bulging
        if cx_to > cx_from:
            cp_left = ((l0 + l1) / 2 - bulge, cy_mid)
            cp_right = ((r0 + r1) / 2 + bulge, cy_mid)
        else:
            cp_left = ((l0 + l1) / 2 + bulge, cy_mid)
            cp_right = ((r0 + r1) / 2 - bulge, cy_mid)

        # Left bezier: (l0, y_from_bot) → cp_left → (l1, y_to_top)
        mt = 1 - t
        left_x = mt**3 * l0 + 3 * mt**2 * t * cp_left[0] + 3 * mt * t**2 * cp_left[0] + t**3 * l1
        left_y = mt**3 * y_from_bot + 3 * mt**2 * t * cp_left[1] + 3 * mt * t**2 * cp_left[1] + t**3 * y_to_top

        # Right bezier: (r0, y_from_bot) → cp_right → (r1, y_to_top)
        right_x = mt**3 * r0 + 3 * mt**2 * t * cp_right[0] + 3 * mt * t**2 * cp_right[0] + t**3 * r1
        right_y = mt**3 * y_from_bot + 3 * mt**2 * t * cp_right[1] + 3 * mt * t**2 * cp_right[1] + t**3 * y_to_top

        # Build closed path: left curve top→bottom, then right curve bottom→top
        vertices = []
        for i in range(n_curve_pts):
            vertices.append((left_x[i], left_y[i]))
        for i in range(n_curve_pts - 1, -1, -1):
            vertices.append((right_x[i], right_y[i]))

        ribbon = Polygon(vertices, facecolor=color, edgecolor="none",
                         alpha=alpha, linewidth=0)
        ax.add_patch(ribbon)

    # ── 2. Draw community blocks with mosaic (vector scatter) ─────
    print("  Drawing community blocks (mosaic)...")
    xs_all = []
    ys_all = []
    cs_all = []
    for L, blocks in enumerate(blocks_per_layer):
        y = ys[L]
        for blk in blocks:
            x0 = 0.05 + blk["start_ei"] * ew_per_expert
            x1 = 0.05 + blk["end_ei"] * ew_per_expert
            w = x1 - x0

            for ei in range(blk["start_ei"], blk["end_ei"]):
                ex = 0.05 + ei * ew_per_expert + ew_per_expert / 2
                xs_all.append(ex)
                ys_all.append(y)
                cs_all.append(blk["color"])

            # Block border (subtle)
            rect = Rectangle((x0, y - block_height * 0.6), w, block_height * 1.2,
                              facecolor="none", edgecolor=blk["color"],
                              linewidth=0.4, alpha=0.55)
            ax.add_patch(rect)

    # Single scatter call = vector markers in PDF
    sz = (ew_per_expert * 1.2 * 72) ** 2  # marker size in points^2
    ax.scatter(xs_all, ys_all, c=cs_all, s=sz, marker='o',
               edgecolors='none', alpha=0.7, linewidths=0, rasterized=False)

    # ── 3. Labels ──────────────────────────────────────────────────
    for L in range(0, n_layers, 5):
        ax.text(0.043, ys[L], f"L{L:02d}", fontsize=6, va="center", ha="right",
                color="#555", fontweight="bold")

    # ── 31-dimension legend: one row per category ────────────────
    legend_y_start = 0.985
    row_h = 0.025
    legend_x_cat = 0.06    # category label x
    legend_x_dim = 0.155   # first dim block x
    dim_spacing = 0.100

    for cat_idx, cat in enumerate(CATS):
        py = legend_y_start - cat_idx * row_h
        dims = CAT_DIMS[cat]

        # Category label
        ax.text(legend_x_cat, py, fmt_dim(cat),
                fontsize=6.5, va="center", ha="left",
                color="#555", fontweight="bold",
                transform=ax.transAxes)

        # Dimension color blocks in a row
        for di, dim in enumerate(dims):
            px = legend_x_dim + di * dim_spacing
            color = DIM_PALETTE.get(dim, "#888")
            ax.add_patch(Rectangle((px, py - 0.005), 0.016, 0.010,
                                   transform=ax.transAxes,
                                   facecolor=color, edgecolor="none", alpha=0.9))
            ax.text(px + 0.020, py, fmt_dim(dim),
                    fontsize=5.5, va="center", ha="left",
                    color="#555", transform=ax.transAxes)

    n_comms = graph["metadata"]["n_communities"]
    ax.set_title(
        f"MoE Expert Routing Brain Regions  —  "
        f"Qwen3.6\u201135B\u2011A3B  (40 layers × 256 experts, "
        f"{n_comms} communities, {len(flows):,} block-to-block flows)",
        fontsize=12, fontweight="bold", pad=14,
    )


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading...")
    graph, cooc = load()
    blocks_per_layer, expert_block = build_community_blocks(graph)

    n_blocks_total = sum(len(b) for b in blocks_per_layer)
    print(f"  {n_blocks_total} community blocks across {N_LAYERS} layers")

    flows = compute_block_flows(blocks_per_layer, expert_block, cooc)
    print(f"  {len(flows)} block-to-block flows")

    print("Rendering...")
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H), facecolor="white")
    ax.set_xlim(0.04, 0.96)
    ax.set_ylim(0.03, 0.97)
    ax.axis("off")
    ax.set_facecolor("#FCFCFC")

    draw_sankey(fig, ax, blocks_per_layer, flows, graph)

    print(f"Saving {OUT_PDF}...")
    fig.savefig(OUT_PDF, dpi=600, facecolor="white", edgecolor="none")
    fig.savefig(OUT_PNG, dpi=300, facecolor="white", edgecolor="none")
    plt.close(fig)

    size_mb = OUT_PDF.stat().st_size / 1024 / 1024
    print(f"Done: {OUT_PDF} ({size_mb:.1f} MB PDF)")
    print(f"      {OUT_PNG}")


if __name__ == "__main__":
    main()
