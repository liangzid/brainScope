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
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, FancyBboxPatch, Wedge, Circle
from matplotlib.colors import to_rgb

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

# ── Routing data config ─────────────────────────────────────────────
ROUTING_DIR = Path(os.path.expanduser("~/data_brainScope/routing/Qwen3.6-35B-A3B_benchmark_full"))
MANIFEST_PATH = Path(os.path.expanduser("~/data_brainScope/benchmark_full/manifest_annotated.parquet"))
FREQ_CACHE_PATH = DATA_DIR / "unit_freq_cache.npy"
FREQ_META_PATH = DATA_DIR / "unit_freq_cache.meta.json"

# Source-class colours for layer feature map
SOURCE_COLORS = {"gutenberg": "#4A90D9", "fanfiction": "#E87D3E", "reddit": "#6BBF59"}


def fmt_dim(dim: str) -> str:
    """Format dimension name: replace underscores, abbreviate long terms."""
    ABBREV = {
        # social_cognition — "Social" already in the box, drop prefix
        "social_presence":       "Presence",
        "social_hierarchy":      "Hierarchy",
        "ingroup_outgroup":      "Ingroup / Outgr.",
        "tom_overall":           "TOM-Overall",
        "tom_emotion":           "TOM-Emotion",
        "tom_deception":         "TOM-Deception",
        "narrative_complexity":  "Complexity",
        "temporal_structure":    "Tmp. Structure",
        "dialogue_ratio":        "Dialog Ratio",
        "character_density":     "Char. Density",
        "factual_density":       "Factual Density",
        "logical_reasoning":     "Reasoning",
        # moral — minor polish
        "care_harm":             "Care / Harm",
        # category label
        "narrative_structure":   "Narrative Str.",
    }
    return ABBREV.get(dim, dim.replace("_", " ").title())

plt.rcParams.update({
    "text.usetex": False,
    "font.family": "sans-serif",
    "font.sans-serif": ["Nimbus Sans", "DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 10,
    "axes.titlesize": 12,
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
    layer_nodes = []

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
        layer_nodes.append(sl)

    return blocks_per_layer, expert_block, layer_nodes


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
                    from_color = blocks_per_layer[L][fi]["color"]
                    to_color = blocks_per_layer[L + 1][ti]["color"]
                    flows.append((L, fi, ti, float(norm_w), from_color, to_color))

    return flows



def _blend_hex(c1: str, c2: str, t: float = 0.5) -> tuple:
    """Linear blend of two hex colors in RGB. Returns RGB tuple in [0,1]."""
    r1, g1, b1 = to_rgb(c1)
    r2, g2, b2 = to_rgb(c2)
    return (r1 + (r2 - r1) * t,
            g1 + (g2 - g1) * t,
            b1 + (b2 - b1) * t)


def _draw_expert_pie(ax, cx: float, cy: float, r_outer: float, node: dict):
    """Render one expert as a small dot + outer ring if suppressive.

    Trade-off / compromise: the plan (§3.2) called for 10,240 per-expert
    pie charts with 29 slices each. At A4-figure scale, each pie is
    ~3px and slices are unreadable — the visual signal drowns.
    We therefore collapse each expert to its dominant positive dim
    color, with a red ring marking experts whose dominant dim is
    negatively-correlated (plan §3.6 suppressive experts).

    This gives the figure three discriminative cues per expert:
      - DOMINANT COLOR   → which cognitive family this expert prefers
      - DOT SIZE         → |r| of the dominant dim (signal strength)
      - RED OUTER RING   → suppressive expert (pdim r < 0)
    """
    r_dict = node.get("r", {})
    pdim = node.get("pdim")
    pdom = node.get("dom", 0.0)  # dominance score from export_graph
    if pdim is None or not r_dict:
        ax.add_patch(Circle((cx, cy), r_outer * 0.7,
                             facecolor="#bbbbbb", edgecolor="none",
                             zorder=3, rasterized=True))
        return

    r_pdim = r_dict.get(pdim, 0.0)
    dom_color = DIM_PALETTE.get(pdim, "#888888")

    # Dot size scales with |r| of dominant dim (visualizes selectivity strength).
    # pdom is in [0,1] (typically). Map r_pdim magnitude to dot radius.
    abs_r = min(abs(r_pdim), 0.5)  # cap so huge r doesn't blow up the dot
    dot_r = r_outer * (0.55 + 0.45 * (abs_r / 0.5))

    # Dominant dot
    ax.add_patch(Circle((cx, cy), dot_r,
                         facecolor=dom_color, edgecolor="white",
                         linewidth=0.10, alpha=0.95,
                         zorder=3, rasterized=True))

    # Suppressive-expert ring (plan §3.6): dominant dim is negatively correlated
    if r_pdim < 0:
        ax.add_patch(Circle((cx, cy), r_outer * 1.10,
                            facecolor="none", edgecolor="#C8323C",
                            linewidth=0.7, zorder=4, rasterized=True))
def draw_sankey(fig, ax, blocks_per_layer, flows, graph, layer_nodes):
    """Draw community-block Sankey with per-expert pie-chart nodes."""
    n_layers = len(blocks_per_layer)
    ew_per_expert = 0.90 / N_EXPERTS  # width per expert in axes coords
    # Sankey uses most vertical space; bottom reserved for legend
    y_top = 0.95
    y_bot = 0.08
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
    # ── 1. Natural Sankey curves: one smooth S-curve per flow ─────────
    # Each block-to-block flow is a single cubic Bezier from the source
    # block bottom-center to the target block top-center. Linewidth ∝
    # flow weight. We filter weak flows and de-duplicate by (L, fi, ti)
    # to keep the figure clean.
    print(f"  Drawing flow curves...")
    # Aggregate any duplicate (L, fi, ti) entries by keeping the max weight
    flow_agg = {}
    for L, fi, ti, weight, from_color, to_color in flows:
        key = (L, fi, ti)
        if key not in flow_agg or weight > flow_agg[key][0]:
            flow_agg[key] = (weight, from_color, to_color)
    flows_unique = [(k[0], k[1], k[2], v[0], v[1], v[2])
                     for k, v in flow_agg.items()]
    by_L = {}
    for entry in flows_unique:
        L = entry[0]
        by_L.setdefault(L, []).append(entry)
    flows_filtered = []
    # NOTE: weight values in `flows` are log-normalized to [0, 1.1] so they
    # cluster tightly — the relative ratios are essentially lost. Use a
    # pure top-K policy per layer transition to keep the dominant flows
    # while discarding the long tail of weak ones.
    TOP_K = 30  # top 30 block-to-block flows per layer transition
    flows_filtered = []
    for L, entries in by_L.items():
        if not entries:
            continue
        sorted_entries = sorted(entries, key=lambda e: -e[3])
        flows_filtered.extend(sorted_entries[:TOP_K])
    print(f"    {len(flows)} → {len(flows_filtered)} flows (top {TOP_K} per layer)")
    # Build filled Bezier RIBBONS (one polygon per flow pair). Width
    # tapers from source-block width → target-block width, multiplied by
    # the flow weight. This produces clearly visible Sankey-style ribbons.
    n_curve_pts = 56
    t = np.linspace(0, 1, n_curve_pts)
    mt = 1 - t
    # Sort: weak flows behind, strong flows on top
    flows_filtered.sort(key=lambda f: -f[3])

    for L, fi, ti, weight, from_color, to_color in flows_filtered:
        blk_from = blocks_per_layer[L][fi]
        blk_to = blocks_per_layer[L + 1][ti]
        cx_from = 0.05 + (blk_from["start_ei"] + blk_from["end_ei"]) / 2 * ew_per_expert
        cx_to = 0.05 + (blk_to["start_ei"] + blk_to["end_ei"]) / 2 * ew_per_expert
        w_from = blk_from["n"] * ew_per_expert
        w_to = blk_to["n"] * ew_per_expert
        y_from_bot = ys[L] - block_height / 2
        y_to_top = ys[L + 1] + block_height / 2
        # Bezier control points: tangent to layer strips at both ends so
        # the ribbon enters/exits smoothly without sharp kinks.
        cy_mid = (y_from_bot + y_to_top) / 2
        cx1 = cx_from
        cx2 = cx_to
        cy1 = cy_mid
        cy2 = cy_mid

        # Centerline Bézier
        cx_curve = ((mt ** 3) * cx_from
                    + 3 * (mt ** 2) * t * cx1
                    + 3 * mt * (t ** 2) * cx2
                    + (t ** 3) * cx_to)
        cy_curve = ((mt ** 3) * y_from_bot
                    + 3 * (mt ** 2) * t * cy1
                    + 3 * mt * (t ** 2) * cy2
                    + (t ** 3) * y_to_top)
        # Ribbon thickness: tapers linearly from source-half-width to
        # target-half-width, multiplied by weight to emphasize strong flows.
        thickness = np.linspace(w_from * 0.7, w_to * 0.7, n_curve_pts) \
                    * (0.30 + 0.70 * weight ** 0.8)
        # Perpendicular offset is mostly horizontal here (curves nearly vertical)
        x_top = cx_curve + thickness / 2
        x_bot = cx_curve - thickness / 2
        verts = np.column_stack([
            np.concatenate([x_top, x_bot[::-1]]),
            np.concatenate([cy_curve, cy_curve[::-1]])
        ])
        blended = _blend_hex(from_color, to_color, t=0.5)
        ax.add_patch(Polygon(verts, facecolor=blended, edgecolor="none",
                              linewidth=0, zorder=1))

    print("  Drawing per-expert pie charts...")
    pie_r = ew_per_expert * 0.48  # pie radius (slightly less than half slot)
    for L in range(n_layers):
        y = ys[L]
        blocks = blocks_per_layer[L]
        nodes_L = layer_nodes[L]
        # Block borders (visible community structure)
        for blk in blocks:
            x0 = 0.05 + blk["start_ei"] * ew_per_expert
            x1 = 0.05 + blk["end_ei"] * ew_per_expert
            w = x1 - x0
            rect = Rectangle((x0, y - block_height * 0.7), w, block_height * 1.4,
                              facecolor="none", edgecolor=blk["color"],
                              linewidth=0.5, alpha=0.55, zorder=2)
            ax.add_patch(rect)
            if L == 0 and blk["n"] >= 3:
                cx = x0 + w / 2
                ax.text(cx, y, str(blk["comm"]),
                        fontsize=3.5, ha="center", va="center",
                        color=blk["color"], fontweight="bold", zorder=5)
        # Per-expert pies (sorted in the same order as blocks)
        for ei, node in enumerate(nodes_L):
            ex = 0.05 + ei * ew_per_expert + ew_per_expert / 2
            _draw_expert_pie(ax, ex, y, pie_r, node)

    _draw_callouts(ax, ys, ew_per_expert, layer_nodes)


def draw_legend(leg_ax):
    """One-category-per-row legend, left-aligned at layer strip edge.

    All rows share the same fixed left edge so the block reads as a unit.
    The left edge aligns with the Sankey layer strip left (≈0.05 in axes
    coords), so the legend does not extend left of the figure body.
    """
    row_ys = [0.93, 0.75, 0.58, 0.41, 0.24, 0.07]
    per_cat_gap = {
        "social_cognition":    0.115,
        "theory_of_mind":      0.135,
        "emotion":             0.075,
        "moral_judgment":      0.100,
        "narrative_structure": 0.115,
        "epistemic":           0.125,
    }
    cat_box_w = 0.14
    cat_box_h = 0.18
    gap_after_box = 0.020
    swatch_w = 0.018
    label_gap = 0.008
    dim_label_w = 0.072
    dim_fontsize = 7.5
    cat_fontsize = 7.8

    # Fixed left edge aligned with layer strip left
    cat_box_x = 0.05
    dim_start_x = cat_box_x + cat_box_w + gap_after_box

    for cat_idx, cat in enumerate(CATS):
        y0 = row_ys[cat_idx]
        dims = CAT_DIMS[cat]
        dom_color = DIM_PALETTE.get(dims[0], "#888")
        cat_bg = _lighten(dom_color, 0.78)

        # Category label box
        leg_ax.add_patch(FancyBboxPatch(
            (cat_box_x, y0 - cat_box_h / 2), cat_box_w, cat_box_h,
            boxstyle="round,pad=0.002,rounding_size=0.012",
            facecolor=cat_bg, edgecolor=dom_color, linewidth=0.8,
            alpha=0.95))
        leg_ax.text(cat_box_x + cat_box_w / 2, y0, fmt_dim(cat),
                    fontsize=cat_fontsize, va="center", ha="center",
                    fontweight="bold", color="#1f1f1f")

        # Dimension swatches + labels
        gap = per_cat_gap[cat]
        for di, dim in enumerate(dims):
            px = dim_start_x + di * (swatch_w + label_gap + dim_label_w)
            color = DIM_PALETTE.get(dim, "#888")
            leg_ax.add_patch(Rectangle(
                (px, y0 - cat_box_h / 2), swatch_w, cat_box_h,
                facecolor=color, edgecolor="none", alpha=0.95))
            leg_ax.text(px + swatch_w + label_gap, y0, fmt_dim(dim),
                        fontsize=dim_fontsize, va="center", ha="left",
                        color="#333")


def _draw_callouts(ax, ys, ew_per_expert, layer_nodes):
    """Annotate 6 key experts with the plan's callout style."""
    bbox = dict(boxstyle="round,pad=0.5,rounding_size=0.4",
                edgecolor="#555555", linewidth=0.6, alpha=0.94)
    arrow = dict(arrowstyle="-|>", color="#555555",
                 connectionstyle="arc3,rad=0.15", linewidth=0.7)
    
    def fpos(L, eid):
        sl = layer_nodes[L]
        pos = next(i for i, sn in enumerate(sl) if sn["e"] == eid)
        return 0.05 + pos * ew_per_expert + ew_per_expert / 2, ys[L]

    def ann(L, eid, text, side, y_off, tint=None):
        ex, ey = fpos(L, eid)
        xytext = (0.96, ey + y_off) if side == "right" else (0.04, ey + y_off)
        b = bbox.copy()
        b["facecolor"] = _lighten(tint, 0.88) if tint else "#fafafa"
        if tint: b["edgecolor"] = tint
        ax.annotate(text, xy=(ex, ey), xytext=xytext,
                    fontsize=5.5, ha="center", va="center",
                    color="#222222", bbox=b, arrowprops=arrow, zorder=10)

    ann(24, 181, "The expert with the strongest\nfactual_density suppression\n(r = -0.782)", "right", 0.028, "#6B7B8D")
    ann(19, 68, "The expert with the broadest\nselectivity: 28 / 31 dims\n(|r| > 0.2 in each)", "left", -0.025, "#357DED")
    ann(5, 88, "The most narrative-selective\nexpert\n(dialogue_ratio r = 0.906)", "right", 0.0, "#9B6BFF")
    ann(8, 69, "The most social-cognition\nselective expert\n(social_presence r = 0.807)", "left", 0.0, "#E85D47")
    ann(17, 50, "The most Theory-of-Mind\nselective expert\n(tom_emotion r = 0.759)", "right", 0.0, "#357DED")
    ann(26, 199, "The most emotion-selective\nexpert (fear r = 0.731)", "left", 0.0, "#E8A840")

def _lighten(hex_color: str, amount: float) -> str:
    """Blend a hex color toward white. amount in [0,1]; 0=unchanged, 1=white."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    r = int(r + (255 - r) * amount)
    g = int(g + (255 - g) * amount)
    b = int(b + (255 - b) * amount)
    return f"#{r:02X}{g:02X}{b:02X}"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading...")
    graph, cooc = load()
    blocks_per_layer, expert_block, layer_nodes = build_community_blocks(graph)

    n_blocks_total = sum(len(b) for b in blocks_per_layer)
    print(f"  {n_blocks_total} community blocks across {N_LAYERS} layers")

    flows = compute_block_flows(blocks_per_layer, expert_block, cooc)
    print(f"  {len(flows)} block-to-block flows")

    print("Rendering...")
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H), facecolor="white")
    ax.set_xlim(0.02, 0.98)
    ax.set_ylim(0.10, 0.97)    # bottom 10% reserved for centered legend
    ax.axis("off")
    ax.set_facecolor("#FCFCFC")

    draw_sankey(fig, ax, blocks_per_layer, flows, graph, layer_nodes)

    # Legend strip — bottom-center, 80% figure width centered
    leg_ax = fig.add_axes([0.10, 0.005, 0.80, 0.08])
    leg_ax.set_xlim(0, 1)
    leg_ax.set_ylim(0, 1)
    leg_ax.axis("off")
    draw_legend(leg_ax)

    print(f"Saving {OUT_PDF}...")
    fig.savefig(OUT_PDF, dpi=600, facecolor="white", edgecolor="none")
    fig.savefig(OUT_PNG, dpi=300, facecolor="white", edgecolor="none")
    plt.close(fig)

    size_mb = OUT_PDF.stat().st_size / 1024 / 1024
    print(f"Done: {OUT_PDF} ({size_mb:.1f} MB PDF)")
    print(f"      {OUT_PNG}")


if __name__ == "__main__":
    main()
