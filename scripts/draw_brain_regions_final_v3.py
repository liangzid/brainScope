"""Final-corpus (v3) computational brain atlas for BrainScope.

Adapted from outputs/yanyu_drafts/draw_brain_regions_a4_white_v10_1.py
(same layout engine) for the 68-dimension / 15-system ontology and the
thresholded parcellation of communities_final_v3.py:

* expert instances below the selectivity floor (max |r| < 0.30) carry
  pcat = "unassigned" and render as a grey no-man's-land stratum;
* system summaries cover 15 systems + the grey stratum (16 cards in
  two rows, legend in four columns);
* block-to-block flows still aggregate the co-occurrence tensor of the
  final corpus (12,438 units).

Run from the BrainScope repository root:

    uv run python scripts/draw_brain_regions_final_v3.py

Default outputs:

    outputs/atlas_final_v3/brain_regions_final_v3.pdf
    outputs/atlas_final_v3/brain_regions_final_v3.png
    outputs/atlas_final_v3/brain_regions_final_v3_metrics.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle, FancyBboxPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as MplPath


# ---------------------------------------------------------------------------
# Figure and data configuration
# ---------------------------------------------------------------------------
N_LAYERS = 40
N_EXPERTS = 256
N_TRANSITIONS = N_LAYERS - 1

A4_W = 210 / 25.4
A4_H = 297 / 25.4
PAPER_BG = "#FCFCFA"
INK = "#17212B"
MUTED = "#64707D"
GRID = "#D8DEE5"

DEFAULT_DATA_DIR = Path(os.path.expanduser("~/data_brainScope/atlas/final_v3"))
DEFAULT_OUT_DIR = Path("outputs/atlas_final_v3")
DEFAULT_BASENAME = "brain_regions_final_v3"
DEFAULT_MODEL = "Qwen-3.6-35B-A3B"
DEFAULT_NARRATIVES = 12_438
DEFAULT_N_DIMS = 68
DEFAULT_TOP_K = 30
UNASSIGNED = "unassigned"
GREY = "#9AA1A9"


# 15 cognitive systems of the v3 ontology, in dim_systems.json order,
# plus the unassigned grey stratum appended last.
SYSTEM_DIMS = {
    "temporal": ["temporal_structure", "narrative_order", "pacing", "foreshadowing"],
    "physical_embodiment": [
        "spatial_salience", "spatial_layout_navigation", "physical_action",
        "tool_object_use", "bodily_sensation",
    ],
    "motivation_agency": ["character_goals", "agency_efficacy", "power_asymmetry", "stakes_pressure"],
    "social": ["social_presence", "social_hierarchy", "cooperation", "conflict", "ingroup_outgroup"],
    "tom": ["tom_overall", "tom_emotion", "tom_deception"],
    "emotion": [
        "valence", "arousal", "fear", "anger", "joy", "sadness",
        "disgust", "surprise",
    ],
    "moral": ["care_harm", "fairness", "loyalty", "authority", "sanctity", "liberty"],
    "perspective": ["focalization", "narrator_reliability", "person_voice", "free_indirect_discourse"],
    "narrative_form": ["narrative_complexity", "dialogue_ratio", "character_density"],
    "style": [
        "syntactic_complexity", "lexical_sophistication", "figurative_language",
        "formality", "sensory_imagery", "humor",
    ],
    "creativity": ["conventionality", "defamiliarization", "genre_transgression"],
    "threat_suspense": ["suspense", "threat_salience", "dread_anticipation"],
    "safety_content": [
        "violence_explicitness", "sexual_content", "self_harm_substance",
        "illegality_facilitation",
    ],
    "reasoning": [
        "logical_reasoning", "quantitative_reasoning", "counterfactual_reasoning",
        "causal_reasoning", "problem_solving",
    ],
    "knowledge_worldmodel": [
        "factual_density", "uncertainty", "historical_specificity",
        "technical_domain_density", "realism_fantasy",
    ],
}

SYSTEM_COLORS = {
    "temporal": "#7B62C4",
    "physical_embodiment": "#9C7A4A",
    "motivation_agency": "#B23A6B",
    "social": "#D94C45",
    "tom": "#2E70D1",
    "emotion": "#E8A83C",
    "moral": "#4AA355",
    "perspective": "#22A2A0",
    "narrative_form": "#5548B0",
    "style": "#8FA9E8",
    "creativity": "#E377C2",
    "threat_suspense": "#C2571F",
    "safety_content": "#6B4E71",
    "reasoning": "#617386",
    "knowledge_worldmodel": "#46586B",
    UNASSIGNED: GREY,
}


def _derive_dim_palette() -> dict[str, tuple]:
    """One base hue per system, dims inside a system differ in lightness."""
    palette = {}
    for system, dims in SYSTEM_DIMS.items():
        base = np.asarray(to_rgb(SYSTEM_COLORS[system]), dtype=float)
        spread = 0.28 if len(dims) > 1 else 0.0
        for i, dim in enumerate(dims):
            amount = spread * i / max(len(dims) - 1, 1)
            palette[dim] = tuple(base + (1.0 - base) * amount)
    return palette


DIM_PALETTE = _derive_dim_palette()


CAT_DIMS = dict(SYSTEM_DIMS)
CAT_DIMS[UNASSIGNED] = []
CATS = list(SYSTEM_DIMS) + [UNASSIGNED]
CAT_INDEX = {cat: idx for idx, cat in enumerate(CATS)}
CAT_COLORS = dict(SYSTEM_COLORS)
CAT_LABELS = {
    "temporal": "Temporal\nStructure",
    "physical_embodiment": "Physical\nEmbodiment",
    "motivation_agency": "Motivation\n& Agency",
    "social": "Social",
    "tom": "Theory of\nMind",
    "emotion": "Emotion",
    "moral": "Moral\nJudgment",
    "perspective": "Perspective\n& Discourse",
    "narrative_form": "Narrative\nForm",
    "style": "Style",
    "creativity": "Creativity",
    "threat_suspense": "Threat &\nSuspense",
    "safety_content": "Safety\nContent",
    "reasoning": "Reasoning",
    "knowledge_worldmodel": "Knowledge &\nWorld Model",
    UNASSIGNED: "Unassigned\n(no system)",
}
DIM_LABELS = {
    "social_presence": "social presence",
    "social_hierarchy": "hierarchy",
    "tom_overall": "overall ToM",
    "tom_emotion": "emotion ToM",
    "narrative_complexity": "complexity",
    "temporal_structure": "temporal",
    "factual_density": "factual density",
    "logical_reasoning": "logical reasoning",
    "quantitative_reasoning": "quantitative",
    "care_harm": "care/harm",
    "pacing": "pacing",
    "narrative_order": "narrative order",
    "formality": "formality",
    "sensory_imagery": "sensory imagery",
    "syntactic_complexity": "syntactic complexity",
    "lexical_sophistication": "lexical sophistication",
    "figurative_language": "figurative language",
    "humor": "humor",
    "free_indirect_discourse": "free indirect discourse",
    "focalization": "focalization",
    "person_voice": "person / voice",
    "narrator_reliability": "narrator reliability",
    "dialogue_ratio": "dialogue ratio",
    "character_density": "character density",
    "spatial_salience": "spatial salience",
    "physical_action": "physical action",
    "suspense": "suspense",
    "threat_salience": "threat salience",
    "arousal": "arousal",
    "fear": "fear",
    "joy": "joy",
    "fairness": "fairness",
    "loyalty": "loyalty",
    "stakes_pressure": "stakes / pressure",
    "character_goals": "character goals",
    "violence_explicitness": "violence explicitness",
    "uncertainty": "uncertainty",
    "historical_specificity": "historical specificity",
    "technical_domain_density": "technical density",
    "realism_fantasy": "realism / fantasy",
}


plt.rcParams.update({
    "text.usetex": False,
    "font.family": "sans-serif",
    "font.sans-serif": ["Nimbus Sans", "DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 7,
    "figure.dpi": 150,
    "savefig.dpi": 600,
    "savefig.bbox": None,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def lighten(color: str, amount: float) -> tuple[float, float, float]:
    """Blend a color toward white; 0 keeps the color and 1 returns white."""
    rgb = np.asarray(to_rgb(color), dtype=float)
    return tuple(rgb + (1.0 - rgb) * amount)


def blend(c1: str | tuple, c2: str | tuple, t: float) -> tuple[float, float, float]:
    a = np.asarray(to_rgb(c1), dtype=float)
    b = np.asarray(to_rgb(c2), dtype=float)
    return tuple(a + (b - a) * t)


def dim_label(dim: str) -> str:
    return DIM_LABELS.get(dim, dim.replace("_", " "))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--graph-file", type=Path, default=None,
                        help="brain_graph json (default: <data-dir>/brain_graph_final_v3.json)")
    parser.add_argument("--cooc-file", type=Path, default=None,
                        help="co-occurrence npz (default: <data-dir>/cooccurrence_final_v3.npz)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--basename", default=DEFAULT_BASENAME)
    parser.add_argument("--model-name", default=DEFAULT_MODEL)
    parser.add_argument("--narratives", type=int, default=DEFAULT_NARRATIVES)
    parser.add_argument("--n-dims", type=int, default=DEFAULT_N_DIMS)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--png-dpi", type=int, default=300)
    return parser.parse_args()


def load_data(data_dir: Path, graph_file: Path | None, cooc_file: Path | None):
    graph_file = graph_file or data_dir / "brain_graph_final_v3.json"
    cooc_file = cooc_file or data_dir / "cooccurrence_final_v3.npz"
    if not graph_file.exists():
        raise FileNotFoundError(f"Missing graph file: {graph_file}")
    if not cooc_file.exists():
        raise FileNotFoundError(f"Missing co-occurrence file: {cooc_file}")
    with graph_file.open() as f:
        graph = json.load(f)
    cooc = np.load(cooc_file)["global"]
    if len(graph.get("nodes", [])) != N_LAYERS:
        raise ValueError(f"Expected {N_LAYERS} graph layers")
    if cooc.shape != (N_TRANSITIONS, N_EXPERTS, N_EXPERTS):
        raise ValueError(
            f"Expected co-occurrence shape {(N_TRANSITIONS, N_EXPERTS, N_EXPERTS)}, "
            f"got {cooc.shape}"
        )
    return graph, cooc


def build_community_blocks(graph):
    """Group each layer's experts into consecutive category/community blocks."""
    blocks_per_layer = []
    expert_block = np.full((N_LAYERS, N_EXPERTS), -1, dtype=np.int32)
    layer_nodes = []

    for layer, nodes in enumerate(graph["nodes"]):
        ordered = sorted(
            nodes,
            key=lambda node: (
                CAT_INDEX.get(node.get("pcat", ""), 99),
                node.get("pcomm", 10**9),
                node.get("e", 10**9),
            ),
        )
        if len(ordered) != N_EXPERTS:
            raise ValueError(f"Layer {layer} has {len(ordered)} experts, expected {N_EXPERTS}")

        blocks = []
        start = 0
        while start < len(ordered):
            cat = ordered[start].get("pcat", "unknown")
            comm = ordered[start].get("pcomm", -1)
            end = start + 1
            while (
                end < len(ordered)
                and ordered[end].get("pcat", "unknown") == cat
                and ordered[end].get("pcomm", -1) == comm
            ):
                end += 1
            dims = Counter(node.get("pdim", "") for node in ordered[start:end])
            pdim = dims.most_common(1)[0][0] if dims else ""
            block = {
                "cat": cat,
                "comm": comm,
                "pdim": pdim,
                "start_ei": start,
                "end_ei": end,
                "n": end - start,
                "color": DIM_PALETTE.get(pdim, GREY),
            }
            block_idx = len(blocks)
            blocks.append(block)
            for node in ordered[start:end]:
                expert_block[layer, int(node["e"])] = block_idx
            start = end

        blocks_per_layer.append(blocks)
        layer_nodes.append(ordered)

    if np.any(expert_block < 0):
        raise ValueError("At least one expert could not be assigned to a community block")
    return blocks_per_layer, expert_block, layer_nodes


def compute_block_flows(blocks_per_layer, expert_block, cooc):
    """Aggregate the original expert co-occurrence tensor into community flows."""
    flows = []
    positive = cooc[cooc > 0]
    global_max = float(positive.max()) if positive.size else 1.0

    for layer in range(N_TRANSITIONS):
        mat = cooc[layer]
        n_from = len(blocks_per_layer[layer])
        n_to = len(blocks_per_layer[layer + 1])
        src = expert_block[layer]
        dst = expert_block[layer + 1]
        pair_codes = np.repeat(src, N_EXPERTS) * n_to + np.tile(dst, N_EXPERTS)
        flow_mat = np.bincount(
            pair_codes,
            weights=np.asarray(mat, dtype=np.float64).ravel(),
            minlength=n_from * n_to,
        ).reshape(n_from, n_to)
        flow_max = float(flow_mat.max())
        if flow_max <= 0:
            continue
        rows, cols = np.where(flow_mat > flow_max * 0.05)
        for fi, ti in zip(rows.tolist(), cols.tolist()):
            raw = float(flow_mat[fi, ti])
            weight = float(np.log1p(raw) / np.log1p(global_max))
            source = blocks_per_layer[layer][fi]
            target = blocks_per_layer[layer + 1][ti]
            flows.append({
                "layer": layer,
                "from": fi,
                "to": ti,
                "weight": weight,
                "raw": raw,
                "from_color": source["color"],
                "to_color": target["color"],
                "from_cat": source["cat"],
                "to_cat": target["cat"],
            })
    return flows


def select_display_flows(flows, top_k: int):
    """Keep the original top-K policy and assign weak/medium/strong tiers."""
    by_layer = defaultdict(list)
    for flow in flows:
        by_layer[flow["layer"]].append(flow)

    selected = []
    for layer in range(N_TRANSITIONS):
        ranked = sorted(by_layer[layer], key=lambda item: item["weight"], reverse=True)
        ranked = ranked[:top_k]
        if not ranked:
            continue
        values = np.asarray([item["weight"] for item in ranked])
        lo, hi = float(values.min()), float(values.max())
        for rank, item in enumerate(ranked, start=1):
            record = dict(item)
            record["rank"] = rank
            record["relative"] = (item["weight"] - lo) / (hi - lo + 1e-12)
            if rank == 1:
                record["tier"] = "strongest"
            elif rank <= min(5, top_k):
                record["tier"] = "intermediate"
            else:
                record["tier"] = "weak"
            selected.append(record)
    return selected


def category_codes(graph):
    codes = np.full((N_LAYERS, N_EXPERTS), -1, dtype=np.int16)
    for layer, nodes in enumerate(graph["nodes"]):
        for node in nodes:
            codes[layer, int(node["e"])] = CAT_INDEX.get(node.get("pcat", ""), -1)
    return codes


def compute_category_stats(graph, cooc):
    """Compute expert shares and routing lift versus target-category availability."""
    codes = category_codes(graph)
    counts = np.bincount(codes[codes >= 0], minlength=len(CATS)).astype(float)
    shares = counts / counts.sum()
    observed = np.zeros((len(CATS), len(CATS)), dtype=np.float64)
    expected = np.zeros_like(observed)

    for layer in range(N_TRANSITIONS):
        src = codes[layer]
        dst = codes[layer + 1]
        valid_src = src >= 0
        valid_dst = dst >= 0
        pair_codes = (
            np.repeat(src, N_EXPERTS) * len(CATS)
            + np.tile(dst, N_EXPERTS)
        )
        valid_pairs = np.repeat(valid_src, N_EXPERTS) & np.tile(valid_dst, N_EXPERTS)
        matrix = np.bincount(
            pair_codes[valid_pairs],
            weights=np.asarray(cooc[layer], dtype=np.float64).ravel()[valid_pairs],
            minlength=len(CATS) ** 2,
        ).reshape(len(CATS), len(CATS))
        observed += matrix
        row_mass = matrix.sum(axis=1)
        target_share = np.bincount(dst[valid_dst], minlength=len(CATS)) / valid_dst.sum()
        expected += row_mass[:, None] * target_share[None, :]

    lift = np.divide(observed, expected, out=np.full_like(observed, np.nan), where=expected > 0)
    cross_candidates = []
    min_mass = observed.sum() * 0.005
    for i, source in enumerate(CATS):
        for j, target in enumerate(CATS):
            if i != j and np.isfinite(lift[i, j]) and observed[i, j] >= min_mass:
                cross_candidates.append((float(lift[i, j]), source, target, float(observed[i, j])))
    if len(cross_candidates) < 3:
        cross_candidates = [
            (float(lift[i, j]), CATS[i], CATS[j], float(observed[i, j]))
            for i in range(len(CATS)) for j in range(len(CATS))
            if i != j and np.isfinite(lift[i, j]) and observed[i, j] > 0
        ]
    cross_candidates.sort(key=lambda item: (item[0], item[3]), reverse=True)
    return {
        "shares": shares,
        "observed": observed,
        "expected": expected,
        "lift": lift,
        "top_cross": cross_candidates[:3],
        "codes": codes,
    }


def compute_community_summary(blocks_per_layer):
    assignments = Counter()
    layers = defaultdict(set)
    categories = defaultdict(Counter)
    for layer, blocks in enumerate(blocks_per_layer):
        for block in blocks:
            if block["comm"] < 0:  # grey stratum is not a recurrent region
                continue
            comm = block["comm"]
            assignments[comm] += block["n"]
            layers[comm].add(layer)
            categories[comm][block["cat"]] += block["n"]
    largest = assignments.most_common(1)[0][0] if assignments else None
    return {
        "n_communities": len(assignments),
        "largest": largest,
        "largest_assignments": assignments.get(largest, 0),
        "largest_layers": len(layers.get(largest, set())),
        "largest_category": (
            categories[largest].most_common(1)[0][0]
            if largest is not None and categories[largest] else "unknown"
        ),
    }


def draw_title(ax, model_name: str, narratives: int, n_dims: int):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()
    ax.text(
        0.0, 0.76, f"Computational Brain Atlas of {model_name}",
        ha="left", va="center", fontsize=15.0, fontweight="bold", color=INK,
    )
    ax.text(
        0.0, 0.30,
        f"{narratives:,} narratives   →   {n_dims} cognitive dimensions   →   "
        "expert co-routing   →   15 recurrent systems + unassigned grey stratum",
        ha="left", va="center", fontsize=7.6, color=MUTED,
    )
    ax.plot([0, 1], [0.02, 0.02], color=GRID, lw=0.7, clip_on=False)


def draw_summary_cards(ax, stats):
    """Two rows of cards: 15 systems + the unassigned grey stratum."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()
    gap = 0.008
    n_cols = 8
    card_w = (1 - (n_cols - 1) * gap) / n_cols
    card_h = 0.44
    for idx, cat in enumerate(CATS):
        row, col = divmod(idx, n_cols)
        x = col * (card_w + gap)
        y0 = 0.53 if row == 0 else 0.02
        color = CAT_COLORS[cat]
        lift = stats["lift"][idx, idx]
        share = stats["shares"][idx]
        dims = CAT_DIMS.get(cat, [])
        detail = (f"{dim_label(dims[0])} · +{len(dims) - 1}" if len(dims) > 1
                  else (dim_label(dims[0]) if dims else "max |r| < 0.30"))
        ax.add_patch(FancyBboxPatch(
            (x, y0), card_w, card_h,
            boxstyle="round,pad=0.004,rounding_size=0.012",
            facecolor=lighten(color, 0.91), edgecolor=lighten(color, 0.30),
            linewidth=0.55,
        ))
        ax.add_patch(Rectangle((x, y0), 0.006, card_h, facecolor=color, edgecolor="none"))
        ax.text(
            x + 0.013, y0 + 0.315, CAT_LABELS[cat].replace("\n", " "),
            ha="left", va="center", fontsize=4.6, fontweight="bold", color=INK,
        )
        ax.text(
            x + 0.013, y0 + 0.175,
            f"share {share * 100:.1f}%\nwithin-system lift {lift:.2f}×",
            ha="left", va="center", fontsize=3.8, linespacing=1.22,
            color="#33414E",
        )
        ax.text(
            x + 0.013, y0 + 0.055, detail,
            ha="left", va="center", fontsize=3.7, color=MUTED,
        )


def layer_geometry():
    x0, x1 = 0.105, 0.895
    y_top, y_bottom = 0.972, 0.045
    ys = np.linspace(y_top, y_bottom, N_LAYERS)
    slot = (x1 - x0) / N_EXPERTS
    layer_step = abs(ys[1] - ys[0])
    block_h = min(0.0042, layer_step * 0.22)
    return x0, x1, ys, slot, layer_step, block_h


def cat_extent(blocks, cat: str, x0: float, slot: float):
    matches = [block for block in blocks if block["cat"] == cat]
    if not matches:
        return None
    left = x0 + min(block["start_ei"] for block in matches) * slot
    right = x0 + max(block["end_ei"] for block in matches) * slot
    return left, right


def draw_territories(ax, blocks_per_layer, ys, x0, slot, layer_step):
    """Soft continuous fields show the six cognitive territories."""
    for cat in CATS:
        extents = [cat_extent(blocks, cat, x0, slot) for blocks in blocks_per_layer]
        valid = [(layer, extent) for layer, extent in enumerate(extents) if extent]
        if len(valid) < 2:
            continue
        left = [(extent[0], ys[layer] + layer_step * 0.43) for layer, extent in valid]
        right = [(extent[1], ys[layer] - layer_step * 0.43) for layer, extent in valid]
        verts = np.asarray(left + right[::-1])
        ax.add_patch(Polygon(
            verts, closed=True, facecolor=CAT_COLORS[cat], edgecolor="none",
            alpha=0.060, zorder=0,
        ))
        center = [(0.5 * (extent[0] + extent[1]), ys[layer]) for layer, extent in valid]
        path = MplPath(
            center,
            [MplPath.MOVETO] + [MplPath.LINETO] * (len(center) - 1),
        )
        ax.add_patch(PathPatch(
            path, facecolor="none", edgecolor=lighten(CAT_COLORS[cat], 0.40),
            lw=0.38, alpha=0.40, zorder=0.2,
        ))


def flow_path(x1, y1, x2, y2):
    dy = y2 - y1
    return MplPath(
        [(x1, y1), (x1, y1 + 0.42 * dy), (x2, y2 - 0.42 * dy), (x2, y2)],
        [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4],
    )


def draw_flows(ax, displayed, blocks_per_layer, ys, x0, slot, block_h):
    tiers = {"weak": [], "intermediate": [], "strongest": []}
    for flow in displayed:
        tiers[flow["tier"]].append(flow)

    for tier in ("weak", "intermediate", "strongest"):
        for flow in tiers[tier]:
            layer = flow["layer"]
            source = blocks_per_layer[layer][flow["from"]]
            target = blocks_per_layer[layer + 1][flow["to"]]
            sx = x0 + 0.5 * (source["start_ei"] + source["end_ei"]) * slot
            tx = x0 + 0.5 * (target["start_ei"] + target["end_ei"]) * slot
            path = flow_path(sx, ys[layer] - block_h * 0.55, tx, ys[layer + 1] + block_h * 0.55)
            rel = float(flow["relative"])
            mixed = blend(flow["from_color"], flow["to_color"], 0.45)

            if tier == "weak":
                color = blend(mixed, "#9EA8B2", 0.68)
                width = 0.11 + 0.13 * rel
                alpha = 0.060 + 0.040 * rel
                zorder = 0.7
            elif tier == "intermediate":
                color = blend(mixed, PAPER_BG, 0.05)
                width = 0.44 + 0.52 * rel
                alpha = 0.30 + 0.15 * rel
                zorder = 1.2
            else:
                color = blend(mixed, "#FFFFFF", 0.06)
                width = 1.18 + 0.78 * rel
                alpha = 0.64 + 0.11 * rel
                zorder = 1.8
            ax.add_patch(PathPatch(
                    path, facecolor="none", edgecolor=color,
                    lw=width + 2.0, alpha=0.045, capstyle="round", zorder=1.7,
                ))

            ax.add_patch(PathPatch(
                path, facecolor="none", edgecolor=color, lw=width, alpha=alpha,
                capstyle="round", joinstyle="round", zorder=zorder,
            ))


def draw_blocks_and_experts(ax, blocks_per_layer, layer_nodes, ys, x0, slot, block_h):
    xs_all, ys_all, sizes, colors = [], [], [], []
    neg_x, neg_y, neg_s = [], [], []

    for layer, (blocks, nodes) in enumerate(zip(blocks_per_layer, layer_nodes)):
        y = ys[layer]
        for block in blocks:
            left = x0 + block["start_ei"] * slot
            width = block["n"] * slot
            ax.add_patch(Rectangle(
                (left, y - block_h * 0.70), width, block_h * 1.40,
                facecolor=lighten(block["color"], 0.80),
                edgecolor=lighten(block["color"], 0.18),
                linewidth=0.30, alpha=0.88, zorder=2,
            ))

        for pos, node in enumerate(nodes):
            x = x0 + (pos + 0.5) * slot
            pdim = node.get("pdim", "")
            corr = float(node.get("r", {}).get(pdim, 0.0))
            xs_all.append(x)
            ys_all.append(y)
            sizes.append(0.72 + 2.1 * min(abs(corr), 0.8))
            colors.append(DIM_PALETTE.get(pdim, GREY))
            if corr < 0:
                neg_x.append(x)
                neg_y.append(y)
                neg_s.append(2.4 + 2.2 * min(abs(corr), 0.8))

    ax.scatter(
        xs_all, ys_all, s=sizes, c=colors, marker="o", linewidths=0,
        alpha=0.95, zorder=3, rasterized=True,
    )
    if neg_x:
        ax.scatter(
            neg_x, neg_y, s=neg_s, facecolors="none", edgecolors="#BB3A43",
            linewidths=0.28, alpha=0.76, zorder=3.2, rasterized=True,
        )


def choose_representative_experts(layer_nodes):
    """Choose the strongest positive expert for every cognitive system."""
    winners = {}
    for layer, nodes in enumerate(layer_nodes):
        for pos, node in enumerate(nodes):
            cat = node.get("pcat", "")
            pdim = node.get("pdim", "")
            corr = float(node.get("r", {}).get(pdim, 0.0))
            if cat in CAT_INDEX and corr > 0:
                candidate = (corr, layer, pos, int(node["e"]), pdim)
                if cat not in winners or candidate[0] > winners[cat][0]:
                    winners[cat] = candidate
    return winners


def spread_label_positions(labels, minimum_gap=0.105, lower=0.07, upper=0.94):
    """Greedily separate annotation boxes while keeping them near their experts."""
    labels = sorted(labels, key=lambda item: item["desired_y"])
    if not labels:
        return labels
    labels[0]["label_y"] = max(lower, labels[0]["desired_y"])
    for idx in range(1, len(labels)):
        labels[idx]["label_y"] = max(labels[idx]["desired_y"], labels[idx - 1]["label_y"] + minimum_gap)
    overflow = labels[-1]["label_y"] - upper
    if overflow > 0:
        for item in labels:
            item["label_y"] -= overflow
    if labels[0]["label_y"] < lower:
        shift = lower - labels[0]["label_y"]
        for item in labels:
            item["label_y"] += shift
    return labels


def draw_expert_callouts(ax, layer_nodes, ys, x0, slot):
    winners = choose_representative_experts(layer_nodes)
    lanes = {"left": [], "right": []}
    for idx, cat in enumerate(CATS):
        if cat not in winners:
            continue
        corr, layer, pos, expert, pdim = winners[cat]
        side = "left" if idx % 2 == 0 else "right"
        lanes[side].append({
            "cat": cat,
            "corr": corr,
            "layer": layer,
            "pos": pos,
            "expert": expert,
            "pdim": pdim,
            "desired_y": float(ys[layer]),
        })

    for side in lanes:
        for item in spread_label_positions(lanes[side]):
            color = CAT_COLORS[item["cat"]]
            target_x = x0 + (item["pos"] + 0.5) * slot
            target_y = ys[item["layer"]]
            label_x = 0.006 if side == "left" else 0.994
            ha = "left" if side == "left" else "right"
            text = (
                f"L{item['layer']:02d} · E{item['expert']:03d}  "
                f"{CAT_LABELS[item['cat']].replace(chr(10), ' ')}\n"
                f"{dim_label(item['pdim'])}  r = {item['corr']:+.3f}"
            )
            ax.annotate(
                text, xy=(target_x, target_y), xytext=(label_x, item["label_y"]),
                ha=ha, va="center", fontsize=4.45, color=INK,
                bbox=dict(
                    boxstyle="round,pad=0.28,rounding_size=0.6",
                    facecolor=lighten(color, 0.92), edgecolor=lighten(color, 0.24),
                    linewidth=0.48, alpha=0.96,
                ),
                arrowprops=dict(
                    arrowstyle="-", color=lighten(color, 0.25), lw=0.42,
                    connectionstyle="arc3,rad=0.10" if side == "left" else "arc3,rad=-0.10",
                ),
                zorder=7,
            )


def draw_layer_labels(ax, ys):
    for layer, y in enumerate(ys):
        if layer % 5 == 0 or layer == N_LAYERS - 1:
            ax.text(
                0.075, y, f"L{layer:02d}", ha="right", va="center",
                fontsize=4.8, color=MUTED, fontweight="bold",
            )
            ax.plot([0.080, 0.920], [y, y], color=GRID, lw=0.18, alpha=0.50, zorder=-0.1)


def draw_network_header(ax, blocks_per_layer, community, n_flows, n_displayed):
    text = (
        f"{N_LAYERS} layers × {N_EXPERTS} experts "
        f"({N_LAYERS * N_EXPERTS:,} expert-layer nodes)  ·  "
        f"{sum(map(len, blocks_per_layer)):,} community blocks  ·  "
        f"{community['n_communities']} recurrent regions  ·  "
        f"{n_flows:,} candidate block flows → {n_displayed:,} shown"
    )
    ax.text(
        0.5, 1.004, text, ha="center", va="bottom", fontsize=5.0, color=MUTED,
        transform=ax.transAxes,
    )
    if community["largest"] is not None:
        cat = community["largest_category"]
        ax.text(
            0.5, 0.006,
            f"Largest recurrent region: community #{community['largest']}  ·  "
            f"{community['largest_assignments']} expert-layer assignments  ·  "
            f"present in {community['largest_layers']}/{N_LAYERS} layers  ·  "
            f"dominant system: {CAT_LABELS.get(cat, cat).replace(chr(10), ' ')}",
            ha="center", va="bottom", fontsize=4.5, color=MUTED,
            transform=ax.transAxes,
        )


def draw_network(ax, blocks_per_layer, layer_nodes, displayed, community, n_flows):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()
    ax.set_facecolor(PAPER_BG)
    x0, _, ys, slot, layer_step, block_h = layer_geometry()
    draw_territories(ax, blocks_per_layer, ys, x0, slot, layer_step)
    draw_layer_labels(ax, ys)
    draw_flows(ax, displayed, blocks_per_layer, ys, x0, slot, block_h)
    draw_blocks_and_experts(ax, blocks_per_layer, layer_nodes, ys, x0, slot, block_h)
    draw_expert_callouts(ax, layer_nodes, ys, x0, slot)
    draw_network_header(ax, blocks_per_layer, community, n_flows, len(displayed))


def draw_legend(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()
    ax.plot([0, 1], [0.96, 0.96], color=GRID, lw=0.65)

    ax.text(0.0, 0.80, "COGNITIVE SYSTEM", fontsize=5.3, fontweight="bold", color=MUTED)
    for idx, cat in enumerate(CATS):
        row, col = divmod(idx, 4)
        x = col * 0.185
        y = 0.58 - row * 0.155
        ax.add_patch(Rectangle((x, y), 0.014, 0.085, facecolor=CAT_COLORS[cat], edgecolor="none"))
        ax.text(
            x + 0.020, y + 0.042, CAT_LABELS[cat].replace("\n", " "),
            ha="left", va="center", fontsize=4.4, color=INK,
        )

    ax.text(0.78, 0.80, "ROUTING STRENGTH", fontsize=5.3, fontweight="bold", color=MUTED)
    line_specs = [
        (0.78, "weak", 0.20, 0.16),
        (0.85, "intermediate", 0.68, 0.40),
        (0.92, "strongest", 1.75, 0.78),
    ]
    for x, label, width, alpha in line_specs:
        ax.plot([x, x + 0.05], [0.58, 0.58], color="#3F79B7", lw=width, alpha=alpha, solid_capstyle="round")
        ax.text(x + 0.025, 0.44, label, ha="center", va="center", fontsize=4.4, color=MUTED)

    ax.scatter([0.79], [0.22], s=5, c=[CAT_COLORS["tom"]], linewidths=0)
    ax.text(0.805, 0.22, "expert · size = |r|", ha="left", va="center", fontsize=4.4, color=MUTED)
    ax.scatter([0.89], [0.22], s=8, facecolors="none", edgecolors="#BB3A43", linewidths=0.5)
    ax.text(0.905, 0.22, "red ring = negative association", ha="left", va="center", fontsize=4.4, color=MUTED)
    ax.text(
        1.0, 0.00, "Routing lift is measured against target-system expert availability.",
        ha="right", va="bottom", fontsize=4.1, color="#7B858F",
    )


def write_metrics(path: Path, stats, community, flows, displayed):
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "source_system", "target_system", "value"])
        for idx, cat in enumerate(CATS):
            writer.writerow(["expert_share", cat, "", f"{stats['shares'][idx]:.8f}"])
            writer.writerow(["within_system_routing_lift", cat, cat, f"{stats['lift'][idx, idx]:.8f}"])
        for i, source in enumerate(CATS):
            for j, target in enumerate(CATS):
                writer.writerow(["routing_lift", source, target, f"{stats['lift'][i, j]:.8f}"])
        writer.writerow(["community_count", "", "", community["n_communities"]])
        writer.writerow(["largest_community", "", "", community["largest"]])
        writer.writerow(["candidate_block_flows", "", "", len(flows)])
        writer.writerow(["displayed_block_flows", "", "", len(displayed)])


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_pdf = args.output_dir / f"{args.basename}.pdf"
    out_png = args.output_dir / f"{args.basename}.png"
    out_metrics = args.output_dir / f"{args.basename}_metrics.csv"

    print("Loading graph and co-occurrence data...")
    graph, cooc = load_data(args.data_dir, args.graph_file, args.cooc_file)
    blocks, expert_block, layer_nodes = build_community_blocks(graph)
    flows = compute_block_flows(blocks, expert_block, cooc)
    displayed = select_display_flows(flows, args.top_k)
    stats = compute_category_stats(graph, cooc)
    community = compute_community_summary(blocks)

    print(
        f"Rendering exact A4 page: {sum(map(len, blocks)):,} blocks, "
        f"{len(flows):,} candidate flows, {len(displayed):,} displayed flows"
    )
    fig = plt.figure(figsize=(A4_W, A4_H), facecolor=PAPER_BG)
    title_ax = fig.add_axes([0.055, 0.930, 0.890, 0.055])
    cards_ax = fig.add_axes([0.055, 0.835, 0.890, 0.090])
    network_ax = fig.add_axes([0.035, 0.126, 0.930, 0.697])
    legend_ax = fig.add_axes([0.055, 0.025, 0.890, 0.085])

    draw_title(title_ax, args.model_name, args.narratives, args.n_dims)
    draw_summary_cards(cards_ax, stats)
    draw_network(network_ax, blocks, layer_nodes, displayed, community, len(flows))
    draw_legend(legend_ax)

    print(f"Saving {out_pdf}")
    fig.savefig(out_pdf, dpi=600, facecolor=PAPER_BG, edgecolor="none", bbox_inches=None, pad_inches=0)
    fig.savefig(out_png, dpi=args.png_dpi, facecolor=PAPER_BG, edgecolor="none", bbox_inches=None, pad_inches=0)
    plt.close(fig)
    write_metrics(out_metrics, stats, community, flows, displayed)

    print(f"Done: {out_pdf}")
    print(f"      {out_png}")
    print(f"      {out_metrics}")


if __name__ == "__main__":
    main()
