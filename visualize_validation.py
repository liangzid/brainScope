#!/usr/bin/env python3
"""Visualise Experiment D validation results.

Reads CSV/JSON from ~/data_brainScope/validation/ and outputs
publication-quality PDF figures to ../paper_brainScope/paper/figures/.

Usage:
    uv run python visualize_validation.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import FancyBboxPatch
from scipy.cluster.hierarchy import linkage, dendrogram, leaves_list
from scipy.spatial.distance import squareform

# ── Config ───────────────────────────────────────────────────────────

VAL_DIR = Path.home() / "data_brainScope" / "validation"
FIG_DIR = Path.home() / "paper_brainScope" / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

CATEGORY_ORDER = ["Social", "ToM", "Emotion", "Moral", "Narrative", "Epistemic"]
CAT_COLORS = {
    "Social": "#E41A1C", "ToM": "#377EB8", "Emotion": "#4DAF4A",
    "Moral": "#984EA3", "Narrative": "#FF7F00", "Epistemic": "#A65628",
}
NARRATIVE_COLORS = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a",
                    "#66a61e", "#e6ab02", "#a6761d", "#666666"]

TAXONOMY: dict[str, list[str]] = {
    "Social": ["social_presence","social_hierarchy","conflict","cooperation","ingroup_outgroup"],
    "ToM": ["tom_overall","tom_emotion","tom_deception"],
    "Emotion": ["valence","arousal","fear","anger","joy","sadness","disgust","surprise"],
    "Moral": ["care_harm","fairness","loyalty","authority","sanctity","liberty"],
    "Narrative": ["narrative_complexity","temporal_structure","dialogue_ratio","character_density","causality"],
    "Epistemic": ["factual_density","logical_reasoning","uncertainty","planning"],
}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "DejaVu Serif", "Times New Roman"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

# Use seaborn style if available for publication-quality aesthetics
try:
    import seaborn as _sns
    _sns.set_style("whitegrid")
    _sns.set_context("paper", font_scale=1.0)
except ImportError:
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except Exception:
        pass  # fall through to matplotlib defaults

# ── Helpers ──────────────────────────────────────────────────────────

def _load_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(VAL_DIR / name)

def _load_json(name: str) -> dict:
    with open(VAL_DIR / name) as f:
        return json.load(f)

# ── Figure 2a: Scatter (social_presence vs mean_social) ──────────────

def fig_scatter(llm_dim: str = "social_presence", human_dim: str = "mean_social",
                output_name: str = "fig_d1_social_scatter.pdf"):
    """Scatter plot: LLM score vs human rating, coloured by narrative."""
    df = _load_csv("miao_scatter_data.csv")
    corr_df = _load_csv("miao_correlations.csv")
    row = corr_df[(corr_df["dimension"] == llm_dim) & (corr_df["target"] == human_dim)]
    partial_r = row["partial_r"].values[0] if len(row) else 0.0
    raw_r = row["raw_r"].values[0] if len(row) else 0.0

    fig, ax = plt.subplots(figsize=(4, 3.5))
    narratives = sorted(df["narrative"].unique())

    for i, nar in enumerate(narratives):
        sub = df[df["narrative"] == nar]
        ax.scatter(sub[llm_dim], sub[human_dim], c=NARRATIVE_COLORS[i],
                   s=28, edgecolors="white", linewidth=0.3, zorder=3,
                   label=f"Narrative {int(nar)}")

    # Overall regression line
    mask = df[llm_dim].notna() & df[human_dim].notna()
    x, y = df.loc[mask, llm_dim].values, df.loc[mask, human_dim].values
    slope, intercept = np.polyfit(x, y, 1)
    xs = np.linspace(x.min() - 5, x.max() + 5, 100)
    ax.plot(xs, slope * xs + intercept, "k-", linewidth=1.2, zorder=2)

    # Identity line
    ax.plot([0, 100], [0, 100], "k--", linewidth=0.6, alpha=0.4, zorder=1)

    ax.set_xlabel(f"LLM {llm_dim.replace('_',' ')}")
    ax.set_ylabel(f"Human {human_dim.replace('_',' ')}")
    ax.set_xlim(-2, 102)
    ax.set_ylim(-2, 102)
    ax.text(0.03, 0.97, f"$r_\\mathrm{{partial}}$ = {partial_r:+.3f}",
            transform=ax.transAxes, va="top", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="grey", alpha=0.8))
    ax.legend(fontsize=6, loc="lower right", ncol=2, framealpha=0.8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / output_name)
    plt.close(fig)
    print(f"  → {FIG_DIR / output_name}")


# ── Figure 2b: Forest plot ───────────────────────────────────────────

def fig_forest(llm_dim: str = "social_presence", target: str = "mean_social",
               output_name: str = "fig_d1_social_forest.pdf"):
    """Forest plot: per-narrative r with 95% CI + meta-analytic diamond."""
    df = _load_csv("per_narrative_rs.csv")
    sub = df[(df["dimension"] == llm_dim) & (df["target"] == target)]
    if sub.empty:
        print(f"  No data for {llm_dim} → {target}")
        return

    narratives = sorted(sub["narrative"].unique())
    rs = []
    lowers = []
    uppers = []
    for nar in narratives:
        r_row = sub[sub["narrative"] == nar]
        rs.append(r_row["r"].values[0])
        lowers.append(r_row["ci_lower"].values[0])
        uppers.append(r_row["ci_upper"].values[0])

    meta_r = sub["meta_r"].values[0]
    meta_p = sub["meta_p"].values[0]

    fig, ax = plt.subplots(figsize=(4, 2.8))

    y_positions = list(range(len(narratives), 0, -1))

    for i, (r, lo, hi) in enumerate(zip(rs, lowers, uppers)):
        color = NARRATIVE_COLORS[i]
        ax.errorbar(r, y_positions[i], xerr=[[r - lo], [hi - r]],
                    fmt="o", color=color, capsize=3, markersize=6,
                    elinewidth=1.5, markeredgewidth=0.5, markeredgecolor="white")
        ax.text(1.02, y_positions[i], f"{r:+.3f}", va="center", fontsize=7,
                transform=ax.get_yaxis_transform())

    # Meta diamond
    ax.plot(meta_r, 0, "D", color="black", markersize=8, zorder=5)
    ax.axhline(0.5, color="grey", linewidth=0.6, linestyle="--", alpha=0.5)
    ax.axvline(0, color="grey", linewidth=0.8, linestyle="-", alpha=0.4)

    ax.set_yticks(y_positions)
    ax.set_yticklabels([f"Narrative {int(n)}" for n in narratives], fontsize=7)
    ax.set_xlabel("Pearson r")
    ax.set_title(f"Per-narrative r ({llm_dim.replace('_',' ')}), meta r = {meta_r:+.3f}",
                 fontsize=9)
    ax.set_ylim(-0.5, len(narratives) + 0.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / output_name)
    plt.close(fig)
    print(f"  → {FIG_DIR / output_name}")


# ── Figure 2a+b combined ─────────────────────────────────────────────

def fig_d1_combined(llm_dim: str = "social_presence", human_dim: str = "mean_social",
                    output_name: str = "fig_d1_combined.pdf"):
    """Combined scatter + forest in one 2-panel figure (publication quality)."""
    # Load data
    scatter_df = _load_csv("miao_scatter_data.csv")
    corr_df = _load_csv("miao_correlations.csv")
    meta_df = _load_csv("per_narrative_rs.csv")

    row = corr_df[(corr_df["dimension"] == llm_dim) & (corr_df["target"] == human_dim)]
    partial_r = row["partial_r"].values[0] if len(row) else 0.0
    raw_r = row["raw_r"].values[0] if len(row) else 0.0

    meta_sub = meta_df[(meta_df["dimension"] == llm_dim) & (meta_df["target"] == human_dim)]
    meta_r = meta_sub["meta_r"].values[0] if len(meta_sub) else 0.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.5, 4.0),
                                    gridspec_kw={"width_ratios": [1.15, 0.85]})

    # ═══════════════════════════════════════════════════════════════
    # Panel A: Scatter
    # ═══════════════════════════════════════════════════════════════
    narratives = sorted(scatter_df["narrative"].unique())
    for i, nar in enumerate(narratives):
        sub = scatter_df[scatter_df["narrative"] == nar]
        ax1.scatter(sub[llm_dim], sub[human_dim],
                    c=NARRATIVE_COLORS[i], s=38, edgecolors="white",
                    linewidth=0.6, zorder=3, alpha=0.85,
                    label=f"Narrative {int(nar)}")

    # Regression line
    mask = scatter_df[llm_dim].notna() & scatter_df[human_dim].notna()
    x, y = scatter_df.loc[mask, llm_dim].values, scatter_df.loc[mask, human_dim].values
    slope, intercept = np.polyfit(x, y, 1)
    xs = np.linspace(x.min() - 5, x.max() + 5, 100)
    ax1.plot(xs, slope * xs + intercept, color="#222222", linewidth=1.4, zorder=2)

    # Identity line
    ax1.plot([0, 100], [0, 100], color="#888888", linewidth=0.7,
             linestyle=(0, (6, 4)), alpha=0.5, zorder=1)

    ax1.set_xlabel(f"LLM {llm_dim.replace('_',' ')}", fontsize=10)
    ax1.set_ylabel(f"Human {human_dim.replace('_',' ')}", fontsize=10)
    ax1.set_xlim(-2, 102)
    ax1.set_ylim(-2, 102)

    # Statistics annotation (partial r only)
    ax1.text(0.03, 0.97, f"partial $r$ = {partial_r:+.3f}",
             transform=ax1.transAxes, va="top", fontsize=8.5,
             bbox=dict(boxstyle="round,pad=0.4", fc="white",
                       ec="#cccccc", alpha=0.9))

    ax1.legend(fontsize=6, loc="lower right", ncol=2,
               framealpha=0.85, edgecolor="#dddddd")
    # Panel label
    ax1.text(-0.08, 1.02, "a", transform=ax1.transAxes,
             fontsize=13, fontweight="bold", va="bottom", ha="left")

    # ═══════════════════════════════════════════════════════════════
    # Panel B: Forest
    # ═══════════════════════════════════════════════════════════════
    nar_list = sorted(meta_sub["narrative"].unique())
    rs_vals, lo_vals, hi_vals = [], [], []
    for nar in nar_list:
        r_row = meta_sub[meta_sub["narrative"] == nar]
        rs_vals.append(r_row["r"].values[0])
        lo_vals.append(r_row["ci_lower"].values[0])
        hi_vals.append(r_row["ci_upper"].values[0])

    y_positions = list(range(len(nar_list), 0, -1))

    # CI shaded bands behind the error bars
    for i, (r_v, lo, hi) in enumerate(zip(rs_vals, lo_vals, hi_vals)):
        ax2.fill_betweenx([y_positions[i] - 0.28, y_positions[i] + 0.28],
                           lo, hi, color=NARRATIVE_COLORS[i], alpha=0.12,
                           zorder=1)

    # Error bars + point estimates
    for i, (r_v, lo, hi) in enumerate(zip(rs_vals, lo_vals, hi_vals)):
        ax2.errorbar(r_v, y_positions[i], xerr=[[r_v - lo], [hi - r_v]],
                     fmt="o", color=NARRATIVE_COLORS[i], capsize=4,
                     markersize=7, elinewidth=1.8, markeredgewidth=0.8,
                     markeredgecolor="white", zorder=3)

    # Right-aligned r values (tight to plot)
    for i, r_v in enumerate(rs_vals):
        ax2.text(0.98, y_positions[i], f"{r_v:+.3f}",
                 va="center", fontsize=7.5, fontfamily="monospace",
                 transform=ax2.get_yaxis_transform(),
                 color="#444444", ha="left")

    # Meta-analytic diamond
    diamond_hw = 0.3
    diamond_verts = [
        (meta_r, 0),
        (meta_r + diamond_hw, 0.22),
        (meta_r, 0.44),
        (meta_r - diamond_hw, 0.22),
    ]
    diamond = plt.Polygon(diamond_verts, facecolor="#333333",
                          edgecolor="#111111", linewidth=0.8, zorder=5)
    ax2.add_patch(diamond)

    # Reference lines
    ax2.axhline(0.5, color="#cccccc", linewidth=0.6, linestyle="--",
                alpha=0.7)
    ax2.axvline(0, color="#666666", linewidth=1.0, linestyle="-",
                alpha=0.5, zorder=0)

    ax2.set_yticks(y_positions)
    ax2.set_yticklabels([f"Narrative {int(n)}" for n in nar_list],
                        fontsize=8)
    ax2.set_xlabel("Pearson $r$", fontsize=10)
    ax2.set_ylim(-0.6, len(nar_list) + 0.55)

    # Meta stats annotation (top-left to avoid diamond collision)
    meta_p = meta_sub["meta_p"].values[0] if len(meta_sub) else 0.0
    if meta_p < 0.001:
        p_str = "$p$ < 0.001"
    elif meta_p < 0.01:
        p_str = f"$p$ = {meta_p:.4f}"
    elif meta_p < 0.05:
        p_str = f"$p$ = {meta_p:.4f}"
    else:
        p_str = f"$p$ = {meta_p:.3f}"
    meta_text = f"Meta-analytic $r$ = {meta_r:+.3f}\n{p_str}"
    ax2.text(0.04, 0.96, meta_text,
             transform=ax2.transAxes, ha="left", va="top",
             fontsize=8.5,
             bbox=dict(boxstyle="round,pad=0.4", fc="white",
                       ec="#cccccc", alpha=0.9))

    # Panel label
    ax2.text(-0.08, 1.02, "b", transform=ax2.transAxes,
             fontsize=13, fontweight="bold", va="bottom", ha="left")

    fig.tight_layout()
    fig.savefig(FIG_DIR / output_name)
    plt.close(fig)
    print(f"  → {FIG_DIR / output_name}")





# ── Supplementary Figure S1: 31-dimension full correlation heatmap ────

def _get_leaves(Z, node, n_leaves):
    """Return all leaf indices under *node* in a linkage matrix Z."""
    if node < n_leaves:
        return [int(node)]
    idx = int(node) - n_leaves
    left = int(Z[idx, 0])
    right = int(Z[idx, 1])
    return _get_leaves(Z, left, n_leaves) + _get_leaves(Z, right, n_leaves)


def fig_full_29x29_heatmap(output_name: str = "fig_s1_full_heatmap.pdf"):
    """31-dimension Pearson correlation heatmap with dendrogram.

    Dendrogram branches are coloured by the *majority theoretical category*
    of their descendant leaves.  Branches whose leaves are split across
    categories (>40% minority) are drawn in light grey, revealing where
    the data-driven clustering diverges from the 6-category taxonomy.
    """
    corr_df = _load_csv("corr_matrix_29.csv")
    corr_df = corr_df.set_index(corr_df.columns[0])
    corr_df.index.name = None

    # Reorder by dendrogram
    with open(VAL_DIR / "dendrogram_order.json") as f:
        order = json.load(f)
    available = [d for d in order if d in corr_df.columns]
    mat = corr_df.loc[available, available].values

    # Build dendrogram (Ward linkage on 1 - |r|)
    dist = 1 - np.abs(mat)
    np.fill_diagonal(dist, 0)
    condensed = squareform(dist, checks=False)
    Z = linkage(condensed, method="ward")

    # Category mapping
    dim_to_cat = {}
    for cat, dims in TAXONOMY.items():
        for d in dims:
            dim_to_cat[d] = cat

    # Pretty display names
    labels = [d.replace("_", " ") for d in available]
    label_colors = [CAT_COLORS.get(dim_to_cat.get(d, ""), "#666666") for d in available]

    n = len(available)
    leaf_cats = [dim_to_cat.get(d, "") for d in available]

    # ── Dendrogram link colour: majority theoretical category ──
    def _link_color(link_id):
        """Colour link by majority category of its leaves; grey if mixed."""
        from collections import Counter
        leaves = _get_leaves(Z, int(link_id), n)
        cats = [leaf_cats[leaf] for leaf in leaves if leaf < n]
        if not cats:
            return "#aaaaaa"
        counts = Counter(cats)
        majority_cat, majority_n = counts.most_common(1)[0]
        if majority_n / len(cats) >= 0.6:
            return CAT_COLORS.get(majority_cat, "#888888")
        return "#cccccc"  # mixed → light grey

    # ── Figure layout ──
    fig = plt.figure(figsize=(14, 12.5))

    # Dendrogram — top strip (with y-axis distance scale)
    ax_dendro = fig.add_axes([0.17, 0.90, 0.72, 0.07])
    dendro = dendrogram(
        Z, ax=ax_dendro, orientation="top", no_labels=True,
        above_threshold_color="#dddddd", link_color_func=_link_color,
    )
    # Show distance scale on left side of dendrogram
    ax_dendro.spines["left"].set_visible(True)
    ax_dendro.spines["left"].set_color("#888888")
    ax_dendro.spines["left"].set_linewidth(0.6)
    ax_dendro.set_ylabel("Ward distance\n(1 $-$ |r|)", fontsize=7.5, color="#555555")
    ax_dendro.tick_params(axis="y", labelsize=6.5, colors="#888888", length=2)
    ax_dendro.spines["top"].set_visible(False)
    ax_dendro.spines["right"].set_visible(False)
    ax_dendro.spines["bottom"].set_visible(False)

    # Method annotation inside dendrogram area
    ax_dendro.text(
        0.98, 0.85, "Ward linkage on 1 $-$ |r|",
        transform=ax_dendro.transAxes, ha="right", va="top",
        fontsize=6.5, color="#888888", style="italic",
    )

    # Heatmap — no cell-separating grid; one pixel per dimension
    ax_heat = fig.add_axes([0.17, 0.08, 0.72, 0.81])
    im = ax_heat.imshow(mat, cmap="RdBu_r", vmin=-0.8, vmax=0.8, aspect="auto")

    # ── Y-axis: dimension labels, colour-coded ──
    ax_heat.set_yticks(range(n))
    ax_heat.set_yticklabels(labels, fontsize=8.5)
    for tick_label, color in zip(ax_heat.get_yticklabels(), label_colors):
        tick_label.set_color(color)

    # ── X-axis: dimension labels, rotated 90° ──
    ax_heat.set_xticks(range(n))
    ax_heat.set_xticklabels(labels, rotation=90, fontsize=8.5)
    for tick_label, color in zip(ax_heat.get_xticklabels(), label_colors):
        tick_label.set_color(color)

    # ── Category legend (centred above dendrogram) ──
    legend_handles = []
    for cat in CATEGORY_ORDER:
        legend_handles.append(
            plt.Line2D(
                [0], [0], marker="s", color="w",
                markerfacecolor=CAT_COLORS[cat], markersize=8, label=cat,
            )
        )
    leg = fig.legend(
        handles=legend_handles,
        loc="upper center", fontsize=9, framealpha=0.9,
        ncol=len(CATEGORY_ORDER), bbox_to_anchor=(0.5, 0.99),
        columnspacing=1.2, handletextpad=0.5,
    )

    # ── Colorbar ──
    cbar_ax = fig.add_axes([0.90, 0.08, 0.015, 0.81])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Pearson r", fontsize=10)
    cbar.ax.tick_params(labelsize=8)

    fig.savefig(FIG_DIR / output_name)
    plt.close(fig)
    print(f"  → {FIG_DIR / output_name}")


# ── Supplementary Figure S2: ToM combined ────────────────────────────

def fig_s2_tom(output_name: str = "fig_s2_tom_combined.pdf"):
    """ToM version of the combined scatter+forest figure."""
    fig_d1_combined(llm_dim="tom_emotion", human_dim="mean_tom",
                    output_name=output_name)


# ── Main ─────────────────────────────────────────────────────────────

def main():
    print("Generating validation figures...")
    print(f"  Output directory: {FIG_DIR}")

    print("\n[Figure 2a+b] Social scatter + forest")
    fig_d1_combined("social_presence", "mean_social", "fig_2_annotation_validation.pdf")

    print("\n[Figure S1] 31-dimension full heatmap")
    fig_full_29x29_heatmap("fig_s1_full_heatmap.pdf")

    print("\n[Figure S2] ToM scatter + forest")
    fig_s2_tom("fig_s2_tom_combined.pdf")

    print(f"\nDone. {len(list(FIG_DIR.glob('*.pdf')))} figures → {FIG_DIR}")


if __name__ == "__main__":
    main()
