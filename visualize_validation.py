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
NARRATIVE_COLORS = ["#1f77b4","#ff7f0e","#2ca02c","#d62728",
                    "#9467bd","#8c564b","#e377c2","#7f7f7f"]

TAXONOMY: dict[str, list[str]] = {
    "Social": ["social_presence","social_hierarchy","conflict","cooperation","ingroup_outgroup"],
    "ToM": ["tom_overall","tom_emotion","tom_deception"],
    "Emotion": ["valence","arousal","fear","anger","joy","sadness","disgust","surprise"],
    "Moral": ["care_harm","fairness","loyalty","authority","sanctity","liberty"],
    "Narrative": ["narrative_complexity","temporal_structure","dialogue_ratio","character_density","causality"],
    "Epistemic": ["factual_density","logical_reasoning","uncertainty","planning"],
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})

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
    """Combined scatter + forest in one 2-panel figure."""
    # Load data
    scatter_df = _load_csv("miao_scatter_data.csv")
    corr_df = _load_csv("miao_correlations.csv")
    meta_df = _load_csv("per_narrative_rs.csv")

    row = corr_df[(corr_df["dimension"] == llm_dim) & (corr_df["target"] == human_dim)]
    partial_r = row["partial_r"].values[0] if len(row) else 0.0

    meta_sub = meta_df[(meta_df["dimension"] == llm_dim) & (meta_df["target"] == human_dim)]
    meta_r = meta_sub["meta_r"].values[0] if len(meta_sub) else 0.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3.8),
                                    gridspec_kw={"width_ratios": [1.1, 0.9]})

    # ── Panel A: Scatter ──
    narratives = sorted(scatter_df["narrative"].unique())
    for i, nar in enumerate(narratives):
        sub = scatter_df[scatter_df["narrative"] == nar]
        ax1.scatter(sub[llm_dim], sub[human_dim], c=NARRATIVE_COLORS[i],
                    s=22, edgecolors="white", linewidth=0.3, zorder=3,
                    label=f"Narrative {int(nar)}")

    mask = scatter_df[llm_dim].notna() & scatter_df[human_dim].notna()
    x, y = scatter_df.loc[mask, llm_dim].values, scatter_df.loc[mask, human_dim].values
    slope, intercept = np.polyfit(x, y, 1)
    xs = np.linspace(x.min() - 5, x.max() + 5, 100)
    ax1.plot(xs, slope * xs + intercept, "k-", linewidth=1.0, zorder=2)
    ax1.plot([0, 100], [0, 100], "k--", linewidth=0.5, alpha=0.35, zorder=1)

    ax1.set_xlabel(f"LLM {llm_dim.replace('_',' ')}")
    ax1.set_ylabel(f"Human {human_dim.replace('_',' ')}")
    ax1.set_xlim(-2, 102)
    ax1.set_ylim(-2, 102)
    ax1.text(0.03, 0.97, f"partial $r$ = {partial_r:+.3f}",
             transform=ax1.transAxes, va="top", fontsize=8,
             bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="grey", alpha=0.8))
    ax1.legend(fontsize=5.5, loc="lower right", ncol=2, framealpha=0.7)
    ax1.set_title("a", loc="left", fontweight="bold", fontsize=10)

    # ── Panel B: Forest ──
    nar_list = sorted(meta_sub["narrative"].unique())
    rs_vals = []
    lo_vals = []
    hi_vals = []
    for nar in nar_list:
        r_row = meta_sub[meta_sub["narrative"] == nar]
        rs_vals.append(r_row["r"].values[0])
        lo_vals.append(r_row["ci_lower"].values[0])
        hi_vals.append(r_row["ci_upper"].values[0])

    y_positions = list(range(len(nar_list), 0, -1))
    for i, (r_v, lo, hi) in enumerate(zip(rs_vals, lo_vals, hi_vals)):
        ax2.errorbar(r_v, y_positions[i], xerr=[[r_v - lo], [hi - r_v]],
                     fmt="o", color=NARRATIVE_COLORS[i], capsize=3, markersize=5,
                     elinewidth=1.2, markeredgewidth=0.5, markeredgecolor="white")

    ax2.plot(meta_r, 0, "D", color="black", markersize=7, zorder=5)
    ax2.axhline(0.5, color="grey", linewidth=0.5, linestyle="--", alpha=0.4)
    ax2.axvline(0, color="grey", linewidth=0.6, linestyle="-", alpha=0.35)

    ax2.set_yticks(y_positions)
    ax2.set_yticklabels([f"Narrative {int(n)}" for n in nar_list], fontsize=7)
    ax2.set_xlabel("Pearson $r$")
    ax2.set_title("b", loc="left", fontweight="bold", fontsize=10)

    # Meta annotation
    meta_p = meta_sub["meta_p"].values[0] if len(meta_sub) else 0.0
    p_str = f"p = {meta_p:.4f}" if meta_p >= 0.001 else "p < 0.001"
    ax2.text(0.95, 0.05, f"meta $r$ = {meta_r:+.3f}\n{p_str}",
             transform=ax2.transAxes, ha="right", va="bottom", fontsize=7.5,
             bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="grey", alpha=0.8))

    fig.tight_layout()
    fig.savefig(FIG_DIR / output_name)
    plt.close(fig)
    print(f"  → {FIG_DIR / output_name}")


# ── Figure 2c: 6×6 block heatmap ─────────────────────────────────────

def fig_block_heatmap(output_name: str = "fig_d2_block_heatmap.pdf"):
    """6×6 block-averaged |r| heatmap."""
    df = _load_csv("block_corr_matrix_6.csv")
    df = df.set_index(df.columns[0])
    df.index.name = None
    # Ensure order
    cats = [c for c in CATEGORY_ORDER if c in df.columns]
    mat = df.loc[cats, cats].values

    fig, ax = plt.subplots(figsize=(4.5, 3.8))
    im = ax.imshow(mat, cmap="YlOrRd", vmin=0.2, vmax=0.65)

    # Annotate cells
    for i in range(len(cats)):
        for j in range(len(cats)):
            val = mat[i, j]
            color = "white" if val > 0.45 else "black"
            ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                    fontsize=8, color=color, fontweight="bold" if i == j else "normal")

    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels(cats, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(cats)))
    ax.set_yticklabels(cats, fontsize=8)
    ax.set_title("Mean |r| within & between cognitive categories", fontsize=10)

    cbar = fig.colorbar(im, ax=ax, shrink=0.82, pad=0.02)
    cbar.set_label("Mean |r|", fontsize=8)

    # Compute and annotate within/between
    within_vals = [mat[i, i] for i in range(len(cats))]
    between_vals = []
    for i in range(len(cats)):
        for j in range(i + 1, len(cats)):
            between_vals.append(mat[i, j])
    mean_w = np.mean(within_vals)
    mean_b = np.mean(between_vals)
    ax.text(0.5, -0.18,
            f"within: {mean_w:.3f}  |  between: {mean_b:.3f}  |  ratio: {mean_w/mean_b:.2f}",
            transform=ax.transAxes, ha="center", fontsize=8, style="italic")

    fig.tight_layout()
    fig.savefig(FIG_DIR / output_name)
    plt.close(fig)
    print(f"  → {FIG_DIR / output_name}")


# ── Supplementary Figure S1: 29×29 full heatmap ──────────────────────

def fig_full_29x29_heatmap(output_name: str = "fig_s1_full_heatmap.pdf"):
    """29×29 correlation heatmap with dendrogram."""
    corr_df = _load_csv("corr_matrix_29.csv")
    corr_df = corr_df.set_index(corr_df.columns[0])
    corr_df.index.name = None

    # Reorder by dendrogram
    with open(VAL_DIR / "dendrogram_order.json") as f:
        order = json.load(f)
    available = [d for d in order if d in corr_df.columns]
    mat = corr_df.loc[available, available].values

    # Build dendrogram
    dist = 1 - np.abs(mat)
    np.fill_diagonal(dist, 0)
    condensed = squareform(dist, checks=False)
    Z = linkage(condensed, method="ward")

    # Assign colours by category
    dim_to_cat = {}
    for cat, dims in TAXONOMY.items():
        for d in dims:
            dim_to_cat[d] = cat
    cat_colors = [CAT_COLORS.get(dim_to_cat.get(d, ""), "#888888") for d in available]

    fig = plt.figure(figsize=(10, 8))

    # Dendrogram (top)
    gs = fig.add_gridspec(2, 2, width_ratios=[0.12, 0.88], height_ratios=[0.15, 0.85],
                          hspace=0.02, wspace=0.02)
    ax_dendro = fig.add_subplot(gs[0, 1])
    dendro = dendrogram(Z, ax=ax_dendro, orientation="top", no_labels=True,
                        above_threshold_color="grey", color_threshold=0)
    ax_dendro.axis("off")

    # Heatmap
    ax_heat = fig.add_subplot(gs[1, 1])
    im = ax_heat.imshow(mat, cmap="RdBu_r", vmin=-0.8, vmax=0.8, aspect="auto")
    ax_heat.set_xticks([])
    ax_heat.set_yticks([])

    # Side colour bar (categories)
    ax_side = fig.add_subplot(gs[1, 0])
    n = len(available)
    cat_matrix = np.zeros((n, 1, 3))
    for i, d in enumerate(available):
        c_hex = CAT_COLORS.get(dim_to_cat.get(d, ""), "#888888")
        cat_matrix[i, 0] = matplotlib.colors.to_rgb(c_hex)
    ax_side.imshow(cat_matrix, aspect="auto")
    ax_side.set_xticks([])
    ax_side.set_yticks([])
    # Category labels on the side
    prev_cat = None
    for i, d in enumerate(available):
        cat = dim_to_cat.get(d, "")
        if cat != prev_cat:
            ax_side.text(-0.3, i, cat, ha="right", va="center",
                         fontsize=6, color=CAT_COLORS.get(cat, "grey"),
                         fontweight="bold")
            prev_cat = cat

    # Colour bar
    cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Pearson r", fontsize=8)

    fig.suptitle("29×29 LLM cognitive dimension correlation matrix", fontsize=11, y=0.98)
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

    print("\n[Figure 2c] 6×6 block heatmap")
    fig_block_heatmap("fig_2c_block_heatmap.pdf")

    print("\n[Figure S1] 29×29 full heatmap")
    fig_full_29x29_heatmap("fig_s1_full_heatmap.pdf")

    print("\n[Figure S2] ToM scatter + forest")
    fig_s2_tom("fig_s2_tom_combined.pdf")

    print(f"\nDone. {len(list(FIG_DIR.glob('*.pdf')))} figures → {FIG_DIR}")


if __name__ == "__main__":
    main()
