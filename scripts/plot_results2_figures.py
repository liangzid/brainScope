#!/usr/bin/env python3
"""Generate Results 2 figures for the BrainScope paper.

Produces two publication-quality PDFs:
- fig_2a_corpus_stats.pdf
  Panel a: source distribution donut.
  Panel b: word-count distribution by source.
  Panel c: annotation coverage donut (dimensions per category).
- fig_2_annotation_validation.pdf
  Panel a: LLM social_presence versus human social ratings (Miao2025).
  Panel b: per-narrative correlation forest plot with meta-analytic diamond.
  Panel c: six-category block correlation heatmap (convergent and
  discriminant validity).

Data sources (never mocked):
- ~/data_brainScope/benchmark_full/manifest.parquet
- ~/data_brainScope/validation/miao_scatter_data.csv
- ~/data_brainScope/validation/per_narrative_rs.csv
- ~/data_brainScope/validation/miao_correlations.csv
- ~/data_brainScope/validation/block_corr_matrix_6.csv

Usage:
    uv run python scripts/plot_results2_figures.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.colors import Normalize


# ── Config ───────────────────────────────────────────────────────────────

DATA_DIR = Path.home() / "data_brainScope"
BENCH_MANIFEST = DATA_DIR / "benchmark_full" / "manifest.parquet"
VAL_DIR = DATA_DIR / "validation"
FIG_DIR = Path.home() / "paper_brainScope" / "paper" / "figures"

CATEGORY_ORDER = ["Social", "ToM", "Emotion", "Moral", "Narrative", "Epistemic"]
CAT_COLORS = {
    "Social": "#D55E00",
    "ToM": "#0072B2",
    "Emotion": "#009E73",
    "Moral": "#CC79A7",
    "Narrative": "#E69F00",
    "Epistemic": "#56B4E9",
}
SOURCE_COLORS = {
    "Gutenberg": "#0072B2",
    "Fanfiction": "#E69F00",
    "Reddit": "#009E73",
}
NARRATIVE_COLORS = [
    "#1b9e77", "#d95f02", "#7570b3", "#e7298a",
    "#66a61e", "#e6ab02", "#a6761d", "#666666",
]

TAXONOMY: dict[str, list[str]] = {
    "Social": ["social_presence", "social_hierarchy", "conflict", "cooperation", "ingroup_outgroup"],
    "ToM": ["tom_overall", "tom_emotion", "tom_deception"],
    "Emotion": ["valence", "arousal", "fear", "anger", "joy", "sadness", "disgust", "surprise"],
    "Moral": ["care_harm", "fairness", "loyalty", "authority", "sanctity", "liberty"],
    "Narrative": ["narrative_complexity", "temporal_structure", "dialogue_ratio", "character_density", "causality"],
    "Epistemic": ["factual_density", "logical_reasoning", "uncertainty", "planning"],
}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "DejaVu Serif", "Times New Roman"],
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})


# ── Helpers ─────────────────────────────────────────────────────────────

def _panel_label(ax: plt.Axes, label: str) -> None:
    """Draw a bold panel label above the top-left corner of an axis."""
    ax.text(
        -0.15, 1.06, label, transform=ax.transAxes,
        fontsize=13, fontweight="bold", va="bottom", ha="left",
    )


def _donut(
    ax: plt.Axes,
    sizes: list[float],
    labels: list[str],
    colors: list[str],
    center_top: str,
    center_bottom: str,
    show_labels: bool = True,
) -> None:
    """Draw a donut chart with counts and percentages outside, or with the
    centre text only when a separate legend is used."""
    total = float(sum(sizes))
    wedges, _ = ax.pie(
        sizes,
        colors=colors,
        startangle=90,
        counterclock=False,
        wedgeprops=dict(width=0.38, edgecolor="white", linewidth=1.5),
    )
    if show_labels:
        for wedge, label, size in zip(wedges, labels, sizes):
            ang = np.deg2rad((wedge.theta1 + wedge.theta2) / 2.0)
            x = 1.38 * np.cos(ang)
            y = 1.38 * np.sin(ang)
            pct = size / total * 100.0
            ha = "left" if x >= 0 else "right"
            x = x + (0.06 if x >= 0 else -0.06)
            ax.text(
                x, y, f"{label}\n{size:,.0f} ({pct:.1f}%)",
                ha=ha, va="center", fontsize=7.5, color="#333333",
            )
    ax.text(
        0, 0.10, center_top, ha="center", va="center",
        fontsize=11, fontweight="bold", color="#222222",
    )
    ax.text(
        0, -0.10, center_bottom, ha="center", va="center",
        fontsize=8, color="#555555",
    )


# ── Corpus statistics figure ────────────────────────────────────────────

def plot_corpus_stats(output_name: str = "fig_2a_corpus_stats.pdf") -> None:
    """Plot source composition, length distribution, and annotation coverage."""
    manifest = pd.read_parquet(BENCH_MANIFEST)
    source_counts = manifest["source"].value_counts()
    source_map = {"gutenberg": "Gutenberg", "fanfiction": "Fanfiction", "reddit": "Reddit"}
    source_counts = source_counts.rename(index=source_map)

    category_sizes = [len(dims) for dims in TAXONOMY.values()]
    category_labels = [f"{cat}" for cat in CATEGORY_ORDER]

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 4.3))

    # Panel a: source distribution donut.
    ax = axes[0]
    order = ["Gutenberg", "Fanfiction", "Reddit"]
    sizes = [source_counts[src] for src in order]
    colors = [SOURCE_COLORS[src] for src in order]
    _donut(
        ax, sizes, order, colors,
        "9,388", "narrative units",
    )
    _panel_label(ax, "a")

    # Panel b: word-count distribution by source.
    ax = axes[1]
    bins = np.linspace(500, 2000, 41)
    for src in order:
        values = manifest.loc[manifest["source"].map(source_map) == src, "word_count"]
        ax.hist(
            values, bins=bins, density=True, histtype="stepfilled",
            alpha=0.45, color=SOURCE_COLORS[src], label=f"{src} (n={len(values):,})",
            edgecolor="white", linewidth=0.4,
        )
    mean_words = float(manifest["word_count"].mean())
    y_top = ax.get_ylim()[1] * 1.18
    ax.set_ylim(0, y_top)
    ax.axvline(mean_words, color="#222222", linewidth=1.2, linestyle="--")
    ax.annotate(
        f"mean = {mean_words:,.0f}",
        xy=(mean_words, y_top * 0.78),
        xytext=(mean_words - 165, y_top * 0.94),
        fontsize=7.5, color="#222222",
        arrowprops=dict(arrowstyle="-", color="#222222", linewidth=0.7),
    )
    ax.set_xlabel("Words per unit")
    ax.set_ylabel("Probability density")
    ax.set_xlim(480, 2020)
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.16),
        ncol=3, frameon=False, fontsize=6.5,
        handletextpad=0.4, columnspacing=1.2,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    _panel_label(ax, "b")

    # Panel c: annotation coverage donut.
    ax = axes[2]
    colors_cat = [CAT_COLORS[cat] for cat in CATEGORY_ORDER]
    total_dims = sum(category_sizes)
    _donut(
        ax, category_sizes, category_labels, colors_cat,
        "31", "cognitive dimensions",
        show_labels=False,
    )
    legend_labels = [
        f"{cat} ({size}, {size / total_dims * 100:.1f}%)"
        for cat, size in zip(CATEGORY_ORDER, category_sizes)
    ]
    ax.legend(
        [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors_cat],
        legend_labels,
        loc="upper center", bbox_to_anchor=(0.5, -0.10),
        ncol=3, frameon=False, fontsize=6.3, handlelength=1.0,
        handletextpad=0.4, columnspacing=1.0,
    )
    _panel_label(ax, "c")

    fig.tight_layout(w_pad=1.0)
    out_path = FIG_DIR / output_name
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  → {out_path}")


# ── Annotation validation figure ────────────────────────────────────────

def _load_validation_data() -> dict[str, pd.DataFrame]:
    """Load all validation CSVs into a dictionary keyed by short names."""
    return {
        "scatter": pd.read_csv(VAL_DIR / "miao_scatter_data.csv"),
        "per_narrative": pd.read_csv(VAL_DIR / "per_narrative_rs.csv"),
        "correlations": pd.read_csv(VAL_DIR / "miao_correlations.csv"),
        "block": pd.read_csv(VAL_DIR / "block_corr_matrix_6.csv", index_col=0),
    }


def _plot_scatter_panel(
    ax: plt.Axes,
    scatter_df: pd.DataFrame,
    corr_df: pd.DataFrame,
) -> None:
    """Plot LLM social_presence against human mean social ratings."""
    llm_dim = "social_presence"
    human_dim = "mean_social"
    narratives = sorted(scatter_df["narrative"].unique())
    rng = np.random.default_rng(0)

    for i, nar in enumerate(narratives):
        sub = scatter_df[scatter_df["narrative"] == nar]
        x_vals = sub[llm_dim].values + rng.uniform(-1.2, 1.2, size=len(sub))
        y_vals = sub[human_dim].values + rng.uniform(-1.2, 1.2, size=len(sub))
        ax.scatter(
            x_vals, y_vals,
            c=NARRATIVE_COLORS[i], s=30, edgecolors="white",
            linewidth=0.4, zorder=3, alpha=0.7,
            label=f"Narrative {int(nar)}",
        )

    mask = scatter_df[llm_dim].notna() & scatter_df[human_dim].notna()
    x, y = scatter_df.loc[mask, llm_dim].values, scatter_df.loc[mask, human_dim].values
    slope, intercept = np.polyfit(x, y, 1)
    xs = np.linspace(x.min() - 5, x.max() + 5, 100)
    ax.plot(xs, slope * xs + intercept, color="#222222", linewidth=1.2, zorder=2)
    ax.plot([0, 100], [0, 100], color="#999999", linewidth=0.7,
            linestyle=(0, (6, 4)), alpha=0.6, zorder=1)

    row = corr_df[(corr_df["dimension"] == llm_dim) & (corr_df["target"] == human_dim)]
    partial_r = row["partial_r"].values[0]
    raw_r = row["raw_r"].values[0]
    n = int(row["n"].values[0])

    ax.set_xlabel("LLM social presence")
    ax.set_ylabel("Human social rating")
    ax.set_xlim(-3, 103)
    ax.set_ylim(-3, 103)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(alpha=0.25, linewidth=0.5)
    ax.set_title(
        f"partial $r$ = {partial_r:+.3f}, raw $r$ = {raw_r:+.3f} ($n$ = {n})",
        fontsize=8, pad=5,
    )
    ax.legend(
        fontsize=5.8, loc="upper center", bbox_to_anchor=(0.5, -0.15),
        ncol=4, frameon=False, handletextpad=0.2, columnspacing=0.6,
        markerscale=1.4,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _plot_forest_panel(ax: plt.Axes, per_narrative_df: pd.DataFrame) -> None:
    """Plot per-narrative correlations with confidence intervals and meta diamond."""
    sub = per_narrative_df[
        (per_narrative_df["dimension"] == "social_presence")
        & (per_narrative_df["target"] == "mean_social")
    ]
    narratives = sorted(sub["narrative"].unique())
    y_positions = list(range(len(narratives), 0, -1))

    for i, nar in enumerate(narratives):
        row = sub[sub["narrative"] == nar].iloc[0]
        r_val, lo, hi = row["r"], row["ci_lower"], row["ci_upper"]
        ax.errorbar(
            r_val, y_positions[i], xerr=[[r_val - lo], [hi - r_val]],
            fmt="o", color=NARRATIVE_COLORS[i], capsize=4, markersize=6.5,
            elinewidth=1.6, markeredgewidth=0.7, markeredgecolor="white", zorder=3,
        )
        ax.text(
            1.03, y_positions[i], f"{r_val:+.3f}",
            va="center", fontsize=6.5, color="#444444",
            transform=ax.get_yaxis_transform(),
        )

    meta_r = sub["meta_r"].iloc[0]
    meta_p = sub["meta_p"].iloc[0]
    diamond_hw = 0.28
    diamond = Polygon(
        [
            (meta_r, 0),
            (meta_r + diamond_hw, 0.20),
            (meta_r, 0.40),
            (meta_r - diamond_hw, 0.20),
        ],
        facecolor="#333333", edgecolor="#111111", linewidth=0.8, zorder=5,
    )
    ax.add_patch(diamond)

    ax.axvline(0, color="#666666", linewidth=1.0, alpha=0.45, zorder=0)
    ax.grid(axis="x", alpha=0.2, linewidth=0.5)
    ax.set_yticks(y_positions)
    ax.set_yticklabels([f"Narrative {int(n)}" for n in narratives], fontsize=7)
    ax.set_xlabel("Pearson $r$")
    ax.set_xlim(-0.85, 1.45)
    ax.set_ylim(-0.8, len(narratives) + 0.55)
    p_str = "$p$ < 0.001" if meta_p < 0.001 else f"$p$ = {meta_p:.4f}"
    ax.set_title(
        f"Meta-analytic $r$ = {meta_r:+.3f}, {p_str}",
        fontsize=8, pad=5,
    )
    ax.text(
        1.06, len(narratives) + 0.35, "r",
        va="bottom", fontsize=6.5, color="#444444",
        transform=ax.get_yaxis_transform(),
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _plot_block_heatmap_panel(ax: plt.Axes, block_df: pd.DataFrame) -> None:
    """Plot the six-category block correlation matrix as an annotated heatmap."""
    mat = block_df.loc[CATEGORY_ORDER, CATEGORY_ORDER].values
    vmin, vmax = 0.22, 0.63
    norm = Normalize(vmin=vmin, vmax=vmax)
    im = ax.imshow(mat, cmap="Reds", norm=norm, aspect="auto")

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            value = mat[i, j]
            color = "white" if value > 0.48 else "#333333"
            fontweight = "bold" if i == j else "normal"
            ax.text(
                j, i, f"{value:.2f}", ha="center", va="center",
                fontsize=7.5, color=color, fontweight=fontweight,
            )

    ax.set_xticks(range(len(CATEGORY_ORDER)))
    ax.set_yticks(range(len(CATEGORY_ORDER)))
    ax.set_xticklabels(CATEGORY_ORDER, rotation=25, ha="right", fontsize=7.5)
    ax.set_yticklabels(CATEGORY_ORDER, fontsize=7.5)
    ax.tick_params(axis="x", pad=5)
    ax.tick_params(axis="y", pad=3)
    for tick, cat in zip(ax.get_xticklabels(), CATEGORY_ORDER):
        tick.set_color(CAT_COLORS[cat])
    for tick, cat in zip(ax.get_yticklabels(), CATEGORY_ORDER):
        tick.set_color(CAT_COLORS[cat])

    within = np.mean(np.diag(mat))
    between = (np.sum(mat) - np.sum(np.diag(mat))) / (mat.size - mat.shape[0])
    ax.set_title(
        f"within = {within:.2f}, between = {between:.2f}",
        fontsize=8, pad=6,
    )

    cbar = plt.colorbar(im, ax=ax, fraction=0.05, pad=0.08)
    cbar.set_label("Mean |Pearson r|", fontsize=8, labelpad=4)
    cbar.ax.tick_params(labelsize=7)


def plot_annotation_validation(output_name: str = "fig_2_annotation_validation.pdf") -> None:
    """Plot the three-panel annotation validation composite figure."""
    data = _load_validation_data()
    fig, axes = plt.subplots(
        1, 3, figsize=(11.0, 4.2),
        gridspec_kw={"width_ratios": [1.05, 0.90, 1.00]},
    )

    _plot_scatter_panel(axes[0], data["scatter"], data["correlations"])
    _panel_label(axes[0], "a")

    _plot_forest_panel(axes[1], data["per_narrative"])
    _panel_label(axes[1], "b")

    _plot_block_heatmap_panel(axes[2], data["block"])
    _panel_label(axes[2], "c")

    fig.tight_layout(w_pad=1.2)
    out_path = FIG_DIR / output_name
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  → {out_path}")


# ── Main ────────────────────────────────────────────────────────────────

def main() -> None:
    """Generate both Results 2 figures."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    print("Generating Results 2 figures...")
    plot_corpus_stats()
    plot_annotation_validation()
    print("Done.")


if __name__ == "__main__":
    main()
