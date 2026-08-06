#!/usr/bin/env python3
"""Generate Results 2 figures for the BrainScope paper.

Produces two publication-quality PDFs:
- fig_2a_corpus_stats.pdf
  Panel a: source distribution donut.
  Panel b: word-count distribution by source.
  Panel c: dominant-assignment share of all 31 cognitive dimensions.
- fig_2_annotation_validation.pdf
  Panel a: LLM social_presence versus human social ratings (Miao2025).
  Panel b: per-narrative correlation forest plot with meta-analytic diamond.
  Panel c: six-category block correlation heatmap (convergent and
  discriminant validity) with a permutation test p-value.

Data sources (never mocked):
- ~/data_brainScope/benchmark_full/manifest.parquet
- ~/data_brainScope/benchmark_full/manifest_classified.parquet
- ~/data_brainScope/validation/miao_scatter_data.csv
- ~/data_brainScope/validation/per_narrative_rs.csv
- ~/data_brainScope/validation/miao_correlations.csv
- ~/data_brainScope/validation/corr_matrix_29.csv
- ~/data_brainScope/validation/block_corr_matrix_6.csv

Usage:
    uv run python scripts/plot_results2_figures.py
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import Polygon, Rectangle
from matplotlib.colors import Normalize


# ── Config ───────────────────────────────────────────────────────────────

DATA_DIR = Path.home() / "data_brainScope"
BENCH_MANIFEST = DATA_DIR / "benchmark_full" / "manifest.parquet"
BENCH_CLASSIFIED = DATA_DIR / "benchmark_full" / "manifest_classified.parquet"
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
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})


# ── Helpers ─────────────────────────────────────────────────────────────

def _panel_label(ax: plt.Axes, label: str) -> None:
    """Draw a bold panel label above the top-left corner of an axis."""
    ax.text(
        -0.17, 1.10, label, transform=ax.transAxes,
        fontsize=13, fontweight="bold", va="bottom", ha="left",
    )


def _report_axes(fig: plt.Figure, name: str) -> None:
    """Print the axes boxes so the shared baseline can be verified."""
    for i, ax in enumerate(fig.axes[:3]):
        x0, y0, width, height = ax.get_position().bounds
        print(
            f"  {name} panel {chr(97 + i)}: "
            f"x0 = {x0:.3f}, y0 = {y0:.3f}, width = {width:.3f}, height = {height:.3f}"
        )


def _donut(
    ax: plt.Axes,
    sizes: list[float],
    colors: list[str],
    center_top: str,
    center_bottom: str,
) -> None:
    """Draw a clean donut with centre text and no external labels.

    REVIEW: pie charts are drawn with equal aspect, which would normally
    shrink the axes box and break the shared baseline with neighbouring
    panels. Setting adjustable='datalim' keeps the axes box full-height
    while preserving circular wedges.
    """
    wedges, _ = ax.pie(
        sizes,
        colors=colors,
        startangle=90,
        counterclock=False,
        wedgeprops=dict(width=0.36, edgecolor="white", linewidth=1.8),
    )
    ax.set_adjustable("datalim")
    ax.set_xlim(-1.02, 1.02)
    ax.set_ylim(-1.08, 1.08)
    ax.set_autoscale_on(False)
    total = float(sum(sizes))
    for wedge, size in zip(wedges, sizes):
        pct = size / total * 100.0
        ang = np.deg2rad((wedge.theta1 + wedge.theta2) / 2.0)
        if pct >= 8.0:
            x = 0.78 * np.cos(ang)
            y = 0.78 * np.sin(ang)
            ax.text(
                x, y, f"{pct:.0f}%",
                ha="center", va="center", fontsize=8,
                color="white", fontweight="bold",
            )
        else:
            x_end = 1.38 * np.cos(ang)
            y_end = 1.38 * np.sin(ang)
            ax.plot(
                [1.04 * np.cos(ang), 1.18 * np.cos(ang)],
                [1.04 * np.sin(ang), 1.18 * np.sin(ang)],
                color="#999999", linewidth=0.7,
            )
            ax.text(
                x_end, y_end, f"{pct:.1f}%",
                ha="center", va="center", fontsize=7.5, color="#444444",
            )
    ax.text(
        0, 0.08, center_top, ha="center", va="center",
        fontsize=12, fontweight="bold", color="#222222",
    )
    ax.text(
        0, -0.12, center_bottom, ha="center", va="center",
        fontsize=8, color="#666666",
    )


def _block_difference(labels: np.ndarray, mat: np.ndarray, pairs: np.ndarray) -> float:
    """Return mean within-category |r| minus mean between-category |r|.

    The block statistic mirrors the 6 by 6 block heatmap: each cell is the
    mean |r| of the dimension pairs in that category pair, and the reported
    within and between values are the means of the diagonal and off-diagonal
    cells respectively.
    """
    cat_idx = np.array([CATEGORY_ORDER.index(label) for label in labels])
    sums = np.zeros((6, 6))
    counts = np.zeros((6, 6))
    a = cat_idx[pairs[:, 0]]
    b = cat_idx[pairs[:, 1]]
    np.add.at(sums, (a, b), mat[pairs[:, 0], pairs[:, 1]])
    np.add.at(counts, (a, b), 1)
    block = (sums + sums.T) / np.maximum(counts + counts.T, 1)
    within = np.trace(block) / 6
    between = (block.sum() - np.trace(block)) / 30
    return within - between


def _block_permutation_p(
    mat: np.ndarray,
    labels: np.ndarray,
    n_permutations: int = 30000,
    seed: int = 321,
) -> float:
    """One-sided permutation p-value for the within versus between difference.

    REVIEW: the null distribution shuffles the category labels of the 31
    dimensions while preserving the six category sizes. The p-value is the
    fraction of permutations whose block difference reaches the observed
    value, with a fixed seed for reproducibility.
    """
    rng = np.random.default_rng(seed)
    pairs = np.array(list(combinations(range(len(labels)), 2)))
    observed = _block_difference(labels, mat, pairs)
    diffs = np.empty(n_permutations)
    for k in range(n_permutations):
        diffs[k] = _block_difference(rng.permutation(labels), mat, pairs)
    return (np.sum(diffs >= observed) + 1) / (n_permutations + 1)


# ── Corpus statistics figure ────────────────────────────────────────────

def plot_corpus_stats(output_name: str = "fig_2a_corpus_stats.pdf") -> None:
    """Plot source composition, length distribution, and 31-dimension shares."""
    manifest = pd.read_parquet(BENCH_MANIFEST)
    classified = pd.read_parquet(BENCH_CLASSIFIED)
    source_map = {"gutenberg": "Gutenberg", "fanfiction": "Fanfiction", "reddit": "Reddit"}
    source_counts = manifest["source"].map(source_map).value_counts()

    fig, axes = plt.subplots(
        1, 3, figsize=(11.2, 4.4),
        gridspec_kw={"width_ratios": [0.95, 1.05, 1.45]},
    )

    # Panel a: source distribution donut.
    order = ["Gutenberg", "Fanfiction", "Reddit"]
    sizes = [source_counts[src] for src in order]
    colors = [SOURCE_COLORS[src] for src in order]
    _donut(axes[0], sizes, colors, "9,388", "narrative units")
    _panel_label(axes[0], "a")

    # Panel b: word-count distribution by source.
    ax = axes[1]
    bins = np.linspace(500, 2000, 41)
    for src in order:
        values = manifest.loc[manifest["source"].map(source_map) == src, "word_count"]
        ax.hist(
            values, bins=bins, density=True, histtype="stepfilled",
            alpha=0.5, color=SOURCE_COLORS[src],
            edgecolor="white", linewidth=0.4,
        )
    mean_words = float(manifest["word_count"].mean())
    y_top = ax.get_ylim()[1] * 1.16
    ax.set_ylim(0, y_top)
    ax.axvline(mean_words, color="#333333", linewidth=1.2, linestyle="--")
    ax.annotate(
        f"mean = {mean_words:,.0f}",
        xy=(mean_words, y_top * 0.70),
        xytext=(mean_words - 170, y_top * 0.96),
        fontsize=7.5, color="#333333",
        arrowprops=dict(arrowstyle="-", color="#333333", linewidth=0.7),
    )
    ax.set_xlabel("Words per unit")
    ax.set_ylabel("Probability density")
    ax.set_xlim(480, 2020)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    _panel_label(ax, "b")

    # Panel c: dominant-assignment share of all 31 dimensions.
    ax = axes[2]
    column_map = {
        "Social": "social_cognition_dominant",
        "ToM": "theory_of_mind_dominant",
        "Emotion": "emotion_dominant",
        "Moral": "moral_judgment_dominant",
        "Narrative": "narrative_structure_dominant",
        "Epistemic": "epistemic_dominant",
    }
    rows = []
    for cat, column in column_map.items():
        shares = classified[column].value_counts(normalize=True)
        for dim in TAXONOMY[cat]:
            rows.append((cat, dim, float(shares.get(dim, 0.0))))
    share_df = pd.DataFrame(rows, columns=["category", "dimension", "share"])
    share_df = (
        share_df.assign(rank=lambda d: d.groupby("category")["share"].rank(ascending=False))
        .sort_values(["category", "rank"], ascending=[True, True])
        .reset_index(drop=True)
    )
    # Add a small vertical gap between category blocks so the six groups
    # remain visually separated without extra grid lines.
    y_positions = []
    cursor = len(share_df)
    for _, block in share_df.groupby("category", sort=False):
        size = len(block)
        y_positions.extend(cursor - np.arange(size))
        cursor -= size + 0.45
    y_positions = np.asarray(y_positions, dtype=float)
    for y, (_, row) in zip(y_positions, share_df.iterrows()):
        ax.barh(
            y, row["share"], height=0.72,
            color=CAT_COLORS[row["category"]],
            edgecolor="white", linewidth=0.4,
        )
        label_x = max(row["share"] + 0.008, 0.045)
        ax.text(
            label_x, y, f"{row['share'] * 100:.0f}%",
            va="center", fontsize=6.0, color="#444444",
        )
    ax.set_yticks(y_positions)
    ax.set_yticklabels(share_df["dimension"], fontsize=6.2)
    ax.set_xlim(0, 0.90)
    ax.set_ylim(-1.0, max(y_positions) + 0.8)
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.xaxis.grid(True, alpha=0.2, linewidth=0.5)
    ax.set_xlabel("Share of dominant assignments", labelpad=4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    _panel_label(ax, "c")

    # Shared bottom legends keep all three panels on the same baseline.
    source_handles = [Rectangle((0, 0), 1, 1, color=SOURCE_COLORS[src]) for src in order]
    source_labels = [f"{src} ({source_counts[src]:,})" for src in order]
    category_handles = [Rectangle((0, 0), 1, 1, color=CAT_COLORS[cat]) for cat in CATEGORY_ORDER]
    category_labels = [f"{cat} ({len(TAXONOMY[cat])} dims)" for cat in CATEGORY_ORDER]
    fig.legend(
        source_handles, source_labels,
        loc="lower center", bbox_to_anchor=(0.5, -0.04),
        ncol=3, frameon=False, fontsize=6.5,
        handlelength=1.0, handletextpad=0.4, columnspacing=1.0,
    )
    fig.legend(
        category_handles, category_labels,
        loc="lower center", bbox_to_anchor=(0.5, -0.12),
        ncol=6, frameon=False, fontsize=6.5,
        handlelength=1.0, handletextpad=0.4, columnspacing=0.8,
    )

    fig.tight_layout(w_pad=1.0)
    _report_axes(fig, "corpus")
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
        "corr_matrix": pd.read_csv(VAL_DIR / "corr_matrix_29.csv"),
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
    ax.set_title("LLM versus human social ratings", fontsize=8.5, pad=5)
    ax.text(
        0.5, -0.26,
        f"partial $r$ = {partial_r:+.3f}, raw $r$ = {raw_r:+.3f}, $n$ = {n}",
        transform=ax.transAxes, ha="center", va="top",
        fontsize=7, color="#555555",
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
            1.04, y_positions[i], f"{r_val:+.3f}",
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
    ax.set_xlabel("Pearson $r$", labelpad=6)
    ax.set_xlim(-0.85, 1.45)
    ax.set_ylim(-0.8, len(narratives) + 0.55)
    p_str = "$p$ < 0.001" if meta_p < 0.001 else f"$p$ = {meta_p:.4f}"
    ax.set_title("Per-narrative agreement", fontsize=8.5, pad=5)
    ax.text(
        0.5, -0.26,
        f"meta $r$ = {meta_r:+.3f}, {p_str}",
        transform=ax.transAxes, ha="center", va="top",
        fontsize=7, color="#555555",
    )
    ax.text(
        1.05, len(narratives) + 0.30, "r",
        va="bottom", fontsize=6.5, color="#444444",
        transform=ax.get_yaxis_transform(),
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _plot_block_heatmap_panel(ax: plt.Axes, block_df: pd.DataFrame, corr_df: pd.DataFrame) -> None:
    """Plot the six-category block correlation matrix with a permutation p-value."""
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
                fontsize=8, color=color, fontweight=fontweight,
            )

    ax.set_xticks(range(len(CATEGORY_ORDER)))
    ax.set_yticks(range(len(CATEGORY_ORDER)))
    ax.set_xticklabels(CATEGORY_ORDER, rotation=25, ha="right", fontsize=7.5)
    ax.set_yticklabels(CATEGORY_ORDER, fontsize=7.5)
    ax.tick_params(axis="x", pad=5)
    ax.tick_params(axis="y", pad=6)
    for tick, cat in zip(ax.get_xticklabels(), CATEGORY_ORDER):
        tick.set_color(CAT_COLORS[cat])
    for tick, cat in zip(ax.get_yticklabels(), CATEGORY_ORDER):
        tick.set_color(CAT_COLORS[cat])

    within = np.mean(np.diag(mat))
    between = (np.sum(mat) - np.sum(np.diag(mat))) / (mat.size - mat.shape[0])

    # Permutation test on the full 31 by 31 correlation matrix.
    corr_matrix = corr_df.set_index(corr_df.columns[0])
    dims = [d for d in corr_matrix.columns if d in dim2cat()]
    full_mat = np.abs(corr_matrix.loc[dims, dims].values)
    labels = np.array([dim2cat()[d] for d in dims])
    p_value = _block_permutation_p(full_mat, labels)

    ax.set_title("Convergent and discriminant validity", fontsize=8.5, pad=5)
    ax.text(
        0.5, -0.28,
        f"within = {within:.2f}, between = {between:.2f}, permutation $p$ = {p_value:.3f}",
        transform=ax.transAxes, ha="center", va="top",
        fontsize=7, color="#555555",
    )
    print(
        f"  Block validity: within = {within:.4f}, between = {between:.4f}, "
        f"permutation p = {p_value:.4f}"
    )

    cbar = plt.colorbar(im, ax=ax, fraction=0.05, pad=0.12)
    cbar.set_label("Mean |Pearson r|", fontsize=9, labelpad=4)
    cbar.ax.tick_params(labelsize=7)


def dim2cat() -> dict[str, str]:
    """Return the dimension to category mapping."""
    return {dim: cat for cat, dims in TAXONOMY.items() for dim in dims}


def plot_annotation_validation(output_name: str = "fig_2_annotation_validation.pdf") -> None:
    """Plot the three-panel annotation validation composite figure."""
    data = _load_validation_data()
    fig, axes = plt.subplots(
        1, 3, figsize=(11.2, 4.7),
        gridspec_kw={"width_ratios": [1.05, 0.90, 1.10]},
    )

    _plot_scatter_panel(axes[0], data["scatter"], data["correlations"])
    _panel_label(axes[0], "a")

    _plot_forest_panel(axes[1], data["per_narrative"])
    _panel_label(axes[1], "b")

    _plot_block_heatmap_panel(axes[2], data["block"], data["corr_matrix"])
    _panel_label(axes[2], "c")

    narrative_handles = [
        Rectangle((0, 0), 1, 1, color=NARRATIVE_COLORS[i])
        for i in range(8)
    ]
    fig.legend(
        narrative_handles,
        [f"Narrative {i + 1}" for i in range(8)],
        loc="lower center", bbox_to_anchor=(0.5, -0.03),
        ncol=8, frameon=False, fontsize=6.3,
        handlelength=1.0, handletextpad=0.4, columnspacing=1.0,
    )

    fig.tight_layout(w_pad=1.2)
    _report_axes(fig, "validation")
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
