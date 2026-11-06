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
from matplotlib.lines import Line2D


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
    "Gutenberg": "#4477AA",
    "Fanfiction": "#EE6677",
    "Reddit": "#228833",
}
NARRATIVE_COLORS = [
    "#1b9e77", "#d95f02", "#7570b3", "#e7298a",
    "#66a61e", "#e6ab02", "#a6761d", "#666666",
]
NARRATIVE_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]

TAXONOMY: dict[str, list[str]] = {
    "Social": ["social_presence", "social_hierarchy", "conflict", "cooperation", "ingroup_outgroup"],
    "ToM": ["tom_overall", "tom_emotion", "tom_deception"],
    "Emotion": ["valence", "arousal", "fear", "anger", "joy", "sadness", "disgust", "surprise"],
    "Moral": ["care_harm", "fairness", "loyalty", "authority", "sanctity", "liberty"],
    "Narrative": ["narrative_complexity", "temporal_structure", "dialogue_ratio", "character_density", "causality"],
    "Epistemic": ["factual_density", "logical_reasoning", "uncertainty", "planning"],
}

CUSTOM_RCPARAMS = {
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "DejaVu Serif", "Times New Roman"],
    "font.size": 10.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 11,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
}
plt.rcParams.update(CUSTOM_RCPARAMS)


# ── Helpers ─────────────────────────────────────────────────────────────

def _panel_label(ax: plt.Axes, label: str, y_offset: float = 0.015) -> None:
    """Draw a bold panel label above the top-left corner of an axis."""
    fig = ax.figure
    pos = ax.get_position()
    fig.text(
        pos.x0 - 0.008, pos.y1 + y_offset, label,
        ha="right", va="bottom", fontsize=10, fontweight="bold",
    )


def _report_axes(fig: plt.Figure, name: str) -> None:
    """Print the axes boxes so the shared baseline can be verified."""
    for i, ax in enumerate(fig.axes):
        x0, y0, width, height = ax.get_position().bounds
        print(
            f"  {name} panel {chr(97 + i)}: "
            f"x0 = {x0:.3f}, y0 = {y0:.3f}, width = {width:.3f}, height = {height:.3f}"
        )


def _mini_donut(
    ax: plt.Axes,
    center: tuple[float, float],
    radius: float,
    sizes: list[float],
    colors: list[str],
    labels: list[str],
    center_top: str,
    center_bottom: str,
    fontsize: float = 6.5,
) -> None:
    """Draw a small donut with outside callout labels at a given centre.

    Every slice receives a leader line and an outside label, which keeps the
    wedges clean and avoids text overflow inside narrow slices. The caller is
    responsible for setting the equal-aspect data limits.
    """
    cx, cy = center
    total = float(sum(sizes))
    wedges, _ = ax.pie(
        sizes,
        colors=colors,
        center=center,
        radius=radius,
        startangle=90,
        counterclock=False,
        wedgeprops=dict(width=radius * 0.46, edgecolor="white", linewidth=1.6),
    )
    for wedge, size, label in zip(wedges, sizes, labels):
        pct = size / total * 100.0
        ang = np.deg2rad((wedge.theta1 + wedge.theta2) / 2.0)
        label_fontsize = fontsize * (0.85 if pct < 5.0 else 1.0)
        label_radius = 1.52 if pct < 5.0 else 1.42
        x_end = cx + radius * label_radius * np.cos(ang)
        y_end = cy + radius * label_radius * np.sin(ang)
        ax.plot(
            [cx + radius * 1.02 * np.cos(ang), cx + radius * 1.18 * np.cos(ang)],
            [cy + radius * 1.02 * np.sin(ang), cy + radius * 1.14 * np.sin(ang)],
            color="#999999", linewidth=0.7,
        )
        label_text = (
            f"{label} {size:,.0f} ({pct:.1f}%)"
            if pct < 5.0
            else f"{label}\n{size:,.0f} ({pct:.1f}%)"
        )
        ax.text(
            x_end, y_end, label_text,
            ha="center", va="center", fontsize=label_fontsize, color="#333333",
        )
    ax.text(
        cx, cy + radius * 0.06, center_top, ha="center", va="center",
        fontsize=9.5, fontweight="bold", color="#222222",
    )
    ax.text(
        cx, cy - radius * 0.08, center_bottom, ha="center", va="center",
        fontsize=7.5, fontweight="bold", color="#222222",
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

def _draw_share_bars(
    ax: plt.Axes,
    share_df: pd.DataFrame,
    categories: list[str],
    pad_rows: int = 0,
    mirror: bool = False,
) -> None:
    """Draw horizontal bars for the dominant-assignment share of dimensions.

    Dimensions are ordered by category and then by descending share, with a
    small gap between category blocks. Value labels sit at the bar tips.
    """
    blocks = []
    for cat in categories:
        block = share_df[share_df["category"] == cat].sort_values("share", ascending=False)
        blocks.append(block)
    sub = pd.concat(blocks, ignore_index=True)

    y_positions = []
    cursor = len(sub)
    for cat in categories:
        size = int((sub["category"] == cat).sum())
        y_positions.extend(cursor - np.arange(size))
        cursor -= size + 0.6
    y_positions = np.asarray(y_positions, dtype=float)

    for y, (_, row) in zip(y_positions, sub.iterrows()):
        ax.barh(
            y, row["share"], height=0.48,
            color=CAT_COLORS[row["category"]],
            edgecolor="white", linewidth=0.4,
        )
        if mirror:
            label_x = min(row["share"] + 0.012, 0.97)
        else:
            label_x = max(row["share"] + 0.012, 0.06)
        ax.text(
            label_x, y, f"{row['share'] * 100:.0f}%",
            va="center", ha="right" if mirror else "left",
            fontsize=7.2, color="#333333",
            fontweight="bold",
        )
    ax.set_yticks(y_positions)
    display_names = sub["dimension"].str.replace("_", " ").str.title()
    display_names = display_names.str.replace(r"^Tom ", "ToM ", regex=True)
    ax.set_yticklabels(display_names, fontsize=6.5)
    ax.set_xlim(0, 1.00)
    ax.set_ylim(-0.8 - pad_rows, max(y_positions) + 0.6)
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.xaxis.grid(True, alpha=0.15, linewidth=0.5)
    ax.tick_params(axis="x", labelsize=7.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if mirror:
        # REVIEW: invert AFTER set_xlim, otherwise set_xlim(0, 1) resets the
        # axis direction and the left chart silently falls back to left-aligned.
        ax.invert_xaxis()


def plot_corpus_stats(output_name: str = "fig_2a_corpus_stats.pdf") -> None:
    """Plot corpus composition, length distribution, and 31-dimension shares.

    Layout: panels a and b on the first row, panel c on the second row as two
    side-by-side bar panels. The native width is close to the journal text
    width so that fonts remain readable after scaling.
    """
    manifest = pd.read_parquet(BENCH_MANIFEST)
    classified = pd.read_parquet(BENCH_CLASSIFIED)
    source_map = {"gutenberg": "Gutenberg", "fanfiction": "Fanfiction", "reddit": "Reddit"}
    source_counts = manifest["source"].map(source_map).value_counts()

    fig = plt.figure(figsize=(5.4, 6.0))
    outer = fig.add_gridspec(2, 1, height_ratios=[0.95, 1.60], hspace=0.35)
    top = outer[0].subgridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.25)
    bottom = outer[1].subgridspec(1, 2, width_ratios=[1.0, 1.0], wspace=1.75)

    # Panel a: large source distribution donut with direct labels.
    ax = fig.add_subplot(top[0, 0])
    order = ["Gutenberg", "Fanfiction", "Reddit"]
    sizes = [source_counts[src] for src in order]
    colors = [SOURCE_COLORS[src] for src in order]
    _mini_donut(
        ax, (0.0, 0.02), 0.85, sizes, colors, order,
        "9,388", "units", fontsize=6.5,
    )
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlim(-1.55, 1.55)
    ax.set_ylim(-1.30, 1.40)
    ax.set_autoscale_on(False)

    # Panel b: word-count distribution by source.
    ax = fig.add_subplot(top[0, 1])
    bins = np.linspace(500, 2000, 41)
    for src in order:
        values = manifest.loc[manifest["source"].map(source_map) == src, "word_count"]
        ax.hist(
            values, bins=bins, density=True, histtype="stepfilled",
            alpha=0.5, color=SOURCE_COLORS[src],
            edgecolor="white", linewidth=0.4,
        )
    mean_words = float(manifest["word_count"].mean())
    y_top = ax.get_ylim()[1] * 1.24
    ax.set_ylim(0, y_top)
    ax.axvline(mean_words, color="#333333", linewidth=1.2, linestyle="--", zorder=4)
    ax.text(
        0.5, 1.01, f"mean = {mean_words:,.0f}",
        transform=ax.transAxes, ha="center", va="bottom",
        fontsize=7.5, color="#222222", fontweight="bold",
    )
    ax.set_xlabel("Words per unit", fontsize=6.5, labelpad=4)
    ax.set_ylabel("Density", fontsize=6.5)
    ax.set_xlim(480, 2040)
    ax.set_xticks([500, 1000, 1500, 2000])
    ax.tick_params(labelsize=6.0)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.3f}"))
    source_legend_handles = [Rectangle((0, 0), 1, 1, color=SOURCE_COLORS[src]) for src in order]
    ax.legend(
        source_legend_handles, order,
        loc="upper left", bbox_to_anchor=(0.02, 0.98),
        frameon=False, fontsize=5.5,
        handlelength=1.0, handletextpad=0.4,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel c: dominant-assignment share of all 31 dimensions, split into
    # two side-by-side bar panels so that every row stays readable.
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

    ax_c1 = fig.add_subplot(bottom[0, 0])
    ax_c2 = fig.add_subplot(bottom[0, 1])
    _draw_share_bars(ax_c1, share_df, ["Social", "ToM", "Emotion"], mirror=True)
    _draw_share_bars(ax_c2, share_df, ["Moral", "Narrative", "Epistemic"], pad_rows=1)
    # Move the y axis and y labels of the left bar chart to its right side,
    # so the two sub-panels face each other symmetrically.
    ax_c1.yaxis.tick_right()
    ax_c1.yaxis.set_label_position("right")
    ax_c1.spines["left"].set_visible(False)
    ax_c1.spines["right"].set_visible(True)
    ax_c1.set_title("Social, ToM and Emotion", fontsize=7.5, fontweight="bold", pad=8)
    ax_c2.set_title("Moral, Narrative and Epistemic", fontsize=7.5, fontweight="bold", pad=8)
    fig.text(0.5, 0.130, "Share of dominant assignments", ha="center", fontsize=6.8)

    # Shared bottom legends for source and category colour mappings.
    source_handles = [Rectangle((0, 0), 1, 1, color=SOURCE_COLORS[src]) for src in order]
    fig.legend(
        source_handles, order,
        loc="lower center", bbox_to_anchor=(0.5, 0.085),
        ncol=3, frameon=False, fontsize=7,
        handlelength=1.0, handletextpad=0.4, columnspacing=1.0,
    )
    category_handles = [Rectangle((0, 0), 1, 1, color=CAT_COLORS[cat]) for cat in CATEGORY_ORDER]
    category_labels = [f"{cat} ({len(TAXONOMY[cat])})" for cat in CATEGORY_ORDER]
    fig.legend(
        category_handles, category_labels,
        loc="lower center", bbox_to_anchor=(0.5, 0.035),
        ncol=6, frameon=False, fontsize=7,
        handlelength=1.0, handletextpad=0.4, columnspacing=0.8,
    )

    fig.subplots_adjust(left=0.10, right=0.97, top=0.94, bottom=0.17)
    fig.text(
        0.055, fig.axes[0].get_position().y1 + 0.015, "a",
        ha="left", va="bottom", fontsize=10, fontweight="bold",
    )
    _panel_label(fig.axes[1], "b")
    fig.text(
        0.055, fig.axes[2].get_position().y1 + 0.015, "c",
        ha="left", va="bottom", fontsize=10, fontweight="bold",
    )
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
        x_vals = sub[llm_dim].values + rng.uniform(-2.0, 2.0, size=len(sub))
        y_vals = sub[human_dim].values + rng.uniform(-2.0, 2.0, size=len(sub))
        ax.scatter(
            x_vals, y_vals,
            c=NARRATIVE_COLORS[i], s=42, marker=NARRATIVE_MARKERS[i],
            edgecolors="white", linewidth=0.4, zorder=3, alpha=0.75,
        )

    mask = scatter_df[llm_dim].notna() & scatter_df[human_dim].notna()
    x, y = scatter_df.loc[mask, llm_dim].values, scatter_df.loc[mask, human_dim].values
    slope, intercept = np.polyfit(x, y, 1)
    xs = np.linspace(x.min() - 5, x.max() + 5, 100)
    ax.plot(xs, slope * xs + intercept, color="#111111", linewidth=1.6, zorder=2)

    row = corr_df[(corr_df["dimension"] == llm_dim) & (corr_df["target"] == human_dim)]
    partial_r = row["partial_r"].values[0]
    raw_r = row["raw_r"].values[0]
    n = int(row["n"].values[0])

    ax.set_xlabel("LLM social presence", labelpad=8)
    ax.set_ylabel("Human mean rating")
    ax.set_xlim(-3, 103)
    ax.set_ylim(-3, 103)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(alpha=0.15, linewidth=0.5)
    ax.set_title("LLM versus human social ratings", fontsize=10.5, pad=6)
    ax.text(
        0.02, 0.94,
        f"partial $r$ = {partial_r:+.3f}\nraw $r$ = {raw_r:+.3f}\n$n$ = {n}",
        transform=ax.transAxes, ha="left", va="top",
        fontsize=8.5, color="#333333", linespacing=1.45,
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cccccc",
                  alpha=0.95, lw=0.6),
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _plot_forest_panel(ax: plt.Axes, per_narrative_df: pd.DataFrame) -> None:
    """Plot per-narrative correlations with confidence intervals and meta diamond."""
    sub = per_narrative_df[
        (per_narrative_df["dimension"] == "social_presence")
        & (per_narrative_df["target"] == "mean_social")
    ]
    narratives = sorted(
        sub["narrative"].unique(),
        key=lambda n: -float(sub.loc[sub["narrative"] == n, "r"].iloc[0]),
    )
    y_positions = list(range(len(narratives), 0, -1))

    for i, nar in enumerate(narratives):
        nar_idx = int(nar) - 1
        row = sub[sub["narrative"] == nar].iloc[0]
        r_val, lo, hi = row["r"], row["ci_lower"], row["ci_upper"]
        ax.errorbar(
            r_val, y_positions[i], xerr=[[r_val - lo], [hi - r_val]],
            fmt="none", marker=NARRATIVE_MARKERS[nar_idx],
            color=NARRATIVE_COLORS[nar_idx], capsize=3, markersize=6.5,
            elinewidth=1.5, markeredgewidth=0.7, markeredgecolor="white", zorder=3,
        )
        ax.text(
            # REVIEW: use ax.transData (live limits), not ax.get_yaxis_transform(),
            # which caches a stale data transform after set_xlim and shifted labels.
            1.26, y_positions[i], f"{r_val:.3f}",
            va="center", fontsize=8, color="#444444",
            transform=ax.transData,
        )

    meta_r = sub["meta_r"].iloc[0]
    meta_p = sub["meta_p"].iloc[0]
    diamond_hw = 0.14
    diamond = Polygon(
        [
            (meta_r, 0),
            (meta_r + diamond_hw, 0.16),
            (meta_r, 0.40),
            (meta_r - diamond_hw, 0.16),
        ],
        facecolor="#333333", edgecolor="#111111", linewidth=0.8, zorder=5,
    )
    ax.add_patch(diamond)
    ax.text(
        meta_r + 0.22, 0.16, f"summary $r$ = {meta_r:.3f}",
        fontsize=7.5, color="#444444", va="center", ha="left",
    )

    ax.axvline(0.8, color="#dddddd", linewidth=0.5, zorder=0)
    ax.axvline(0, color="#222222", linewidth=1.1, alpha=0.65, zorder=0)
    ax.grid(axis="x", alpha=0.18, linewidth=0.5)
    ax.set_yticks(y_positions)
    ax.set_yticklabels([f"N. {int(n)}" for n in narratives], fontsize=8.5)
    ax.set_xticks([-0.5, 0.0, 0.5, 1.0])
    ax.tick_params(axis="x", labelsize=8.5)
    ax.set_xlabel("Pearson $r$", labelpad=8)
    ax.set_xlim(-0.60, 1.65)
    ax.set_ylim(-1.0, len(narratives) + 0.55)
    p_str = "$p$ < 0.001" if meta_p < 0.001 else f"$p$ = {meta_p:.4f}"
    ax.set_title("Per-narrative agreement (n = 9 each)", fontsize=10.5, pad=6)
    ax.text(
        0.5, -0.24,
        f"meta $r$ = {meta_r:+.3f}, {p_str}",
        transform=ax.transAxes, ha="center", va="top",
        fontsize=9.5, color="#444444",
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _plot_block_heatmap_panel(ax: plt.Axes, block_df: pd.DataFrame, corr_df: pd.DataFrame) -> None:
    """Plot the six-category block correlation matrix with a permutation p-value."""
    mat = block_df.loc[CATEGORY_ORDER, CATEGORY_ORDER].values
    vmin, vmax = 0.20, 0.68
    norm = Normalize(vmin=vmin, vmax=vmax)
    im = ax.imshow(mat, cmap="Reds", norm=norm, aspect="auto")

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            value = mat[i, j]
            color = "white" if value > 0.48 else "#1a1a1a"
            fontweight = "bold" if i == j else "normal"
            ax.text(
                j, i, f"{value:.2f}", ha="center", va="center",
                fontsize=10, color=color, fontweight=fontweight,
            )

    ax.set_xticks(range(len(CATEGORY_ORDER)))
    ax.set_yticks(range(len(CATEGORY_ORDER)))
    ax.set_xticklabels(CATEGORY_ORDER, rotation=50, ha="right", fontsize=7.5)
    # Symmetric matrix: row and column categories are identical, so only the
    # bottom labels are kept. This frees width for panels a and b.
    ax.set_yticklabels([])
    ax.tick_params(axis="x", pad=8)
    ax.tick_params(axis="y", length=0)
    for tick, cat in zip(ax.get_xticklabels(), CATEGORY_ORDER):
        tick.set_color(CAT_COLORS[cat])
    for tick, cat in zip(ax.get_yticklabels(), CATEGORY_ORDER):
        tick.set_color(CAT_COLORS[cat])

    # Thin white lines between cells make the 6x6 blocks easier to read.
    ax.set_xticks(np.arange(-0.5, len(CATEGORY_ORDER), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(CATEGORY_ORDER), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)

    within = np.mean(np.diag(mat))
    between = (np.sum(mat) - np.sum(np.diag(mat))) / (mat.size - mat.shape[0])

    # Permutation test on the full 31 by 31 correlation matrix.
    corr_matrix = corr_df.set_index(corr_df.columns[0])
    dims = [d for d in corr_matrix.columns if d in dim2cat()]
    full_mat = np.abs(corr_matrix.loc[dims, dims].values)
    labels = np.array([dim2cat()[d] for d in dims])
    p_value = _block_permutation_p(full_mat, labels)

    ax.set_title("Convergent and discriminant validity", fontsize=10.5, pad=6)
    ax.text(
        0.5, -0.26,
        f"within = {within:.2f}, between = {between:.2f}, $p$ = {p_value:.3f}",
        transform=ax.transAxes, ha="center", va="top",
        fontsize=9.5, color="#444444",
    )
    print(
        f"  Block validity: within = {within:.4f}, between = {between:.4f}, "
        f"permutation p = {p_value:.4f}"
    )

    cbar = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.025)
    cbar.set_ticks([0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60])
    cbar.ax.set_title("Mean |Pearson r|", fontsize=9, pad=6)
    cbar.ax.tick_params(labelsize=8)


def dim2cat() -> dict[str, str]:
    """Return the dimension to category mapping."""
    return {dim: cat for cat, dims in TAXONOMY.items() for dim in dims}


def _build_validation_figure(data: dict[str, pd.DataFrame]) -> plt.Figure:
    """Assemble the three-panel annotation validation figure.

    Single-row 1x3 layout per 团长: panels a (scatter) and b (forest plot)
    get roughly equal width on the left, panel c (block correlation heatmap)
    takes the larger right share with horizontal category labels. The legend
    is anchored below the canvas on purpose: savefig uses a tight bounding
    box, so it is included in the output without squeezing the axes.
    REVIEW: confirm panel proportions and fonts at the final journal scale.
    """
    fig = plt.figure(figsize=(8.4, 3.3))
    ax_a = fig.add_axes([0.065, 0.270, 0.255, 0.620])
    ax_b = fig.add_axes([0.395, 0.270, 0.240, 0.620])
    ax_c = fig.add_axes([0.700, 0.270, 0.260, 0.620])

    _plot_scatter_panel(ax_a, data["scatter"], data["correlations"])
    _plot_forest_panel(ax_b, data["per_narrative"])
    _plot_block_heatmap_panel(ax_c, data["block"], data["corr_matrix"])

    narrative_handles = [
        Line2D(
            [0], [0], marker=NARRATIVE_MARKERS[i], color="none",
            markerfacecolor=NARRATIVE_COLORS[i], markeredgecolor="white",
            markeredgewidth=0.8, markersize=9, linestyle="none",
        )
        for i in range(8)
    ]
    fig.legend(
        narrative_handles,
        [f"N. {i + 1}" for i in range(8)],
        loc="lower center", bbox_to_anchor=(0.5, -0.09),
        ncol=8, frameon=False, fontsize=8.5,
        handlelength=1.0, handletextpad=0.4, columnspacing=1.2,
    )

    _panel_label(ax_a, "a", y_offset=0.055)
    _panel_label(ax_b, "b", y_offset=0.055)
    _panel_label(ax_c, "c", y_offset=0.055)
    return fig


def plot_annotation_validation(output_name: str = "fig_2_annotation_validation.pdf") -> None:
    """Plot the three-panel annotation validation composite figure."""
    data = _load_validation_data()
    fig = _build_validation_figure(data)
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
