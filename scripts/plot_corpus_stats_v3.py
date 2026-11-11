#!/usr/bin/env python3
"""Final Fantasy corpus statistics figure, v3 ontology (2026-11-07).

Regenerates the Fig. 3 corpus statistics panel for the 68-dimension /
15-system / 5-cluster ontology:
  (a) source composition donut (9,388 units, three sources, unchanged)
  (b) word-count distribution by source (unchanged)
  (c) dominant-assignment share of all 68 dimensions, where the dominant
      child dimension of a unit within a system is the dimension whose
      score sits in the highest corpus percentile (方案 A', percentile
      within-system argmax) — replaces the raw-score argmax whose winners
      tracked marginal means (tom_overall 79% in v1, 60% in v3 raw).

Style matched to plot_results2_figures.plot_corpus_stats. Data:
  manifest_annotated_v3.parquet (DeepSeek-direct uniform protocol).

Usage:
    uv run python scripts/plot_corpus_stats_v3.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from plot_results2_figures import FIG_DIR, SOURCE_COLORS, _mini_donut

from brainscope.benchmark.ontology_v3 import SYSTEMS, CLUSTERS

DATA = Path.home() / "data_brainScope" / "benchmark_full" / "manifest_annotated_v3.parquet"

# Five-cluster palette; per-dim bars take the cluster colour, system
# identity is carried by row-group headers (15 systems are too many for
# a bottom legend).
CLUSTER_COLORS = {
    "situation": "#1B9E77",
    "social_affective": "#D95F02",
    "discourse": "#7570B3",
    "threat_safety": "#E7298A",
    "epistemic_formal": "#66A61E",
}
CLUSTER_LABELS = {
    "situation": "Situation tracking",
    "social_affective": "Social-affective",
    "discourse": "Discourse craft",
    "threat_safety": "Threat and safety",
    "epistemic_formal": "Epistemic and formal",
}
# Short system names for row-group headers
SYSTEM_SHORT = {
    "temporal": "Temporal", "physical_embodiment": "Physical/embodiment",
    "motivation_agency": "Motivation/agency", "social": "Social",
    "tom": "ToM", "emotion": "Emotion", "moral": "Moral",
    "perspective": "Perspective/discourse", "narrative_form": "Narrative form",
    "style": "Style", "creativity": "Creativity",
    "threat_suspense": "Threat/suspense", "safety_content": "Safety content",
    "reasoning": "Reasoning", "knowledge_worldmodel": "Knowledge/world model",
}
# Short forms for the panel-c group headers (full names are wider than
# narrow dimension groups and collide when printed horizontally)
SYSTEM_ABBREV = {
    "temporal": "Temp", "physical_embodiment": "Phys", "motivation_agency": "Mot",
    "social": "Soc", "tom": "ToM", "emotion": "Emot", "moral": "Mor",
    "perspective": "Persp", "narrative_form": "Narr", "style": "Style",
    "creativity": "Crea", "threat_suspense": "Threat", "safety_content": "Safety",
    "reasoning": "Reason", "knowledge_worldmodel": "Know",
}
LEFT_SYSTEMS = ["temporal", "physical_embodiment", "motivation_agency",
                "social", "tom", "emotion", "moral"]
RIGHT_SYSTEMS = ["perspective", "narrative_form", "style", "creativity",
                 "threat_suspense", "safety_content", "reasoning",
                 "knowledge_worldmodel"]


def percentile_dominant_shares(df: pd.DataFrame) -> pd.DataFrame:
    """Share of within-system dominant assignments over corpus percentiles."""
    pct = df[[d for spec in SYSTEMS.values() for d in spec["dims"]]].rank(pct=True)
    rows = []
    for system, spec in SYSTEMS.items():
        dominant = pct[spec["dims"]].idxmax(axis=1)
        shares = dominant.value_counts(normalize=True)
        for dim in spec["dims"]:
            rows.append({
                "system": system,
                "cluster": spec["cluster"],
                "dimension": dim,
                "share": float(shares.get(dim, 0.0)),
            })
    return pd.DataFrame(rows)


def draw_system_profile(ax: plt.Axes, df: pd.DataFrame,
                        systems: list[str]) -> None:
    """Panel b: per-system mean score with mean within-dimension SD."""
    means, sds, colors = [], [], []
    for system in systems:
        spec = SYSTEMS[system]
        means.append(df[spec["dims"]].mean().mean())
        sds.append(df[spec["dims"]].std().mean())
        colors.append(CLUSTER_COLORS[spec["cluster"]])
    xs = np.arange(len(systems))
    ax.bar(xs, means, yerr=sds, width=0.62, color=colors,
           error_kw={"ecolor": "#555555", "elinewidth": 0.7, "capsize": 1.4})
    ax.set_xticks(xs)
    ax.set_xticklabels([SYSTEM_SHORT[s] for s in systems],
                       rotation=60, ha="right", fontsize=5.0)
    ax.set_ylabel("Mean score (mean within-dimension SD)", fontsize=6.0)
    ax.tick_params(axis="y", labelsize=5.5)
    ax.set_ylim(0, 78)
    ax.yaxis.grid(True, color="#dddddd", linewidth=0.4, linestyle="--")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def draw_dim_bars(ax: plt.Axes, share_df: pd.DataFrame,
                  systems: list[str]) -> None:
    """Panel c: VERTICAL share bars, one column per dimension, grouped by
    system with alternating light bands and bold system names above each
    group (per-dimension labels rotated beneath)."""
    x = 0.0
    positions, heights, colors, dim_labels = [], [], [], []
    groups: list[tuple[str, float, float]] = []
    for system in systems:
        g = share_df[share_df["system"] == system]
        start = x
        for _, r in g.iterrows():
            positions.append(x)
            heights.append(r["share"] * 100)
            colors.append(CLUSTER_COLORS[r["cluster"]])
            dim_labels.append(r["dimension"].replace("_", " "))
            x += 1.0
        groups.append((system, start, x - 1.0))
        x += 1.3  # gap between systems
    ax.bar(positions, heights, width=0.78, color=colors, edgecolor="none")
    top = max(heights) * 1.30
    ax.set_ylim(0, top)
    for i, (system, x0, x1) in enumerate(groups):
        if i % 2 == 0:
            ax.axvspan(x0 - 0.6, x1 + 0.6, color="#f6f6f6", zorder=0)
        # Stagger the short group headers on two levels so adjacent
        # names can never run together over narrow groups
        level = top * 0.97 if i % 2 == 0 else top * 0.86
        ax.text((x0 + x1) / 2, level, SYSTEM_ABBREV[system],
                ha="center", va="top", fontsize=5.2, fontweight="bold",
                color="#333333")
    ax.set_xticks(positions)
    ax.set_xticklabels(dim_labels, rotation=90, fontsize=4.6)
    ax.tick_params(axis="x", length=0, pad=1.0)
    ax.tick_params(axis="y", labelsize=5.5)
    ax.set_xlim(-1.0, x - 0.7)
    ax.yaxis.grid(True, color="#dddddd", linewidth=0.4, linestyle="--")
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.spines[["top", "right"]].set_visible(False)


def main() -> None:
    df = pd.read_parquet(DATA)
    source_map = {"gutenberg": "Gutenberg", "fanfiction": "Fanfiction", "reddit": "Reddit"}
    src = df["source"].astype(str).str.split("/").str[0].map(source_map)
    order = ["Gutenberg", "Fanfiction", "Reddit"]
    counts = [int((src == s).sum()) for s in order]

    shares = percentile_dominant_shares(df)
    all_systems = LEFT_SYSTEMS + RIGHT_SYSTEMS

    fig = plt.figure(figsize=(7.0, 6.6))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.45], hspace=0.42)
    top = outer[0].subgridspec(1, 2, width_ratios=[1.0, 1.55], wspace=0.30)
    bottom = outer[1].subgridspec(1, 1)

    # Panel a: source donut + corpus-scale key (texts unchanged by the
    # v3 re-annotation, so the composition numbers carry over and the
    # word statistics are annotated here instead of a dead histogram)
    ax = fig.add_subplot(top[0, 0])
    _mini_donut(ax, (0.0, 0.02), 0.85, counts,
                [SOURCE_COLORS[s] for s in order], order,
                "9,388", "units", fontsize=6.5)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlim(-1.55, 1.55)
    ax.set_ylim(-1.75, 1.40)
    ax.set_autoscale_on(False)
    mean_words = float(df["word_count"].mean())
    sd_words = float(df["word_count"].std())
    ax.text(0.0, -1.48, "68 dimensions, 15 systems, 5 clusters",
            ha="center", va="center", fontsize=5.8, color="#333333")
    ax.text(0.0, -1.66, f"{mean_words:,.0f} ± {sd_words:.0f} words per unit",
            ha="center", va="center", fontsize=5.8, color="#333333")

    # Panel b: per-system annotation profile (v3 statistics)
    ax_b = fig.add_subplot(top[0, 1])
    draw_system_profile(ax_b, df, all_systems)

    # Panel c: dominant shares, vertical bars
    ax_c = fig.add_subplot(bottom[0])
    draw_dim_bars(ax_c, shares, all_systems)

    fig.text(0.5, 0.055, "Share of dominant assignments within system "
                         "(corpus-percentile argmax)", ha="center", fontsize=6.5)
    cluster_handles = [Rectangle((0, 0), 1, 1, color=c) for c in CLUSTER_COLORS.values()]
    fig.legend(cluster_handles, list(CLUSTER_LABELS.values()), loc="lower center",
               bbox_to_anchor=(0.5, 0.012), ncol=5, frameon=False, fontsize=6.4,
               handlelength=1.0, handletextpad=0.4, columnspacing=0.8)

    fig.subplots_adjust(left=0.075, right=0.985, top=0.95, bottom=0.235)
    fig.text(0.012, fig.axes[0].get_position().y1 + 0.012, "a",
             ha="left", va="bottom", fontsize=10, fontweight="bold")
    fig.text(0.40, fig.axes[1].get_position().y1 + 0.012, "b",
             ha="left", va="bottom", fontsize=10, fontweight="bold")
    fig.text(0.012, fig.axes[2].get_position().y1 + 0.010, "c",
             ha="left", va="bottom", fontsize=10, fontweight="bold")

    out = FIG_DIR / "fig_2a_corpus_stats_v3.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"  -> {out}")


if __name__ == "__main__":
    main()
