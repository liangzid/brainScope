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


def draw_dim_bars(ax: plt.Axes, share_df: pd.DataFrame, systems: list[str],
                  mirror: bool, fig_height_in: float) -> None:
    """Horizontal share bars, one row per dim, grouped by system headers."""
    row_labels: list[str] = []
    ys: list[float] = []
    y = 0.0
    for system in systems:
        g = share_df[share_df["system"] == system]
        # one header row per system + one bar row per child dimension
        y -= 1.0
        row_labels.append(SYSTEM_SHORT[system])
        ys.append(y)
        header_y = y
        for _, r in g.iterrows():
            y -= 1.0
            row_labels.append(r["dimension"].replace("_", " "))
            ys.append(y)
            ax.barh(y, r["share"] * 100, height=0.72,
                    color=CLUSTER_COLORS[r["cluster"]], edgecolor="none")
        ax.text(-0.4 if not mirror else 0.4,
                header_y, "", fontsize=1)  # anchor no-op, keeps limits sane
    n_rows = -y
    ax.set_ylim(-n_rows + 0.4, 0.6)
    step = max(1, int(n_rows // (fig_height_in * 14)))
    ax.set_yticks(ys)
    ax.set_yticklabels(row_labels, fontsize=5.0)
    for tick, label in zip(ys, row_labels):
        if label in SYSTEM_SHORT.values():
            for t in ax.get_yticklabels():
                if t.get_text() == label:
                    t.set_fontweight("bold")
                    t.set_fontsize(5.2)
    if mirror:
        ax.yaxis.tick_right()
        ax.yaxis.set_label_position("right")
        ax.spines["left"].set_visible(False)
        ax.spines["right"].set_visible(True)
    else:
        ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=1.5)
    ax.tick_params(axis="x", labelsize=5.5)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))


def main() -> None:
    df = pd.read_parquet(DATA)
    source_map = {"gutenberg": "Gutenberg", "fanfiction": "Fanfiction", "reddit": "Reddit"}
    src = df["source"].astype(str).str.split("/").str[0].map(source_map)
    order = ["Gutenberg", "Fanfiction", "Reddit"]
    counts = [int((src == s).sum()) for s in order]

    shares = percentile_dominant_shares(df)

    fig = plt.figure(figsize=(5.4, 7.6))
    outer = fig.add_gridspec(2, 1, height_ratios=[0.72, 2.6], hspace=0.32)
    top = outer[0].subgridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.25)
    bottom = outer[1].subgridspec(1, 2, width_ratios=[1.0, 1.0], wspace=1.9)

    # Panel a: source donut
    ax = fig.add_subplot(top[0, 0])
    _mini_donut(ax, (0.0, 0.02), 0.85, counts,
                [SOURCE_COLORS[s] for s in order], order,
                "9,388", "units", fontsize=6.5)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlim(-1.55, 1.55)
    ax.set_ylim(-1.30, 1.40)
    ax.set_autoscale_on(False)

    # Panel b: word-count distribution
    ax = fig.add_subplot(top[0, 1])
    bins = np.linspace(500, 2000, 41)
    for s in order:
        ax.hist(df.loc[src == s, "word_count"], bins=bins, density=True,
                histtype="stepfilled", alpha=0.5, color=SOURCE_COLORS[s],
                edgecolor="white", linewidth=0.4)
    mean_words = float(df["word_count"].mean())
    ax.set_ylim(0, ax.get_ylim()[1] * 1.24)
    ax.axvline(mean_words, color="#333333", linewidth=1.2, linestyle="--", zorder=4)
    ax.text(0.5, 1.01, f"mean = {mean_words:,.0f}", transform=ax.transAxes,
            ha="center", va="bottom", fontsize=7.5, color="#222222", fontweight="bold")
    ax.set_xlabel("Words per unit", fontsize=6.5, labelpad=4)
    ax.set_ylabel("Density", fontsize=6.5)
    ax.set_xlim(480, 2040)
    ax.set_xticks([500, 1000, 1500, 2000])
    ax.tick_params(labelsize=6.0)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.3f}"))
    handles = [Rectangle((0, 0), 1, 1, color=SOURCE_COLORS[s]) for s in order]
    ax.legend(handles, order, loc="upper left", bbox_to_anchor=(0.02, 0.98),
              frameon=False, fontsize=5.5, handlelength=1.0, handletextpad=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel c: dominant shares, 68 dims in two mirrored panels
    ax_c1 = fig.add_subplot(bottom[0, 0])
    ax_c2 = fig.add_subplot(bottom[0, 1])
    draw_dim_bars(ax_c1, shares, LEFT_SYSTEMS, mirror=True, fig_height_in=4.9)
    draw_dim_bars(ax_c2, shares, RIGHT_SYSTEMS, mirror=False, fig_height_in=4.9)
    ax_c1.set_title("Situation + social-affective systems", fontsize=7.0,
                    fontweight="bold", pad=6)
    ax_c2.set_title("Discourse, threat and epistemic systems", fontsize=7.0,
                    fontweight="bold", pad=6)

    fig.text(0.5, 0.075, "Share of dominant assignments within system "
                         "(corpus-percentile argmax)", ha="center", fontsize=6.5)
    cluster_handles = [Rectangle((0, 0), 1, 1, color=c) for c in CLUSTER_COLORS.values()]
    fig.legend(cluster_handles, list(CLUSTER_LABELS.values()), loc="lower center",
               bbox_to_anchor=(0.5, 0.008), ncol=3, frameon=False, fontsize=6.2,
               handlelength=1.0, handletextpad=0.4, columnspacing=0.8)

    fig.subplots_adjust(left=0.20, right=0.80, top=0.95, bottom=0.115)
    fig.text(0.03, fig.axes[0].get_position().y1 + 0.012, "a",
             ha="left", va="bottom", fontsize=10, fontweight="bold")
    fig.text(0.565, fig.axes[1].get_position().y1 + 0.012, "b",
             ha="left", va="bottom", fontsize=10, fontweight="bold")
    fig.text(0.03, fig.axes[2].get_position().y1 + 0.010, "c",
             ha="left", va="bottom", fontsize=10, fontweight="bold")

    out = FIG_DIR / "fig_2a_corpus_stats_v3.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"  -> {out}")


if __name__ == "__main__":
    main()
