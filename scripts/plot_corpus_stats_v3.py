#!/usr/bin/env python3
"""Final Fantasy corpus statistics figure, final composition (2026-11-12).

Panels:
  (a) two-ring composition donut of the FULL 12,438-unit corpus: outer
      ring = four registers (narrative base / narrative strata /
      reasoning / expository), inner ring = fourteen sources.
  (b) per-system mean annotation score with mean within-dimension SD.
  (c) dominant-assignment share of all 68 dimensions as vertical bars
      SPLIT INTO TWO ROWS (situation+social-affective on top,
      discourse+threat+epistemic below), one row per system group.

Data: panel (a) reads the text-side parquets (complete now); panels
(b)/(c) read the scored units — manifest_final_v3.parquet when it
exists, else the interim scored assembly (base + scored strata +
scored reasoning register), which is within ~1 pp of final.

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

from plot_results2_figures import FIG_DIR

from brainscope.benchmark.ontology_v3 import SYSTEMS, ALL_DIMS_V3

DATA_FULL = Path.home() / "data_brainScope" / "benchmark_full"
STRATA = Path.home() / "data_brainScope" / "benchmark_strata"
REASONING = Path.home() / "data_brainScope" / "benchmark_reasoning"
STRATA_NAMES = ["modernist", "detective", "adventure", "fairytale", "humor"]
REGISTER_SOURCES = ["gsm8k", "math", "logiqa", "gut-logic", "gut-science", "wiki"]

CLUSTER_COLORS = {
    "situation": "#1B9E77", "social_affective": "#D95F02",
    "discourse": "#7570B3", "threat_safety": "#E7298A",
    "epistemic_formal": "#66A61E",
}
CLUSTER_LABELS = {
    "situation": "Situation tracking", "social_affective": "Social-affective",
    "discourse": "Discourse craft", "threat_safety": "Threat and safety",
    "epistemic_formal": "Epistemic and formal",
}
SYSTEM_SHORT = {
    "temporal": "Temporal", "physical_embodiment": "Physical/embodiment",
    "motivation_agency": "Motivation/agency", "social": "Social",
    "tom": "ToM", "emotion": "Emotion", "moral": "Moral",
    "perspective": "Perspective/discourse", "narrative_form": "Narrative form",
    "style": "Style", "creativity": "Creativity",
    "threat_suspense": "Threat/suspense", "safety_content": "Safety content",
    "reasoning": "Reasoning", "knowledge_worldmodel": "Knowledge/world model",
}
SYSTEM_ABBREV = {
    "temporal": "Temp", "physical_embodiment": "Phys", "motivation_agency": "Mot",
    "social": "Soc", "tom": "ToM", "emotion": "Emot", "moral": "Mor",
    "perspective": "Persp", "narrative_form": "Narr", "style": "Style",
    "creativity": "Crea", "threat_suspense": "Threat", "safety_content": "Safety",
    "reasoning": "Reason", "knowledge_worldmodel": "Know",
}
ROW1_SYSTEMS = ["temporal", "physical_embodiment", "motivation_agency",
                "social", "tom", "emotion", "moral"]
ROW2_SYSTEMS = ["perspective", "narrative_form", "style", "creativity",
                "threat_suspense", "safety_content", "reasoning",
                "knowledge_worldmodel"]

# Register palette: hue per register, lightness steps for inner sources
REGISTER_FACE = {
    "Narrative": "#4C72B0", "Genre strata": "#DD8452",
    "Reasoning": "#55A868", "Expository": "#8172B3",
}
# Full system names wrapped to two lines so every group header fits its
# own group width (no abbreviations, no collisions)
SYSTEM_WRAP = {
    "temporal": "Temporal", "physical_embodiment": "Physical/\nembodiment",
    "motivation_agency": "Motivation/\nagency", "social": "Social",
    "tom": "ToM", "emotion": "Emotion", "moral": "Moral",
    "perspective": "Perspective/\ndiscourse", "narrative_form": "Narrative\nform",
    "style": "Style", "creativity": "Creativity",
    "threat_suspense": "Threat/\nsuspense", "safety_content": "Safety\ncontent",
    "reasoning": "Reasoning", "knowledge_worldmodel": "Knowledge/\nworld model",
}
SOURCE_FILL = {
    "gutenberg": "#4C72B0", "fanfiction": "#7A9CC6", "reddit": "#A8C2DC",
    "modernist": "#EEAF85", "adventure": "#E89A6C", "fairytale": "#E28B54",
    "humor": "#DD8452", "detective": "#D5763F",
    "gsm8k": "#55A868", "math": "#79BC8A", "logiqa": "#9DD0AB",
    "gut-logic": "#3E7E52", "gut-science": "#4A9260",
    "wiki": "#8172B3",
}


def load_text_side() -> pd.DataFrame:
    """All 12,438 text units with register/source labels (no scores)."""
    frames = []
    base = pd.read_parquet(DATA_FULL / "manifest.parquet")
    frames.append(base[["unit_id", "source", "word_count"]].assign(register="Narrative"))
    for s in STRATA_NAMES:
        d = pd.read_parquet(STRATA / f"{s}.parquet")
        frames.append(d[["unit_id", "source", "word_count"]].assign(register="Genre strata"))
    for s in REGISTER_SOURCES:
        d = pd.read_parquet(REASONING / f"{s}.parquet")
        frames.append(d[["unit_id", "source", "word_count"]].assign(register=(
            "Expository" if s == "wiki" else "Reasoning")))
    return pd.concat(frames, ignore_index=True)


def load_scored() -> pd.DataFrame:
    """Scored units: final manifest if present, else interim assembly."""
    final = DATA_FULL / "manifest_final_v3.parquet"
    if final.exists():
        print("using manifest_final_v3.parquet")
        return pd.read_parquet(final)
    base = pd.read_parquet(DATA_FULL / "manifest_annotated_v3.parquet")
    parts = [base]
    strata_scores = STRATA / "annotated" / "strata_v3_annotated.parquet"
    if strata_scores.exists():
        sc = pd.read_parquet(strata_scores).dropna(subset=ALL_DIMS_V3)
        have = sc["unit_id"]
        for s in STRATA_NAMES:
            txt = pd.read_parquet(STRATA / f"{s}.parquet")
            m = txt[txt["unit_id"].isin(have)].merge(
                sc[["unit_id"] + ALL_DIMS_V3], on="unit_id", how="inner")
            parts.append(m)
    reg_scores = pd.read_parquet(REASONING / "reasoning_register_annotated.parquet")
    reg_scores = reg_scores[["unit_id"] + ALL_DIMS_V3]
    for s in REGISTER_SOURCES:
        txt = pd.read_parquet(REASONING / f"{s}.parquet")
        m = txt[["unit_id", "source", "word_count"]].merge(
            reg_scores, on="unit_id", how="inner").dropna(subset=ALL_DIMS_V3)
        parts.append(m)
    out = pd.concat([p[["unit_id", "source", "word_count"] + ALL_DIMS_V3]
                     for p in parts], ignore_index=True)
    print(f"INTERIM scored assembly: {len(out)} units "
          "(final manifest pending tonight's chain)")
    return out


def draw_source_donut(ax: plt.Axes, texts: pd.DataFrame) -> None:
    """Panel a: single-ring donut over the fourteen basic sources, every
    source labelled ON the chart via leader lines to two flanking label
    columns (assigned by wedge side, so leaders never cross and labels
    never collide by construction)."""
    texts = texts.copy()
    texts["src"] = texts["source"].astype(str).str.split("/").str[0]
    is_strata = texts["register"] == "Genre strata"
    texts.loc[is_strata, "src"] = texts.loc[is_strata, "unit_id"].str.split("_").str[1]
    display = {"gutenberg": "Gutenberg", "fanfiction": "AO3", "reddit": "Reddit",
               "modernist": "Modernist", "detective": "Detective",
               "adventure": "Adventure", "fairytale": "Fairy tale",
               "humor": "Humor", "gsm8k": "GSM8K", "math": "MATH",
               "logiqa": "LogiQA", "gut-logic": "Logic classics",
               "gut-science": "Science classics", "wiki": "Wikipedia"}
    counts = texts.groupby("src").size().sort_values(ascending=False)
    total = int(counts.sum())

    wedges, _ = ax.pie(counts.values, radius=1.04, center=(0.34, 0.0),
                       colors=[SOURCE_FILL[s] for s in counts.index],
                       startangle=90, counterclock=False,
                       wedgeprops=dict(width=0.34, edgecolor="white",
                                       linewidth=0.8))
    # Big slices (>= 20%) are labelled INSIDE their wedges in white, with
    # the name and percentage on two radial stations, both rotated to run
    # along the wedge tangent: the ring is radially too thin for horizontal
    # text of this size, whose overflow would land white-on-white outside
    # the wedge. The remaining twelve sources flank the donut in one
    # left-side column with leader lines (angle-ordered, never crossing).
    small_entries = []
    for w, (src, n) in zip(wedges, counts.items()):
        mid = np.deg2rad((w.theta1 + w.theta2) / 2.0)
        frac = n / total
        if frac >= 0.20:
            pct = f"{frac*100:.0f}%"
            rot = float(np.degrees(mid)) + 90.0
            for txt, r_station, f_size in (
                (display[src], 0.80, 10.5), (pct, 0.96, 10.0),
            ):
                ax.text(0.34 + r_station * np.cos(mid),
                        r_station * np.sin(mid), txt,
                        ha="center", va="center", rotation=rot,
                        fontsize=f_size, color="white", fontweight="bold")
        else:
            pct = f"{frac*100:.0f}%" if frac >= 0.02 else f"{frac*100:.1f}%"
            small_entries.append({"name": display[src], "pct": pct,
                                  "edge": (0.34 + 1.04 * np.cos(mid),
                                           1.04 * np.sin(mid)),
                                  "ang": mid})
    small_entries.sort(key=lambda e: -e["ang"])
    ys = np.linspace(1.24, -1.08, len(small_entries))
    for e, y in zip(small_entries, ys):
        ax.annotate(f"{e['name']} {e['pct']}",
                    xy=e["edge"], xytext=(-1.52, y),
                    ha="right", va="center", fontsize=10.5, color="#333333",
                    arrowprops=dict(arrowstyle="-", color="#999999",
                                    lw=0.55, shrinkA=0, shrinkB=2))
    ax.text(0.34, 0.10, f"{total:,}", ha="center", va="center",
            fontsize=15.5, fontweight="bold")
    ax.text(0.34, -0.14, "units", ha="center", va="center", fontsize=10,
            color="#555555")
    ax.set_xlim(-2.16, 1.86)
    ax.set_ylim(-1.28, 1.34)
    ax.set_aspect("equal")


def draw_system_profile(ax: plt.Axes, df: pd.DataFrame,
                        systems: list[str]) -> None:
    """Panel b: per-system mean score with mean within-dimension SD."""
    means = [df[SYSTEMS[s]["dims"]].mean().mean() for s in systems]
    sds = [df[SYSTEMS[s]["dims"]].std().mean() for s in systems]
    colors = [CLUSTER_COLORS[SYSTEMS[s]["cluster"]] for s in systems]
    xs = np.arange(len(systems))
    ax.bar(xs, means, yerr=sds, width=0.62, color=colors,
           error_kw={"ecolor": "#555555", "elinewidth": 0.7, "capsize": 1.4})
    ax.set_xticks(xs)
    # Abbreviated system names, vertical: at caption-matched font size the
    # full names cannot fit this narrow column (full names appear as the
    # group headers of panel c).
    ax.set_xticklabels([SYSTEM_ABBREV[s] for s in systems],
                       rotation=90, fontsize=9.0)
    ax.set_ylabel("Mean score (mean within-dim SD)", fontsize=11.0)
    ax.tick_params(axis="y", labelsize=10.5)
    ax.set_ylim(0, 78)
    ax.yaxis.grid(True, color="#dddddd", linewidth=0.4, linestyle="--")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def percentile_dominant_shares(df: pd.DataFrame) -> pd.DataFrame:
    """Within-system dominant child = highest corpus percentile."""
    pct = df[ALL_DIMS_V3].rank(pct=True)
    rows = []
    for system, spec in SYSTEMS.items():
        dominant = pct[spec["dims"]].idxmax(axis=1)
        shares = dominant.value_counts(normalize=True)
        for dim in spec["dims"]:
            rows.append({"system": system, "cluster": spec["cluster"],
                         "dimension": dim,
                         "share": float(shares.get(dim, 0.0))})
    return pd.DataFrame(rows)


def draw_dim_row(ax: plt.Axes, share_df: pd.DataFrame, systems: list[str],
                 ymax: float) -> None:
    """One row of panel c: vertical share bars for a subset of systems."""
    x = 0.0
    positions, heights, colors, labels = [], [], [], []
    groups = []
    for system in systems:
        g = share_df[share_df["system"] == system]
        start = x
        for _, r in g.iterrows():
            positions.append(x)
            heights.append(r["share"] * 100)
            colors.append(CLUSTER_COLORS[r["cluster"]])
            labels.append(r["dimension"].replace("_", " "))
            x += 1.0
        groups.append((system, start, x - 1.0))
        x += 1.3
    ax.bar(positions, heights, width=0.78, color=colors, edgecolor="none")
    ax.set_ylim(0, ymax)
    for i, (system, x0, x1) in enumerate(groups):
        if i % 2 == 0:
            ax.axvspan(x0 - 0.6, x1 + 0.6, color="#f6f6f6", zorder=0)
        ax.text((x0 + x1) / 2, ymax * 0.98, SYSTEM_WRAP[system],
                ha="center", va="top", fontsize=10.0, fontweight="bold",
                color="#333333", linespacing=1.05)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=90, fontsize=8.2)
    ax.tick_params(axis="x", length=0, pad=1.5)
    ax.tick_params(axis="y", labelsize=10.5)
    ax.set_xlim(-1.0, x - 0.7)
    ax.yaxis.grid(True, color="#dddddd", linewidth=0.4, linestyle="--")
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.spines[["top", "right"]].set_visible(False)


def main() -> None:
    texts = load_text_side()
    scored = load_scored()
    shares = percentile_dominant_shares(scored)
    ymax = max(55.0, shares["share"].max() * 100 * 1.22)

    # Width is pinned (font-size budget assumes rendering at 0.94 textwidth);
    # height is tuned so figure + caption fit one text block: the donut row
    # and the share-bar rows carry only the height their content needs and
    # the rotated labels hang into the inter-row gaps.
    fig = plt.figure(figsize=(7.0, 7.75))
    outer = fig.add_gridspec(3, 1, height_ratios=[0.68, 0.42, 0.42],
                             hspace=0.55)
    top = outer[0].subgridspec(1, 2, width_ratios=[1.66, 1.10], wspace=0.22)
    c1 = outer[1].subgridspec(1, 1)
    c2 = outer[2].subgridspec(1, 1)

    # Panel a: two-ring composition donut of the final corpus
    ax_a = fig.add_subplot(top[0, 0])
    draw_source_donut(ax_a, texts)

    # Panel b: per-system annotation profile
    ax_b = fig.add_subplot(top[0, 1])
    draw_system_profile(ax_b, scored, ROW1_SYSTEMS + ROW2_SYSTEMS)

    # Panel c: dominant shares in two rows
    ax_c1 = fig.add_subplot(c1[0])
    draw_dim_row(ax_c1, shares, ROW1_SYSTEMS, ymax)
    ax_c2 = fig.add_subplot(c2[0])
    draw_dim_row(ax_c2, shares, ROW2_SYSTEMS, ymax)

    cluster_handles = [Rectangle((0, 0), 1, 1, color=c)
                       for c in CLUSTER_COLORS.values()]
    # Anchored below the canvas with loc="upper center": the anchor is the
    # legend TOP, placed beneath the lowest tip of the bottom-row rotated
    # labels, and the tight bbox on savefig pulls it into the output.
    fig.legend(cluster_handles, list(CLUSTER_LABELS.values()),
               loc="upper center", bbox_to_anchor=(0.5, -0.045), ncol=3,
               frameon=False, fontsize=10.0, handlelength=1.0,
               handletextpad=0.4, columnspacing=0.8)

    fig.subplots_adjust(left=0.075, right=0.985, top=0.960, bottom=0.135)
    for ax, label in ((fig.axes[0], "a"), (fig.axes[1], "b"),
                      (fig.axes[2], "c")):
        fig.text(ax.get_position().x0 - 0.058,
                 ax.get_position().y1 + 0.012, label,
                 ha="left", va="bottom", fontsize=13, fontweight="bold")

    out = FIG_DIR / "fig_2a_corpus_stats_v3.pdf"
    # Tight bbox: the vertical dimension labels of panels c hang below
    # their axes into the inter-row gaps and must not be clipped.
    fig.savefig(out, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(out.with_suffix(".png"), dpi=220, bbox_inches="tight",
                pad_inches=0.08)
    plt.close(fig)
    print(f"  -> {out}")


if __name__ == "__main__":
    main()
