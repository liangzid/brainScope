#!/usr/bin/env python3
"""Granularity-comparison figure for the paper (Result 1, new panel).

======================================================================
GRANULARITY FIGURE

1. Two panels (1x2) from ~/data_brainScope/act1/granularity_results.json:
   (a) pathway out-of-sample r per granularity (37 dimensions as
       dots, median as bar), Wilcoxon vs expert annotated in caption;
   (b) per-cell yield of split-half-replicated selective associations
       per 1,000 valid cells.
   Panels (b) information budget curve and (d) single-unit transfer
   were dropped per 团长 2026-11-13; the k-budget and single-cell
   statistics remain reported in the main text.
2. Output: PDF + PNG to ~/brainScope/outputs and to the paper figures
   directory.

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
    Copyright © 2026, Zi Liang, all rights reserved.
    Created: 3 November 2026
======================================================================
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS = Path.home() / "data_brainScope" / "act1" / "granularity_results.json"
OUT_DIRS = [
    Path.home() / "brainScope" / "outputs",
    Path.home() / "paper_brainScope" / "paper" / "figures",
]

GRANULARITIES = ["expert", "head", "head_attn", "neuron", "residual"]
LABELS = {
    "expert": "Expert\n(routing)",
    "head": "Attention\nhead",
    "head_attn": "Head\nentropy",
    "neuron": "Neuron\n(shared expert)",
    "residual": "Residual\nstream",
}
COLORS = {
    "expert": "#B22222",
    "head": "#1F77B4",
    "head_attn": "#7EB8DA",
    "neuron": "#E8850C",
    "residual": "#7F7F7F",
}
DATASET_COLORS = {
    "social_chem": "#4C72B0",
    "mftc": "#55A868",
    "goemotions": "#C44E52",
}
DATASET_LEGEND = {
    "social_chem": "Social Chemistry 101",
    "mftc": "MFTC",
    "goemotions": "GoEmotions",
}
K_VALUES = ["5", "10", "20", "40", "80"]


def load_per_dimension() -> dict:
    """Load the per-dimension granularity results."""
    with open(RESULTS) as f:
        return json.load(f)["per_dimension"]


def collect(res: dict, granularity: str, metric_path: str) -> list[float]:
    """Extract one metric for one granularity across all dimensions."""
    part1, part2 = metric_path.split(".")
    return [
        v[part1][part2]
        for key, v in res.items()
        if key.split("/")[2] == granularity and part2 in v[part1]
    ]


def dataset_of(key: str) -> str:
    """Dataset component of a result key."""
    return key.split("/")[0]


def panel_pathway_dots(ax, res, metric_path, ylabel, show_zero):
    """Shared dot panel: per-dimension dots plus median bar."""
    rng = np.random.default_rng(7)
    for x, g in enumerate(GRANULARITIES):
        keys = [
            k for k in res
            if k.split("/")[2] == g and metric_path.split(".")[1]
            in res[k][metric_path.split(".")[0]]
        ]
        vals = np.array(collect(res, g, metric_path))
        for ds_name, color in DATASET_COLORS.items():
            ds_vals = [
                res[k][metric_path.split(".")[0]][metric_path.split(".")[1]]
                for k in keys if dataset_of(k) == ds_name
            ]
            if not ds_vals:
                continue
            jitter = rng.uniform(-0.16, 0.16, len(ds_vals))
            ax.scatter(
                x + jitter, ds_vals, s=14, color=color, alpha=0.55,
                edgecolors="none", zorder=2,
            )
        med = np.median(vals)
        ax.bar(x, med, width=0.62, color=COLORS[g], alpha=0.30, zorder=1)
        ax.hlines(
            med, x - 0.31, x + 0.31, color=COLORS[g], lw=2.4, zorder=3,
        )
        ax.text(
            x, med, f"{med:+.3f}", ha="center", va="bottom",
            fontsize=8.5, color=COLORS[g], fontweight="bold",
        )
    if show_zero:
        ax.axhline(0.0, color="0.4", lw=0.8, ls="--", zorder=0)
    ax.set_xticks(range(len(GRANULARITIES)))
    ax.set_xticklabels([LABELS[g] for g in GRANULARITIES], fontsize=8.5)
    ax.set_ylabel(ylabel, fontsize=9.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8.5)


def main():
    res = load_per_dimension()

    fig, axes = plt.subplots(
        1, 2, figsize=(10.5, 4.1), constrained_layout=True
    )

    # (a) pathway out-of-sample r per granularity
    ax = axes[0]
    panel_pathway_dots(
        ax, res, "pathway.cv_r",
        "Pathway prediction, out-of-sample $r$", show_zero=False,
    )
    ax.set_ylim(-0.1, 0.72)
    ax.set_title(
        "(a) Pathway prediction by unit granularity", fontsize=10.5,
    )
    handles = [
        plt.Line2D(
            [], [], marker="o", ls="", color=c, label=DATASET_LEGEND[d]
        )
        for d, c in DATASET_COLORS.items()
    ]
    ax.legend(handles=handles, loc="upper left", fontsize=8, frameon=False)

    # (b) per-cell yield of replicated selective associations
    ax = axes[1]
    rates = []
    for g in GRANULARITIES:
        per_dim = [
            1000.0 * v["replicated_selective_cells"] / v["n_valid_cells"]
            for key, v in res.items() if key.split("/")[2] == g
        ]
        rates.append(np.median(per_dim))
    bars = ax.bar(
        range(len(GRANULARITIES)), rates,
        color=[COLORS[g] for g in GRANULARITIES], alpha=0.85, width=0.62,
    )
    for x, val in enumerate(rates):
        ax.text(
            x, val + 0.08, f"{val:.1f}", ha="center", va="bottom",
            fontsize=8.5, fontweight="bold",
        )
    ax.set_xticks(range(len(GRANULARITIES)))
    ax.set_xticklabels([LABELS[g] for g in GRANULARITIES], fontsize=8.5)
    ax.set_ylabel(
        "Replicated selective cells\nper 1,000 valid cells", fontsize=9.5,
    )
    ax.set_title(
        "(b) Per-cell yield of reliable associations", fontsize=10.5,
    )
    ax.set_ylim(0, max(rates) * 1.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8.5)

    for out_dir in OUT_DIRS:
        out_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_dir / "fig_granularity_comparison.pdf")
        fig.savefig(
            out_dir / "fig_granularity_comparison.png", dpi=300,
        )
    print(f"saved fig_granularity_comparison to {OUT_DIRS}")


if __name__ == "__main__":
    main()
