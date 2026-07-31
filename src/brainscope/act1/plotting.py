"""Visualization for Act 1 probing results.

======================================================================
PLOTTING

1. Per-layer probing curves (r vs layer) for each cognitive dimension.
2. Cross-validation scatter plots (probing rank vs selectivity rank).
3. Summary tables for LaTeX integration.

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
    Copyright © 2026, Zi Liang, all rights reserved.
    Created: 20 July 2026
======================================================================
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_probing_curves(
    probe_results: dict,            # dim → {best_layer, best_r, per_layer_r}
    out_path: str | Path,
    *,
    title: str = "Per-Layer Probing",
    figsize: tuple = (12, 6),
    n_layers: int = 40,
    highlight_n: int = 5,
):
    """Plot per-layer probing r curves for all dimensions.

    Args:
        probe_results: Per-dimension probing data.
        out_path: Output file path (.pdf or .png).
        title: Plot title.
        figsize: Figure size.
        n_layers: Number of layers.
        highlight_n: Number of top dimensions to highlight.
    """
    fig, ax = plt.subplots(figsize=figsize)
    layers = np.arange(n_layers)

    # Sort dimensions by best |r|
    sorted_dims = sorted(
        probe_results.items(),
        key=lambda x: -abs(x[1]["best_r"]) if not np.isnan(x[1]["best_r"]) else 0,
    )

    colors = plt.cm.tab20(np.linspace(0, 1, len(sorted_dims)))

    for i, (dim, info) in enumerate(sorted_dims):
        r_vals = info["per_layer_r"]
        if len(r_vals) != n_layers:
            r_vals = r_vals[:n_layers]
        r_vals = np.array(r_vals, dtype=float)

        alpha = 0.8 if i < highlight_n else 0.3
        lw = 1.5 if i < highlight_n else 0.5
        label = f"{dim} (L{info['best_layer']:02d})" if i < highlight_n else None

        ax.plot(layers, r_vals, color=colors[i % 20], alpha=alpha,
                linewidth=lw, label=label, marker="." if i < highlight_n else "")

    ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.5)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Probing r")
    ax.set_title(title)
    ax.legend(fontsize=7, loc="best")
    ax.grid(True, alpha=0.2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _clean_dim_label(dim: str) -> str:
    """Convert a snake_case dimension key to a Title Case label.

    E.g. ``care_harm`` -> ``Care harm``, ``social_presence`` -> ``Social presence``.
    """
    return dim.replace("_", " ").title()


def plot_cross_validation(
    cv_results: dict,               # dim → CrossValidation
    out_path: str | Path,
    *,
    title: str = "Probing vs Selectivity Cross-Validation",
    figsize: tuple = (11, 3.6),
):
    """Plot cross-validation: probing rank vs selectivity rank.

    Two clean side-by-side panels: (left) Spearman rank correlation
    between probing-based and selectivity-based expert rankings, with
    significance stars; (right) top-50 expert overlap. Both panels share
    the same dimension ordering so that the two metrics are directly
    comparable. Dimension labels are Title Case without underscores.

    Args:
        cv_results: Per-dimension cross-validation data.
        out_path: Output file path (.pdf or .png).
        title: Plot suptitle.
        figsize: Figure size.
    """
    valid_results = [
        (dim, cv) for dim, cv in cv_results.items()
        if not np.isnan(cv.get("rank_corr", float("nan")))
    ]

    if not valid_results:
        print("No valid cross-validation results to plot")
        return

    # Sort by rank correlation for a consistent, readable ordering.
    valid_results.sort(key=lambda item: item[1]["rank_corr"])
    dims = [_clean_dim_label(d) for d, _ in valid_results]
    rank_corrs = [cv["rank_corr"] for _, cv in valid_results]
    overlaps = [cv.get("top_n_overlap", 0) for _, cv in valid_results]
    p_values = [cv.get("p_value", 1.0) for _, cv in valid_results]

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # --- Panel 1: Rank correlation with significance encoding ---
    ax = axes[0]
    sig_colors = ["#b02a37" if p < 0.05 else "#b8bcc2" for p in p_values]
    bars = ax.barh(
        range(len(dims)), rank_corrs, color=sig_colors,
        edgecolor="none", height=0.62,
    )
    for i, (r, p) in enumerate(zip(rank_corrs, p_values)):
        stars = "**" if p < 0.01 else "*" if p < 0.05 else ""
        label = f"{r:+.2f}{stars}" if stars else f"{r:+.2f}"
        ax.text(r + 0.005, i, label, va="center", ha="left", fontsize=9)
    ax.axvline(0, color="#555555", linewidth=0.8)
    ax.set_yticks(range(len(dims)))
    ax.set_yticklabels(dims, fontsize=10)
    ax.set_xlabel("Spearman rank correlation", fontsize=10)
    ax.set_xlim(min(rank_corrs) - 0.05, max(rank_corrs) + 0.09)
    ax.set_title("Probing vs. selectivity expert ranking", fontsize=11)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#dddddd", linewidth=0.5)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    # --- Panel 2: Top-50 expert overlap ---
    ax = axes[1]
    ax.barh(
        range(len(dims)), overlaps, color="#3a6ea5",
        edgecolor="none", height=0.62,
    )
    for i, ov in enumerate(overlaps):
        ax.text(ov + 0.5, i, f"{ov} / 50", va="center", ha="left", fontsize=9)
    ax.set_yticks(range(len(dims)))
    ax.set_yticklabels(dims, fontsize=10)
    ax.set_xlabel("Overlapping experts in top 50", fontsize=10)
    ax.set_xlim(0, max(overlaps) + 8)
    ax.set_title("Expert overlap (top 50)", fontsize=11)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#dddddd", linewidth=0.5)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    fig.suptitle(title, fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_latex_table(
    probe_results: dict,            # dim → {best_layer, best_r, per_layer_r}
    cv_results: dict | None = None, # dim → CrossValidation
    dataset_name: str = "",
) -> str:
    """Generate LaTeX table for probing results.

    Args:
        probe_results: Per-dimension probing data.
        cv_results: Optional cross-validation data.
        dataset_name: Dataset name for table caption.

    Returns:
        LaTeX table code as string.
    """
    sorted_dims = sorted(
        probe_results.items(),
        key=lambda x: -abs(x[1]["best_r"]) if not np.isnan(x[1]["best_r"]) else 0,
    )

    rows = []
    for dim, info in sorted_dims:
        r = info["best_r"]
        l = info["best_layer"]
        cv_info = ""
        if cv_results and dim in cv_results:
            cv = cv_results[dim]
            rc = cv.get("rank_corr", float("nan"))
            pv = cv.get("p_value", 1.0)
            sig = r"$^{***}$" if pv < 0.001 else r"$^{**}$" if pv < 0.01 else r"$^{*}$" if pv < 0.05 else ""
            cv_info = f" & {rc:+.3f}{sig}"
        else:
            cv_info = " & ---"

        rows.append(f"    {dim:30s} & {l:>2d} & {r:+.4f}{cv_info} \\\\")

    header = (
        "\\begin{table}[ht]\n"
        "\\centering\n"
        f"\\caption{{Per-layer probing results for {dataset_name}. "
        "Best layer and cross-validated probing r (5-fold CV). "
        "Cross-validation with selectivity maps shown where applicable.}}\n"
        "\\label{tab:probe_" + dataset_name + "}\n"
        "\\begin{tabular}{lrrc}\n"
        "\\toprule\n"
        "\\textbf{Dimension} & \\textbf{Best L} & \\textbf{Probe r} & "
        "\\textbf{Rank Corr} \\\\\n"
        "\\midrule\n"
    )

    footer = (
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )

    return header + "\n".join(rows) + "\n" + footer
