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


def plot_cross_validation(
    cv_results: dict,               # dim → CrossValidation
    out_path: str | Path,
    *,
    title: str = "Probing vs Selectivity Cross-Validation",
    figsize: tuple = (10, 8),
):
    """Plot cross-validation: probing rank vs selectivity rank.

    Args:
        cv_results: Per-dimension cross-validation data.
        out_path: Output file path.
        title: Plot title.
        figsize: Figure size.
    """
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    axes = axes.flatten()

    valid_results = [
        (dim, cv) for dim, cv in cv_results.items()
        if not np.isnan(cv.get("rank_corr", float("nan")))
    ]

    if not valid_results:
        print("No valid cross-validation results to plot")
        plt.close(fig)
        return

    # Panel 1: Bar chart of rank correlations
    ax = axes[0]
    dims = [d for d, _ in valid_results]
    r_vals = [cv["rank_corr"] for _, cv in valid_results]
    colors = ["#2ca02c" if r > 0 else "#d62728" for r in r_vals]
    ax.barh(range(len(dims)), r_vals, color=colors)
    ax.set_yticks(range(len(dims)))
    ax.set_yticklabels(dims, fontsize=8)
    ax.set_xlabel("Spearman Rank Correlation")
    ax.set_title("Probing vs Selectivity Rank Correlation")
    ax.axvline(x=0, color="gray", linewidth=0.5)
    ax.grid(True, alpha=0.2, axis="x")

    # Panel 2: Top-N overlap
    ax = axes[1]
    overlaps = [cv.get("top_n_overlap", 0) for _, cv in valid_results]
    ax.barh(range(len(dims)), overlaps, color="#1f77b4")
    ax.set_yticks(range(len(dims)))
    ax.set_yticklabels(dims, fontsize=8)
    ax.set_xlabel("Top-50 Overlap")
    ax.set_title("Expert Overlap (Top-50)")
    ax.grid(True, alpha=0.2, axis="x")

    # Panel 3: p-values
    ax = axes[2]
    p_vals = [cv.get("p_value", 1.0) for _, cv in valid_results]
    ax.barh(range(len(dims)), -np.log10(np.maximum(p_vals, 1e-10)), color="#ff7f0e")
    ax.set_yticks(range(len(dims)))
    ax.set_yticklabels(dims, fontsize=8)
    ax.set_xlabel("-log10(p)")
    ax.set_title("Significance (-log10 p)")
    ax.axvline(x=-np.log10(0.05), color="red", linestyle="--", linewidth=0.5, label="p=0.05")
    ax.axvline(x=-np.log10(0.01), color="darkred", linestyle="--", linewidth=0.5, label="p=0.01")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.2, axis="x")

    # Panel 4: Summary text
    ax = axes[3]
    ax.axis("off")
    summary_lines = ["Cross-Validation Summary", ""]
    for dim, cv in valid_results:
        rc = cv["rank_corr"]
        pv = cv["p_value"]
        ov = cv["top_n_overlap"]
        sig = "***" if pv < 0.001 else "**" if pv < 0.01 else "*" if pv < 0.05 else ""
        summary_lines.append(f"{dim}: r={rc:+.3f}{sig} (p={pv:.4f}, overlap={ov}/50)")
    ax.text(0.05, 0.95, "\n".join(summary_lines), fontsize=8, va="top",
            fontfamily="monospace", transform=ax.transAxes)

    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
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
