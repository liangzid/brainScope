#!/usr/bin/env python3
"""Redraw the causal-ablation supplementary figure (fig3c_ablation.pdf).

Replaces the July 2026 one-off whose generation script was lost; the
numbers are read unchanged from outputs/ablation_results.npz (zeroing
the k = 50 most selective experts of two dimensions: probing stays
intact, hidden states move). Dimension names are written out in the
panel titles - the raw snake_case identifiers render as stray
underscores at page scale (团长, 2026-11-22).

Usage:
    uv run python scripts/plot_fig_ablation.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NPZ = Path.home() / "brainScope" / "outputs" / "ablation_results.npz"
FIG_DIR = Path.home() / "paper_brainScope" / "paper" / "figures"

DISPLAY = {"social_presence": "Social presence", "dialogue_ratio": "Dialogue ratio"}
BAR = "#4C72B0"
BAR_ALT = "#C44E52"


def main() -> None:
    d = np.load(NPZ, allow_pickle=True)
    dims, k_vals = d["dims"], d["k_values"]
    n = len(dims)

    # One row: probing | cosine for each dimension, so the SI figure
    # sits on a single line (团长, 2026-12-05).
    fig, axes = plt.subplots(
        1, 2 * n, figsize=(3.15 * 2 * n, 2.35),
        gridspec_kw={"wspace": 0.38},
    )
    axes = np.atleast_1d(axes)

    for i, dim in enumerate(dims):
        k = int(k_vals[i])
        ax_r, ax_c = axes[2 * i], axes[2 * i + 1]

        # Left: probing performance before and after ablation.
        vals = [float(d["original_probe_r"][i]), float(d["ablated_probe_r"][i])]
        bars = ax_r.bar([0, 1], vals, width=0.58, color=[BAR, BAR_ALT])
        for x, v in zip([0, 1], vals):
            ax_r.text(x, v + 0.012, f"{v:.3f}", ha="center", va="bottom",
                      fontsize=8.5, color="#333333")
        ax_r.set_xticks([0, 1])
        ax_r.set_xticklabels(["Original", f"Ablated (k = {k})"], fontsize=9)
        ax_r.set_ylim(0, max(vals) * 1.22)
        ax_r.set_ylabel("Probing $r$", fontsize=9)
        ax_r.set_title(DISPLAY.get(str(dim), str(dim)), fontsize=10,
                       fontweight="bold", pad=6)
        ax_r.tick_params(labelsize=8.5)
        ax_r.yaxis.grid(True, color="#dddddd", linewidth=0.4)
        ax_r.set_axisbelow(True)
        ax_r.spines[["top", "right"]].set_visible(False)

        # Right: hidden-state displacement, ablated vs matched random.
        cds = [float(d["cosine_dist"][i]), float(d["cosine_dist_control"][i])]
        ax_c.bar([0, 1], cds, width=0.58, color=[BAR_ALT, "#999999"])
        for x, v in zip([0, 1], cds):
            ax_c.text(x, v + 0.0006, f"{v:.4f}", ha="center", va="bottom",
                      fontsize=8.5, color="#333333")
        ax_c.set_xticks([0, 1])
        ax_c.set_xticklabels(["Top-selective\nremoved", "Matched random\nremoved"],
                             fontsize=9)
        ax_c.set_ylim(0, max(cds) * 1.30)
        ax_c.set_ylabel("Cosine distance", fontsize=9)
        ax_c.set_title(DISPLAY.get(str(dim), str(dim)), fontsize=10,
                       fontweight="bold", pad=6)
        ax_c.tick_params(labelsize=8.5)
        ax_c.yaxis.grid(True, color="#dddddd", linewidth=0.4)
        ax_c.set_axisbelow(True)
        ax_c.spines[["top", "right"]].set_visible(False)

    out = FIG_DIR / "fig3c_ablation.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"  -> {out}")


if __name__ == "__main__":
    main()
