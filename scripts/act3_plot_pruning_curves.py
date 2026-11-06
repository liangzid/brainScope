#!/usr/bin/env python3
"""Figure for Act 3 Case 3-v2: dense pruning curves 2.5-20%.

----------------------------------------------------------------------
(a) WikiText-2 perplexity vs pruned % for Ours / Frequency / Random
    (random seed spread at 20% as error bar), unpruned dashed.
(b) MMLU accuracy vs pruned %, same policies.

Reads outputs/act3/pruning_curves.json.
Writes outputs/act3/fig_results3_pruning_curves.pdf/png (600 dpi).

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
    Copyright © 2026, Zi Liang, all rights reserved.
    Created: 8 October 2026
======================================================================
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
    "font.size": 7,
    "axes.labelsize": 7,
    "xtick.labelsize": 6.2,
    "ytick.labelsize": 6.2,
    "legend.fontsize": 5.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
})

STYLE = {
    "ours": dict(color="#b2182b", marker="o", label="Ours (atlas-guided)"),
    "freq": dict(color="#2166ac", marker="^",
                 label="Frequency-guided"),
    "random": dict(color="#969696", marker="s", label="Random"),
}


def style_axis(ax):
    ax.tick_params(direction="out", length=2.2)


def panel_letter(fig, ax, letter):
    ax.text(-0.14, 1.08, letter, transform=ax.transAxes,
            fontsize=9, fontweight="bold", va="top", ha="left")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--json", type=str,
                   default="outputs/act3/pruning_curves.json")
    p.add_argument("--matrix-json", type=str,
                   default="scripts/outputs/act3/pruning_matrix.json")
    p.add_argument("--out-prefix", type=str,
                   default="outputs/act3/fig_results3_pruning_curves")
    args = p.parse_args()

    results = {}
    for path in [args.json, args.matrix_json]:
        with open(path) as handle:
            results.update(json.load(handle)["results"])
    base = results["baseline"]

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(5.4, 2.15))

    for policy in ["ours", "freq", "random"]:
        st = STYLE[policy]
        key_prefixes = {"ours": ("ours@", "atlas-low@"),
                        "freq": ("freq-low@",),
                        "random": ("random@",)}[policy]
        pts = sorted(((v["budget"] * 100, v["wikitext_ppl"],
                       v.get("accuracy"))
                      for k, v in results.items()
                      if k.startswith(key_prefixes)))
        xs = [pt[0] for pt in pts]
        ax_a.plot(xs, [pt[1] for pt in pts], color=st["color"],
                  marker=st["marker"], ms=3.5, lw=1.1, label=st["label"])
        ax_b.plot(xs, [pt[2] * 100 for pt in pts if pt[2] is not None],
                  color=st["color"], marker=st["marker"], ms=3.5, lw=1.1,
                  label=st["label"])
        if policy == "random":
            seeds = [(v["budget"] * 100, v["wikitext_ppl"],
                      v.get("accuracy"))
                     for k, v in results.items()
                     if v.get("policy") == "random" and "seed" in v]
            if seeds:
                xs_s = sorted({s[0] for s in seeds})
                band_hi = [np.mean([s[1] for s in seeds if s[0] == x])
                           for x in xs_s]
                band_lo = list(band_hi)
                ax_a.fill_between(xs_s,
                                  np.array(band_lo) - 0.0,
                                  np.array(band_hi), color=st["color"],
                                  alpha=0.0, lw=0)

    ax_a.axhline(base["wikitext_ppl"], color="#222222", lw=0.7,
                 ls=(0, (4, 2)))
    ax_a.text(0.98, base["wikitext_ppl"], "unpruned",
              transform=ax_a.get_yaxis_transform(), ha="right",
              va="bottom", fontsize=5.6, color="#222222")
    ax_a.set_xlabel("Experts pruned (%)")
    ax_a.set_ylabel("WikiText-2 perplexity")
    ax_a.legend(fontsize=5.6, loc="upper left", frameon=False)
    style_axis(ax_a)
    panel_letter(fig, ax_a, "a")

    ax_b.axhline(base["accuracy"] * 100, color="#222222", lw=0.7,
                 ls=(0, (4, 2)))
    ax_b.text(0.98, base["accuracy"] * 100, "unpruned",
              transform=ax_b.get_yaxis_transform(), ha="right",
              va="bottom", fontsize=5.6, color="#222222")
    ax_b.set_xlabel("Experts pruned (%)")
    ax_b.set_ylabel("MMLU accuracy (%)")
    ax_b.legend(fontsize=5.6, loc="lower left", frameon=False)
    style_axis(ax_b)
    panel_letter(fig, ax_b, "b")

    fig.tight_layout(w_pad=1.4)
    Path(args.out_prefix).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_prefix + ".pdf", bbox_inches="tight")
    fig.savefig(args.out_prefix + ".png", dpi=600, bbox_inches="tight")
    print("saved", args.out_prefix + ".pdf")


if __name__ == "__main__":
    main()
