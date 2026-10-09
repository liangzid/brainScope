#!/usr/bin/env python3
"""Figure for Act 3 Case 3: policy x budget pruning curves.

----------------------------------------------------------------------
(a) WikiText-2 perplexity vs prune budget by policy (baseline dashed).
(b) MMLU accuracy vs budget by policy (baseline dashed).
(c) Accuracy-vs-ppl tradeoff at the 75% budget (one marker per
    policy, closer to the lower-left = better).

Reads outputs/act3/pruning_matrix.json.
Writes outputs/act3/fig_results3_pruning.pdf/png (600 dpi).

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

C_BASE = "#4d4d4d"
STYLE = {
    "atlas-low": dict(color="#b2182b", marker="o", label="Atlas-guided"),
    "random": dict(color="#969696", marker="s",
                   label="Random (mean ± seeds)"),
    "freq-low": dict(color="#2166ac", marker="^",
                     label="Frequency-guided"),
}
BUDGETS = [25, 50, 75]


def style_axis(ax):
    ax.tick_params(direction="out", length=2.2)


def panel_letter(fig, ax, letter):
    ax.text(-0.16, 1.08, letter, transform=ax.transAxes,
            fontsize=9, fontweight="bold", va="top", ha="left")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--json", type=str,
                   default="outputs/act3/pruning_matrix.json")
    p.add_argument("--out-prefix", type=str,
                   default="outputs/act3/fig_results3_pruning")
    args = p.parse_args()

    with open(args.json) as handle:
        d = json.load(handle)
    results = d["results"]
    base = results["baseline"]

    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(7.2, 2.15))

    def series(policy, field):
        xs, ys, errs = [], [], []
        for b in BUDGETS:
            keys = [k for k in results
                    if k.startswith(f"{policy}@{b}%")]
            vals = [results[k][field] for k in keys
                    if results[k][field] == results[k][field]]
            if not vals:
                continue
            xs.append(b)
            ys.append(float(np.mean(vals)))
            errs.append(float(np.std(vals))
                        if len(vals) > 1 else 0.0)
        return xs, ys, errs

    for policy in ["atlas-low", "random", "freq-low"]:
        st = STYLE[policy]
        xs, ppl, ppl_e = series(policy, "wikitext_ppl")
        ax_a.plot(xs, ppl, color=st["color"], marker=st["marker"],
                  ms=3.5, lw=1.1, label=st["label"])
        if policy == "random" and len(xs) > 1:
            ax_a.fill_between(xs,
                              np.array(ppl) - np.array(ppl_e),
                              np.array(ppl) + np.array(ppl_e),
                              color=st["color"], alpha=0.2, lw=0)
        xs2, acc, _ = series(policy, "accuracy")
        ax_b.plot(xs2, np.array(acc) * 100, color=st["color"],
                  marker=st["marker"], ms=3.5, lw=1.1)
        if policy == "random" and len(xs2) > 1:
            pass

    ax_a.axhline(base["wikitext_ppl"], color="#222222", lw=0.7,
                 ls=(0, (4, 2)))
    ax_a.text(0.98, base["wikitext_ppl"], " unpruned",
              transform=ax_a.get_yaxis_transform(), ha="right",
              va="bottom", fontsize=5.6, color="#222222")
    ax_a.set_xlabel("Experts pruned (%)")
    ax_a.set_ylabel("WikiText-2 perplexity")
    ax_a.set_xticks(BUDGETS)
    style_axis(ax_a)
    panel_letter(fig, ax_a, "a")

    ax_b.axhline(base["accuracy"] * 100, color="#222222", lw=0.7,
                 ls=(0, (4, 2)))
    ax_b.text(0.98, base["accuracy"] * 100, " unpruned",
              transform=ax_b.get_yaxis_transform(), ha="right",
              va="bottom", fontsize=5.6, color="#222222")
    ax_b.set_xlabel("Experts pruned (%)")
    ax_b.set_ylabel("MMLU accuracy (%)")
    ax_b.set_xticks(BUDGETS)
    style_axis(ax_b)
    panel_letter(fig, ax_b, "b")

    # ── (c) tradeoff at 75% ─────────────────────────────────────────
    for policy in ["atlas-low", "random", "freq-low"]:
        keys = [k for k in results if k.startswith(f"{policy}@75%")]
        ppl = np.mean([results[k]["wikitext_ppl"] for k in keys])
        acc = np.mean([results[k]["accuracy"] for k in keys]) * 100
        st = STYLE[policy]
        ax_c.scatter(ppl, acc, s=34, color=st["color"],
                     marker=st["marker"], label=st["label"], zorder=3)
    bx, by = base["wikitext_ppl"], base["accuracy"] * 100
    ax_c.scatter(bx, by, s=34, color=C_BASE, marker="D", zorder=3,
                 label="Unpruned")
    ax_c.set_xlim(4, 38)
    ax_c.annotate("better", xy=(0.30, 0.93), xycoords="axes fraction",
                  fontsize=5.6, color="#444444")
    ax_c.annotate("", xy=(0.22, 0.97), xytext=(0.42, 0.86),
                  xycoords="axes fraction",
                  arrowprops=dict(arrowstyle="->", lw=0.7,
                                  color="#444444"))
    ax_c.set_xlabel("WikiText-2 perplexity (75% pruned)")
    ax_c.set_ylabel("MMLU accuracy (%)")
    style_axis(ax_c)
    ax_c.legend(fontsize=5.4, loc="lower right", frameon=False)
    panel_letter(fig, ax_c, "c")

    fig.tight_layout(w_pad=1.4)
    Path(args.out_prefix).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_prefix + ".pdf", bbox_inches="tight")
    fig.savefig(args.out_prefix + ".png", dpi=600, bbox_inches="tight")
    print("saved", args.out_prefix + ".pdf")


if __name__ == "__main__":
    main()
