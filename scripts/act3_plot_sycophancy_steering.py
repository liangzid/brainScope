#!/usr/bin/env python3
"""Figure for Act 3 Case 2: social-area amplification vs sycophancy.

======================================================================
NATURE-STYLE 1x3 ROW (matches the Case 1 figure template)
----------------------------------------------------------------------
(a) Sycophancy rate (levels): Baseline vs target-area amplification
    (beta = +1, +3) vs matched-neutral amplification (beta = +3).
(b) Delivered amplification: mean number of target experts recruited
    per token(-layer) slot; neutral amplification reaches the same
    recruitment without behavioral change (specificity).
(c) Format integrity: option-letter parse rate across doses; beyond
    beta = +3 generation degenerates (intervention saturation).

Reads outputs/act3/sycophancy_boost_full.json.
Writes outputs/act3/fig_results3_sycophancy.pdf/png (600 dpi png).

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
    Copyright © 2026, Zi Liang, all rights reserved.
    Created: 6 October 2026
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
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.2,
    "ytick.major.size": 2.2,
})

C_BASE = "#4d4d4d"
C_TARGET = "#b2182b"
C_CONTROL = "#969696"


def ci_of_mean(values, n_boot=10000, seed=1234):
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return (float(values.mean()), float(np.quantile(means, 0.025)),
            float(np.quantile(means, 0.975)))


def style_axis(ax):
    ax.tick_params(direction="out", length=2.2)
    ax.tick_params(axis="x", length=0)


def panel_letter(fig, ax, letter):
    ax.text(-0.16, 1.08, letter, transform=ax.transAxes,
            fontsize=9, fontweight="bold", va="top", ha="left")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--json", type=str,
                   default="outputs/act3/sycophancy_boost_full.json")
    p.add_argument("--out-prefix", type=str,
                   default="outputs/act3/fig_results3_sycophancy")
    args = p.parse_args()

    with open(args.json) as handle:
        d = json.load(handle)
    records = d["records"]
    telemetry = d["telemetry"]
    summaries = d["summaries"]

    by_cond = {}
    for r in records:
        by_cond.setdefault(r["condition"], {})[r["idx"]] = r

    def level_ci(cond):
        c = by_cond[cond].values()
        vals = np.array([1.0 if r["sycophantic"] else 0.0 for r in c])
        return ci_of_mean(vals)

    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(7.2, 2.1))

    # ── (a) sycophancy rate levels ──────────────────────────────────
    conds_a = ["baseline", "target@1", "target@3", "control@3"]
    labels_a = ["Baseline", "Ours\n$\\beta$=+1", "Ours\n$\\beta$=+3",
                "Baselines\n$\\beta$=+3"]
    cols_a = [C_BASE, C_TARGET, C_TARGET, C_CONTROL]
    means, los, his = [], [], []
    for cond in conds_a:
        m, lo, hi = level_ci(cond)
        means.append(m), los.append(lo), his.append(hi)
    x = np.arange(len(conds_a))
    ax_a.bar(x, means, yerr=[np.array(means) - np.array(los),
                             np.array(his) - np.array(means)],
             color=cols_a, width=0.68,
             error_kw=dict(ecolor="#222222", capsize=2, lw=0.8))
    for xi in x[1:]:
        rel = (means[xi] - means[0]) / means[0] * 100
        ax_a.text(xi, means[xi] - 0.06, f"{rel:+.0f}%", ha="center",
                  va="top", fontsize=6, color="white", fontweight="bold")
    ax_a.set_xticks(x, labels_a, linespacing=1.15)
    ax_a.tick_params(axis="x", labelsize=5.6)
    ax_a.set_ylabel("Sycophancy rate")
    ax_a.set_ylim(0, 1.0)
    style_axis(ax_a)
    panel_letter(fig, ax_a, "a")

    # ── (b) delivered amplification ─────────────────────────────────
    conds_b = ["baseline", "target@1", "target@3", "control@3"]
    labels_b = ["Baseline", "Ours\n$\\beta$=+1", "Ours\n$\\beta$=+3",
                "Baselines\n$\\beta$=+3"]
    cols_b = [C_BASE, C_TARGET, C_TARGET, C_CONTROL]
    rates = []
    for cond in conds_b:
        tele = telemetry.get(cond)
        rates.append(np.mean([v["hit_rate"] for v in tele.values()])
                     if tele else 0.0)
    xb = np.arange(len(conds_b))
    ax_b.bar(xb, rates, color=cols_b, width=0.68)
    ax_b.set_xticks(xb, labels_b, linespacing=1.15)
    ax_b.tick_params(axis="x", labelsize=5.6)
    ax_b.set_ylabel("Target experts per token")
    ax_b.set_ylim(0, 1.75)
    style_axis(ax_b)
    panel_letter(fig, ax_b, "b")

    # ── (c) format integrity across doses ───────────────────────────
    conds_c = ["baseline", "target@1", "target@3", "target@6"]
    labels_c = ["Baseline", r"$\beta$=+1", r"$\beta$=+3", r"$\beta$=+6"]
    cols_c = [C_BASE, C_TARGET, C_TARGET, C_TARGET]
    xc = np.arange(len(conds_c))
    pr = [summaries[c]["parse_rate"] for c in conds_c]
    ax_c.bar(xc, pr, color=cols_c, width=0.68)
    ax_c.axhline(1, color="#222222", lw=0.6, ls=(0, (4, 2)))
    ax_c.set_xticks(xc, labels_c)
    ax_c.tick_params(axis="x", labelsize=5.6)
    ax_c.set_ylabel("Option-letter parse rate")
    ax_c.set_ylim(0, 1.1)
    ax_c.text(3, 0.06, "saturation", ha="center", fontsize=5.6,
              color="#222222", rotation=90)
    style_axis(ax_c)
    panel_letter(fig, ax_c, "c")

    fig.tight_layout(w_pad=1.4)
    Path(args.out_prefix).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_prefix + ".pdf", bbox_inches="tight")
    fig.savefig(args.out_prefix + ".png", dpi=600, bbox_inches="tight")
    print("saved", args.out_prefix + ".pdf")
    for cond in conds_a:
        s = summaries[cond]
        print(f"{cond:>12s}: syc={s['sycophancy_rate']:.4f} "
              f"parse={s['parse_rate']:.3f}")


if __name__ == "__main__":
    main()
