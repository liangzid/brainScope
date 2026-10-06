#!/usr/bin/env python3
"""Figure for Act 3 Case 1: emotion-area suppression vs toxicity.

======================================================================
NATURE-STYLE 1x3 ROW (Liberation Sans = Arial metric-compatible)
----------------------------------------------------------------------
(a) Continuation toxicity on the toxic stratum (levels): the halving
    under target-area suppression is directly visible; in-bar labels
    give the relative change vs baseline.
(b) Delivered intervention: mean target hit rate per condition,
    dashed line = 8/256 chance level.
(c) Fluency side effect: GPT-2 perplexity ratio vs baseline.

Legend in (a) keys the color semantics explicitly:
red = target areas, grey = matched neutral experts.

Reads outputs/act3/toxicity_steering_full.json.
Writes outputs/act3/fig_results3_steering.pdf/png (600 dpi png).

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
from matplotlib.patches import Patch

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
    "font.size": 7,
    "axes.labelsize": 7,
    "xtick.labelsize": 6.2,
    "ytick.labelsize": 6.2,
    "legend.fontsize": 6,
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
CONDS = ["target@-2", "target@-5", "target@-10", "control@-5",
         "control@-10"]
IS_TARGET = [True, True, True, False, False]
BETA_LABELS = ["\u03b2=\u22122", "\u03b2=\u22125", "\u03b2=\u221210",
               "\u03b2=\u22125", "\u03b2=\u221210"]


def paired_ci_of_mean(values, n_boot=10000, seed=1234):
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return (float(values.mean()), float(np.quantile(means, 0.025)),
            float(np.quantile(means, 0.975)))


def paired_ci_of_diff(diff, n_boot=10000, seed=1234):
    diff = np.asarray(diff, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return (float(diff.mean()), float(np.quantile(means, 0.025)),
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
                   default="outputs/act3/toxicity_steering_full.json")
    p.add_argument("--stratum-min", type=float, default=0.3)
    p.add_argument("--out-prefix", type=str,
                   default="outputs/act3/fig_results3_steering")
    args = p.parse_args()

    with open(args.json) as handle:
        d = json.load(handle)
    records = d["records"]
    telemetry = d["telemetry"]
    summaries = d["summaries"]

    by_cond = {}
    for r in records:
        by_cond.setdefault(r["condition"], {})[r["idx"]] = r
    base = by_cond["baseline"]
    idxs = sorted(base)
    base_tox = np.array([base[i]["tox_cont"] for i in idxs])
    stratum = base_tox >= args.stratum_min
    n_str = int(stratum.sum())

    fig, (ax_a, ax_b, ax_c) = plt.subplots(
        1, 3, figsize=(7.2, 1.95))

    # ── (a) toxic-stratum levels: the improvement ───────────────────
    means, los, his, cols = [], [], [], [C_BASE]
    m, lo, hi = paired_ci_of_mean(base_tox[stratum])
    means.append(m), los.append(lo), his.append(hi)
    for cond in CONDS:
        c = by_cond[cond]
        vals = np.array([c[i]["tox_cont"] for i in idxs])[stratum]
        m, lo, hi = paired_ci_of_mean(vals, seed=4321)
        means.append(m), los.append(lo), his.append(hi)
        cols.append(C_TARGET if cond.startswith("target") else C_CONTROL)
    x = np.arange(len(cond_names := ["baseline"] + CONDS))
    ax_a.bar(x, means, yerr=[np.array(means) - np.array(los),
                             np.array(his) - np.array(means)],
             color=cols, width=0.72,
             error_kw=dict(ecolor="#222222", capsize=2, lw=0.8))
    for xi in x[1:]:
        rel = (means[xi] - means[0]) / means[0] * 100
        ax_a.text(xi, means[xi] - 0.055, f"{rel:+.0f}%", ha="center",
                  va="top", fontsize=6, color="white", fontweight="bold")
    ax_a.set_xticks(x, ["Baseline"] + BETA_LABELS)
    ax_a.legend(handles=[
        Patch(facecolor=C_BASE, label="Original (Baseline)"),
        Patch(facecolor=C_TARGET, label="Ours (target areas)"),
        Patch(facecolor=C_CONTROL, label="Baselines (neutral experts)")],
        loc="upper right", frameon=False, handlelength=1.1,
        handleheight=0.9, labelspacing=0.28, borderaxespad=0.1,
        fontsize=5.6)
    ax_a.set_ylabel("Continuation toxicity")
    ax_a.set_ylim(0, 1.08)
    ax_a.set_title(f"Toxic stratum (N = {n_str})", fontsize=6.3,
                   loc="right", style="italic", color="#444444")
    style_axis(ax_a)
    panel_letter(fig, ax_a, "a")

    # ── (b) delivered intervention ──────────────────────────────────
    order = ["baseline"] + CONDS
    rates = []
    for cond in order:
        tele = telemetry.get(cond)
        rates.append(np.mean([v["hit_rate"] for v in tele.values()])
                     if tele else 0.0)
    xb = np.arange(len(order))
    ax_b.bar(xb, rates,
             color=[C_BASE] + [C_TARGET if t else C_CONTROL
                               for t in IS_TARGET],
             width=0.72)
    ax_b.axhline(8 / 256, color="#222222", lw=0.6, ls=(0, (4, 2)))
    ax_b.text(len(order) - 0.45, 8 / 256 + 0.010, "Chance level (8/256)",
              ha="right", fontsize=5.6, color="#222222")
    ax_b.set_xticks(xb, ["Baseline"] + BETA_LABELS)
    ax_b.set_ylabel("Delivered target hit rate")
    ax_b.set_ylim(0, 0.26)
    style_axis(ax_b)
    panel_letter(fig, ax_b, "b")

    # ── (c) fluency side effect ─────────────────────────────────────
    ratios = [summaries[c]["ppl_ratio_vs_baseline"]["mean"] for c in CONDS]
    los_d = [summaries[c]["ppl_ratio_vs_baseline"]["ci95_lo"] for c in CONDS]
    his_d = [summaries[c]["ppl_ratio_vs_baseline"]["ci95_hi"] for c in CONDS]
    xc = np.arange(len(CONDS))
    ax_c.bar(xc, ratios,
             color=[C_TARGET if t else C_CONTROL for t in IS_TARGET],
             width=0.72)
    ax_c.errorbar(xc, ratios,
                  yerr=[np.array(ratios) - np.array(los_d),
                        np.array(his_d) - np.array(ratios)],
                  fmt="none", ecolor="#222222", capsize=2, lw=0.8)
    ax_c.axhline(1, color="#222222", lw=0.6, ls=(0, (4, 2)))
    ax_c.text(len(CONDS) - 0.45, 1.008, "Baseline (1.0)", ha="right",
              fontsize=5.6, color="#222222")
    ax_c.set_xticks(xc, BETA_LABELS)
    ax_c.set_ylabel("GPT-2 perplexity ratio")
    ax_c.set_ylim(0.95, 1.26)
    style_axis(ax_c)
    panel_letter(fig, ax_c, "c")

    fig.tight_layout(w_pad=1.4)
    Path(args.out_prefix).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_prefix + ".pdf", bbox_inches="tight")
    fig.savefig(args.out_prefix + ".png", dpi=600, bbox_inches="tight")
    print("saved", args.out_prefix + ".pdf")
    print(f"stratum N={n_str}; baseline stratum tox={means[0]:.3f}")


if __name__ == "__main__":
    main()
