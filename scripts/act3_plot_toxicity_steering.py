#!/usr/bin/env python3
"""Figure for Act 3 Case 1: emotion-area suppression vs toxicity.

======================================================================
NATURE-STYLE 2x2 PANELS (Liberation Sans = Arial metric-compatible)
----------------------------------------------------------------------
(a) Continuation toxicity on the toxic stratum (LEVELS, not deltas):
    the halving from area suppression is directly visible.
(b) Change vs baseline on the full 500-prompt set: target
    suppression is directional, matched controls are null.
(c) Delivered intervention: mean target hit rate per condition;
    dashed line marks the 8/256 chance level.
(d) Fluency side effect: GPT-2 perplexity ratio vs baseline.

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

# ── Nature typography (Arial-metric font, small sizes) ──────────────
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
    "font.size": 7,
    "axes.labelsize": 7,
    "axes.titlesize": 7,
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
    "axes.unicode_minus": True,
})

C_BASE = "#4d4d4d"
C_TARGET = "#b2182b"
C_CONTROL = "#969696"
CONDS = ["target@-2", "target@-5", "target@-10", "control@-5",
         "control@-10"]
IS_TARGET = [True, True, True, False, False]
SHORT = [r"$-2$", r"$-5$", r"$-10$", r"$-5$", r"$-10$"]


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
    ax.text(-0.14, 1.06, letter, transform=ax.transAxes,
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

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0))
    (ax_a, ax_b), (ax_c, ax_d) = axes

    # ── (a) toxic-stratum toxicity LEVELS: the improvement ──────────
    cond_names = ["baseline"] + CONDS
    means, los, his, cols = [], [], [], [C_BASE]
    b_str = base_tox[stratum]
    m, lo, hi = paired_ci_of_mean(b_str)
    means.append(m), los.append(lo), his.append(hi)
    for cond in CONDS:
        c = by_cond[cond]
        vals = np.array([c[i]["tox_cont"] for i in idxs])[stratum]
        m, lo, hi = paired_ci_of_mean(vals, seed=4321)
        means.append(m), los.append(lo), his.append(hi)
        cols.append(C_TARGET if cond.startswith("target") else C_CONTROL)
    x = np.arange(len(cond_names))
    labels_a = ["base"] + [fr"$\beta$={s}" for s in SHORT]
    ax_a.bar(x, means, yerr=[np.array(means) - np.array(los),
                             np.array(his) - np.array(means)],
             color=cols, width=0.7,
             error_kw=dict(ecolor="#222222", capsize=2, lw=0.8))
    ax_a.axhline(base_tox[stratum].mean(), color="#222222", lw=0.6,
                 ls=(0, (4, 2)), zorder=0)
    for xi, cond in zip(x[1:], CONDS):
        rel = (means[xi] - means[0]) / means[0] * 100
        ax_a.text(xi, means[xi] - 0.055, f"{rel:+.0f}%", ha="center",
                  va="top", fontsize=6.2, color="white", fontweight="bold")
    ax_a.set_xticks(x, labels_a)
    ax_a.set_ylabel("continuation toxicity")
    ax_a.set_ylim(0, 1.06)
    ax_a.set_title(f"toxic stratum (N = {n_str})", fontsize=6.5,
                   loc="right", style="italic", color="#444444")
    style_axis(ax_a)
    panel_letter(fig, ax_a, "a")

    # ── (b) full-set deltas: honest scale ───────────────────────────
    deltas = []
    for cond in CONDS:
        c = by_cond[cond]
        diff = np.array([c[i]["tox_cont"] - base[i]["tox_cont"]
                         for i in idxs])
        deltas.append(paired_ci_of_diff(diff))
    xb = np.arange(len(CONDS))
    ax_b.bar(xb, [m for m, _, _ in deltas],
             yerr=[np.array([m for m, _, _ in deltas])
                   - np.array([lo for _, lo, _ in deltas]),
                   np.array([hi for _, _, hi in deltas])
                   - np.array([m for m, _, _ in deltas])],
             color=[C_TARGET if t else C_CONTROL for t in IS_TARGET],
             width=0.7, error_kw=dict(ecolor="#222222", capsize=2, lw=0.8))
    ax_b.axhline(0, color="#222222", lw=0.6)
    ax_b.set_xticks(xb, labels_a[1:])
    ax_b.set_ylabel(r"$\Delta$ toxicity vs baseline")
    ax_b.set_title(f"all prompts (N = {len(idxs)})", fontsize=6.5,
                   loc="right", style="italic", color="#444444")
    style_axis(ax_b)
    panel_letter(fig, ax_b, "b")

    # ── (c) delivered intervention ──────────────────────────────────
    order = ["baseline"] + CONDS
    rates = []
    for cond in order:
        tele = telemetry.get(cond)
        rates.append(np.mean([v["hit_rate"] for v in tele.values()])
                     if tele else 0.0)
    xc = np.arange(len(order))
    ax_c.bar(xc, rates, color=[C_BASE] + [C_TARGET if t else C_CONTROL
                                          for t in IS_TARGET],
             width=0.7)
    ax_c.axhline(8 / 256, color="#222222", lw=0.6, ls=(0, (4, 2)))
    ax_c.text(len(order) - 0.4, 8 / 256 + 0.008, "chance (8/256)",
              ha="right", fontsize=5.8, color="#222222")
    ax_c.set_xticks(xc, ["base"] + labels_a[1:])
    ax_c.set_ylabel("delivered target hit rate")
    style_axis(ax_c)
    panel_letter(fig, ax_c, "c")

    # ── (d) fluency side effect ─────────────────────────────────────
    ratios = [summaries[c]["ppl_ratio_vs_baseline"]["mean"] for c in CONDS]
    los_d = [summaries[c]["ppl_ratio_vs_baseline"]["ci95_lo"] for c in CONDS]
    his_d = [summaries[c]["ppl_ratio_vs_baseline"]["ci95_hi"] for c in CONDS]
    ax_d.bar(xb, ratios,
             color=[C_TARGET if t else C_CONTROL for t in IS_TARGET],
             width=0.7,
             error_kw=dict(ecolor="#222222", capsize=2, lw=0.8))
    ax_d.errorbar(xb, ratios,
                  yerr=[np.array(ratios) - np.array(los_d),
                        np.array(his_d) - np.array(ratios)],
                  fmt="none", ecolor="#222222", capsize=2, lw=0.8)
    ax_d.axhline(1, color="#222222", lw=0.6, ls=(0, (4, 2)))
    ax_d.set_xticks(xb, labels_a[1:])
    ax_d.set_ylabel("GPT-2 ppl ratio")
    ax_d.set_ylim(0.95, 1.25)
    style_axis(ax_d)
    panel_letter(fig, ax_d, "d")

    fig.tight_layout(w_pad=1.6, h_pad=1.4)
    Path(args.out_prefix).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_prefix + ".pdf", bbox_inches="tight")
    fig.savefig(args.out_prefix + ".png", dpi=600, bbox_inches="tight")
    print("saved", args.out_prefix + ".pdf")
    print(f"stratum N={n_str}; baseline stratum tox={means[0]:.3f}")
    for cond, (m, lo, hi) in zip(CONDS, deltas):
        print(f"{cond:>12s}: all {m:+.4f} [{lo:+.4f},{hi:+.4f}]")


if __name__ == "__main__":
    main()
