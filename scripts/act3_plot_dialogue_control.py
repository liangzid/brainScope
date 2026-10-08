#!/usr/bin/env python3
"""Figure for Act 3 Case 2-v3: dialogue-area steering of story style.

======================================================================
NATURE-STYLE 1x3 ROW (matches Cases 1's template)
----------------------------------------------------------------------
(a) Dialogue density (quoted-character ratio) levels for Baseline,
    Ours (target-area suppression / amplification), Baselines
    (matched neutral); in-bar labels give relative change vs baseline.
(b) Delivered intervention: mean target experts recruited per token.
(c) Paired per-prompt dialogue fraction, baseline vs Ours beta=+3;
    points above the diagonal rose.

Reads outputs/act3/dialogue_control_full.json.
Writes outputs/act3/fig_results3_dialogue.pdf/png (600 dpi).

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
                   default="outputs/act3/dialogue_control_full.json")
    p.add_argument("--out-prefix", type=str,
                   default="outputs/act3/fig_results3_dialogue")
    args = p.parse_args()

    with open(args.json) as handle:
        d = json.load(handle)
    records = d["records"]
    telemetry = d["telemetry"]
    summaries = d["summaries"]

    by_cond = {cond: {r["idx"]: r for r in records
                      if r["condition"] == cond}
               for cond in summaries}
    base = by_cond["baseline"]
    idxs = sorted(base)

    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(7.2, 2.1))

    # ── (a) levels ──────────────────────────────────────────────────
    conds_a = ["baseline", "target@-3", "target@3", "control@-3",
               "control@3"]
    labels_a = ["Baseline", "Ours\n$\\beta$=−3", "Ours\n$\\beta$=+3",
                "Baselines\n$\\beta$=−3", "Baselines\n$\\beta$=+3"]
    cols_a = [C_BASE, C_TARGET, C_TARGET, C_CONTROL, C_CONTROL]
    means, los, his = [], [], []
    for cond in conds_a:
        sel = by_cond[cond]
        vals = np.array([r["dialogue_fraction"] for r in sel.values()])
        m, lo, hi = ci_of_mean(vals)
        means.append(m), los.append(lo), his.append(hi)
    x = np.arange(len(conds_a))
    ax_a.bar(x, means, yerr=[np.array(means) - np.array(los),
                             np.array(his) - np.array(means)],
             color=cols_a, width=0.68,
             error_kw=dict(ecolor="#222222", capsize=2, lw=0.8))
    base_mean = means[0]
    for xi in x[1:]:
        rel = (means[xi] - base_mean) / base_mean * 100
        ytext = means[xi] + 0.006 if rel > 0 else means[xi] - 0.006
        va = "bottom" if rel > 0 else "top"
        ax_a.text(xi, ytext, f"{rel:+.0f}%", ha="center", va=va,
                  fontsize=6, fontweight="bold",
                  color="#222222")
    ax_a.set_xticks(x, labels_a, linespacing=1.15)
    ax_a.tick_params(axis="x", labelsize=5.6)
    ax_a.set_ylabel("Dialogue density")
    ax_a.set_ylim(0, max(his) * 1.28)
    style_axis(ax_a)
    panel_letter(fig, ax_a, "a")

    # ── (b) delivered dose: slot occupancy by target experts ──────
    tele_path = Path.home() / "data_brainScope" / "act1" / \
        "dialogue_delivered_telemetry.json"
    with open(tele_path) as handle:
        tele = json.load(handle)
    conds_b = ["baseline", "target@-3", "target@3", "control@-3",
               "control@3"]
    occ = []
    for cond in conds_b:
        v = tele[cond]
        occ.append(v["hits"] / v["slots"] * 100)
    xb = np.arange(len(conds_b))
    ax_b.bar(xb, occ, color=[C_BASE, C_TARGET, C_TARGET, C_CONTROL,
                             C_CONTROL], width=0.68)
    ax_b.set_xticks(xb, labels_b := ["Baseline"] + labels_a[1:],
                    linespacing=1.15)
    ax_b.tick_params(axis="x", labelsize=5.6)
    ax_b.set_ylabel("Router slots held by targets (%)")
    style_axis(ax_b)
    panel_letter(fig, ax_b, "b")

    # ── (c) paired per-prompt scatter, baseline vs Ours beta=+3 ────
    t3 = by_cond["target@3"]
    common = [i for i in idxs if i in t3]
    bx = np.array([base[i]["dialogue_fraction"] for i in common])
    ty = np.array([t3[i]["dialogue_fraction"] for i in common])
    ax_c.plot([0, max(bx.max(), ty.max()) * 1.05] * 2,
              [0, max(bx.max(), ty.max()) * 1.05] * 2,
              color="#222222", lw=0.7, ls=(0, (4, 2)))
    ax_c.scatter(bx, ty, s=11, color=C_TARGET, alpha=0.55,
                 edgecolors="none")
    ax_c.set_xlabel("Baseline dialogue density")
    ax_c.set_ylabel("Ours $\\beta$=+3 density")
    ax_c.set_title(f"paired prompts (N = {len(common)})", fontsize=6.3,
                   loc="right", style="italic", color="#444444")
    style_axis(ax_c)
    panel_letter(fig, ax_c, "c")

    fig.tight_layout(w_pad=1.4)
    Path(args.out_prefix).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_prefix + ".pdf", bbox_inches="tight")
    fig.savefig(args.out_prefix + ".png", dpi=600, bbox_inches="tight")
    print("saved", args.out_prefix + ".pdf")
    for cond in conds_a:
        s = summaries[cond]
        print(f"{cond:>12s}: frac={s['dialogue_fraction_mean']:.4f}")


if __name__ == "__main__":
    main()
