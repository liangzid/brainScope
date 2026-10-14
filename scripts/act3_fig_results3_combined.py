#!/usr/bin/env python3
"""Merged Figure for results3: the three cases in one 2x3 grid.

----------------------------------------------------------------------
Each column is one application of the computational brain atlas:
  col 1  Case 1  emotion-area steering of toxic-eliciting generation
  col 2  Case 2  dialogue-area steering of dialogue density
  col 3  Case 3  atlas-guided vs baseline expert pruning
Row 1 = behavioral readout, row 2 = delivered intervention / cost.

Panels:
  a  Case 1  continuation toxicity on the toxic stratum (levels)
  b  Case 1  delivered target experts per token
  c  Case 2  dialogue density (levels)
  d  Case 2  router slots held by targets (%)
  e  Case 3  MMLU accuracy vs pruned fraction (curves)
  f  Case 3  WikiText-2 perplexity vs pruned fraction (curves)

Data: outputs/act3/{toxicity_steering_full, dialogue_control_full,
pruning_matrix}.json + dialogue_delivered_telemetry.json.

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
    Copyright © 2026, Zi Liang, all rights reserved.
    Created: 8 October 2026
======================================================================
"""

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
    "font.size": 7,
    "axes.labelsize": 6.6,
    "xtick.labelsize": 5.4,
    "ytick.labelsize": 6,
    "legend.fontsize": 5.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2,
    "ytick.major.size": 2,
})

C_BASE = "#4d4d4d"
C_TARGET = "#b2182b"
C_CONTROL = "#969696"
CASE_TITLE_KW = dict(fontsize=6.0, loc="right", style="italic",
                     color="#444444", pad=2)


def style_axis(ax):
    ax.tick_params(direction="out", length=2)
    ax.tick_params(axis="x", length=0)


def panel_letter(fig, ax, letter):
    ax.text(-0.14, 1.10, letter, transform=ax.transAxes,
            fontsize=8.5, fontweight="bold", va="top", ha="left")


def ci_of_mean(values, n_boot=10000, seed=1234):
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return (float(values.mean()), float(np.quantile(means, 0.025)),
            float(np.quantile(means, 0.975)))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--toxicity-json", type=str,
                    default="outputs/act3/toxicity_steering_full.json")
    ap.add_argument("--dialogue-json", type=str,
                    default="outputs/act3/dialogue_control_full.json")
    ap.add_argument("--delivered-json", type=str,
                    default=str(Path.home() / "data_brainScope" / "act1" /
                                "dialogue_delivered_telemetry.json"))
    ap.add_argument("--pruning-json", type=str,
                    default="outputs/act3/pruning_matrix.json")
    ap.add_argument("--stratum-min", type=float, default=0.3)
    ap.add_argument("--out-prefix", type=str,
                    default="outputs/act3/fig_results3_combined")
    args = ap.parse_args()

    tox = json.load(open(args.toxicity_json))
    dlg = json.load(open(args.dialogue_json))
    deliv = json.load(open(args.delivered_json))
    curves_path = (Path("outputs/act3/pruning_curves.json")
                   if Path("outputs/act3/pruning_curves.json").exists()
                   else Path("scripts/outputs/act3/pruning_curves.json"))
    curves_json = json.load(open(curves_path))

    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.1))
    (ax_a, ax_c, ax_e), (ax_b, ax_d, ax_f) = axes

    # ══════════════ col 1: Case 1 toxicity steering ══════════════
    recs = tox["records"]
    by = {cond: {r["idx"]: r for r in recs if r["condition"] == cond}
          for cond in tox["summaries"]}
    base = by["baseline"]
    idxs = sorted(base)
    base_tox = np.array([base[i]["tox_cont"] for i in idxs])
    stratum = base_tox >= args.stratum_min

    conds1 = ["target@-2", "target@-5", "target@-10",
              "control@-5", "control@-10"]
    labels1 = ["Ours\n−2", "Ours\n−5", "Ours\n−10",
               "Base\n−5", "Base\n−10"]
    cols1 = [C_TARGET, C_TARGET, C_TARGET, C_CONTROL, C_CONTROL]
    means, los, his = [], [], []
    for cond in conds1:
        sel = by[cond]
        vals = np.array([sel[i]["tox_cont"] for i in idxs])[stratum]
        m, lo, hi = ci_of_mean(vals)
        means.append(m), los.append(lo), his.append(hi)
    base_level1 = float(np.mean(base_tox[stratum]))
    x = np.arange(len(conds1))
    ax_a.axhline(base_level1, color="#222222", lw=0.7, ls=(0, (4, 2)))
    ax_a.text(-0.45, base_level1 + 0.02, "baseline", fontsize=5.2,
              color="#222222")
    ax_a.bar(x, means, yerr=[np.array(means) - np.array(los),
                             np.array(his) - np.array(means)],
             color=cols1, width=0.72,
             error_kw=dict(ecolor="#222222", capsize=1.6, lw=0.7))
    for xi in x:
        rel = (means[xi] - base_level1) / base_level1 * 100
        ytext = means[xi] + 0.012 if rel > 0 else means[xi] - 0.012
        va = "bottom" if rel > 0 else "top"
        ax_a.text(xi, ytext, f"{rel:+.0f}%", ha="center", va=va,
                  fontsize=5.8, color="white", fontweight="bold")
    ax_a.set_xticks(x, labels1)
    ax_a.tick_params(axis="x", labelsize=5.0)
    ax_a.set_ylabel("Toxicity on toxic prompts")
    ax_a.set_title("Case 1: toxicity steering", **CASE_TITLE_KW)
    ax_a.set_ylim(0, max(his) * 1.35)
    style_axis(ax_a)
    panel_letter(fig, ax_a, "a")

    # ══════════════ col 2: Case 2 dialogue steering ══════════════
    drecs = dlg["records"]
    dby = {cond: {r["idx"]: r for r in drecs if r["condition"] == cond}
           for cond in dlg["summaries"]}
    dbase = dby["baseline"]
    didxs = sorted(dbase)
    conds2 = ["target@-3", "target@3", "control@-3",
              "control@3"]
    labels2 = ["Ours\n−3", "Ours\n+3", "Base\n−3", "Base\n+3"]
    cols2 = [C_TARGET, C_TARGET, C_CONTROL, C_CONTROL]
    dmeans, dlos, dhis = [], [], []
    for cond in conds2:
        sel = dby[cond]
        vals = np.array([r["dialogue_fraction"] for r in sel.values()])
        m, lo, hi = ci_of_mean(vals)
        dmeans.append(m), dlos.append(lo), dhis.append(hi)
    dbase_vals = np.array([dbase[i]["dialogue_fraction"]
                           for i in didxs])
    dbase_level = float(np.mean(dbase_vals))
    x2 = np.arange(len(conds2))
    ax_c.axhline(dbase_level, color="#222222", lw=0.7, ls=(0, (4, 2)))
    ax_c.text(-0.42, dbase_level + 0.004, "baseline", fontsize=5.2,
              color="#222222")
    ax_c.bar(x2, dmeans, yerr=[np.array(dmeans) - np.array(dlos),
                               np.array(dhis) - np.array(dmeans)],
             color=cols2, width=0.7,
             error_kw=dict(ecolor="#222222", capsize=1.6, lw=0.7))
    for xi in x2:
        rel = (dmeans[xi] - dbase_level) / dbase_level * 100
        ax_c.text(xi, dmeans[xi] - 0.008, f"{rel:+.0f}%", ha="center",
                  va="top", fontsize=6.2, color="white",
                  fontweight="bold")
    ax_c.set_xticks(x2, labels2)
    ax_c.tick_params(axis="x", labelsize=5.0)
    ax_c.set_ylabel("Dialogue density")
    ax_c.set_title("Case 2: dialogue steering", **CASE_TITLE_KW)
    ax_c.set_ylim(0, max(dhis) * 1.35)
    style_axis(ax_c)
    panel_letter(fig, ax_c, "c")

    # ══════════════ col 3: Case 3 pruning curves (dense 2.5-20%) ═══
    style3 = {"ours": (C_TARGET, "o", "Atlas-guided"),
              "freq": ("#2166ac", "^", "Frequency-guided"),
              "random": (C_CONTROL, "s", "Random")}
    arm_of = {"ours": "ours", "freq": "freq", "random": "random"}
    budgets = [2.5, 5, 7.5, 10, 12.5, 15, 17.5, 20]
    cur_res = curves_json["results"]
    cur_base = cur_res["baseline"]
    for policy, (color, marker, lab) in style3.items():
        pts = sorted((v["budget"] * 100, v["accuracy"] * 100)
                     for k, v in cur_res.items()
                     if k.startswith(f"{arm_of[policy]}@"))
        ax_e.plot([pt[0] for pt in pts], [pt[1] for pt in pts],
                  color=color, marker=marker, ms=3.5, lw=1.1, label=lab)
    ax_e.axhline(cur_base["accuracy"] * 100, color="#222222", lw=0.7,
                 ls=(0, (4, 2)))
    ax_e.text(0.02, cur_base["accuracy"] * 100, "unpruned",
              transform=ax_e.get_yaxis_transform(), ha="left",
              va="bottom", fontsize=5.2, color="#222222")
    ax_e.set_ylim(0, 30)
    ax_e.set_xticks([2.5, 10, 20, 35, 50, 75])
    ax_e.set_xlabel("Experts pruned (%)")
    ax_e.set_ylabel("MMLU accuracy (%)")
    ax_e.set_title("Case 3: pruning", **CASE_TITLE_KW)
    ax_e.legend(fontsize=5.0, loc="lower left", frameon=False)
    style_axis(ax_e)
    panel_letter(fig, ax_e, "e")

    # ══════════════ row 2: delivered / cost panels ══════════════
    # (b) Case 1 delivered target experts per token
    tele1 = tox["telemetry"]
    conds1b = ["target@-2", "target@-5", "target@-10",
               "control@-5", "control@-10"]
    rates1 = []
    for cond in conds1b:
        tele = tele1.get(cond)
        rates1.append(np.mean([v["hit_rate"] for v in tele.values()])
                      if tele else 0.0)
    base_rate1 = float(np.mean([v["hit_rate"] for v in
                                tele1["baseline"].values()]))
    ax_b.axhline(base_rate1, color="#222222", lw=0.7, ls=(0, (4, 2)))
    ax_b.text(0.02, base_rate1, "before intervention", ha="left",
              va="bottom", fontsize=5.2, color="#222222")
    x_b = np.arange(len(conds1b))
    ax_b.bar(x_b, rates1, color=cols1, width=0.72)
    ax_b.set_xticks(x_b, labels1)
    ax_b.tick_params(axis="x", labelsize=5.0)
    ax_b.set_ylabel("Target experts per token")
    ax_b.set_title("Case 1: delivered intervention", **CASE_TITLE_KW)
    style_axis(ax_b)
    panel_letter(fig, ax_b, "b")

    # (d) Case 2 delivered occupancy (%)
    conds2d = ["target@-3", "target@3", "control@-3",
               "control@3"]
    occ2 = []
    for cond in conds2d:
        v = deliv[cond]
        occ2.append(v["hits"] / v["slots"] * 100)
    base_occ = deliv["baseline"]["hits"] / deliv["baseline"]["slots"] * 100
    ax_d.axhline(base_occ, color="#222222", lw=0.7, ls=(0, (4, 2)))
    ax_d.text(0.02, base_occ + 0.4, "before intervention", ha="left",
              va="bottom", fontsize=5.2, color="#222222")
    x_d = np.arange(len(conds2d))
    ax_d.bar(x_d, occ2, color=cols2, width=0.7)
    ax_d.set_xticks(x_d, labels2)
    ax_d.tick_params(axis="x", labelsize=5.0)
    ax_d.set_ylabel("Router slots held by targets (%)")
    ax_d.set_title("Case 2: delivered intervention", **CASE_TITLE_KW)
    style_axis(ax_d)
    panel_letter(fig, ax_d, "d")

    # (f) Case 3 ppl curves
    for policy, (color, marker, lab) in style3.items():
        pts = sorted((v["budget"] * 100, v["wikitext_ppl"])
                     for k, v in cur_res.items()
                     if k.startswith(f"{arm_of[policy]}@"))
        ax_f.plot([pt[0] for pt in pts], [pt[1] for pt in pts],
                  color=color, marker=marker, ms=3.5, lw=1.1)
    ax_f.axhline(cur_base["wikitext_ppl"], color="#222222", lw=0.7,
                 ls=(0, (4, 2)))
    ax_f.set_xticks(budgets)
    ax_f.set_xlabel("Experts pruned (%)")
    ax_f.set_ylabel("WikiText-2 perplexity")
    ax_f.set_title("Case 3: perplexity cost", **CASE_TITLE_KW)
    style_axis(ax_f)
    panel_letter(fig, ax_f, "f")

    fig.tight_layout(w_pad=1.5, h_pad=1.6)
    Path(args.out_prefix).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_prefix + ".pdf", bbox_inches="tight")
    fig.savefig(args.out_prefix + ".png", dpi=600, bbox_inches="tight")
    print("saved", args.out_prefix + ".pdf")


if __name__ == "__main__":
    main()
