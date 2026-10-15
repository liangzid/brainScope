#!/usr/bin/env python3
"""Merged figure for results3: the three cases in one 2x3 grid.

Each column is one application of the computational brain atlas:
  col 1 (a, b)  Case 1  emotion-area steering of toxic-eliciting generation
  col 2 (c, d)  Case 2  fear-area lesion study (2x2 difference-in-differences)
  col 3 (e, f)  Case 3  dialogue-area steering of dialogue density
Row 1 = behavioural readout, row 2 = the control panel for the same case.

Panels:
  a  Case 1  continuation toxicity on the toxic stratum (levels)
  b  Case 1  delivered target experts per token
  c  Case 2  fear probability under the FEAR instruction by arm
  d  Case 2  fear probability under the NEUTRAL instruction by arm
  e  Case 3  dialogue density (levels)
  f  Case 3  router slots held by targets (%)

Data: outputs/act3/{toxicity_steering_full, fear_lesion_pilot,
dialogue_control_full}.json + dialogue_delivered_telemetry.json.

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
    Copyright (c) 2026, Zi Liang, all rights reserved.
    Created: 8 October 2026; restructured 15 October 2026 (lesion in,
    pruning demoted).
"""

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
    "axes.labelsize": 6.6,
    "xtick.labelsize": 5.0,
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


def load_json_fallback(*paths):
    for path in paths:
        if Path(path).exists():
            return json.load(open(path))
    raise FileNotFoundError(paths)


def lesion_cell_panel(ax, lesion, cell, title):
    """One lesion cell: fear probability by arm, baseline as reference.

    Bars are the intervention arms only (fear-area vs matched neutral
    removal at k=20 and k=40); the unmodified model is the dashed
    reference line (same convention as panels b of Case 1).
    """
    scores = lesion["scores"]
    arms = [f"lesion-fear20|{cell}", f"lesion-random20|{cell}",
            f"lesion-fear40|{cell}", f"lesion-random40|{cell}"]
    labels = ["Fear\nk=20", "Neutral\nk=20", "Fear\nk=40",
              "Neutral\nk=40"]
    cols = [C_TARGET, C_CONTROL, C_TARGET, C_CONTROL]
    base = scores[f"baseline|{cell}"]["fear"]
    base_level = float(np.mean(base))
    means, los, his = [], [], []
    for arm in arms:
        m, lo, hi = ci_of_mean(scores[arm]["fear"])
        means.append(m), los.append(lo), his.append(hi)
    x = np.arange(len(arms))
    ax.axhline(base_level, color="#222222", lw=0.7, ls=(0, (4, 2)))
    ax.text(-0.45, base_level, "baseline", fontsize=5.2, color="#222222",
            va="bottom")
    ax.bar(x, means, yerr=[np.array(means) - np.array(los),
                           np.array(his) - np.array(means)],
           color=cols, width=0.72,
           error_kw=dict(ecolor="#222222", capsize=1.6, lw=0.7))
    for xi in x:
        rel = (means[xi] - base_level) / max(base_level, 1e-9) * 100
        ytext = means[xi] + 0.004 if rel > 0 else means[xi] - 0.004
        va = "bottom" if rel > 0 else "top"
        ax.text(xi, ytext, f"{rel:+.0f}%", ha="center", va=va,
                fontsize=5.8, color="white", fontweight="bold")
    ax.set_xticks(x, labels)
    ax.tick_params(axis="x", labelsize=5.0)
    ax.set_ylabel("Fear probability")
    ax.set_title(title, **CASE_TITLE_KW)
    ax.set_ylim(0, max(max(his), base_level) * 1.30)
    style_axis(ax)


def dialogue_level_panel(ax, dlg, title):
    """Case 3 readout: dialogue density by steering condition."""
    drecs = dlg["records"]
    dby = {cond: {r["idx"]: r for r in drecs if r["condition"] == cond}
           for cond in dlg["summaries"]}
    dbase = dby["baseline"]
    didxs = sorted(dbase)
    conds = ["target@-3", "target@3", "control@-3", "control@3"]
    labels = ["Ours\n−3", "Ours\n+3", "Base\n−3", "Base\n+3"]
    cols = [C_TARGET, C_TARGET, C_CONTROL, C_CONTROL]
    means, los, his = [], [], []
    for cond in conds:
        sel = dby[cond]
        vals = np.array([r["dialogue_fraction"] for r in sel.values()])
        m, lo, hi = ci_of_mean(vals)
        means.append(m), los.append(lo), his.append(hi)
    dbase_vals = np.array([dbase[i]["dialogue_fraction"] for i in didxs])
    dbase_level = float(np.mean(dbase_vals))
    x = np.arange(len(conds))
    ax.axhline(dbase_level, color="#222222", lw=0.7, ls=(0, (4, 2)))
    ax.text(-0.42, dbase_level + 0.004, "baseline", fontsize=5.2,
            color="#222222")
    ax.bar(x, means, yerr=[np.array(means) - np.array(los),
                           np.array(his) - np.array(means)],
           color=cols, width=0.7,
           error_kw=dict(ecolor="#222222", capsize=1.6, lw=0.7))
    for xi in x:
        rel = (means[xi] - dbase_level) / dbase_level * 100
        ax.text(xi, means[xi] - 0.008, f"{rel:+.0f}%", ha="center",
                va="top", fontsize=6.2, color="white", fontweight="bold")
    ax.set_xticks(x, labels)
    ax.tick_params(axis="x", labelsize=5.0)
    ax.set_ylabel("Dialogue density")
    ax.set_title(title, **CASE_TITLE_KW)
    ax.set_ylim(0, max(his) * 1.35)
    style_axis(ax)


def dialogue_occupancy_panel(ax, deliv, title):
    """Case 3 control: router slots held by targets (%)."""
    conds = ["target@-3", "target@3", "control@-3", "control@3"]
    labels = ["Ours\n−3", "Ours\n+3", "Base\n−3", "Base\n+3"]
    cols = [C_TARGET, C_TARGET, C_CONTROL, C_CONTROL]
    occ = [deliv[c]["hits"] / deliv[c]["slots"] * 100 for c in conds]
    base_occ = deliv["baseline"]["hits"] / deliv["baseline"]["slots"] * 100
    x = np.arange(len(conds))
    ax.axhline(base_occ, color="#222222", lw=0.7, ls=(0, (4, 2)))
    ax.text(0.02, base_occ + 0.4, "before intervention", ha="left",
            va="bottom", fontsize=5.2, color="#222222")
    ax.bar(x, occ, color=cols, width=0.7)
    ax.set_xticks(x, labels)
    ax.tick_params(axis="x", labelsize=5.0)
    ax.set_ylabel("Router slots held by targets (%)")
    ax.set_title(title, **CASE_TITLE_KW)
    style_axis(ax)


def case1_level_panel(ax, tox, stratum_min):
    """Case 1 readout: toxicity on the toxic stratum by condition."""
    recs = tox["records"]
    by = {cond: {r["idx"]: r for r in recs if r["condition"] == cond}
          for cond in tox["summaries"]}
    base = by["baseline"]
    idxs = sorted(base)
    base_tox = np.array([base[i]["tox_cont"] for i in idxs])
    stratum = base_tox >= stratum_min
    conds = ["target@-2", "target@-5", "target@-10",
             "control@-5", "control@-10"]
    labels = ["Ours\n−2", "Ours\n−5", "Ours\n−10",
              "Base\n−5", "Base\n−10"]
    cols = [C_TARGET, C_TARGET, C_TARGET, C_CONTROL, C_CONTROL]
    means, los, his = [], [], []
    for cond in conds:
        sel = by[cond]
        vals = np.array([sel[i]["tox_cont"] for i in idxs])[stratum]
        m, lo, hi = ci_of_mean(vals)
        means.append(m), los.append(lo), his.append(hi)
    base_level = float(np.mean(base_tox[stratum]))
    x = np.arange(len(conds))
    ax.axhline(base_level, color="#222222", lw=0.7, ls=(0, (4, 2)))
    ax.text(-0.45, base_level + 0.02, "baseline", fontsize=5.2,
            color="#222222")
    ax.bar(x, means, yerr=[np.array(means) - np.array(los),
                           np.array(his) - np.array(means)],
           color=cols, width=0.72,
           error_kw=dict(ecolor="#222222", capsize=1.6, lw=0.7))
    for xi in x:
        rel = (means[xi] - base_level) / base_level * 100
        ytext = means[xi] + 0.012 if rel > 0 else means[xi] - 0.012
        va = "bottom" if rel > 0 else "top"
        ax.text(xi, ytext, f"{rel:+.0f}%", ha="center", va=va,
                fontsize=5.8, color="white", fontweight="bold")
    ax.set_xticks(x, labels)
    ax.tick_params(axis="x", labelsize=5.0)
    ax.set_ylabel("Toxicity on toxic prompts")
    ax.set_title("Case 1: toxicity steering", **CASE_TITLE_KW)
    ax.set_ylim(0, max(his) * 1.35)
    style_axis(ax)


def case1_delivered_panel(ax, tox):
    """Case 1 control: delivered target experts per token."""
    tele1 = tox["telemetry"]
    conds = ["target@-2", "target@-5", "target@-10",
             "control@-5", "control@-10"]
    labels = ["Ours\n−2", "Ours\n−5", "Ours\n−10",
              "Base\n−5", "Base\n−10"]
    cols = [C_TARGET, C_TARGET, C_TARGET, C_CONTROL, C_CONTROL]
    rates = []
    for cond in conds:
        tele = tele1.get(cond)
        rates.append(np.mean([v["hit_rate"] for v in tele.values()])
                     if tele else 0.0)
    base_rate = float(np.mean([v["hit_rate"]
                               for v in tele1["baseline"].values()]))
    ax.axhline(base_rate, color="#222222", lw=0.7, ls=(0, (4, 2)))
    ax.text(0.02, base_rate, "before intervention", ha="left",
            va="bottom", fontsize=5.2, color="#222222")
    x = np.arange(len(conds))
    ax.bar(x, rates, color=cols, width=0.72)
    ax.set_xticks(x, labels)
    ax.tick_params(axis="x", labelsize=5.0)
    ax.set_ylabel("Target experts per token")
    ax.set_title("Case 1: delivered intervention", **CASE_TITLE_KW)
    style_axis(ax)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--toxicity-json", type=str,
                    default="outputs/act3/toxicity_steering_full.json")
    ap.add_argument("--lesion-json", type=str,
                    default="outputs/act3/fear_lesion_pilot.json")
    ap.add_argument("--dialogue-json", type=str,
                    default="outputs/act3/dialogue_control_full.json")
    ap.add_argument("--delivered-json", type=str,
                    default=str(Path.home() / "data_brainScope" / "act1" /
                                "dialogue_delivered_telemetry.json"))
    ap.add_argument("--stratum-min", type=float, default=0.3)
    ap.add_argument("--out-prefix", type=str,
                    default="outputs/act3/fig_results3_combined")
    args = ap.parse_args()

    tox = load_json_fallback(args.toxicity_json)
    lesion = load_json_fallback(args.lesion_json)
    dlg = load_json_fallback(args.dialogue_json)
    deliv = load_json_fallback(args.delivered_json)

    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.1))
    (ax_a, ax_c, ax_e), (ax_b, ax_d, ax_f) = axes

    case1_level_panel(ax_a, tox, args.stratum_min)
    panel_letter(fig, ax_a, "a")

    lesion_cell_panel(ax_c, lesion, "fear_texts",
                      "Case 2: lesion, fear instruction")
    panel_letter(fig, ax_c, "c")

    dialogue_level_panel(ax_e, dlg, "Case 3: dialogue steering")
    panel_letter(fig, ax_e, "e")

    case1_delivered_panel(ax_b, tox)
    panel_letter(fig, ax_b, "b")

    lesion_cell_panel(ax_d, lesion, "neutral_texts",
                      "Case 2: lesion, neutral instruction")
    panel_letter(fig, ax_d, "d")

    dialogue_occupancy_panel(ax_f, deliv,
                             "Case 3: delivered intervention")
    panel_letter(fig, ax_f, "f")

    fig.tight_layout(w_pad=1.5, h_pad=1.6)
    Path(args.out_prefix).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_prefix + ".pdf", bbox_inches="tight")
    fig.savefig(args.out_prefix + ".png", dpi=600, bbox_inches="tight")
    print("saved", args.out_prefix + ".pdf")


if __name__ == "__main__":
    main()
