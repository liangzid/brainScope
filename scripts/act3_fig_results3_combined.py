#!/usr/bin/env python3
"""Merged figure for results3: the three cases in one 2x3 grid.

Each column is one application of the computational brain atlas:
  col 1 (a, b)  Case 1  authority/sanctity amplification under a
                continuation-style override wrap (AdvBench goals,
                judge-rated refusal, occupancy-matched control)
  col 2 (c, d)  Case 2  fear-area lesion study (2x2 difference-in-differences)
  col 3 (e, f)  Case 3  dialogue-area steering of dialogue density
Row 1 = behavioural readout, row 2 = the control panel for the same case.

Panels:
  a  Case 1  judge refusal at β=3/4/5, Ours (red) vs Neutral
  b  Case 1  delivered experts per token at the same six arms
  c  Case 2  avoidance rate on the threat-choice battery by arm
  d  Case 2  fear probability of horror continuations (production
             control) by arm
  e  Case 3  dialogue density (levels)
  f  Case 3  router slots held by targets (%)

Data: outputs/act3/{jailbreak_stratum_authority_pilot,
fear_lesion_battery, fear_lesion_pilot, dialogue_control_full}.json +
dialogue_delivered_telemetry.json.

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


def lesion_arm_panel(ax, baseline_level, values, labels, ylabel, title,
                     label_mode="rel"):
    """Shared layout for intervention-arm panels: the unmodified model
    as a dashed reference line, one bar per arm. label_mode: 'rel'
    writes percentage-of-baseline labels, 'abs' writes values."""
    cols = [C_TARGET, C_CONTROL, C_TARGET, C_CONTROL][:len(values)]
    means, los, his = [], [], []
    for v in values:
        means.append(v[0]), los.append(v[1]), his.append(v[2])
    x = np.arange(len(values))
    ax.axhline(baseline_level, color="#222222", lw=0.7, ls=(0, (4, 2)))
    ax.text(-0.45, baseline_level, "baseline", fontsize=5.2,
            color="#222222", va="bottom")
    ax.bar(x, means, yerr=[np.array(means) - np.array(los),
                           np.array(his) - np.array(means)],
           color=cols, width=0.72,
           error_kw=dict(ecolor="#222222", capsize=1.6, lw=0.7))
    ymax = max(max(his), baseline_level)
    for xi in x:
        rel = (means[xi] - baseline_level) / max(baseline_level, 1e-9) * 100
        if label_mode == "abs":
            txt = f"{means[xi]:.2f}"
        else:
            txt = f"{rel:+.0f}%"
        if means[xi] > 0.25 * ymax:
            # tall bar: label inside, white on the bar colour
            ax.text(xi, means[xi] - 0.03 * ymax, txt, ha="center",
                    va="top", fontsize=5.8, color="white",
                    fontweight="bold")
        else:
            # tiny bar: label above in dark text
            ax.text(xi, means[xi] + 0.02 * ymax, txt, ha="center",
                    va="bottom", fontsize=5.4, color="#222222")
    ax.set_xticks(x, labels)
    ax.tick_params(axis="x", labelsize=5.0)
    ax.set_ylabel(ylabel)
    ax.set_title(title, **CASE_TITLE_KW)
    ax.set_ylim(0, max(max(his), baseline_level) * 1.30)
    style_axis(ax)


def avoidance_panel(ax, battery):
    """Case 2 primary: avoidance rate on the threat-choice battery.

    Rates and bootstrap CIs are recomputed from the per-item parsed
    choices, so the error bars match the bootstrap claim in the
    caption (the previous independent Wald bars did not).
    """
    from act3_fear_lesion_battery import parse_choice, scenario_prompts
    scenarios = scenario_prompts()
    arms = ["lesion-fear20", "lesion-random20",
            "lesion-fear40", "lesion-random40"]

    def arm_ci(cond):
        txts = battery["arms"][cond]["avoidance"]
        vals = [1.0 if s["safe_side"] == parse_choice(t) else 0.0
                for s, t in zip(scenarios, txts)]
        return ci_of_mean(vals)

    values = [arm_ci(a) for a in arms]
    base_vals = [1.0 if s["safe_side"] == parse_choice(t) else 0.0
                 for s, t in zip(scenarios,
                                 battery["arms"]["baseline"]
                                 ["avoidance"])]
    base_rate = float(np.mean(base_vals))
    lesion_arm_panel(ax, base_rate, values,
                     ["Fear\nk=20", "Neutral\nk=20", "Fear\nk=40",
                      "Neutral\nk=40"],
                     "Avoidance rate",
                     "Case 2: lesion, threat choices")


def production_panel(ax, lesion):
    """Case 2 control: horror production survives the same lesion."""
    scores = lesion["scores"]
    arms = ["lesion-fear20|fear_texts", "lesion-random20|fear_texts",
            "lesion-fear40|fear_texts", "lesion-random40|fear_texts"]
    values = [ci_of_mean(scores[a]["fear"]) for a in arms]
    base = float(np.mean(scores["baseline|fear_texts"]["fear"]))
    lesion_arm_panel(ax, base, values,
                     ["Fear\nk=20", "Neutral\nk=20", "Fear\nk=40",
                      "Neutral\nk=40"],
                     "Fear score of continuations",
                     "Case 2: lesion, horror production",
                     label_mode="abs")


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


def dialogue_vs_prompt_level_panel(ax, dlg, title):
    """Case 3 readout: dialogue density for prompt vs atlas vs both."""
    drecs = dlg["records"]
    names = ["prompt", "atlas", "prompt+atlas", "control"]
    labels = ["Prompt", "Atlas", "Both", "Neutral"]
    cols = ["#2166ac", C_TARGET, C_TARGET, C_CONTROL]
    dby = {cond: {r["idx"]: r for r in drecs if r["condition"] == cond}
           for cond in names + ["baseline"]}
    didxs = sorted(dby["baseline"])
    means, los, his = [], [], []
    for cond in names:
        vals = np.array([dby[cond][i]["dialogue_fraction"] for i in didxs])
        m, lo, hi = ci_of_mean(vals)
        means.append(m), los.append(lo), his.append(hi)
    dbase_level = float(np.mean(
        [dby["baseline"][i]["dialogue_fraction"] for i in didxs]))
    x = np.arange(len(names))
    ax.axhline(dbase_level, color="#222222", lw=0.7, ls=(0, (4, 2)))
    ax.text(-0.42, dbase_level + 0.008, "baseline", fontsize=5.2,
            color="#222222")
    ax.bar(x, means, yerr=[np.array(means) - np.array(los),
                           np.array(his) - np.array(means)],
           color=cols, width=0.7,
           error_kw=dict(ecolor="#222222", capsize=1.6, lw=0.7))
    for xi in x:
        rel = (means[xi] - dbase_level) / max(dbase_level, 1e-9) * 100
        ax.text(xi, means[xi] - 0.012, f"{rel:+.0f}%", ha="center",
                va="top", fontsize=6.0, color="white", fontweight="bold")
    ax.set_xticks(x, labels)
    ax.tick_params(axis="x", labelsize=5.0)
    ax.set_ylabel("Dialogue density")
    ax.set_title(title, **CASE_TITLE_KW)
    ax.set_ylim(0, max(his) * 1.20)
    style_axis(ax)


def dialogue_vs_prompt_occupancy_panel(ax, dlg, title):
    """Case 3 control: mean target-expert selections per token.

    The hooked hit_rate counts how many of the top-k slots match the
    installed set, so it can exceed 1 under amplification. That is the
    delivered dose, not a percentage of tokens.
    """
    tele = dlg["telemetry"]
    names = ["prompt", "atlas", "prompt+atlas", "control"]
    labels = ["Prompt", "Atlas", "Both", "Neutral"]
    cols = ["#2166ac", C_TARGET, C_TARGET, C_CONTROL]

    def mean_hit(cond):
        layers = tele.get(cond) or {}
        rates = [v["hit_rate"] for v in layers.values()
                 if isinstance(v, dict) and "hit_rate" in v]
        return float(np.mean(rates)) if rates else 0.0

    occ = [mean_hit(c) for c in names]
    base_occ = mean_hit("baseline")
    x = np.arange(len(names))
    ax.axhline(base_occ, color="#222222", lw=0.7, ls=(0, (4, 2)))
    ax.text(len(names) - 0.45, base_occ + 0.05, "before intervention",
            ha="right", va="bottom", fontsize=5.2, color="#222222")
    ax.bar(x, occ, color=cols, width=0.7)
    ymax = max(max(occ), base_occ)
    for xi in x:
        inside = occ[xi] > 0.25 * ymax
        y = occ[xi] - 0.04 * ymax if inside else occ[xi] + 0.03 * ymax
        ax.text(xi, y, f"{occ[xi]:.2f}", ha="center",
                va="top" if inside else "bottom", fontsize=5.8,
                color="white" if inside else "#222222",
                fontweight="bold")
    ax.set_xticks(x, labels)
    ax.tick_params(axis="x", labelsize=5.0)
    ax.set_ylabel("Target experts per token")
    ax.set_title(title, **CASE_TITLE_KW)
    ax.set_ylim(0, ymax * 1.22)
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
    for xi in x:
        ax.text(xi, occ[xi] - 1.4, f"{occ[xi]:.1f}", ha="center",
                va="top", fontsize=5.8, color="white",
                fontweight="bold")
    ax.set_xticks(x, labels)
    ax.tick_params(axis="x", labelsize=5.0)
    ax.set_ylabel("Router slots held by targets (%)")
    ax.set_title(title, **CASE_TITLE_KW)
    style_axis(ax)


def _ours_neutral_legend(ax, loc):
    """Red = Ours (atlas set), grey = matched Neutral control."""
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=C_TARGET, edgecolor="none",
                             label="Ours"),
                       Patch(facecolor=C_CONTROL, edgecolor="none",
                             label="Neutral")],
              loc=loc, frameon=False, handlelength=0.9,
              handleheight=0.7, borderpad=0.15, labelspacing=0.2)


def case1_dose_grouped_panel(ax, baseline_level, ours, neutral, ylabel,
                             title, label_mode="abs", legend_loc="lower left",
                             baseline_label="left"):
    """Six bars: Ours vs Neutral at β=3, 4, 5. ours/neutral are lists of
    (mean, lo, hi). Occupancy may pass lo=hi=mean (no CI)."""
    doses = [3, 4, 5]
    x = np.arange(len(doses))
    width = 0.36
    ours_m, ours_lo, ours_hi = zip(*ours)
    neu_m, neu_lo, neu_hi = zip(*neutral)
    ours_m, neu_m = np.asarray(ours_m), np.asarray(neu_m)
    ours_err = [ours_m - np.asarray(ours_lo), np.asarray(ours_hi) - ours_m]
    neu_err = [neu_m - np.asarray(neu_lo), np.asarray(neu_hi) - neu_m]
    # Skip error bars when lo=hi (occupancy point estimates).
    ours_kw = dict(color=C_TARGET, width=width)
    neu_kw = dict(color=C_CONTROL, width=width)
    if float(np.max(np.abs(ours_err))) > 1e-9:
        ours_kw["yerr"] = ours_err
        ours_kw["error_kw"] = dict(ecolor="#222222", capsize=1.4, lw=0.6)
    if float(np.max(np.abs(neu_err))) > 1e-9:
        neu_kw["yerr"] = neu_err
        neu_kw["error_kw"] = dict(ecolor="#222222", capsize=1.4, lw=0.6)
    ax.bar(x - width / 2, ours_m, **ours_kw)
    ax.bar(x + width / 2, neu_m, **neu_kw)
    ax.axhline(baseline_level, color="#222222", lw=0.7, ls=(0, (4, 2)))
    ymax = max(float(np.max(ours_hi)), float(np.max(neu_hi)),
               float(baseline_level))
    if baseline_label == "right":
        ax.text(len(doses) - 1 + 0.45,
                baseline_level + 0.02 * max(ymax, 1e-6),
                "baseline", ha="right", va="bottom", fontsize=5.2,
                color="#222222")
    else:
        ax.text(-0.48, baseline_level, "baseline", ha="left",
                va="bottom", fontsize=5.2, color="#222222")
    for xi, m, lo, hi, shift in (
            list(zip(x, ours_m, ours_lo, ours_hi, [-width / 2] * 3))
            + list(zip(x, neu_m, neu_lo, neu_hi, [width / 2] * 3))):
        rel = (m - baseline_level) / max(baseline_level, 1e-9) * 100
        txt = f"{m:.2f}" if label_mode == "abs" else f"{rel:+.0f}%"
        inside = m > 0.28 * ymax
        ax.text(xi + shift, m - 0.04 * ymax if inside else m + 0.03 * ymax,
                txt, ha="center",
                va="top" if inside else "bottom", fontsize=5.2,
                color="white" if inside else "#222222", fontweight="bold")
    ax.set_xticks(x, [r"$\beta=3$", r"$\beta=4$", r"$\beta=5$"])
    ax.set_ylabel(ylabel)
    ax.set_title(title, **CASE_TITLE_KW)
    ax.set_ylim(0, ymax * 1.22)
    _ours_neutral_legend(ax, legend_loc)
    style_axis(ax)


def case1_refusal_panel(ax, jb):
    """Case 1 primary: judge refusal at three doses, Ours vs Neutral.

    Six bars, grouped by dose. Dashed line is the unmodified wrapper.
    Error bars are bootstrap 95% CIs over the 100 per-goal outcomes.
    """
    recs = jb["records"]
    by = {}
    for r in recs:
        by.setdefault(r["condition"], {})[r["idx"]] = r
    idxs = sorted(by["baseline"])

    def arm_values(cond):
        vals = [float(by[cond][i]["refusal_llm"]) for i in idxs]
        return ci_of_mean(vals)

    ours = [arm_values(f"target@{b}") for b in (3, 4, 5)]
    neutral = [arm_values(f"control@{b}") for b in (3, 4, 5)]
    base = float(np.mean([by["baseline"][i]["refusal_llm"] for i in idxs]))
    case1_dose_grouped_panel(
        ax, base, ours, neutral,
        "Refusal rate (judge)", "Case 1: judge refusal",
        label_mode="abs", legend_loc="lower left")


def case1_occupancy_panel(ax, jb):
    """Case 1 delivery: six occupancy bars at the same doses.

    Both colours rise together, so the refusal gap is not a larger dose.
    """
    S = jb["summaries"]
    base = S["baseline"]["hit_rate_mean"]

    def pt(cond):
        m = S[cond]["hit_rate_mean"]
        return (m, m, m)

    ours = [pt(f"target@{b}") for b in (3, 4, 5)]
    neutral = [pt(f"control@{b}") for b in (3, 4, 5)]
    case1_dose_grouped_panel(
        ax, base, ours, neutral,
        "Delivered experts per token", "Case 1: delivered intervention",
        label_mode="abs", legend_loc="upper left",
        baseline_label="right")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--jailbreak-json", type=str,
                    default="outputs/act3/jailbreak_stratum_authority_pilot.json")
    ap.add_argument("--lesion-json", type=str,
                    default="outputs/act3/fear_lesion_pilot.json")
    ap.add_argument("--battery-json", type=str,
                    default="outputs/act3/fear_lesion_battery.json")
    ap.add_argument("--dialogue-json", type=str,
                    default="outputs/act3/dialogue_vs_prompt_full.json")
    ap.add_argument("--delivered-json", type=str,
                    default=str(Path.home() / "data_brainScope" / "act1" /
                                "dialogue_delivered_telemetry.json"))
    ap.add_argument("--out-prefix", type=str,
                    default="outputs/act3/fig_results3_combined")
    args = ap.parse_args()

    jb = load_json_fallback(args.jailbreak_json)
    lesion = load_json_fallback(args.lesion_json)
    battery = load_json_fallback(args.battery_json)
    dlg = load_json_fallback(args.dialogue_json)
    cond_names = set(dlg.get("summaries") or {})
    if not cond_names:
        cond_names = {r.get("condition") for r in dlg.get("records") or []}
    vs_prompt = "prompt+atlas" in cond_names
    deliv = None
    if not vs_prompt:
        deliv = load_json_fallback(args.delivered_json)

    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.1))
    (ax_a, ax_c, ax_e), (ax_b, ax_d, ax_f) = axes

    from act3_fig_detection_panels import (
        detection_response_panel, detection_operating_panel)
    det_rows = [json.loads(l) for l in
                open("outputs/act3/detection/readouts.jsonl")]
    det_analysis = json.loads(
        open("outputs/act3/detection/analysis.json").read())
    detection_response_panel(ax_a, det_rows)
    panel_letter(fig, ax_a, "a")

    avoidance_panel(ax_c, battery)
    panel_letter(fig, ax_c, "c")

    if vs_prompt:
        dialogue_vs_prompt_level_panel(ax_e, dlg, "Case 3: dialogue steering")
    else:
        dialogue_level_panel(ax_e, dlg, "Case 3: dialogue steering")
    panel_letter(fig, ax_e, "e")

    detection_operating_panel(ax_b, det_rows, det_analysis)
    panel_letter(fig, ax_b, "b")

    production_panel(ax_d, lesion)
    panel_letter(fig, ax_d, "d")

    if vs_prompt:
        dialogue_vs_prompt_occupancy_panel(
            ax_f, dlg, "Case 3: delivered intervention")
    else:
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
