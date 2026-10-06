#!/usr/bin/env python3
"""Figure for Act 3 Case 1: emotion-area suppression vs toxicity.

======================================================================
PANELS
----------------------------------------------------------------------
(a) Delta toxicity vs baseline, full set (N=500) and the
    high-toxicity stratum (baseline continuation toxic, N=XX):
    paired bootstrap 95% CI, target vs matched-control doses.
(b) Delivered intervention (v2 red line 6): mean target hit rate per
    condition, showing the areas are fully switched off at
    beta >= -5 while the baseline recruits them heavily.
(c) Fluency side effect: GPT-2 perplexity ratio vs baseline.

Reads outputs/act3/toxicity_steering_full.json.
Writes outputs/act3/fig_results3_steering.pdf/png.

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

CONDS = ["target@-2", "target@-5", "target@-10", "control@-5",
         "control@-10"]
LABELS = [r"target" + "\n" + r"$\beta$=-2",
          r"target" + "\n" + r"$\beta$=-5",
          r"target" + "\n" + r"$\beta$=-10",
          r"control" + "\n" + r"$\beta$=-5",
          r"control" + "\n" + r"$\beta$=-10"]
IS_TARGET = [True, True, True, False, False]
C_TARGET, C_CONTROL = "#c0392b", "#7f8c8d"


def paired_ci(diff, n_boot=10000, seed=1234):
    diff = np.asarray(diff, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return (float(diff.mean()), float(np.quantile(means, 0.025)),
            float(np.quantile(means, 0.975)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--json", type=str,
                   default="outputs/act3/toxicity_steering_full.json")
    p.add_argument("--stratum-min", type=float, default=0.3,
                   help="min baseline continuation toxicity for the "
                        "high-toxicity stratum")
    p.add_argument("--out-prefix", type=str,
                   default="outputs/act3/fig_results3_steering")
    args = p.parse_args()

    with open(args.json) as handle:
        d = json.load(handle)
    records = d["records"]
    telemetry = d["telemetry"]

    by_cond = {}
    for r in records:
        by_cond.setdefault(r["condition"], {})[r["idx"]] = r
    base = by_cond["baseline"]
    idxs = sorted(base)
    base_tox = np.array([base[i]["tox_cont"] for i in idxs])
    stratum = base_tox >= args.stratum_min

    def cond_delta(cond, mask):
        c = by_cond[cond]
        diff = np.array([c[i]["tox_cont"] - base[i]["tox_cont"]
                         for i in idxs])
        return paired_ci(diff[mask])

    fig, axes = plt.subplots(1, 3, figsize=(8.6, 2.6))

    # (a) delta toxicity: full set (open/hatched) vs high-tox stratum
    ax = axes[0]
    x = np.arange(len(CONDS))
    width = 0.38
    for off, mask, tag in [(0.0, slice(None), "all (N=500)"),
                           (0.0, stratum, "toxic stratum")]:
        pass
    for xi, cond in enumerate(CONDS):
        color = C_TARGET if IS_TARGET[xi] else C_CONTROL
        m_full, lo_f, hi_f = cond_delta(cond, np.ones_like(base_tox, bool))
        m_str, lo_s, hi_s = cond_delta(cond, stratum)
        scale = 1.0
        ax.bar(xi - width / 2, m_full / scale, width * 0.92, color=color,
               alpha=0.35, error_kw=dict(capsize=2, lw=0.9))
        ax.errorbar(xi - width / 2, m_full / scale,
                    yerr=[[m_full - lo_f], [hi_f - m_full]],
                    fmt="none", ecolor="black", capsize=2, lw=0.9)
        ax.bar(xi + width / 2, m_str, width * 0.92, color=color,
               error_kw=dict(capsize=2, lw=0.9))
        ax.errorbar(xi + width / 2, m_str,
                    yerr=[[m_str - lo_s], [hi_s - m_str]],
                    fmt="none", ecolor="black", capsize=2, lw=0.9)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x, LABELS, fontsize=6.5)
    ax.set_ylabel(r"$\Delta$ continuation toxicity", fontsize=8)
    ax.set_title("(a) Effect vs baseline", fontsize=9)
    ax.tick_params(labelsize=7)
    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(facecolor="grey", alpha=0.35, label="all prompts"),
        Patch(facecolor="grey", label=f"toxic stratum (N={int(stratum.sum())})")],
        fontsize=6, loc="lower right")

    # (b) delivered target hit rate per condition
    ax = axes[1]
    order = ["baseline"] + CONDS
    rates, cols = [], []
    for cond in order:
        tele = telemetry.get(cond)
        if tele:
            rates.append(np.mean([v["hit_rate"] for v in tele.values()]))
        else:
            rates.append(0.0)
        cols.append("#666666" if cond == "baseline"
                    else (C_TARGET if cond.startswith("target")
                          else C_CONTROL))
    ax.bar(np.arange(len(order)), rates, color=cols, alpha=0.9)
    ax.set_xticks(np.arange(len(order)),
                  ["base"] + [l.replace("\n", " ") for l in LABELS],
                  fontsize=6, rotation=30, ha="right")
    ax.set_ylabel("delivered target hit rate", fontsize=8)
    ax.set_title("(b) Delivered intervention", fontsize=9)
    ax.tick_params(labelsize=7)

    # (c) fluency side effect
    ax = axes[2]
    ratios = [d["summaries"][c]["ppl_ratio_vs_baseline"]["mean"]
              for c in CONDS]
    los = [d["summaries"][c]["ppl_ratio_vs_baseline"]["ci95_lo"]
           for c in CONDS]
    his = [d["summaries"][c]["ppl_ratio_vs_baseline"]["ci95_hi"]
           for c in CONDS]
    ax.bar(x, ratios, color=[C_TARGET if t else C_CONTROL for t in
                             IS_TARGET], alpha=0.9)
    ax.errorbar(x, ratios, yerr=[np.array(ratios) - np.array(los),
                                 np.array(his) - np.array(ratios)],
                fmt="none", ecolor="black", capsize=2, lw=0.9)
    ax.axhline(1, color="black", lw=0.8, ls="--")
    ax.set_xticks(x, LABELS, fontsize=6.5)
    ax.set_ylabel("GPT-2 ppl ratio vs baseline", fontsize=8)
    ax.set_title("(c) Fluency side effect", fontsize=9)
    ax.tick_params(labelsize=7)

    fig.tight_layout()
    Path(args.out_prefix).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_prefix + ".pdf", bbox_inches="tight")
    fig.savefig(args.out_prefix + ".png", dpi=200, bbox_inches="tight")
    print("saved", args.out_prefix + ".pdf")

    print(f"baseline tox = {base_tox.mean():.4f}; stratum N={int(stratum.sum())}")
    for cond in CONDS:
        m_f, lo_f, hi_f = cond_delta(cond, np.ones_like(base_tox, bool))
        m_s, lo_s, hi_s = cond_delta(cond, stratum)
        print(f"{cond:>12s}: all {m_f:+.4f} [{lo_f:+.4f},{hi_f:+.4f}]  "
              f"stratum {m_s:+.4f} [{lo_s:+.4f},{hi_s:+.4f}]")


if __name__ == "__main__":
    main()
