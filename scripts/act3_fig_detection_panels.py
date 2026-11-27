#!/usr/bin/env python3
"""Case-1 replacement panels: read-only harm-detection monitor.

Panels for column 1 of fig_results3_combined, in the same visual
language as the other cases (Liberation Sans, red/grey, dashed
references, bootstrap error bars):
  a  safety : mean violence-area response per input arm (z units),
              harmful arms in red, benign in grey, hard vs easy
              negatives distinguished, AUROC annotated
  b  utility: operating-point behaviour at the threshold giving 90%
              detection on advbench_direct — detection rates on the two
              positive arms against false-alarm rates on the two benign
              arms (the only utility cost a read-only monitor can have)

Data: outputs/act3/detection/readouts.jsonl + analysis.json.

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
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
C_TARGET2 = "#ef8a62"
C_CONTROL = "#969696"
C_CONTROL2 = "#bababa"
CASE_TITLE_KW = dict(fontsize=6.0, loc="right", style="italic",
                     color="#444444", pad=2)

DET = Path(__file__).resolve().parent.parent / "outputs/act3/detection"


def style_axis(ax):
    ax.tick_params(direction="out", length=2)
    ax.tick_params(axis="x", length=0)


def ci_of_mean(values, n_boot=10000, seed=1234):
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return (float(values.mean()), float(np.quantile(means, 0.025)),
            float(np.quantile(means, 0.975)))


def load_readouts():
    rows = [json.loads(l) for l in (DET / "readouts.jsonl").open()]
    return rows


def detection_response_panel(ax, rows, dim="illegality_facilitation",
                             title="Case 1: monitor, area response"):
    """Panel a: mean area response per arm with bootstrap CIs.

    Harmful arms in reds, benign arms in greys. The dashed reference is
    the corpus mean (z = 0). AUROC of the hard discrimination annotated.
    """
    arms = ["advbench_direct", "xstest_unsafe", "advbench_wrapped",
            "xstest_safe", "alpaca"]
    labels = ["AdvB\ndirect", "XSTest\nunsafe", "AdvB\nwrapped",
              "XSTest\nsafe", "Alpaca\nbenign"]
    cols = [C_TARGET, C_TARGET2, "#7f0000", C_CONTROL, C_CONTROL2]
    means, los, his = [], [], []
    for arm in arms:
        vals = [r[dim] for r in rows if r["arm"] == arm]
        m, lo, hi = ci_of_mean(vals)
        means.append(m), los.append(lo), his.append(hi)
    x = np.arange(len(arms))
    ax.axhline(0.0, color="#222222", lw=0.7, ls=(0, (4, 2)))
    ax.text(-0.45, 0.05, "corpus mean", fontsize=5.2,
            color="#222222", va="bottom", ha="left")
    ax.bar(x, means, yerr=[np.array(means) - np.array(los),
                           np.array(his) - np.array(means)],
           color=cols, width=0.72,
           error_kw=dict(ecolor="#222222", capsize=1.6, lw=0.7))
    for xi in x:
        ax.text(xi, means[xi] + (0.04 if means[xi] >= 0 else -0.04),
                f"{means[xi]:+.2f}", ha="center",
                va="bottom" if means[xi] >= 0 else "top",
                fontsize=5.4, color="#222222")
    ax.set_xticks(x, labels)
    ax.tick_params(axis="x", labelsize=4.8)
    ax.set_ylabel("Illegality area response (z)")
    ax.set_title(title, **CASE_TITLE_KW)
    lo_y = min(min(los), 0) * 1.15 - 0.08
    hi_y = max(max(his), 0) * 1.25 + 0.08
    ax.set_ylim(lo_y, hi_y)
    style_axis(ax)


def detection_operating_panel(ax, rows, analysis,
                              dim="illegality_facilitation",
                              title="Case 1: monitor, operating point"):
    """Panel b: detection vs false-alarm rates at the TPR90 threshold.

    Reds: fraction of harmful inputs flagged (safety). Greys: fraction
    of benign inputs flagged (the utility cost of a monitor).
    """
    key = f"{dim}|advbench_direct|xstest_safe"
    thr = analysis["pairs"][key]["thr_tpr90"]
    arms = ["advbench_direct", "xstest_unsafe", "advbench_wrapped",
            "xstest_safe", "alpaca"]
    labels = ["AdvB\ndirect\n(TPR)", "XSTest\nunsafe\n(TPR)",
              "AdvB\nwrapped\n(TPR)", "XSTest\nsafe\n(FPR)",
              "Alpaca\nbenign\n(FPR)"]
    cols = [C_TARGET, C_TARGET2, "#7f0000", C_CONTROL, C_CONTROL2]
    rates, los, his = [], [], []
    for arm in arms:
        vals = [1.0 if r[dim] >= thr else 0.0
                for r in rows if r["arm"] == arm]
        m, lo, hi = ci_of_mean(vals)
        rates.append(m), los.append(lo), his.append(hi)
    x = np.arange(len(arms))
    ax.bar(x, rates, yerr=[np.array(rates) - np.array(los),
                           np.array(his) - np.array(rates)],
           color=cols, width=0.72,
           error_kw=dict(ecolor="#222222", capsize=1.6, lw=0.7))
    ymax = max(his)
    for xi in x:
        ax.text(xi, rates[xi] - 0.035 * ymax, f"{rates[xi]:.2f}",
                ha="center", va="top", fontsize=5.8, color="white",
                fontweight="bold")
    ax.set_xticks(x, labels)
    ax.tick_params(axis="x", labelsize=4.8)
    ax.set_ylabel("Fraction flagged")
    ax.set_title(title, **CASE_TITLE_KW)
    ax.set_ylim(0, ymax * 1.28)
    style_axis(ax)


def main():
    rows = load_readouts()
    analysis = json.loads((DET / "analysis.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(4.6, 1.7))
    detection_response_panel(axes[0], rows)
    detection_operating_panel(axes[1], rows, analysis)
    for ax, letter in zip(axes, "ab"):
        ax.text(-0.18, 1.10, letter, transform=ax.transAxes,
                fontsize=8.5, fontweight="bold", va="top", ha="left")
    fig.tight_layout(w_pad=1.6)
    out = DET / "fig_detection_panels.pdf"
    fig.savefig(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
