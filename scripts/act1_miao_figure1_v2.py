"""
ACT1_MIAO_FIGURE1_V2

1. Rebuild the Result 1 Miao2025 composite figure as a 3x3 panel layout:
   Row 1 (routing-ratings correspondence):
     (a) within-situation routing-rating associations (Qwen, 36 direct-text situations)
     (b) cross-model replication (Qwen vs StdMoE)
     (c) incremental prediction over a lexical baseline (leave-one-timepoint-out)
   Row 2 (cross-narrative stability):
     (d) 8x8 cross-narrative expert-path similarity (full72, ToM and social)
     (e) high- vs low-rating moment control (28 paired narrative pairs)
     (f) representation contrast: 3-dim summaries vs 40-layer expert paths
   Row 3 (functional organization):
     (g) layer-specific roles in the ToM pathway
     (h) expert functional overlap (ToM vs social)
     (i) case-study time series (N6 S7 ToM, N6 S6 social)
2. All statistics are recomputed in this script from the raw feature tables
   with documented protocols:
   - within-situation associations: Pearson r per situation, Fisher-z summary
     across situations (one-sample t-test on Fisher-z values);
   - LOO baseline: per-situation leave-one-timepoint-out OLS with standardized
     features, lex = prefix token count, full = + three routing summaries;
   - LOOCV: leave-one-narrative-out OLS at timepoint level;
   - selectivity: within-situation Fisher-z per expert over 72 situations.
3. 2026-08-03: Initial 3x3 version.

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
    Copyright (c) 2026, Zi Liang, all rights reserved.
    Created: 03 August 2026

KEYPOINT-FOR-REVIEW:
- Panel (c) values are recomputed with the OLS protocol above and give
  ToM lex r=0.71 -> full r=0.87 (Delta=+0.17, 31/36) and social
  r=0.68 -> 0.89 (Delta=+0.21, 34/36). This differs from the current
  results1.tex prose (0.60/0.61 -> 0.83, Delta=+0.23); the prose must be
  aligned after the figure is approved.
- Panels (g) and (h) are computed on the full72 data and therefore update
  the direct36-based layer-role and expert-overlap numbers in the prose.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.patches import Rectangle
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.stats import norm, pearsonr, ttest_1samp, ttest_rel
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

from act1_miao_result1_figure import (
    EXAMPLES,
    alignment_trace,
    draw_timeseries,
    load_expert_list,
    load_expert_vectors,
)


# ---------------------------------------------------------------------------
# Constants and paths
# ---------------------------------------------------------------------------

FEATS = ["prefix_entropy_mean", "prefix_entropy_std", "prefix_margin_mean"]
FEAT_LABELS = ["Entropy mean", "Entropy SD", "Margin mean"]
FEAT_SHORT = ["entropy mean", "entropy SD", "margin mean"]
TARGETS = ["tom", "social"]

QWEN_DIR = (
    Path.home() / "data_brainScope" / "stage1" / "Qwen3.6-35B-A3B_direct36_timepoints"
)
GEMMA_DIR = (
    Path.home() / "data_brainScope" / "stage1" / "Gemma-4-26B-A4B_direct36_timepoints"
)
GPTOSS_DIR = (
    Path.home() / "data_brainScope" / "stage1" / "gpt-oss-120b_direct36_timepoints"
)
MISTRAL_DIR = (
    Path.home() / "data_brainScope" / "stage1" / "Mistral-Small-4-119B-2603_direct36_timepoints"
)
EXPERT_DIR = (
    Path.home() / "data_brainScope" / "expert_path" / "Qwen3.6-35B-A3B_full72"
)

# Publication palette (color-blind friendly pairs used only in distinct panels).
TOM = "#D55E00"
SOCIAL = "#0072B2"
QWEN = "#009E73"
GEMMA = "#0072B2"
GPTOSS = "#CC79A7"
MISTRAL = "#E69F00"
SHARED = "#CC79A7"
GRAY = "#7f7f7f"
NEGATIVE = "#56B4E9"
POSITIVE = "#D55E00"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Inter", "DejaVu Sans"],
        "font.size": 7,
        "axes.titlesize": 8,
        "axes.labelsize": 7,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
    }
)


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------


def load_qwen_timepoints() -> pd.DataFrame:
    """Load the Qwen direct36 per-timepoint routing summary table."""
    return pd.read_parquet(QWEN_DIR / "timepoint_prefix_features.parquet")


def load_model_timepoints(stage_dir: Path) -> pd.DataFrame:
    """Load one model's direct36 per-timepoint routing summary table."""
    return pd.read_parquet(stage_dir / "timepoint_prefix_features.parquet")


def per_situation_r(
    df: pd.DataFrame, feat: str, target_col: str
) -> pd.DataFrame:
    """Within-situation Pearson r between one routing feature and one rating."""
    rows = []
    for (nar, sit), g in df.groupby(["narrative", "situation"]):
        x = g[feat].values.astype(float)
        y = g[target_col].values.astype(float)
        m = np.isfinite(x) & np.isfinite(y)
        if m.sum() < 5:
            continue
        r, _ = pearsonr(x[m], y[m])
        rows.append((int(nar), int(sit), float(r)))
    return pd.DataFrame(rows, columns=["narrative", "situation", "r"])


def fisher_summary(r_vals: np.ndarray, alpha: float = 0.05) -> dict:
    """Fisher-z mean, back-transformed 95% CI, one-sample t and p."""
    z = np.arctanh(np.clip(r_vals, -0.9999, 0.9999))
    n = len(z)
    z_mean = z.mean()
    z_se = z.std(ddof=1) / np.sqrt(n)
    t_stat, p_val = ttest_1samp(z, 0.0)
    zcrit = norm.ppf(1.0 - alpha / 2.0)
    return {
        "mean": float(np.tanh(z_mean)),
        "ci_lo": float(np.tanh(z_mean - zcrit * z_se)),
        "ci_hi": float(np.tanh(z_mean + zcrit * z_se)),
        "t": float(t_stat),
        "p": float(p_val),
        "n": n,
    }


def loo_within_situation(
    df: pd.DataFrame, target_col: str, use_routing: bool
) -> pd.DataFrame:
    """Per-situation leave-one-timepoint-out OLS prediction of one rating."""
    rows = []
    for (nar, sit), g in df.groupby(["narrative", "situation"]):
        g = g.dropna(subset=[target_col]).reset_index(drop=True)
        if len(g) < 10:
            continue
        x = g["prefix_tokens"].values.astype(float).reshape(-1, 1)
        xr = g[FEATS].values.astype(float)
        y = g[target_col].values.astype(float)
        pred = np.full(len(g), np.nan)
        for t in range(len(g)):
            tr = np.ones(len(g), dtype=bool)
            tr[t] = False
            x_tr = np.hstack([x[tr], xr[tr]]) if use_routing else x[tr]
            x_te = np.hstack([x[[t]], xr[[t]]]) if use_routing else x[[t]]
            scaler = StandardScaler().fit(x_tr)
            model = LinearRegression().fit(scaler.transform(x_tr), y[tr])
            pred[t] = model.predict(scaler.transform(x_te))[0]
        r, _ = pearsonr(y, pred)
        rows.append((int(nar), int(sit), float(r)))
    return pd.DataFrame(rows, columns=["narrative", "situation", "r"])


def loocv_by_narrative(
    df: pd.DataFrame, target_col: str, cols: list[str]
) -> dict[int, float]:
    """Leave-one-narrative-out timepoint-level OLS, Pearson r per held-out story."""
    out = {}
    for nar in sorted(df["narrative"].unique()):
        tr = df[df["narrative"] != nar]
        te = df[df["narrative"] == nar]
        x_tr = tr[cols].values.astype(float)
        x_te = te[cols].values.astype(float)
        y_tr = tr[target_col].values.astype(float)
        y_te = te[target_col].values.astype(float)
        m_tr = np.isfinite(y_tr)
        m_te = np.isfinite(y_te)
        scaler = StandardScaler().fit(x_tr[m_tr])
        model = LinearRegression().fit(scaler.transform(x_tr[m_tr]), y_tr[m_tr])
        pred = model.predict(scaler.transform(x_te[m_te]))
        r, _ = pearsonr(y_te[m_te], pred)
        out[int(nar)] = float(r)
    return out


def load_similarity_matrix(path: Path) -> pd.DataFrame:
    """Load an 8x8 cross-narrative similarity matrix indexed by narrative."""
    df = pd.read_csv(path)
    return df.set_index("narrative")


def upper_triangle(matrix: pd.DataFrame) -> np.ndarray:
    """Off-diagonal upper-triangle similarity values."""
    vals = matrix.drop(columns=["narrative"], errors="ignore").values.astype(float)
    return vals[np.triu_indices_from(vals, k=1)]


def narrative_mean_similarity(matrix: pd.DataFrame) -> pd.Series:
    """Mean pairwise similarity of each narrative against all other narratives."""
    vals = matrix.drop(columns=["narrative"], errors="ignore").values.astype(float)
    np.fill_diagonal(vals, np.nan)
    return pd.Series(np.nanmean(vals, axis=1), index=matrix.index)


def cluster_narrative_order(matrix: pd.DataFrame) -> list[int]:
    """Hierarchical cluster order (average linkage) on 1 - similarity."""
    dist = 1.0 - matrix.values
    np.fill_diagonal(dist, 0.0)
    z = linkage(dist[np.triu_indices_from(dist, k=1)], method="average")
    order = leaves_list(z)
    return [int(matrix.index[i]) for i in order]


def expert_selectivity(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """Per-expert within-situation Fisher-z selectivity for one rating."""
    ecols = [f"e{i}" for i in range(256)]
    groups = list(df.groupby(["narrative", "situation"]))
    rs = np.full((256, len(groups)), np.nan)
    for k, (_, g) in enumerate(groups):
        y = g[target].values.astype(float)
        x = g[ecols].values.astype(float)
        m = np.isfinite(y)
        if m.sum() < 10:
            continue
        for j in range(256):
            xj = x[:, j]
            mm = m & np.isfinite(xj)
            if mm.sum() < 10:
                continue
            r, _ = pearsonr(xj[mm], y[mm])
            rs[j, k] = r
    n = (~np.isnan(rs)).sum(axis=1)
    z = np.arctanh(np.clip(rs, -0.9999, 0.9999))
    with np.errstate(invalid="ignore"):
        mean = np.tanh(np.nanmean(z, axis=1))
        se = np.nanstd(z, axis=1, ddof=1) / np.sqrt(n)
        t = np.nanmean(z, axis=1) / se
    p = 2.0 * (1.0 - norm.cdf(np.abs(t)))
    return pd.DataFrame(
        {"expert": range(256), "r": mean, "t": t, "p": p, "n_situations": n}
    )


# ---------------------------------------------------------------------------
# Panel draw functions
# ---------------------------------------------------------------------------


def draw_panel_a(ax: plt.Axes, df: pd.DataFrame) -> None:
    """(a) Within-situation routing-rating associations with 95% CIs."""
    rows = []
    for target, tcol in [("ToM", "current_tom"), ("Social", "current_social")]:
        for feat in FEATS:
            rs = per_situation_r(df, feat, tcol)["r"].values
            rows.append((target, feat, rs))

    y_pos = np.arange(len(rows))
    colors = [TOM if t == "ToM" else SOCIAL for t, _, _ in rows]
    for y, (target, feat, rs) in zip(y_pos, rows):
        jitter = (np.random.default_rng(0).uniform(-0.18, 0.18, len(rs)) + y)
        ax.scatter(rs, jitter, s=4, alpha=0.28, color=colors[y], lw=0, zorder=2)
        s = fisher_summary(rs)
        ax.errorbar(
            [s["mean"]], [y], xerr=[[s["mean"] - s["ci_lo"]], [s["ci_hi"] - s["mean"]]],
            fmt="D", ms=4.5, color=colors[y], ecolor=colors[y], elinewidth=1.0,
            capsize=2.0, zorder=3,
        )
        stars = "***" if s["p"] < 1e-4 else ("**" if s["p"] < 1e-2 else ("*" if s["p"] < 0.05 else "n.s."))
        ax.text(
            0.985, y, f"{s['mean']:+.2f}{stars}",
            transform=ax.get_yaxis_transform(), ha="right", va="center",
            fontsize=6, color=colors[y], fontweight="bold",
        )
    ax.axhline(2.5, color=GRAY, lw=0.5, ls=":")
    ax.axvline(0, color=GRAY, lw=0.7, ls="--", zorder=1)
    ax.set_yticks(y_pos)
    tick_labels = [
        f"{'ToM' if r[0] == 'ToM' else 'Social'} {FEAT_SHORT[i % 3]}"
        for i, r in enumerate(rows)
    ]
    ax.set_yticklabels(tick_labels, fontsize=5.3)
    ax.set_ylim(-0.5, len(rows) - 0.5)
    ax.set_xlim(-1.1, 1.12)
    ax.set_xlabel("Mean within-situation Pearson r (95% CI)")
    ax.text(
        0.16, 1.0, "N = 36 situations", transform=ax.transAxes,
        ha="left", va="bottom", fontsize=6, color=GRAY,
    )


def draw_panel_b(ax: plt.Axes, model_dfs: dict[str, pd.DataFrame]) -> None:
    """(b) Cross-model replication of the entropy-SD signature and margin."""
    model_colors = {
        "Qwen3.6-35B-A3B": (QWEN, "Qwen3.6"),
        "Gemma-4-26B-A4B": (GEMMA, "Gemma-4"),
        "gpt-oss-120b": (GPTOSS, "gpt-oss-120b"),
        "Mistral-Small-4-119B-2603": (MISTRAL, "Mistral-4"),
    }
    models = [(name, model_dfs[name], model_colors[name][0], model_colors[name][1]) for name in model_dfs]
    features = [
        ("prefix_entropy_std", "Entropy SD"),
        ("prefix_margin_mean", "Margin mean"),
    ]
    rows = []
    for mname, mdf, mcolor, mshort in models:
        for feat, flabel in features:
            rs = per_situation_r(mdf, feat, "current_tom")["r"].values
            rows.append((mshort, flabel, rs, mcolor))

    y_pos = np.arange(len(rows))
    ax.axvline(0, color=GRAY, lw=0.7, ls="--")
    for y, (mshort, flabel, rs, color) in zip(y_pos, rows):
        s = fisher_summary(rs)
        marker = "o" if flabel == "Entropy SD" else "s"
        ax.errorbar(
            [s["mean"]], [y], xerr=[[s["mean"] - s["ci_lo"]], [s["ci_hi"] - s["mean"]]],
            fmt=marker, ms=4.5, color=color, mec="white", mew=0.4,
            ecolor=color, elinewidth=1.0, capsize=2.0,
        )
        ax.text(
            1.33, y, f"{s['mean']:+.2f}  p={s['p']:.1e}",
            ha="right", va="center",
            fontsize=5.5, color=color,
        )
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{m} / {f}" for m, f, _, _ in rows], fontsize=5.3)
    ax.set_ylim(-0.5, len(rows) - 0.5)
    ax.set_xlim(-1.15, 1.5)
    ax.set_xlabel("Mean within-situation r vs ToM (95% CI, N = 36)")
    for mname, mdf, mcolor, mshort in models:
        ax.plot([], [], "o", color=mcolor, label=mshort)
    ax.legend(
        loc="lower left", bbox_to_anchor=(0.02, 0.03),
        frameon=False, fontsize=4.8, handlelength=1.0, ncol=2,
    )
    ax.axhline(1.5, color=GRAY, lw=0.5, ls=":")


def draw_panel_c(ax: plt.Axes, df: pd.DataFrame) -> None:
    """(c) Incremental prediction of the routing features over lexical baseline."""
    targets = [("ToM", "current_tom", TOM), ("Social", "current_social", SOCIAL)]
    positions = []
    for i, (label, tcol, color) in enumerate(targets):
        lex = loo_within_situation(df, tcol, use_routing=False)["r"].values
        full = loo_within_situation(df, tcol, use_routing=True)["r"].values
        sl, sf = fisher_summary(lex), fisher_summary(full)
        delta = sf["mean"] - sl["mean"]
        n_pos = int(np.sum(full - lex > 0))
        x0, x1 = i * 2.0, i * 2.0 + 0.8
        positions.append((x0, x1, sl, sf, delta, n_pos, color))

    for x0, x1, sl, sf, delta, n_pos, color in positions:
        ax.errorbar(
            [x0], [sl["mean"]], yerr=[[sl["mean"] - sl["ci_lo"]], [sl["ci_hi"] - sl["mean"]]],
            fmt="o", ms=4.5, color=GRAY, ecolor=GRAY, elinewidth=1.0, capsize=2.0,
        )
        ax.errorbar(
            [x1], [sf["mean"]], yerr=[[sf["mean"] - sf["ci_lo"]], [sf["ci_hi"] - sf["mean"]]],
            fmt="o", ms=4.5, color=color, ecolor=color, elinewidth=1.0, capsize=2.0,
        )
        ax.plot([x0, x1], [sl["mean"], sf["mean"]], color=color, lw=1.0, alpha=0.7)
        ax.text(
            x1 + 0.24, (sl["mean"] + sf["mean"]) / 2,
            f"$\\Delta r$ = {delta:+.2f}\n{n_pos}/36",
            ha="left", va="center", fontsize=5.5, color=color,
        )
    ax.set_xticks([p[0] + 0.4 for p in positions])
    ax.set_xticklabels(["ToM ratings", "Social ratings"])
    ax.set_xlim(-0.45, 4.0)
    ax.set_ylim(0.35, 1.05)
    ax.set_yticks(np.arange(0.4, 1.01, 0.1))
    ax.set_ylabel("Leave-one-timepoint-out CV r (mean of 36 situations)")
    ax.plot([], [], "o", color=GRAY, label="Lexical baseline")
    ax.plot([], [], "o", color="black", label="+ Routing features")
    ax.legend(
        loc="lower left", bbox_to_anchor=(1.0, 1.02),
        frameon=False, fontsize=5.5,
    )


def draw_heatmap(
    ax: plt.Axes, matrix: pd.DataFrame, order: list[int],
    vmin: float, vmax: float, title: str,
) -> None:
    """One 8x8 similarity heatmap with numeric annotations."""
    mat = matrix.loc[order, [f"narrative{n}" for n in order]].values
    im = ax.imshow(mat, vmin=vmin, vmax=vmax, cmap="viridis", aspect="auto")
    labels = [f"N{n}" for n in order]
    ax.set_xticks(range(len(order)), labels)
    ax.tick_params(axis="x", labelsize=5)
    ax.set_yticks(range(len(order)), labels)
    ax.set_xticks(np.arange(-0.5, len(order), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(order), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.8)
    ax.tick_params(which="minor", length=0)
    ax.set_title(title, fontsize=7.5, pad=4)
    return im


def draw_panel_d(ax: plt.Axes) -> None:
    """(d) Cross-narrative expert-path similarity matrices (ToM, social)."""
    tom = load_similarity_matrix(EXPERT_DIR / "path_similarity_tom.csv")
    soc = load_similarity_matrix(EXPERT_DIR / "path_similarity_social.csv")
    order = cluster_narrative_order(tom)
    vmin = min(tom.values.min(), soc.values.min())
    vmax = 1.0
    gs = GridSpecFromSubplotSpec(1, 2, subplot_spec=ax.get_subplotspec(), wspace=0.10)
    ax1 = ax.figure.add_subplot(gs[0, 0])
    ax2 = ax.figure.add_subplot(gs[0, 1])
    im1 = draw_heatmap(ax1, tom, order, vmin, vmax, "ToM")
    draw_heatmap(ax2, soc, order, vmin, vmax, "Social")
    ax1.set_xticklabels([])
    ax2.set_yticklabels([])
    cbar = ax.figure.colorbar(im1, ax=[ax1, ax2], shrink=0.85, pad=0.03)
    cbar.ax.tick_params(labelsize=5.5)
    cbar.set_label("Path similarity r", fontsize=6, labelpad=3)
    for a in (ax1, ax2):
        a.tick_params(labelsize=5.5)
    ax.text(
        0.02, 0.03, "8 narratives, 72 situations",
        transform=ax.transAxes, fontsize=5.5, color=GRAY, va="bottom",
    )
    ax.axis("off")


def draw_panel_e(ax: plt.Axes) -> None:
    """(e) High- vs low-rating moment control, 28 paired narrative pairs."""
    gs = GridSpecFromSubplotSpec(1, 2, subplot_spec=ax.get_subplotspec(), wspace=0.35)
    stats = []
    for k, target in enumerate(TARGETS):
        axk = ax.figure.add_subplot(gs[0, k])
        top = load_similarity_matrix(
            EXPERT_DIR / f"path_similarity_control_top67_{target}.csv"
        )
        bottom = load_similarity_matrix(
            EXPERT_DIR / f"path_similarity_control_bottom33_{target}.csv"
        )
        tv, bv = upper_triangle(top), upper_triangle(bottom)
        color = TOM if target == "tom" else SOCIAL
        rng = np.random.default_rng(0)
        for i in range(len(tv)):
            axk.plot(
                [0, 1], [tv[i], bv[i]], color=GRAY, lw=0.4, alpha=0.25,
                zorder=1,
            )
        st, sb = fisher_summary(tv), fisher_summary(bv)
        z_t, z_b = np.arctanh(np.clip(tv, -0.9999, 0.9999)), np.arctanh(np.clip(bv, -0.9999, 0.9999))
        t_stat, p_val = ttest_rel(z_t, z_b)
        for x, s in [(0, st), (1, sb)]:
            axk.errorbar(
                [x], [s["mean"]],
                yerr=[[s["mean"] - s["ci_lo"]], [s["ci_hi"] - s["mean"]]],
                fmt="D", ms=5, color=color, ecolor=color, elinewidth=1.2,
                capsize=2.5, zorder=3,
            )
        axk.set_xticks([0, 1])
        axk.set_xticklabels(["Top 67%", "Bottom 33%"], fontsize=6)
        axk.set_xlim(-0.3, 1.3)
        axk.set_ylim(0.5, 1.03)
        axk.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
        axk.set_ylabel("Pairwise path similarity r" if k == 0 else "", fontsize=6)
        axk.text(
            0.5, 1.03, "ToM" if target == "tom" else "Social",
            transform=axk.transAxes, ha="center", va="bottom",
            fontsize=7.5, fontweight="bold", color=color,
        )
        name = "ToM" if target == "tom" else "social"
        stats.append(
            f"{name} {st['mean']:.3f} vs {sb['mean']:.3f}, "
            f"t({len(tv) - 1}) = {t_stat:.2f}, p = {p_val:.1e}"
        )
    ax.text(
        0.5, -0.10,
        "28 narrative pairs, full72\n"
        + "\n".join(stats)
        + "\ngray lines: one narrative pair each",
        transform=ax.transAxes, ha="center", va="top",
        fontsize=5, color=GRAY,
    )
    ax.axis("off")


def draw_panel_f(ax: plt.Axes, qwen: pd.DataFrame) -> None:
    """(f) 3-dim summaries do not transfer; 40-layer paths are stable."""
    gs = GridSpecFromSubplotSpec(1, 2, subplot_spec=ax.get_subplotspec(), wspace=0.38)
    ax1 = ax.figure.add_subplot(gs[0, 0])
    ax2 = ax.figure.add_subplot(gs[0, 1])

    # Left: leave-one-narrative-out CV with 3-dim routing summaries vs lexicon.
    nars = sorted(qwen["narrative"].unique())
    for target, tcol, color in [("ToM", "current_tom", TOM), ("Social", "current_social", SOCIAL)]:
        lex = loocv_by_narrative(qwen, tcol, ["prefix_tokens"])
        rt = loocv_by_narrative(qwen, tcol, FEATS)
        xs = np.arange(len(nars))
        ax1.plot(xs, [lex[n] for n in nars], ls="--", lw=0.9, color=color,
                 marker="o", ms=3, alpha=0.75)
        ax1.plot(xs, [rt[n] for n in nars], ls="-", lw=1.0, color=color,
                 marker="o", ms=3)
    ax1.axhline(0, color=GRAY, lw=0.5)
    ax1.set_xticks(np.arange(len(nars)))
    ax1.set_xticklabels([f"N{n}" for n in nars])
    ax1.set_ylim(-1.0, 1.0)
    ax1.set_xlabel("Held-out narrative (direct36)", fontsize=6)
    ax1.set_ylabel("Cross-narrative CV r", fontsize=6)
    ax1.plot([], [], ls="-", color=TOM, label="ToM routing")
    ax1.plot([], [], ls="--", color=TOM, label="ToM lexical")
    ax1.plot([], [], ls="-", color=SOCIAL, label="Social routing")
    ax1.plot([], [], ls="--", color=SOCIAL, label="Social lexical")
    ax1.set_title("3-dim summaries", fontsize=7)

    # Right: per-narrative mean cross-narrative path similarity (full72).
    for target, color in [("tom", TOM), ("social", SOCIAL)]:
        mat = load_similarity_matrix(EXPERT_DIR / f"path_similarity_{target}.csv")
        means = narrative_mean_similarity(mat)
        xs = np.arange(len(means))
        ax2.scatter(xs, means.values, s=9, color=color, zorder=3)
        s = fisher_summary(means.values)
        ax2.errorbar(
            [-0.35], [s["mean"]],
            yerr=[[s["mean"] - s["ci_lo"]], [s["ci_hi"] - s["mean"]]],
            fmt="D", ms=4, color=color, ecolor=color, elinewidth=1.0, capsize=2.0,
        )
    ax2.set_xticks(np.arange(8))
    ax2.set_xticklabels([f"N{n}" for n in range(1, 9)], fontsize=5.5)
    ax2.set_ylim(0.55, 1.02)
    ax2.set_xlim(-0.7, 7.5)
    ax2.set_xlabel("Narrative (full72)", fontsize=6)
    ax2.set_ylabel("Mean path similarity r", fontsize=6)
    ax2.set_title("40-layer paths", fontsize=7)
    ax2.plot([], [], "o", color=TOM, label="ToM")
    ax2.plot([], [], "o", color=SOCIAL, label="Social")
    ax2.legend(loc="lower right", frameon=False, fontsize=5)
    from matplotlib.lines import Line2D
    legend_handles = [
        Line2D([], [], ls="-", color=TOM, lw=1.2, label="ToM routing"),
        Line2D([], [], ls="--", color=TOM, lw=1.0, label="ToM lexical"),
        Line2D([], [], ls="-", color=SOCIAL, lw=1.2, label="Social routing"),
        Line2D([], [], ls="--", color=SOCIAL, lw=1.0, label="Social lexical"),
    ]
    ax.legend(
        handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, -0.06),
        ncol=4, frameon=False, fontsize=4.8, handlelength=1.4, columnspacing=0.9,
    )
    ax.axis("off")


def draw_panel_g(ax: plt.Axes, df: pd.DataFrame) -> None:
    """(g) Layer-specific mean ToM selectivity of the 40 pathway experts."""
    lm = pd.read_csv(EXPERT_DIR / "layer_map_tom.csv")
    sel = expert_selectivity(df, "tom").set_index("expert")
    prof = sel.loc[lm["expert"]].copy()
    prof["layer"] = lm["dominant_layer"].values
    agg = (
        prof.groupby("layer")
        .agg(n=("r", "size"), mean_r=("r", "mean"))
        .reset_index()
        .sort_values("layer")
    )
    y = np.arange(len(agg))
    colors = np.where(agg["mean_r"].values >= 0, POSITIVE, NEGATIVE)
    ax.barh(y, agg["mean_r"].values, height=0.7, color=colors, alpha=0.85)
    ax.axvline(0, color="black", lw=0.6)
    for yi, row in zip(y, agg.itertuples()):
        if abs(row.mean_r) < 0.05:
            continue
        offset = 0.015 if row.mean_r >= 0 else -0.015
        ha = "left" if row.mean_r >= 0 else "right"
        ax.text(
            row.mean_r + offset, yi, f"n={int(row.n)}",
            va="center", ha=ha, fontsize=4.2, color=GRAY,
        )
    ax.set_yticks(y)
    ax.set_yticklabels([str(int(l)) for l in agg["layer"]], fontsize=5)
    ax.set_ylim(-0.6, len(agg) - 0.4)
    ax.set_xlim(-0.6, 0.5)
    ax.set_xticks([-0.4, -0.2, 0.0, 0.2, 0.4])
    ax.set_xlabel("Mean ToM selectivity r (within-situation)", fontsize=6)
    ax.set_ylabel("Layer", fontsize=6)
    ax.text(
        0.99, 0.97, "40 pathway experts, full72",
        transform=ax.transAxes, ha="right", va="top", fontsize=5.5, color=GRAY,
    )


def draw_panel_h(ax: plt.Axes, df: pd.DataFrame) -> None:
    """(h) Functional overlap of significant positive ToM and social experts."""
    sel_tom = expert_selectivity(df, "tom")
    sel_soc = expert_selectivity(df, "social")
    tom_pos = (sel_tom["p"] < 0.05) & (sel_tom["r"] > 0)
    soc_pos = (sel_soc["p"] < 0.05) & (sel_soc["r"] > 0)
    n_tom_only = int((tom_pos & ~soc_pos).sum())
    n_shared = int((tom_pos & soc_pos).sum())
    n_soc_only = int((soc_pos & ~tom_pos).sum())
    n_neither = 256 - n_tom_only - n_shared - n_soc_only

    cats = ["Social-selective\nonly", "Shared\nToM + social", "ToM-selective\nonly"]
    vals = [n_soc_only, n_shared, n_tom_only]
    colors = [SOCIAL, SHARED, TOM]
    bars = ax.barh(cats, vals, color=colors, alpha=0.9, height=0.62)
    for b, v in zip(bars, vals):
        ax.text(
            b.get_width() + 4, b.get_y() + b.get_height() / 2, str(v),
            va="center", fontsize=6.5,
        )
    ax.set_xlim(0, 35)
    ax.set_xlabel("Number of experts (of 256)", fontsize=6)
    ax.set_xticks([0, 10, 20, 30])
    ax.tick_params(axis="y", labelsize=5.5)
    ax.text(
        0.01, 0.06,
        f"significant positive selectivity, p < 0.05 (full72); "
        f"{n_neither}/256 show none",
        transform=ax.transAxes, fontsize=5, va="bottom", ha="left", color=GRAY,
    )


def draw_panel_i(ax: plt.Axes, df: pd.DataFrame) -> None:
    """(i) Case-study time series: ToM tracks, social anti-tracks."""
    gs = GridSpecFromSubplotSpec(1, 2, subplot_spec=ax.get_subplotspec(), wspace=0.0)
    traces = {}
    for narrative, situation, target, label in EXAMPLES:
        experts = load_expert_list(target)
        traces[(narrative, situation)] = alignment_trace(
            df, target, experts, narrative, situation
        )
    ax1 = ax.figure.add_subplot(gs[0, 0])
    ax2 = ax.figure.add_subplot(gs[0, 1], sharey=ax1)
    twin1 = draw_timeseries(
        ax1, traces[(6, 7)], "ToM pathway (N6, S7)",
        note_fontsize=5.5, legend_fontsize=5.5, show_legend=False,
    )
    twin2 = draw_timeseries(
        ax2, traces[(6, 6)], "Social pathway (N6, S6)",
        inverted=True, note_fontsize=5.5, legend_fontsize=5.5,
        show_legend=False,
    )
    ax1.set_title("ToM pathway (N6, S7)", fontsize=6)
    ax2.set_title("Social pathway (N6, S6)", fontsize=6)
    twin1.set_yticks([])
    twin1.set_ylabel("")
    twin2.set_yticks([])
    twin2.set_ylabel("")
    ax2.set_ylabel("")
    ax2.set_xticklabels([])
    ax2.set_xlabel("")
    from matplotlib.lines import Line2D
    legend_handles = [
        Line2D([], [], color="black", lw=1.4, label="Human rating"),
        Line2D([], [], color=SOCIAL, lw=1.4, label="Path alignment (z)"),
        Line2D([], [], color="#ff7f0e", lw=1.2, ls="--",
               label="Inverted alignment (-z)"),
    ]
    ax.legend(
        handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, -0.12),
        ncol=3, frameon=False, fontsize=5, handlelength=1.4, columnspacing=0.9,
    )
    ax.axis("off")


# ---------------------------------------------------------------------------
# Figure assembly
# ---------------------------------------------------------------------------


def build_figure(out_pdf: Path, out_png: Path, dpi: int = 300) -> None:
    """Assemble and save the 3x3 Miao2025 Result 1 figure."""
    qwen = load_qwen_timepoints()
    model_dfs = {
        "Qwen3.6-35B-A3B": qwen,
        "Gemma-4-26B-A4B": load_model_timepoints(GEMMA_DIR),
        "gpt-oss-120b": load_model_timepoints(GPTOSS_DIR),
        "Mistral-Small-4-119B-2603": load_model_timepoints(MISTRAL_DIR),
    }
    vectors = load_expert_vectors()

    fig = plt.figure(figsize=(7.08, 8.7))
    gs = GridSpec(
        3, 3, figure=fig, hspace=0.62, wspace=0.34,
        left=0.135, right=0.985, top=0.955, bottom=0.055,
    )
    panels = [
        (0, 0, draw_panel_a, (qwen,), "a"),
        (0, 1, draw_panel_b, (model_dfs,), "b"),
        (0, 2, draw_panel_c, (qwen,), "c"),
        (1, 0, draw_panel_d, (), "d"),
        (1, 1, draw_panel_e, (), "e"),
        (1, 2, draw_panel_f, (qwen,), "f"),
        (2, 0, draw_panel_g, (vectors,), "g"),
        (2, 1, draw_panel_h, (vectors,), "h"),
        (2, 2, draw_panel_i, (vectors,), "i"),
    ]
    for row, col, func, args, label in panels:
        ax = fig.add_subplot(gs[row, col])
        func(ax, *args)
        ax.text(
            0.005, 1.0, f"({label})", transform=ax.transAxes,
            fontsize=9, fontweight="bold", va="bottom", ha="left",
        )

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, dpi=dpi)
    fig.savefig(out_png, dpi=dpi)
    plt.close(fig)


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Build the 3x3 Miao2025 Result 1 composite figure."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path.home() / "paper_brainScope" / "paper" / "figures",
    )
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()
    out_pdf = args.out_dir / "fig1_miao_path_similarity_3x3.pdf"
    out_png = args.out_dir / "fig1_miao_path_similarity_3x3.png"
    build_figure(out_pdf, out_png, dpi=args.dpi)
    # The LaTeX source references the non-suffixed filename; keep both in sync.
    build_figure(
        args.out_dir / "fig1_miao_path_similarity.pdf",
        args.out_dir / "fig1_miao_path_similarity.png",
        dpi=args.dpi,
    )
    print(f"Saved: {out_pdf}")
    print(f"Saved: {out_png}")


if __name__ == "__main__":
    main()
