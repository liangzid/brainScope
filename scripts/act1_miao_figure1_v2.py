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
from matplotlib import patheffects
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
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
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


def cross_dimension_matrices(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Same-dimension and cross-dimension narrative similarity matrices.

    Builds a per-narrative mean activation vector over the union of the 40 ToM
    and 40 social pathway experts, then returns (ToM-ToM, social-social,
    ToM-social) Pearson similarity matrices indexed by narrative.
    """
    tom_exp = load_expert_list("tom")
    soc_exp = load_expert_list("social")
    union = sorted(set(tom_exp) | set(soc_exp))
    pos = {e: i for i, e in enumerate(union)}
    tom_idx = [pos[e] for e in tom_exp]
    soc_idx = [pos[e] for e in soc_exp]

    def narrative_vectors(experts, positions):
        out = {}
        for nar, g in df.groupby("narrative"):
            vec = np.zeros(len(union))
            acts = g[[f"e{e}" for e in experts]].values.astype(float)
            vec[positions] = acts.mean(axis=0)
            out[int(nar)] = vec
        return out

    tom_vec = narrative_vectors(tom_exp, tom_idx)
    soc_vec = narrative_vectors(soc_exp, soc_idx)
    nars = sorted(tom_vec)

    # Simpler explicit construction to keep the semantics clear.
    def build(vec_a, vec_b):
        return pd.DataFrame(
            [[pearsonr(vec_a[i], vec_b[j])[0] for j in nars] for i in nars],
            index=nars,
            columns=[f"narrative{n}" for n in nars],
        )

    return build(tom_vec, tom_vec), build(soc_vec, soc_vec), build(tom_vec, soc_vec)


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
        ax.scatter(rs, jitter, s=5, alpha=0.28, color=colors[y], lw=0, zorder=2)
        s = fisher_summary(rs)
        ax.errorbar(
            [s["mean"]], [y], xerr=[[s["mean"] - s["ci_lo"]], [s["ci_hi"] - s["mean"]]],
            fmt="D", ms=5.5, color=colors[y], ecolor=colors[y], elinewidth=1.1,
            capsize=2.0, zorder=3,
        )
        stars = "***" if s["p"] < 1e-4 else ("**" if s["p"] < 1e-2 else ("*" if s["p"] < 0.05 else "n.s."))
        ax.text(
            1.27, y, f"{s['mean']:+.2f} {stars}",
            ha="right", va="center",
            fontsize=6.5, color="black", fontweight="bold",
            path_effects=[patheffects.withStroke(linewidth=2.5, foreground="white")],
        )
    ax.axhline(2.5, color=GRAY, lw=0.5, ls=":")
    ax.axvline(0, color=GRAY, lw=0.7, ls="--", zorder=1)
    ax.set_yticks(y_pos)
    feat_short = {"prefix_entropy_mean": "EntM", "prefix_entropy_std": "EntSD", "prefix_margin_mean": "Marg"}
    tick_labels = []
    tick_colors = []
    for target, feat, _ in rows:
        tick_labels.append(f"{'ToM' if target == 'ToM' else 'Soc'}·{feat_short[feat]}")
        tick_colors.append(TOM if target == "ToM" else SOCIAL)
    ax.set_yticklabels(tick_labels, fontsize=6)
    for tick, color in zip(ax.get_yticklabels(), tick_colors):
        tick.set_color(color)
        tick.set_fontweight("bold")
    ax.set_ylim(-0.5, len(rows) - 0.5)
    ax.set_xlim(-1.1, 1.32)
    ax.set_xlabel("Mean within-situation Pearson r (95% CI)")
    ax.text(
        0.5, 1.0, "N = 36 situations", transform=ax.transAxes,
        ha="center", va="bottom", fontsize=7, color=GRAY,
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
            fmt=marker, ms=5.5, color=color, mec="white", mew=0.5,
            ecolor=color, elinewidth=1.0, capsize=2.0,
        )
        ax.text(
            1.33, y, f"{s['mean']:+.2f}  p={s['p']:.1e}",
            ha="right", va="center",
            fontsize=6.5, color="black",
            path_effects=[patheffects.withStroke(linewidth=2.2, foreground="white")],
        )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(["E", "M"] * len(model_dfs), fontsize=6.0)
    for tick, row in zip(ax.get_yticklabels(), rows):
        tick.set_color(row[3])
        tick.set_fontweight("bold")
    ax.set_ylabel("E = entropy SD, M = margin mean", fontsize=5.8, labelpad=2)
    ax.tick_params(axis="y", pad=2)
    ax.set_ylim(-0.5, len(rows) - 0.5)
    ax.set_xlim(-1.15, 1.5)
    ax.set_xlabel("Mean within-situation r vs ToM (95% CI)")
    for mname, mdf, mcolor, mshort in models:
        ax.plot([], [], "o", color=mcolor, label=mshort)
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.20),
        frameon=False, fontsize=5.5, handlelength=1.0, ncol=4,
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

    ax.grid(axis="y", alpha=0.25, lw=0.5, zorder=0)
    for x0, x1, sl, sf, delta, n_pos, color in positions:
        ax.errorbar(
            [x0], [sl["mean"]], yerr=[[sl["mean"] - sl["ci_lo"]], [sl["ci_hi"] - sl["mean"]]],
            fmt="o", ms=5.5, color=GRAY, ecolor=GRAY, elinewidth=1.1, capsize=2.0,
        )
        ax.errorbar(
            [x1], [sf["mean"]], yerr=[[sf["mean"] - sf["ci_lo"]], [sf["ci_hi"] - sf["mean"]]],
            fmt="o", ms=5.5, color=color, ecolor=color, elinewidth=1.1, capsize=2.0,
        )
        ax.plot([x0, x1], [sl["mean"], sf["mean"]], color=color, lw=1.2, alpha=0.75)
        ax.text(
            x1 + 0.24, (sl["mean"] + sf["mean"]) / 2,
            f"$\\Delta r$ = {delta:+.2f}\n{n_pos}/36",
            ha="left", va="center", fontsize=6.5, color=color,
        )
    ax.set_xticks([p[0] + 0.4 for p in positions])
    ax.set_xticklabels(["ToM ratings", "Social ratings"])
    ax.set_xlim(-0.45, 4.0)
    ax.set_ylim(0.35, 1.05)
    ax.set_yticks(np.arange(0.4, 1.01, 0.1))
    ax.set_ylabel("LOO CV r (36 situations)")
    ax.plot([], [], "o", color=GRAY, label="Lexical baseline")
    ax.plot([], [], "o", color="black", label="+ Routing features")
    ax.legend(
        loc="lower left", bbox_to_anchor=(0.03, 0.05),
        frameon=False, fontsize=5.5,
    )


def draw_heatmap(
    ax: plt.Axes, matrix: pd.DataFrame, order: list[int],
    vmin: float, vmax: float, title: str, x_every_other: bool = False,
    cmap: str = "Blues",
) -> None:
    """One 8x8 similarity heatmap with numeric annotations."""
    mat = matrix.loc[order, [f"narrative{n}" for n in order]].values
    im = ax.imshow(mat, vmin=vmin, vmax=vmax, cmap=cmap, aspect="auto")
    labels = [f"N{n}" for n in order]
    if x_every_other:
        labels = [lab if i % 2 == 0 else "" for i, lab in enumerate(labels)]
    ax.set_xticks(range(len(order)), labels, fontsize=4.5)
    ax.tick_params(axis="x", labelsize=4.5, pad=1)
    ax.set_yticks(range(len(order)), labels, fontsize=4.8)
    ax.tick_params(axis="y", labelsize=4.8, pad=2)
    ax.set_xticks(np.arange(-0.5, len(order), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(order), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.6, alpha=0.9)
    ax.tick_params(which="minor", length=0)
    ax.text(
        0.97, 0.97, title, transform=ax.transAxes,
        fontsize=8, va="top", ha="right",
        path_effects=[patheffects.withStroke(linewidth=2, foreground="white")],
    )
    return im


def draw_panel_d(ax: plt.Axes) -> None:
    """(d) Same-dimension and cross-dimension narrative path similarity."""
    tom, soc, cross = cross_dimension_matrices(load_expert_vectors())
    order = cluster_narrative_order(tom)
    vmin = min(tom.values.min(), soc.values.min(), cross.values.min())
    vmax = max(tom.values.max(), soc.values.max(), cross.values.max())
    gs = GridSpecFromSubplotSpec(1, 3, subplot_spec=ax.get_subplotspec(), wspace=0.14)
    ax1 = ax.figure.add_subplot(gs[0, 0])
    ax2 = ax.figure.add_subplot(gs[0, 1])
    ax3 = ax.figure.add_subplot(gs[0, 2])
    im1 = draw_heatmap(ax1, tom, order, vmin, vmax, "ToM", x_every_other=True, cmap="RdBu_r")
    draw_heatmap(ax2, soc, order, vmin, vmax, "Social", x_every_other=True, cmap="RdBu_r")
    draw_heatmap(ax3, cross, order, vmin, vmax, "ToM-Social", x_every_other=True, cmap="RdBu_r")
    ax2.set_yticklabels([])
    ax3.set_yticklabels([])
    cbar = ax.figure.colorbar(im1, ax=[ax1, ax2, ax3], shrink=0.74, pad=0.02)
    cbar.ax.tick_params(labelsize=6.5)
    cbar.set_label("Path similarity r", fontsize=7, labelpad=3)
    for a in (ax1, ax2):
        a.tick_params(labelsize=5.5)
    ax3.tick_params(labelsize=5.5)
    ax.text(
        0.02, 0.03, "8 narratives, 72 situations",
        transform=ax.transAxes, fontsize=5.5, color=GRAY, va="bottom",
    )
    ax.axis("off")


def draw_panel_e(ax: plt.Axes) -> None:
    """(e) High- vs low-rating moment control, 28 paired narrative pairs."""
    gs = GridSpecFromSubplotSpec(1, 2, subplot_spec=ax.get_subplotspec(), wspace=0.35)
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
                [0, 1], [tv[i], bv[i]], color=GRAY, lw=0.5, alpha=0.18,
                zorder=1,
            )
        st, sb = fisher_summary(tv), fisher_summary(bv)
        z_t, z_b = np.arctanh(np.clip(tv, -0.9999, 0.9999)), np.arctanh(np.clip(bv, -0.9999, 0.9999))
        t_stat, p_val = ttest_rel(z_t, z_b)
        for x, s in [(0, st), (1, sb)]:
            axk.errorbar(
                [x], [s["mean"]],
                yerr=[[s["mean"] - s["ci_lo"]], [s["ci_hi"] - s["mean"]]],
                fmt="D", ms=6, color=color, ecolor=color, elinewidth=1.3,
                capsize=2.5, zorder=3,
            )
        axk.set_xticks([0, 1])
        axk.set_xticklabels(["Top 67%", "Bottom 33%"], fontsize=6, rotation=12)
        axk.set_xlim(-0.3, 1.3)
        axk.set_ylim(0.5, 1.03)
        axk.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
        axk.set_ylabel("Pairwise path similarity r" if k == 0 else "", fontsize=7)
        axk.text(
            0.5, 1.03, "ToM" if target == "tom" else "Social",
            transform=axk.transAxes, ha="center", va="bottom",
            fontsize=8.5, fontweight="bold", color=color,
        )
    ax.axis("off")


def draw_panel_f(ax: plt.Axes, qwen: pd.DataFrame) -> None:
    """(f) 3-dim summaries do not transfer; 40-layer paths are stable."""
    gs = GridSpecFromSubplotSpec(1, 2, subplot_spec=ax.get_subplotspec(), wspace=0.38)
    ax1 = ax.figure.add_subplot(gs[0, 0])
    ax2 = ax.figure.add_subplot(gs[0, 1])

    # Left: leave-one-narrative-out CV with 3-dim routing summaries vs lexicon.
    nars = sorted(qwen["narrative"].unique())
    conditions = [
        ("ToM", "current_tom", TOM, "routing"),
        ("ToM", "current_tom", TOM, "lexical"),
        ("Social", "current_social", SOCIAL, "routing"),
        ("Social", "current_social", SOCIAL, "lexical"),
    ]
    ax1.axhline(0, color=GRAY, lw=0.8, ls="--", zorder=1)
    for k, (label, tcol, color, kind) in enumerate(conditions):
        cols = FEATS if kind == "routing" else ["prefix_tokens"]
        rs = np.array([loocv_by_narrative(qwen, tcol, cols)[n] for n in nars])
        s = fisher_summary(rs)
        marker = "o" if kind == "routing" else "s"
        ax1.errorbar(
            [k], [s["mean"]],
            yerr=[[s["mean"] - s["ci_lo"]], [s["ci_hi"] - s["mean"]]],
            fmt=marker, ms=5.5, color=color, ecolor=color,
            elinewidth=1.1, capsize=2.5, zorder=3,
        )
    ax1.set_xticks(np.arange(len(conditions)))
    ax1.set_xticklabels(
        ["ToM rout.", "ToM lex.", "Soc. rout.", "Soc. lex."],
        fontsize=5.8,
    )
    ax1.set_ylim(-0.9, 1.0)
    ax1.set_xlim(-0.5, 3.5)
    ax1.set_xlabel("Held-out narrative condition", fontsize=7)
    ax1.set_ylabel("Cross-narrative r", fontsize=7)
    ax1.plot([], [], "o", color=TOM, ms=5, label="ToM routing")
    ax1.plot([], [], "s", color=TOM, ms=4, label="ToM lexical")
    ax1.plot([], [], "o", color=SOCIAL, ms=5, label="Social routing")
    ax1.plot([], [], "s", color=SOCIAL, ms=4, label="Social lexical")
    ax1.text(
        0.98, 0.97, "3-dim summaries",
        transform=ax1.transAxes, fontsize=7.5, va="top", ha="right",
        path_effects=[patheffects.withStroke(linewidth=2, foreground="white")],
    )
    ax1.legend(loc="lower right", frameon=False, fontsize=5.8, handlelength=1.3)

    # Right: per-narrative mean cross-narrative path similarity (full72).
    for target, color in [("tom", TOM), ("social", SOCIAL)]:
        mat = load_similarity_matrix(EXPERT_DIR / f"path_similarity_{target}.csv")
        means = narrative_mean_similarity(mat)
        xs = np.arange(len(means))
        ax2.scatter(xs, means.values, s=12, color=color, zorder=3)
        s = fisher_summary(means.values)
        ax2.errorbar(
            [-0.35], [s["mean"]],
            yerr=[[s["mean"] - s["ci_lo"]], [s["ci_hi"] - s["mean"]]],
            fmt="D", ms=5, color=color, ecolor=color, elinewidth=1.1, capsize=2.0,
        )
    ax2.set_xticks(np.arange(8))
    ax2.set_xticklabels(
        [f"N{n}" if n % 2 == 1 else "" for n in range(1, 9)],
        fontsize=6.5,
    )
    ax2.set_ylim(0.55, 1.02)
    ax2.set_xlim(-0.7, 7.5)
    ax2.set_xlabel("Narrative (72)", fontsize=7)
    ax2.set_ylabel("Mean path similarity r", fontsize=7)
    ax2.text(
        0.98, 0.97, "40-layer paths",
        transform=ax2.transAxes, fontsize=7.5, va="top", ha="right",
        path_effects=[patheffects.withStroke(linewidth=2, foreground="white")],
    )
    ax2.plot([], [], "o", color=TOM, label="ToM")
    ax2.plot([], [], "o", color=SOCIAL, label="Social")
    ax2.legend(loc="lower right", frameon=False, fontsize=6)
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
    pos = agg["mean_r"].values >= 0
    colors = np.where(pos, POSITIVE, NEGATIVE)
    ax.axhline(0, color=GRAY, lw=0.8, ls="--", zorder=1)
    ax.scatter(
        agg["layer"].values, agg["mean_r"].values,
        s=8 + 10 * agg["n"].values, c=colors, alpha=0.85,
        edgecolor="white", lw=0.4, zorder=3,
    )
    for _, row in agg.nlargest(3, "mean_r").iterrows():
        ax.annotate(
            f"L{int(row.layer)}", (int(row.layer), row.mean_r),
            textcoords="offset points", xytext=(0, 7),
            ha="center", fontsize=5.5, color="black",
        )
    for _, row in agg.nsmallest(3, "mean_r").iterrows():
        ax.annotate(
            f"L{int(row.layer)}", (int(row.layer), row.mean_r),
            textcoords="offset points", xytext=(0, 7),
            ha="center", fontsize=5.5, color="black",
        )
    from scipy.stats import spearmanr
    rho, p_val = spearmanr(agg["layer"], agg["mean_r"])
    ax.text(
        0.03, 0.03,
        f"Spearman $\\rho$ = {rho:+.2f}, p = {p_val:.2f} (26 layers)",
        transform=ax.transAxes, fontsize=5.8, va="bottom", ha="left",
        color="black",
        path_effects=[patheffects.withStroke(linewidth=2, foreground="white")],
    )
    ax.set_xlim(-1, 41)
    ax.set_ylim(-0.58, 0.42)
    ax.set_xticks([1, 10, 20, 30, 40])
    ax.set_xlabel("Layer", fontsize=7)
    ax.set_ylabel("Mean ToM selectivity r", fontsize=7)
    ax.plot([], [], "o", color=POSITIVE, label="Positive selectivity")
    ax.plot([], [], "o", color=NEGATIVE, label="Negative selectivity")
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.14),
        frameon=False, fontsize=6, ncol=2,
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

    y_pos = [1, 0]
    cats = ["ToM-selective", "Social-selective"]
    exclusive = [n_tom_only, n_soc_only]
    mean_r_excl = [
        float(sel_tom.loc[tom_pos & ~soc_pos, "r"].mean()),
        float(sel_soc.loc[soc_pos & ~tom_pos, "r"].mean()),
    ]
    mean_r_shared_tom = float(sel_tom.loc[tom_pos & soc_pos, "r"].mean())
    mean_r_shared_soc = float(sel_soc.loc[tom_pos & soc_pos, "r"].mean())

    ax.barh(
        y_pos, exclusive, height=0.62, color=[TOM, SOCIAL], alpha=0.9,
        edgecolor="white", lw=0.5,
    )
    ax.barh(
        y_pos, [n_shared, n_shared], left=exclusive, height=0.62,
        color=SHARED, alpha=0.9, edgecolor="white", lw=0.5,
        label="Shared (ToM + social)",
    )
    for yi, v in zip(y_pos, exclusive):
        ax.text(v / 2, yi, f"{v}",
                ha="center", va="center", fontsize=6.5, color="white", fontweight="bold")
    for yi, v in zip(y_pos, [n_shared, n_shared]):
        ax.text(v + n_shared / 2, yi, f"{v}",
                ha="center", va="center", fontsize=6.5, color="black")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(cats, fontsize=6.5)
    ax.set_xlim(0, 70)
    ax.set_xlabel("Number of experts (of 256)", fontsize=7)
    ax.set_xticks([0, 20, 40, 60])
    ax.plot([], [], "s", color=TOM, ms=5, label="ToM-only")
    ax.plot([], [], "s", color=SOCIAL, ms=5, label="Social-only")
    ax.plot([], [], "s", color=SHARED, ms=5, label="Shared")
    ax.legend(loc="upper right", frameon=False, fontsize=6)
    ax.text(
        0.02, 0.04,
        f"{n_neither}/256 show no significant positive selectivity\n"
        f"mean $\\bar{{r}}$: ToM-only {mean_r_excl[0]:.2f}, "
        f"Social-only {mean_r_excl[1]:.2f}, "
        f"Shared {mean_r_shared_tom:.2f} / {mean_r_shared_soc:.2f}",
        transform=ax.transAxes, fontsize=5, va="bottom", ha="left",
        color="black",
        path_effects=[patheffects.withStroke(linewidth=1.8, foreground="white")],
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
        ax1, traces[(6, 7)], "",
        note_fontsize=6.5, legend_fontsize=6.5, show_legend=False,
    )
    twin2 = draw_timeseries(
        ax2, traces[(6, 6)], "",
        inverted=True, note_fontsize=6.5, legend_fontsize=6.5,
        show_legend=False,
    )
    ax1.text(
        0.02, 0.97, "ToM (N6, S7)",
        transform=ax1.transAxes, fontsize=7, va="top",
        path_effects=[patheffects.withStroke(linewidth=2, foreground="white")],
    )
    ax2.text(
        0.02, 0.97, "Social (N6, S6)",
        transform=ax2.transAxes, fontsize=7, va="top",
        path_effects=[patheffects.withStroke(linewidth=2, foreground="white")],
    )
    ax2.yaxis.set_visible(False)
    twin1.set_yticks([])
    twin1.set_ylabel("")
    twin2.set_yticks([])
    twin2.set_ylabel("")
    ax2.set_ylabel("")
    ax2.set_xticklabels([])
    ax2.set_xlabel("")
    from matplotlib.lines import Line2D
    legend_handles = [
        Line2D([], [], color="black", lw=1.4, label="Rating"),
        Line2D([], [], color=SOCIAL, lw=1.4, label="Path (z)"),
        Line2D([], [], color="#ff7f0e", lw=1.2, ls="--", label="Inverted (-z)"),
    ]
    ax1.legend(
        handles=legend_handles, loc="upper right",
        frameon=True, framealpha=0.92, fontsize=5.5,
        handlelength=1.2, columnspacing=0.8,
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

    fig = plt.figure(figsize=(8.6, 8.0))
    gs = GridSpec(
        3, 3, figure=fig, hspace=0.58, wspace=0.42,
        left=0.13, right=0.985, top=0.95, bottom=0.06,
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
