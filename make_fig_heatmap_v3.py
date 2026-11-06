#!/usr/bin/env python3
"""v3 ontology correlation heatmap (68 dims / 15 systems), 2026-11-05.

Same two-panel de-biased presentation as make_fig_heatmap_debiased.py,
upgraded to the v3 ontology: (a) raw Pearson, (b) leave-one-out
unit-mean partial correlations. Prints the full statistic set needed for
the paper caption (PC1 share, loading uniformity, off-diagonal mix,
within/between |r| at system and cluster level, permutation p).

Usage:
    uv run python make_fig_heatmap_v3.py [parquet_path]
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import tab20
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import squareform

from brainscope.benchmark.ontology_v3 import (
    SYSTEMS, CLUSTERS, ALL_DIMS_V3, SYSTEM_OF_DIM, check_ontology,
)

DATA_DEFAULT = Path.home() / "data_brainScope" / "benchmark_full" / "manifest_annotated_v3.parquet"
FIG_DIR = Path.home() / "paper_brainScope" / "paper" / "figures"

CLUSTER_ORDER = list(CLUSTERS)
SYSTEM_ORDER = [s for c in CLUSTER_ORDER for s in SYSTEMS if SYSTEMS[s]["cluster"] == c]
SYS_COLORS = {s: tab20(i % 20) for i, s in enumerate(SYSTEM_ORDER)}
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "DejaVu Serif", "Times New Roman"],
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
})


def loo_level_partial_corr(X: np.ndarray) -> np.ndarray:
    """Partial correlations, each dim residualized on the mean of the others."""
    Xs = (X - X.mean(0)) / X.std(0)
    loo = np.column_stack([np.delete(Xs, j, axis=1).mean(1) for j in range(Xs.shape[1])])
    resid = np.empty_like(Xs)
    for j in range(Xs.shape[1]):
        beta = np.polyfit(loo[:, j], Xs[:, j], 1)
        resid[:, j] = Xs[:, j] - np.polyval(beta, loo[:, j])
    return np.corrcoef(resid, rowvar=False)


def perm_test(R: np.ndarray, groups: np.ndarray, n_perm: int = 30000, seed: int = 0) -> float:
    """Permutation p for within-group minus between-group mean |r|."""
    p = R.shape[0]
    iu = np.triu_indices(p, 1)
    same = groups[iu[0]] == groups[iu[1]]
    ar = np.abs(R[iu])
    obs = ar[same].mean() - ar[~same].mean()
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(n_perm):
        g = rng.permutation(groups)
        sm = g[iu[0]] == g[iu[1]]
        if ar[sm].mean() - ar[~sm].mean() >= obs:
            cnt += 1
    return obs, (cnt + 1) / (n_perm + 1)


def report(X: np.ndarray, tag: str) -> None:
    R = np.corrcoef(X, rowvar=False)
    iu = np.triu_indices_from(R, 1)
    r = R[iu]
    sys_g = np.array([SYSTEM_OF_DIM[d] for d in ALL_DIMS_V3])
    clu_g = np.array([SYSTEMS[SYSTEM_OF_DIM[d]]["cluster"] for d in ALL_DIMS_V3])
    same_sys = sys_g[iu[0]] == sys_g[iu[1]]
    same_clu = clu_g[iu[0]] == clu_g[iu[1]]
    Xz = (X - X.mean(0)) / X.std(0)
    _, S, Vt = np.linalg.svd(Xz, full_matrices=False)
    pc1 = Vt[0] * np.sign(Vt[0][0])
    n_pos_load = int((pc1 > 0.5 * np.abs(pc1).max()).sum())
    print(f"[{tag}] off-diag mean={r.mean():+.3f} frac>0={np.mean(r > 0):.3f} "
          f"frac>0.3={np.mean(r > 0.3):.3f}")
    print(f"  PC1 var share={(S**2 / (S**2).sum())[0]:.1%}, "
          f"loadings>0.5*max: {n_pos_load}/{len(ALL_DIMS_V3)}")
    ar = np.abs(r)
    print(f"  |r| sys within={ar[same_sys].mean():.3f} between={ar[~same_sys].mean():.3f}"
          f" | cluster within={ar[same_clu].mean():.3f} between={ar[~same_clu].mean():.3f}")
    print(f"  signed sys within={r[same_sys].mean():+.3f} between={r[~same_sys].mean():+.3f}")


def _get_leaves(Z, node, n_leaves):
    if node < n_leaves:
        return [int(node)]
    idx = int(node) - n_leaves
    return _get_leaves(Z, int(Z[idx, 0]), n_leaves) + _get_leaves(Z, int(Z[idx, 1]), n_leaves)


def draw_panel(fig, rect_dendro, rect_heat, R, title, label_fs=6.5):
    dist = 1 - np.abs(R)
    np.fill_diagonal(dist, 0)
    Z = linkage(squareform(dist, checks=False), method="ward")
    order = _get_leaves(Z, int(Z[-1, 0]), len(R)) + _get_leaves(Z, int(Z[-1, 1]), len(R))
    dims = [ALL_DIMS_V3[i] for i in order]
    mat = R[np.ix_(order, order)]
    labels = [d.replace("_", " ") for d in dims]
    colors = [SYS_COLORS[SYSTEM_OF_DIM[d]] for d in dims]
    n = len(dims)
    leaf_sys = [SYSTEM_OF_DIM[d] for d in dims]

    ax_d = fig.add_axes(rect_dendro)
    dendrogram(Z, ax=ax_d, orientation="top", no_labels=True,
               above_threshold_color="#dddddd",
               link_color_func=lambda k: SYS_COLORS.get(
                   Counter([leaf_sys[i] for i in _get_leaves(Z, k, n)
                            if i < n]).most_common(1)[0][0], "#888888")
               if Counter([leaf_sys[i] for i in _get_leaves(Z, k, n) if i < n]) and
               Counter([leaf_sys[i] for i in _get_leaves(Z, k, n) if i < n]).most_common(1)[0][1]
               / max(1, len(_get_leaves(Z, k, n))) >= 0.6 else "#cccccc")
    ax_d.spines[["top", "right", "bottom"]].set_visible(False)
    ax_d.set_ylabel("Ward distance\n(1 $-$ |r|)", fontsize=6.5, color="#555555")
    ax_d.tick_params(axis="y", labelsize=5.5, colors="#888888", length=2)

    ax_h = fig.add_axes(rect_heat)
    im = ax_h.imshow(mat, cmap="RdBu_r", vmin=-0.9, vmax=0.9, aspect="auto")
    ax_h.set_xticks(range(n))
    ax_h.set_xticklabels(labels, rotation=90, fontsize=label_fs)
    ax_h.set_yticks(range(n))
    ax_h.set_yticklabels(labels, fontsize=label_fs)
    for ticks, cols in ((ax_h.get_xticklabels(), colors), (ax_h.get_yticklabels(), colors)):
        for t, c in zip(ticks, cols):
            t.set_color(c)
    ax_h.set_title(title, fontsize=12, pad=8)
    return im


def main() -> None:
    check_ontology()
    data = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA_DEFAULT
    df = pd.read_parquet(data)
    missing = [d for d in ALL_DIMS_V3 if d not in df.columns]
    if missing:
        raise SystemExit(f"missing dims in {data}: {missing[:5]}...")
    X = df[ALL_DIMS_V3].to_numpy(float)
    n_complete = int(np.isnan(X).any(axis=1).sum())
    print(f"{data}: n={len(df)}, rows with missing dims={n_complete}")
    X = X[~np.isnan(X).any(axis=1)]

    report(X, "raw")
    R_raw = np.corrcoef(X, rowvar=False)
    R_par = loo_level_partial_corr(X)
    report(_resid_from_partial(X), "loo-partial")
    sys_g = np.array([SYSTEM_OF_DIM[d] for d in ALL_DIMS_V3])
    clu_g = np.array([SYSTEMS[SYSTEM_OF_DIM[d]]["cluster"] for d in ALL_DIMS_V3])
    for R, tag in ((R_raw, "raw"), (R_par, "partial")):
        for g, name in ((sys_g, "system"), (clu_g, "cluster")):
            obs, p = perm_test(R, g)
            print(f"  perm[{tag} {name}]: gap={obs:.3f} p={p:.4f}")

    fig = plt.figure(figsize=(13.5, 21))
    draw_panel(fig, [0.19, 0.925, 0.645, 0.028], [0.545, 0.505, 0.645, 0.415],
               R_raw, "a  Raw correlations")
    im = draw_panel(fig, [0.19, 0.475, 0.645, 0.028], [0.095, 0.055, 0.645, 0.415],
                    R_par, "b  Level-removed partial correlations")
    handles = [plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=SYS_COLORS[s],
                          markersize=7, label=s) for s in SYSTEM_ORDER]
    fig.legend(handles=handles, loc="upper center", fontsize=8, framealpha=0.9,
               ncol=5, bbox_to_anchor=(0.53, 0.995), columnspacing=0.9, handletextpad=0.4)
    cbar_ax = fig.add_axes([0.865, 0.055, 0.012, 0.865])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Pearson r", fontsize=10)
    cbar.ax.tick_params(labelsize=8)
    out = FIG_DIR / "fig_s1_full_heatmap_v3.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"  -> {out}")


def _resid_from_partial(X: np.ndarray) -> np.ndarray:
    """Standardized residuals per dim (used only to reuse report())."""
    Xs = (X - X.mean(0)) / X.std(0)
    loo = np.column_stack([np.delete(Xs, j, axis=1).mean(1) for j in range(Xs.shape[1])])
    resid = np.empty_like(Xs)
    for j in range(Xs.shape[1]):
        beta = np.polyfit(loo[:, j], Xs[:, j], 1)
        resid[:, j] = Xs[:, j] - np.polyval(beta, loo[:, j])
    return resid


if __name__ == "__main__":
    main()
