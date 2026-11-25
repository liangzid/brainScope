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
from matplotlib.colors import to_hex
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import squareform

from brainscope.benchmark.ontology_v3 import (
    SYSTEMS, CLUSTERS, ALL_DIMS_V3, SYSTEM_OF_DIM, check_ontology,
)

DATA_DEFAULT = Path.home() / "data_brainScope" / "benchmark_full" / "manifest_final_v3.parquet"
FIG_DIR = Path.home() / "paper_brainScope" / "paper" / "figures"

CLUSTER_ORDER = list(CLUSTERS)
SYSTEM_ORDER = [s for c in CLUSTER_ORDER for s in SYSTEMS if SYSTEMS[s]["cluster"] == c]
SYS_COLORS = {s: to_hex(tab20(i % 20)) for i, s in enumerate(SYSTEM_ORDER)}
# Display names for the legend (raw snake_case identifiers read as stray
# underscores at page scale); kept in sync with SYSTEM_SHORT of
# scripts/plot_corpus_stats_v3.py.
SYSTEM_LABEL = {
    "temporal": "Temporal", "physical_embodiment": "Physical/embodiment",
    "motivation_agency": "Motivation/agency", "social": "Social",
    "tom": "ToM", "emotion": "Emotion", "moral": "Moral",
    "perspective": "Perspective/discourse", "narrative_form": "Narrative form",
    "style": "Style", "creativity": "Creativity",
    "threat_suspense": "Threat/suspense", "safety_content": "Safety content",
    "reasoning": "Reasoning", "knowledge_worldmodel": "Knowledge/world model",
}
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


def draw_panel(fig, rect_dendro, rect_heat, R):
    """One heatmap panel: dendrogram strip + matrix with system colour
    strips (68 per-dimension tick labels are illegible at page scale, so
    system identity is carried by the strips, dendrogram, and legend)."""
    dist = 1 - np.abs(R)
    np.fill_diagonal(dist, 0)
    Z = linkage(squareform(dist, checks=False), method="ward")
    order = _get_leaves(Z, int(Z[-1, 0]), len(R)) + _get_leaves(Z, int(Z[-1, 1]), len(R))
    dims = [ALL_DIMS_V3[i] for i in order]
    mat = R[np.ix_(order, order)]
    colors = [SYS_COLORS[SYSTEM_OF_DIM[d]] for d in dims]
    n = len(dims)
    leaf_sys = [SYSTEM_OF_DIM[d] for d in dims]

    ax_d = fig.add_axes(rect_dendro)

    def _link_color(link_id):
        """Colour a dendrogram link by majority system of its leaves."""
        leaves = _get_leaves(Z, int(link_id), n)
        cats = [leaf_sys[i] for i in leaves if i < n]
        if not cats:
            return "#cccccc"
        cat, cnt = Counter(cats).most_common(1)[0]
        return SYS_COLORS.get(cat, "#888888") if cnt / len(cats) >= 0.6 else "#cccccc"

    dendrogram(Z, ax=ax_d, orientation="top", no_labels=True,
               above_threshold_color="#dddddd", link_color_func=_link_color)
    ax_d.spines[["top", "right", "bottom"]].set_visible(False)
    ax_d.set_ylabel("Ward distance\n(1 $-$ |r|)", fontsize=6.5, color="#555555")
    ax_d.tick_params(axis="y", labelsize=5.5, colors="#888888", length=2)

    ax_h = fig.add_axes(rect_heat)
    im = ax_h.imshow(mat, cmap="RdBu_r", vmin=-0.9, vmax=0.9, aspect="auto")
    # System colour strips along both axes instead of 68 tick labels
    for i, c in enumerate(colors):
        ax_h.add_patch(plt.Rectangle((-1.9, i - 0.5), 0.9, 1.0, color=c, clip_on=False))
        ax_h.add_patch(plt.Rectangle((i - 0.5, n - 0.1), 1.0, 0.9, color=c, clip_on=False))
    ax_h.set_xlim(-2.2, n - 0.5)
    ax_h.set_ylim(n + 1.1, -2.2)
    ax_h.set_xticks([])
    ax_h.set_yticks([])
    return im


def _panel_title(fig, x: float, y: float, title: str) -> None:
    """Left-aligned panel title on its own line, clear of the dendrogram."""
    fig.text(x, y, title, ha="left", va="bottom", fontsize=13)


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

    # 1x2 side-by-side layout (团长 2026-11-12): raw left, partial right
    # 1x2 with SQUARE matrices filling the canvas (团长 2026-11-12):
    # each heat axes box is exactly 5.88 x 5.88 in so no stretching
    fig = plt.figure(figsize=(13.4, 7.9))
    _panel_title(fig, 0.055, 0.905, "a  Raw correlations")
    draw_panel(fig, [0.055, 0.842, 0.439, 0.034], [0.055, 0.085, 0.439, 0.745], R_raw)
    _panel_title(fig, 0.535, 0.905, "b  Level-removed partial correlations")
    im = draw_panel(fig, [0.535, 0.842, 0.439, 0.034], [0.535, 0.085, 0.439, 0.745], R_par)
    handles = [plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=SYS_COLORS[s0],
                          markersize=8, label=SYSTEM_LABEL[s0]) for s0 in SYSTEM_ORDER]
    fig.legend(handles=handles, loc="upper center", fontsize=8.5, framealpha=0.9,
               ncol=5, bbox_to_anchor=(0.5, 1.0), columnspacing=1.0, handletextpad=0.4)
    cbar_ax = fig.add_axes([0.980, 0.085, 0.011, 0.790])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Pearson r", fontsize=11)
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
