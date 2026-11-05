#!/usr/bin/env python3
"""De-biased dimension correlation heatmap for Fever Fantasy (2026-11-05).

Advisor feedback: the 31x31 dimension correlation matrix shows an almost
uniformly positive off-diagonal (positive manifold).  Diagnosis: a unit-level
score level (halo / richness) factor, PC1 = 38.9% variance, corr(PC1, unit
mean) = -0.978.  This script renders the two-panel comparison:

    (a) raw Pearson correlation matrix
    (b) partial correlations after residualizing every dimension on the
        mean of the other 30 dimensions of the same unit (leave-one-out
        level removal, no ipsatization mechanical artefact of -1/(p-1))

Both panels are clustered independently (Ward on 1 - |r|) in the visual
style of visualize_validation.py fig_full_29x29_heatmap.

Usage:
    uv run python make_fig_heatmap_debiased.py
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import squareform

# ── Config (mirrors visualize_validation.py) ──────────────────────────

DATA = Path.home() / "data_brainScope" / "benchmark_full" / "manifest_annotated_llm.parquet"
FIG_DIR = Path.home() / "paper_brainScope" / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

TAXONOMY: dict[str, list[str]] = {
    "Social": ["social_presence", "social_hierarchy", "cooperation", "conflict", "ingroup_outgroup"],
    "ToM": ["tom_overall", "tom_emotion", "tom_deception"],
    "Emotion": ["valence", "arousal", "fear", "anger", "joy", "sadness", "disgust", "surprise"],
    "Moral": ["care_harm", "fairness", "loyalty", "authority", "sanctity", "liberty"],
    "Narrative": ["narrative_complexity", "temporal_structure", "dialogue_ratio", "character_density", "causality"],
    "Epistemic": ["factual_density", "logical_reasoning", "uncertainty", "planning"],
}
CATEGORY_ORDER = list(TAXONOMY)
CAT_COLORS = {
    "Social": "#E41A1C", "ToM": "#377EB8", "Emotion": "#4DAF4A",
    "Moral": "#984EA3", "Narrative": "#FF7F00", "Epistemic": "#A65628",
}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "DejaVu Serif", "Times New Roman"],
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

DIM_TO_CAT = {d: c for c, ds in TAXONOMY.items() for d in ds}
DIMS = [d for c in CATEGORY_ORDER for d in TAXONOMY[c]]


# ── Matrices ──────────────────────────────────────────────────────────

def load_scores() -> np.ndarray:
    """Return the n_units x 31 annotation matrix in taxonomy order."""
    df = pd.read_parquet(DATA)
    missing = [d for d in DIMS if d not in df.columns]
    if missing:
        raise KeyError(f"dimensions missing from parquet: {missing}")
    return df[DIMS].to_numpy(float)


def loo_level_partial_corr(X: np.ndarray) -> np.ndarray:
    """Partial correlations with the leave-one-out unit mean removed.

    Column j of the covariate is the mean of the other 30 dimensions of
    the same unit, so the target dimension never enters its own covariate
    (unlike ipsatization, this introduces no mechanical -1/(p-1) shift).
    """
    Xs = (X - X.mean(0)) / X.std(0)
    loo = np.column_stack([
        np.delete(Xs, j, axis=1).mean(1) for j in range(Xs.shape[1])
    ])
    resid = np.empty_like(Xs)
    for j in range(Xs.shape[1]):
        beta = np.polyfit(loo[:, j], Xs[:, j], 1)
        resid[:, j] = Xs[:, j] - np.polyval(beta, loo[:, j])
    return np.corrcoef(resid, rowvar=False)


def offdiag_report(R: np.ndarray, label: str) -> None:
    iu = np.triu_indices_from(R, k=1)
    r = R[iu]
    same = np.array([DIM_TO_CAT[DIMS[i]] == DIM_TO_CAT[DIMS[j]]
                     for i, j in zip(*iu)])
    print(f"[{label}] mean={r.mean():+.3f} frac>0={np.mean(r > 0):.3f} "
          f"|r| within={np.abs(r[same]).mean():.3f} "
          f"between={np.abs(r[~same]).mean():.3f}")


# ── Dendrogram helpers (as in visualize_validation.py) ────────────────

def _get_leaves(Z, node, n_leaves):
    if node < n_leaves:
        return [int(node)]
    idx = int(node) - n_leaves
    return _get_leaves(Z, int(Z[idx, 0]), n_leaves, ) + \
        _get_leaves(Z, int(Z[idx, 1]), n_leaves)


def ward_order(R: np.ndarray):
    """Ward linkage on 1 - |r|; returns (linkage Z, leaf order)."""
    dist = 1 - np.abs(R)
    np.fill_diagonal(dist, 0)
    Z = linkage(squareform(dist, checks=False), method="ward")
    order = [leaves for leaves in
             (_get_leaves(Z, int(z[0]), len(R)) + _get_leaves(Z, int(z[1]), len(R))
              for z in Z[-1:])]
    return Z, order[0]


def _link_color_factory(Z, leaf_cats, n):
    def _color(link_id):
        leaves = _get_leaves(Z, int(link_id), n)
        cats = [leaf_cats[i] for i in leaves if i < n]
        if not cats:
            return "#aaaaaa"
        cat, cnt = Counter(cats).most_common(1)[0]
        return CAT_COLORS.get(cat, "#888888") if cnt / len(cats) >= 0.6 else "#cccccc"
    return _color


# ── Panel renderer ────────────────────────────────────────────────────

def draw_panel(fig, rect_dendro, rect_heat, R, title):
    """Render one heatmap panel (dendrogram strip + labelled matrix)."""
    Z, order = ward_order(R)
    dims = [DIMS[i] for i in order]
    mat = R[np.ix_(order, order)]
    labels = [d.replace("_", " ") for d in dims]
    label_colors = [CAT_COLORS[DIM_TO_CAT[d]] for d in dims]
    n = len(dims)
    leaf_cats = [DIM_TO_CAT[d] for d in dims]

    ax_d = fig.add_axes(rect_dendro)
    dendrogram(Z, ax=ax_d, orientation="top", no_labels=True,
               above_threshold_color="#dddddd",
               link_color_func=_link_color_factory(Z, leaf_cats, n))
    ax_d.spines[["top", "right", "bottom"]].set_visible(False)
    ax_d.spines["left"].set_color("#888888")
    ax_d.spines["left"].set_linewidth(0.6)
    ax_d.set_ylabel("Ward distance\n(1 $-$ |r|)", fontsize=7.5, color="#555555")
    ax_d.tick_params(axis="y", labelsize=6.5, colors="#888888", length=2)

    ax_h = fig.add_axes(rect_heat)
    im = ax_h.imshow(mat, cmap="RdBu_r", vmin=-0.9, vmax=0.9, aspect="auto")
    ax_h.set_xticks(range(n))
    ax_h.set_xticklabels(labels, rotation=90, fontsize=8.5)
    ax_h.set_yticks(range(n))
    ax_h.set_yticklabels(labels, fontsize=8.5)
    for ticks, colors in ((ax_h.get_xticklabels(), label_colors),
                          (ax_h.get_yticklabels(), label_colors)):
        for t, c in zip(ticks, colors):
            t.set_color(c)
    ax_h.set_title(title, fontsize=12, pad=8)
    return im


def main() -> None:
    X = load_scores()
    R_raw = np.corrcoef(X, rowvar=False)
    R_par = loo_level_partial_corr(X)
    offdiag_report(R_raw, "raw")
    offdiag_report(R_par, "loo-level partial")

    fig = plt.figure(figsize=(13.5, 20.5))
    # Panel (a) on top, panel (b) below; heatmaps share one colour scale.
    draw_panel(fig, [0.185, 0.925, 0.66, 0.030], [0.545, 0.505, 0.66, 0.415],
               R_raw, "a  Raw correlations")
    im = draw_panel(fig, [0.185, 0.475, 0.66, 0.030], [0.095, 0.055, 0.66, 0.415],
                    R_par, "b  Level-removed partial correlations")

    legend_handles = [plt.Line2D([0], [0], marker="s", color="w",
                                 markerfacecolor=CAT_COLORS[c], markersize=8,
                                 label=c) for c in CATEGORY_ORDER]
    fig.legend(handles=legend_handles, loc="upper center", fontsize=10,
               framealpha=0.9, ncol=len(CATEGORY_ORDER),
               bbox_to_anchor=(0.545, 0.995), columnspacing=1.2,
               handletextpad=0.5)

    cbar_ax = fig.add_axes([0.87, 0.055, 0.012, 0.865])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Pearson r", fontsize=10)
    cbar.ax.tick_params(labelsize=8)

    out = FIG_DIR / "fig_s1_full_heatmap_debiased.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"  -> {out}")


if __name__ == "__main__":
    main()
