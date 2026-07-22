"""Cross-validation between probing and selectivity maps.

======================================================================
CROSS_VALIDATE

1. Compares expert rankings from two independent methods:
   (A) Probing contribution (attribution.py) — tells which experts
       contribute to predicting human cognitive-dimension labels.
   (B) Selectivity Spearman r (from atlas/selectivity_maps_full.npz) —
       tells which experts' routing frequency correlates with benchmark
       cognitive-dimension scores.
2. High rank correlation → convergence of independent methods → stronger
   evidence that MoE routing encodes cognitive dimensions.

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
    Copyright © 2026, Zi Liang, all rights reserved.
    Created: 20 July 2026
======================================================================
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from brainscope.act1.config import DIMENSION_MAP, N_LAYERS, N_EXPERTS


@dataclass
class CrossValidation:
    """Result of probing-vs-selectivity cross-validation."""
    dataset: str
    dimension: str
    taxonomy_dim: str | None        # mapped taxonomy dimension
    probing_layer: int               # layer where probing was best
    rank_corr: float                 # Spearman r between rankings
    p_value: float                   # permutation p-value
    top_n_overlap: int               # overlap in top-50 experts
    top_n_jaccard: float             # Jaccard in top-50
    selectivity_layer: int           # layer used for selectivity


def load_selectivity_maps(
    atlas_dir: str | Path | None = None,
) -> dict[str, np.ndarray]:
    """Load selectivity maps from atlas directory.

    Returns:
        dict mapping dimension_name → (n_layers, n_experts) selectivity r.
    """
    if atlas_dir is None:
        atlas_dir = Path.home() / "data_brainScope" / "atlas"
    else:
        atlas_dir = Path(atlas_dir)

    # Try full maps first, fall back to base maps
    for fname in ["selectivity_maps_full.npz", "selectivity_maps.npz"]:
        path = Path(atlas_dir) / fname
        if path.exists():
            data = np.load(path)
            return {k: data[k] for k in data.files}

    raise FileNotFoundError(f"No selectivity maps found in {atlas_dir}")


def cross_validate_ranking(
    probing_ranking: np.ndarray,        # (n_experts,) expert indices sorted by |probing contrib|
    selectivity_map: np.ndarray,        # (n_layers, n_experts) selectivity r
    probing_layer: int | None = None,   # layer to use for selectivity
    *,
    n_top: int = 50,
    n_permutations: int = 1000,
    random_state: int = 42,
) -> CrossValidation:
    """Cross-validate probing ranking against selectivity ranking.

    If probing_layer is None, uses the layer with max mean |selectivity r|
    across all experts.

    Args:
        probing_ranking: Expert indices sorted by probing contribution (descending |contrib|).
        selectivity_map: (n_layers, n_experts) selectivity Spearman r.
        probing_layer: Layer for selectivity (None = auto-select).
        n_top: Top-N for overlap analysis.
        n_permutations: Permutation test iterations.
        random_state: Seed.

    Returns:
        CrossValidation with rank correlation, top-N overlap, p-value.
    """
    n_experts = selectivity_map.shape[1]

    # Select layer for selectivity
    if probing_layer is None:
        mean_abs = np.nanmean(np.abs(selectivity_map), axis=1)
        sel_layer = int(np.nanargmax(mean_abs))
    else:
        sel_layer = probing_layer

    # Get selectivity values for this layer
    sel_values = selectivity_map[sel_layer].copy()
    # Rank experts by absolute selectivity
    sel_valid = ~np.isnan(sel_values)
    sel_abs = np.abs(sel_values)
    sel_ranking = np.argsort(-sel_abs[sel_valid])

    # Align rankings to common expert indices
    valid_experts = np.arange(n_experts)[sel_valid]
    probing_pos = {int(e): i for i, e in enumerate(probing_ranking) if int(e) in valid_experts}
    sel_pos = {int(e): i for i, e in enumerate(sel_ranking)}

    common = sorted(set(probing_pos.keys()) & set(sel_pos.keys()))
    if len(common) < 10:
        return CrossValidation(
            dataset="", dimension="", taxonomy_dim=None,
            probing_layer=probing_layer or -1,
            rank_corr=float("nan"), p_value=1.0,
            top_n_overlap=0, top_n_jaccard=0.0,
            selectivity_layer=sel_layer,
        )

    probing_ranks = np.array([probing_pos[e] for e in common], dtype=float)
    sel_ranks = np.array([sel_pos[e] for e in common], dtype=float)

    # Spearman rank correlation
    rank_corr, _ = spearmanr(probing_ranks, sel_ranks)

    # Top-N overlap
    probing_top = set(int(probing_ranking[i]) for i in range(min(n_top, len(probing_ranking))))
    sel_top = set(int(sel_ranking[i]) for i in range(min(n_top, len(sel_ranking))))
    overlap = len(probing_top & sel_top)
    jaccard = overlap / len(probing_top | sel_top) if (probing_top | sel_top) else 0.0

    # Permutation test
    rng = np.random.RandomState(random_state)
    null_corrs = np.zeros(n_permutations)
    for i in range(n_permutations):
        shuffled = rng.permutation(sel_ranks)
        null_corrs[i], _ = spearmanr(probing_ranks, shuffled)
    p_value = float((np.abs(null_corrs) >= np.abs(rank_corr)).mean())

    return CrossValidation(
        dataset="", dimension="", taxonomy_dim=None,
        probing_layer=probing_layer or -1,
        rank_corr=float(rank_corr),
        p_value=p_value,
        top_n_overlap=overlap,
        top_n_jaccard=jaccard,
        selectivity_layer=sel_layer,
    )


def cross_validate_all(
    probing_rankings: dict[str, np.ndarray],  # dim → expert ranking
    dataset_name: str,
    selectivity_maps: dict[str, np.ndarray],  # taxonomy_dim → (layers, experts)
    probing_best_layers: dict[str, int] | None = None,
    *,
    n_top: int = 50,
) -> dict[str, CrossValidation]:
    """Cross-validate all probing dimensions against selectivity maps.

    Args:
        probing_rankings: Per-dimension expert ranking from probing attribution.
        dataset_name: Which dataset ("social_chem", "goemotions", "mftc").
        selectivity_maps: Per-taxonomy-dimension selectivity maps.
        probing_best_layers: Per-dimension best probing layer.
        n_top: Top-N for overlap.

    Returns:
        dict mapping dim_name → CrossValidation.
    """
    dim_map = DIMENSION_MAP.get(dataset_name, {})
    results: dict[str, CrossValidation] = {}

    for dim, ranking in probing_rankings.items():
        taxonomy_dim = dim_map.get(dim)
        if taxonomy_dim is None or taxonomy_dim not in selectivity_maps:
            continue

        sel_map = selectivity_maps[taxonomy_dim]
        bl = probing_best_layers.get(dim) if probing_best_layers else None

        cv = cross_validate_ranking(
            ranking, sel_map, probing_layer=bl, n_top=n_top,
        )
        cv.dataset = dataset_name
        cv.dimension = dim
        cv.taxonomy_dim = taxonomy_dim
        results[dim] = cv

    return results
