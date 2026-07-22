"""
SELECTIVITY

1. Refined selectivity analysis: p-values, FDR correction, permutation
   null distributions on top of existing selectivity_maps_full.npz.
2. compute_selectivity_inference() -- Spearman r -> p-values + FDR
   compute_permutation_null() -- shuffle-based empirical p per dim
   top_selective_experts() -- per-dimension top-k table
3. 2026-07-20: Initial version.

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
    Copyright (c) 2026, Zi Liang, all rights reserved.
    Created: 20 July 2026
"""


from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
from scipy.stats import spearmanr, rankdata
from scipy.special import betainc
from tqdm import tqdm

from .config import (
    ALL_DIMS, N_LAYERS, N_EXPERTS, N_NODES,
    FREQ_CACHE, SEL_MAPS_FULL, SEL_REFINED,
)


@dataclass
class SelectivityResult:
    """Complete selectivity analysis with statistical inference."""
    r_map: np.ndarray              # (n_dims, n_layers, n_experts)
    p_map: np.ndarray              # (n_dims, n_layers, n_experts) uncorrected
    p_fdr_map: np.ndarray          # FDR-corrected (Benjamini-Hochberg)
    empirical_p: dict[str, float]  # dim -> max|r| empirical p from permutation
    null_max_r: dict[str, np.ndarray]  # dim -> (n_perms,) null max|r|
    dim_names: list[str] = field(default_factory=lambda: ALL_DIMS.copy())
    n_samples: int = 9388
    fdr_alpha: float = 0.05
    n_significant: int = 0         # number of cells with p_fdr < alpha


def _spearman_p_value(r: float, n: int) -> float:
    """Compute two-sided p-value for Spearman r with n samples.

    Uses t-distribution: t = r * sqrt((n-2)/(1-r^2)), df = n-2.
    For |r| ~ 1, returns 0.0.
    """
    if np.isnan(r) or n <= 2:
        return 1.0
    if abs(r) >= 1.0 - 1e-15:
        return 0.0
    denom_sq = 1.0 - r * r
    if denom_sq <= 0:
        return 0.0
    t_stat = r * np.sqrt((n - 2) / denom_sq)
    df = n - 2
    # Two-sided: p = 2 * P(T > |t|)
    # Using betainc for the CDF of t-distribution
    x = df / (df + t_stat * t_stat)
    p_one = 0.5 * betainc(df / 2, 0.5, x) if x > 0 and x < 1 else (0.0 if t_stat > 0 else 1.0)
    return 2.0 * min(p_one, 1.0 - p_one)


def _benjamini_hochberg(p_values: np.ndarray, alpha: float = 0.05) -> tuple[np.ndarray, int]:
    """Benjamini-Hochberg FDR correction on flattened p-values.

    Returns (fdr_adjusted_p_values, n_significant).
    The adjusted p-value for rank i is min(1, min_{j>=i} p_{(j)} * N / j).
    """
    flat_p = p_values.ravel()
    N = len(flat_p)

    # Sort indices by p-value
    sorted_idx = np.argsort(flat_p)
    sorted_p = flat_p[sorted_idx]

    # BH adjusted p-values
    adjusted = np.ones(N)
    for i in range(N - 1, -1, -1):
        rank = i + 1
        bh = sorted_p[i] * N / rank
        if i < N - 1:
            bh = min(bh, adjusted[sorted_idx[i + 1]])
        adjusted[sorted_idx[i]] = bh

    adjusted = np.minimum(adjusted, 1.0)
    n_sig = int(np.sum(adjusted < alpha))
    return adjusted.reshape(p_values.shape), n_sig


def compute_selectivity_inference(
    freq: np.ndarray | None = None,
    sel_maps: dict[str, np.ndarray] | None = None,
    *,
    n_samples: int = 9388,
    fdr_alpha: float = 0.05,
) -> SelectivityResult:
    """Compute p-values and FDR correction from existing selectivity maps.

    If `sel_maps` is provided, use it directly. Otherwise loads from
    SEL_MAPS_FULL and accesses freq_cache for n_samples.

    Parameters
    ----------
    freq : (n_units, n_layers, n_experts) float16 memmap, optional
        Needed only if sel_maps not provided and n_samples needs verification.
    sel_maps : dict[str, (n_layers, n_experts) ndarray], optional
        Pre-loaded selectivity maps. If None, loaded from SEL_MAPS_FULL.

    Returns
    -------
    SelectivityResult with r_map, p_map, p_fdr_map populated.
    """
    if sel_maps is None:
        data = np.load(SEL_MAPS_FULL, allow_pickle=True)
        sel_maps = {k: data[k] for k in data.files}
        dim_names = [k for k in data.files]
    else:
        dim_names = list(sel_maps.keys())

    n_dims = len(dim_names)
    r_map = np.full((n_dims, N_LAYERS, N_EXPERTS), np.nan, dtype=np.float32)
    p_map = np.full((n_dims, N_LAYERS, N_EXPERTS), np.nan, dtype=np.float32)

    for i, dim in enumerate(tqdm(dim_names, desc="p-values per dim")):
        r_mat = sel_maps[dim]
        r_map[i] = r_mat
        for l in range(N_LAYERS):
            for e in range(N_EXPERTS):
                r_val = r_mat[l, e]
                if np.isnan(r_val):
                    p_map[i, l, e] = np.nan
                else:
                    p_map[i, l, e] = _spearman_p_value(float(r_val), n_samples)

    # FDR correction across all cells
    print("Applying Benjamini-Hochberg FDR correction ...")
    p_fdr_map, n_sig = _benjamini_hochberg(p_map, alpha=fdr_alpha)
    total_cells = n_dims * N_LAYERS * N_EXPERTS
    print(f"  {n_sig:,d} / {total_cells:,d} cells significant at FDR {fdr_alpha} "
          f"({100 * n_sig / total_cells:.2f}%)")

    return SelectivityResult(
        r_map=r_map,
        p_map=p_map,
        p_fdr_map=p_fdr_map,
        empirical_p={},
        null_max_r={},
        dim_names=dim_names,
        n_samples=n_samples,
        fdr_alpha=fdr_alpha,
        n_significant=n_sig,
    )


def compute_permutation_null(
    freq: np.ndarray,
    scores_all: np.ndarray,         # (n_units, n_dims)
    dim_names: list[str],
    *,
    n_permutations: int = 1000,
    seed: int = 42,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Compute permutation-based null distribution of max|r| per dimension.

    For each dimension, shuffle the scores n_permutations times,
    compute Spearman r for all experts, and record the max |r|.
    This gives an empirical null distribution of the most selective
    expert under H0 (no association).

    Parameters
    ----------
    freq : (n_units, n_layers, n_experts) float16
        Expert activation frequency per unit.
    scores_all : (n_units, n_dims) float64
        LLM annotation scores.
    dim_names : list[str]
        Dimension names matching scores_all columns.
    n_permutations : int
        Number of shuffle iterations per dimension.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    null_max_r : dict[str, (n_perms,) ndarray]
    empirical_p : dict[str, float]
    """
    rng = np.random.default_rng(seed)
    n_units, n_layers, n_experts = freq.shape
    n_dims = len(dim_names)

    # Pre-compute true max |r| from existing selectivity maps
    sel_data = np.load(SEL_MAPS_FULL, allow_pickle=True)
    true_max_r = {}
    for d in dim_names:
        r_mat = sel_data[d]
        true_max_r[d] = np.nanmax(np.abs(r_mat))

    null_max_r: dict[str, np.ndarray] = {}
    empirical_p: dict[str, float] = {}

    for di, dim in enumerate(tqdm(dim_names, desc="permutation null")):
        scores = scores_all[:, di]
        valid = ~np.isnan(scores)
        scores_v = scores[valid]
        freq_v = freq[valid].astype(np.float32)
        n_valid = scores_v.shape[0]

        null_vals = np.empty(n_permutations, dtype=np.float32)

        for pi in range(n_permutations):
            # Shuffle scores
            shuffled = scores_v[rng.permutation(n_valid)]

            # Compute Spearman r for all experts efficiently
            # Reshape freq to (n_valid, n_layers * n_experts) for vectorized rank
            freq_flat = freq_v.reshape(n_valid, -1)

            # For efficiency, sample a subset of experts per permutation
            # (full 10240 r calculations per permutation x 1000 = 10M, expensive)
            # Strategy: compute all, but use rankdata for speed
            max_abs_r = 0.0

            # Use strides to iterate but vectorize the rank computation
            for l in range(n_layers):
                for e in range(n_experts):
                    acts = freq_v[:, l, e]
                    std_a = acts.std()
                    if std_a == 0:
                        continue
                    r, _ = spearmanr(acts, shuffled)
                    if not np.isnan(r):
                        max_abs_r = max(max_abs_r, abs(r))

            null_vals[pi] = max_abs_r

        null_max_r[dim] = null_vals
        empirical_p[dim] = float(np.mean(null_vals >= true_max_r[dim]))
        tqdm.write(f"  {dim:25s}: true max|r|={true_max_r[dim]:.4f}, "
                   f"empirical p={empirical_p[dim]:.4f}")

    return null_max_r, empirical_p


def top_selective_experts(
    result: SelectivityResult,
    n_top: int = 5,
) -> dict[str, list[tuple[int, int, float, float]]]:
    """Extract top-k most selective experts per dimension.

    Returns
    -------
    dict mapping dim -> list of (layer, expert, r_value, fdr_p_value)
    """
    top = {}
    for di, dim in enumerate(result.dim_names):
        r_mat = result.r_map[di]
        p_mat = result.p_fdr_map[di]

        # Flatten and sort by absolute r
        abs_r = np.abs(r_mat).ravel()
        order = np.argsort(abs_r)[::-1]

        entries = []
        for idx in order[:n_top]:
            l = idx // N_EXPERTS
            e = idx % N_EXPERTS
            r_val = r_mat[l, e]
            p_val = p_mat[l, e]
            if not np.isnan(r_val):
                entries.append((int(l), int(e), float(r_val), float(p_val)))
        top[dim] = entries

    return top
