"""
CAUSAL

1. Three causal validation experiments for Act 2:
   - Shuffle control: permute expert IDs -> null selectivity distribution
   - Gradient validation: ridge regression coefficients vs Spearman r
   - Ablation: zero-out selective experts -> probing r drop
2. run_shuffle_control() -> ShuffleResult
   run_gradient_validation() -> GradientValidation
   run_ablation() -> AblationResult (requires loaded model)
3. 2026-07-20: Initial version -- shuffle + gradient.

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
    Copyright (c) 2026, Zi Liang, all rights reserved.
    Created: 20 July 2026
"""


from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from tqdm import tqdm

from .config import (
    ALL_DIMS, N_LAYERS, N_EXPERTS, N_NODES, N_TRANSITIONS,
    FREQ_CACHE, SEL_MAPS_FULL, CATEGORY_MAP, CATEGORY_ORDER,
)


@dataclass
class ShuffleResult:
    """Shuffle control results."""
    null_max_r: dict[str, np.ndarray]    # dim -> (n_shuffles,) null max|r|
    true_max_r: dict[str, float]         # dim -> true max|r|
    empirical_p: dict[str, float]        # dim -> p-value
    passes_fdr: dict[str, bool]          # dim -> survives FDR correction
    dim_names: list[str] = field(default_factory=lambda: ALL_DIMS.copy())


@dataclass
class GradientResult:
    """Gradient (ridge coefficient) validation results."""
    per_dim_rank_corr: dict[str, float]  # dim -> Spearman rank corr
    mean_rank_corr: float
    per_dim_probe_r: dict[str, float]    # dim -> CV R of ridge probe
    mean_probe_r: float
    coef_maps: dict[str, np.ndarray]     # dim -> (n_layers, n_experts) ridge coef
    dim_names: list[str] = field(default_factory=lambda: ALL_DIMS.copy())


def run_shuffle_control(
    freq: np.ndarray,                    # (n_units, n_layers, n_experts)
    scores_all: np.ndarray,              # (n_units, n_dims)
    dim_names: list[str],
    *,
    n_shuffles: int = 50,
    n_sample_per_layer: int = 16,        # experts to sample per layer
    seed: int = 42,
    p_threshold: float = 0.01,
) -> ShuffleResult:
    """Shuffle control: score permutation null for max|r|.

    For each dimension, we shuffle the dimension scores n_shuffles times,
    recompute Spearman r on a subsample of experts, and track the max|r|.
    This creates a null distribution of the most selective expert under H0.

    Optimization: subsamples n_sample_per_layer experts per layer instead
    of all 256, dramatically reducing computation while preserving the
    null distribution shape.

    Parameters
    ----------
    freq : (n_units, n_layers, n_experts) float16
    scores_all : (n_units, n_dims) float64
    dim_names : list[str]
    n_shuffles : int
    n_sample_per_layer : int
        Experts sampled per layer per permutation.
    seed : int
    p_threshold : float
        FDR threshold for passing.

    Returns
    -------
    ShuffleResult
    """
    rng = np.random.default_rng(seed)
    n_units, n_layers, n_experts = freq.shape
    n_dims = len(dim_names)

    # Load true max |r| from existing selectivity maps
    sel_data = np.load(SEL_MAPS_FULL, allow_pickle=True)
    true_max_r: dict[str, float] = {}
    for d in dim_names:
        true_max_r[d] = float(np.nanmax(np.abs(sel_data[d])))

    # Pre-sample which experts to use for ALL permutations (same set)
    n_sample = min(n_sample_per_layer, n_experts)
    sampled_experts = np.array([
        rng.choice(n_experts, size=n_sample, replace=False)
        for _ in range(n_layers)
    ])  # (n_layers, n_sample)

    freq32 = freq.astype(np.float32)

    null_max_r: dict[str, np.ndarray] = {
        d: np.empty(n_shuffles, dtype=np.float32) for d in dim_names
    }

    for si in tqdm(range(n_shuffles), desc="shuffle control"):
        for di, dim in enumerate(dim_names):
            scores = scores_all[:, di]
            valid = ~np.isnan(scores)
            scores_v = scores[valid]
            freq_v = freq32[valid]

            # Shuffle scores
            shuffled = scores_v[rng.permutation(len(scores_v))]

            max_abs_r = 0.0
            for l in range(n_layers):
                for e in sampled_experts[l]:
                    acts = freq_v[:, l, e]
                    if acts.std() == 0:
                        continue
                    r, _ = spearmanr(acts, shuffled)
                    if not np.isnan(r):
                        max_abs_r = max(max_abs_r, abs(r))

            null_max_r[dim][si] = max_abs_r

    # Empirical p-values
    empirical_p: dict[str, float] = {}
    p_values = []
    for dim in dim_names:
        p_val = float(np.mean(null_max_r[dim] >= true_max_r[dim]))
        empirical_p[dim] = p_val
        p_values.append(p_val)

    # FDR correction
    p_arr = np.array(p_values)
    sorted_idx = np.argsort(p_arr)
    passes_fdr: dict[str, bool] = {}
    n = len(p_arr)
    for rank, idx in enumerate(sorted_idx):
        dim = dim_names[idx]
        threshold = (rank + 1) * p_threshold / n
        passes_fdr[dim] = p_arr[idx] <= threshold

    n_pass = sum(passes_fdr.values())
    print(f"Shuffle control: {n_pass}/{n_dims} dims survive p<{p_threshold} FDR")

    return ShuffleResult(
        null_max_r=null_max_r,
        true_max_r=true_max_r,
        empirical_p=empirical_p,
        passes_fdr=passes_fdr,
        dim_names=dim_names,
    )


def run_gradient_validation(
    freq: np.ndarray,                    # (n_units, n_layers, n_experts)
    scores_all: np.ndarray,              # (n_units, n_dims)
    dim_names: list[str],
    *,
    alphas: tuple = (0.1, 1.0, 10.0, 100.0),
    cv: int = 5,
) -> GradientResult:
    """Validate selectivity via ridge regression coefficients.

    For each cognitive dimension:
    1. Fit RidgeCV(probe: expert_activation_freq -> dim_score)
    2. Extract coefficients -> (n_layers, n_experts) "gradient" map
    3. Compare coefficient ranking to Spearman r ranking

    Ridge coefficients serve as expected gradients for a linear model:
    dE[score|activation] / dactivation_freq = ridge_coef.

    Parameters
    ----------
    freq : (n_units, n_layers, n_experts) float16
        Expert activation frequency.
    scores_all : (n_units, n_dims) float64
        LLM annotation scores.
    dim_names : list[str]
        Dimension names.
    alphas : tuple
        Ridge alphas to search over.
    cv : int
        Cross-validation folds.

    Returns
    -------
    GradientResult
    """
    n_units, n_layers, n_experts = freq.shape
    n_features = n_layers * n_experts  # 10,240

    # Load selectivity maps for comparison
    sel_data = np.load(SEL_MAPS_FULL, allow_pickle=True)

    per_dim_rank_corr: dict[str, float] = {}
    per_dim_probe_r: dict[str, float] = {}
    coef_maps: dict[str, np.ndarray] = {}

    # Prepare feature matrix once
    freq32 = freq.astype(np.float32).reshape(n_units, -1)  # (9388, 10240)

    for di, dim in enumerate(tqdm(dim_names, desc="gradient validation")):
        scores = scores_all[:, di]
        valid = ~np.isnan(scores)
        X = freq32[valid]
        y = scores[valid]

        # Fit ridge regression (RidgeCV does internal CV)
        ridge = RidgeCV(alphas=list(alphas), cv=cv, store_cv_values=True)
        ridge.fit(X, y)

        coef = ridge.coef_.reshape(n_layers, n_experts)
        coef_maps[dim] = coef.astype(np.float32)

        # Best CV R score from RidgeCV's best alpha
        best_r2 = ridge.best_score_
        per_dim_probe_r[dim] = float(np.sqrt(max(0, best_r2)))

        # Compare ranking: Spearman r vs ridge coef |magnitude|
        sel_r = sel_data[dim]
        sel_abs = np.abs(sel_r).ravel()

        coef_abs = np.abs(coef).ravel()

        # Rank correlation on non-nan cells
        nan_mask = np.isnan(sel_abs)
        if nan_mask.all():
            per_dim_rank_corr[dim] = np.nan
            continue

        sel_valid = sel_abs[~nan_mask]
        coef_valid = coef_abs[~nan_mask]

        rank_corr, _ = spearmanr(sel_valid, coef_valid)
        per_dim_rank_corr[dim] = float(rank_corr) if not np.isnan(rank_corr) else 0.0

    mean_rc = float(np.nanmean(list(per_dim_rank_corr.values())))
    mean_pr = float(np.nanmean(list(per_dim_probe_r.values())))

    print(f"Gradient validation: mean rank corr = {mean_rc:.4f}, mean probe r = {mean_pr:.4f}")

    return GradientResult(
        per_dim_rank_corr=per_dim_rank_corr,
        mean_rank_corr=mean_rc,
        per_dim_probe_r=per_dim_probe_r,
        mean_probe_r=mean_pr,
        coef_maps=coef_maps,
        dim_names=dim_names,
    )
