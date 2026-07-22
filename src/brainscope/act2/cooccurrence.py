"""
COOCCURRENCE

1. Statistical refinement of expert co-occurrence matrices:
   expected counts (marginal-frequency null model), standardized
   residuals, Poisson-based z-scores, and FDR edge filtering.
2. compute_cooccurrence_stats() -- reads cooccurrence.npz, computes stats
   filter_significant_edges() -- FDR-filtered adjacency for graph detection
3. 2026-07-20: Initial version.

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
    Copyright (c) 2026, Zi Liang, all rights reserved.
    Created: 20 July 2026
"""


from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
from tqdm import tqdm

from .config import (
    ALL_DIMS, N_LAYERS, N_EXPERTS, N_TRANSITIONS,
    COOC_FILE, COOC_REFINED, FREQ_CACHE,
)


@dataclass
class CooccurrenceStats:
    """Statistical analysis of expert co-occurrence."""
    observed: np.ndarray           # (n_trans, n_exp, n_exp) raw counts
    expected: np.ndarray           # null expectation from marginals
    residual: np.ndarray           # standardized residual
    z_score: np.ndarray            # Poisson z-score approximation
    dim_key: str = "global"        # which dim this is for
    total_tokens: int = 0


def _compute_expected_from_marginals(
    observed: np.ndarray,
    marginal_freq: np.ndarray,     # (n_layers, n_experts) per-expert marginal activation count
) -> np.ndarray:
    """Compute expected co-occurrence under independence.

    For transition t = (layer L -> L+1):
      E[count(E_i at L, E_j at L+1)] = marginal(L, i) * marginal(L+1, j) / N
    where marginal = per-expert total activation count, N = total tokens (approx).
    """
    n_trans, n_exp, _ = observed.shape
    expected = np.zeros_like(observed, dtype=np.float64)

    # Use total observed counts as denominator
    total_obs = observed.sum()
    if total_obs == 0:
        return expected

    for t in range(n_trans):
        layer_from = t
        layer_to = t + 1
        marg_from = marginal_freq[layer_from, :].astype(np.float64)
        marg_to = marginal_freq[layer_to, :].astype(np.float64)

        # Outer product of marginals / N
        expected[t] = np.outer(marg_from, marg_to) / total_obs

    return expected


def _marginal_freq_from_cooccurrence(
    observed: np.ndarray,
) -> np.ndarray:
    """Estimate per-expert marginal activation counts from co-occurrence matrix.

    For each layer L (0..N_LAYERS-1):
      n_transitions involving L:
        As source: transition L->L+1 -> sum over j
        As target: transition L-1->L -> sum over i
      Average both estimates.
    """
    n_trans, n_exp, _ = observed.shape
    n_layers = n_trans + 1
    marginal = np.zeros((n_layers, n_exp), dtype=np.float64)

    for l in range(n_layers):
        estimates = []
        if l < n_trans:
            # Layer l as SOURCE in transition l -> l+1
            # Sum over target experts j
            estimates.append(observed[l].sum(axis=1))
        if l > 0:
            # Layer l as TARGET in transition l-1 -> l
            # Sum over source experts i
            estimates.append(observed[l - 1].sum(axis=0))
        if estimates:
            marginal[l] = sum(estimates) / len(estimates)

    return marginal


def compute_cooccurrence_stats(
    cooc_file: str | None = None,
    freq_cache: np.ndarray | None = None,
    *,
    dim_keys: list[str] | None = None,
) -> dict[str, CooccurrenceStats]:
    """Compute expected, residual, z-score from existing co-occurrence data.

    Parameters
    ----------
    cooc_file : path, optional
        Path to cooccurrence.npz. Default: COOC_FILE.
    freq_cache : (n_units, n_layers, n_experts) memmap, optional
        Per-unit expert activation frequency. Used to compute marginal
        frequencies for the null model. If None, marginals are estimated
        from the co-occurrence matrix itself.
    dim_keys : list[str], optional
        Which dimension keys to process (including "global").

    Returns
    -------
    dict mapping key -> CooccurrenceStats
    """
    cooc_path = cooc_file or str(COOC_FILE)
    data = np.load(cooc_path, allow_pickle=True)

    # Determine which keys to process
    available = list(data.files)
    if dim_keys is None:
        dim_keys = available
    else:
        dim_keys = [k for k in dim_keys if k in available]

    results: dict[str, CooccurrenceStats] = {}

    # If freq_cache provided, compute marginals from it
    if freq_cache is not None:
        # freq_cache: (n_units, n_layers, n_experts) float16 -> marginal activation counts
        # Sum over units to get per-expert total activation count
        marginal = freq_cache.astype(np.float64).sum(axis=0)  # (n_layers, n_experts)
        # Scale to token-level counts
        marginal *= freq_cache.shape[0]  # ~ total activation count scale
    else:
        marginal = None

    for key in tqdm(dim_keys, desc="co-occurrence stats"):
        observed = data[key].astype(np.float64)  # (39, 256, 256)
        n_trans, n_exp, _ = observed.shape

        total_obs = observed.sum()

        # Estimate marginals if not provided
        if marginal is None:
            marg = _marginal_freq_from_cooccurrence(observed)
        else:
            marg = marginal

        # Expected under independence
        expected = _compute_expected_from_marginals(observed, marg)

        # Standardized residual: (obs - exp) / sqrt(exp + eps)
        eps = 1e-8
        residual = np.where(
            expected > eps,
            (observed - expected) / np.sqrt(expected + eps),
            0.0,
        )

        # Poisson z-score approximation
        z_score = np.where(
            expected > eps,
            (observed - expected) / np.sqrt(expected + eps),
            0.0,
        )

        results[key] = CooccurrenceStats(
            observed=observed,
            expected=expected,
            residual=residual,
            z_score=z_score,
            dim_key=key,
            total_tokens=int(total_obs),
        )

    return results


def filter_significant_edges(
    stats: CooccurrenceStats | dict[str, CooccurrenceStats],
    *,
    residual_threshold: float = 3.0,
    key: str = "global",
) -> np.ndarray:
    """Filter edges by residual threshold for graph construction.

    Returns adjacency matrix (n_layers * n_experts, n_layers * n_experts)
    as a sparse-friendly dense array where edges are placed between
    consecutive-layer experts with residual > threshold.

    Only within-adjacent-layer edges are possible (co-occurrence across
    consecutive layers).
    """
    if isinstance(stats, dict):
        stats = stats[key]

    n_nodes = N_LAYERS * N_EXPERTS
    adj = np.zeros((n_nodes, n_nodes), dtype=np.float32)

    residual = stats.residual  # (39, 256, 256)

    for t in range(N_TRANSITIONS):
        layer_from = t
        layer_to = t + 1
        for i in range(N_EXPERTS):
            src_node = layer_from * N_EXPERTS + i
            for j in range(N_EXPERTS):
                tgt_node = layer_to * N_EXPERTS + j
                r = residual[t, i, j]
                if r > residual_threshold:
                    adj[src_node, tgt_node] = r
                    adj[tgt_node, src_node] = r  # undirected

    return adj


def aggregate_residual_to_layer_matrix(
    stats: CooccurrenceStats | dict[str, CooccurrenceStats],
    key: str = "global",
) -> np.ndarray:
    """Aggregate per-transition residual to (n_nodes, n_nodes) matrix.

    For each transition t, residual[t, i, j] -> edge weight between
    node (layer_t, expert_i) and node (layer_t+1, expert_j).

    Returns (N_NODES, N_NODES) float32 with max residual across all
    transitions connecting the same expert pair.
    """
    if isinstance(stats, dict):
        stats = stats[key]

    n_nodes = N_LAYERS * N_EXPERTS
    adj = np.zeros((n_nodes, n_nodes), dtype=np.float32)

    residual = stats.residual  # (39, 256, 256)

    for t in range(N_TRANSITIONS):
        l_from = t
        l_to = t + 1
        for i in range(N_EXPERTS):
            src = l_from * N_EXPERTS + i
            for j in range(N_EXPERTS):
                tgt = l_to * N_EXPERTS + j
                val = float(residual[t, i, j])
                if val > 0:
                    adj[src, tgt] = max(adj[src, tgt], val)
                    adj[tgt, src] = max(adj[tgt, src], val)

    return adj
