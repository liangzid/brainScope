"""Representational Similarity Analysis for Act 1 Prong B.

======================================================================
RSA

1. Computes Representational Dissimilarity Matrices (RDMs) from LLM
   hidden states and fMRI BOLD patterns.
2. Second-order correlation (Spearman) between LLM RDM and fMRI RDM
   per brain region.
3. Permutation test for statistical significance.

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
    Copyright © 2026, Zi Liang, all rights reserved.
    Created: 20 July 2026
======================================================================
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.stats import spearmanr
from scipy.spatial.distance import pdist, squareform
from tqdm import tqdm


@dataclass
class RSAResult:
    """RSA results."""
    per_roi_r: dict[str, float]      # second-order Spearman r per ROI
    per_roi_p: dict[str, float]      # permutation p-value per ROI
    llm_rdm: np.ndarray              # (n_stories, n_stories) LLM RDM
    fmri_rdms: dict[str, np.ndarray] # per-ROI fMRI RDMs
    n_permutations: int


def compute_rdm(
    features: np.ndarray,           # (n_items, n_features)
    metric: str = "cosine",
) -> np.ndarray:
    """Compute Representational Dissimilarity Matrix.

    Args:
        features: (n_items, n_features) per-item feature vectors.
        metric: Distance metric (default: cosine → 1 - cos_sim).

    Returns:
        (n_items, n_items) symmetric RDM.
    """
    distances = pdist(features, metric=metric)
    return squareform(distances)


def compute_llm_rdm(
    per_story_features: list[np.ndarray],  # list of (n_layers, hidden_dim)
    *,
    layers: Sequence[int] | None = None,
    pooling: str = "mean",
) -> np.ndarray:
    """Compute LLM RDM from per-story hidden states.

    Args:
        per_story_features: List of per-story features, each (n_layers, hidden_dim)
            or flat (hidden_dim,).
        layers: Which layers to use (None = all).
        pooling: How to pool across layers: "mean" or "concat".

    Returns:
        (n_stories, n_stories) RDM.
    """
    n_stories = len(per_story_features)
    pooled = []

    for feats in per_story_features:
        f = np.asarray(feats, dtype=np.float64)
        if f.ndim == 2:
            # (n_layers, hidden_dim)
            if layers is not None:
                f = f[list(layers)]
            if pooling == "mean":
                f_vec = f.mean(axis=0)
            else:
                f_vec = f.flatten()
        else:
            f_vec = f
        pooled.append(f_vec)

    features = np.array(pooled)
    return compute_rdm(features)


def rsa_analysis(
    llm_rdm: np.ndarray,            # (n_items, n_items)
    fmri_rdms: dict[str, np.ndarray],  # ROI → (n_items, n_items)
    *,
    n_permutations: int = 1000,
    random_state: int = 42,
) -> RSAResult:
    """Second-order RSA: correlate LLM RDM with fMRI RDMs.

    Args:
        llm_rdm: (n_items, n_items) LLM dissimilarity matrix.
        fmri_rdms: Per-ROI fMRI RDMs.
        n_permutations: Permutation test iterations.
        random_state: Seed.

    Returns:
        RSAResult with per-ROI statistics.
    """
    # Extract upper triangle (excluding diagonal)
    n = llm_rdm.shape[0]
    triu_idx = np.triu_indices(n, k=1)
    llm_vec = llm_rdm[triu_idx]

    per_roi_r: dict[str, float] = {}
    per_roi_p: dict[str, float] = {}

    rng = np.random.RandomState(random_state)

    for roi_name, fmri_rdm in fmri_rdms.items():
        fmri_vec = fmri_rdm[triu_idx]

        # Second-order correlation
        r, _ = spearmanr(llm_vec, fmri_vec)
        r = float(r) if not np.isnan(r) else 0.0
        per_roi_r[roi_name] = r

        # Permutation test
        null_rs = np.zeros(n_permutations)
        for i in range(n_permutations):
            perm_idx = rng.permutation(n)
            perm_rdm = fmri_rdm[perm_idx][:, perm_idx]
            perm_vec = perm_rdm[triu_idx]
            null_r, _ = spearmanr(llm_vec, perm_vec)
            null_rs[i] = null_r if not np.isnan(null_r) else 0.0

        p_val = float((np.abs(null_rs) >= np.abs(r)).mean())
        per_roi_p[roi_name] = p_val

    return RSAResult(
        per_roi_r=per_roi_r,
        per_roi_p=per_roi_p,
        llm_rdm=llm_rdm,
        fmri_rdms=fmri_rdms,
        n_permutations=n_permutations,
    )


def compute_fmri_rdms(
    per_story_bold: dict[str, list[np.ndarray]],
    # ROI → list of (n_voxels,) per story
) -> dict[str, np.ndarray]:
    """Compute per-ROI fMRI RDMs from per-story BOLD patterns.

    Args:
        per_story_bold: ROI → list of per-story voxel patterns.

    Returns:
        ROI → (n_stories, n_stories) RDM.
    """
    rdms: dict[str, np.ndarray] = {}
    for roi, story_patterns in per_story_bold.items():
        features = np.array(story_patterns)
        rdms[roi] = compute_rdm(features)
    return rdms
