"""Voxel-wise fMRI encoding model for Act 1 Prong B.

======================================================================
ENCODING

1. Trains ridge regression: LLM hidden states → fMRI BOLD responses
   for each voxel independently.
2. Uses Finite Impulse Response (FIR) model to handle hemodynamic
   delay: concatenates features from multiple TR lags.
3. Reports per-voxel CV prediction r, mappable to brain atlases.

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
    Copyright © 2026, Zi Liang, all rights reserved.
    Created: 20 July 2026
======================================================================
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr
from tqdm import tqdm


@dataclass
class EncodingResult:
    """Per-voxel encoding model results."""
    subject_id: str
    r_map: np.ndarray             # (n_voxels,) CV prediction r
    r_per_voxel: np.ndarray       # (n_voxels,) raw r values
    predictions: np.ndarray       # (n_timepoints, n_voxels) OOF predictions
    best_alpha: float
    delay_trs: list[int] = field(default_factory=lambda: [1, 2, 3, 4])
    n_voxels: int = 0
    n_timepoints: int = 0


def build_fir_features(
    features: np.ndarray,         # (n_timepoints, n_features)
    delay_trs: Sequence[int] = (1, 2, 3, 4),
) -> np.ndarray:
    """Build Finite Impulse Response feature matrix.

    Concatenates features at multiple TR delays to model the
    hemodynamic response lag. For delay d, feature[t] is paired
    with BOLD[t + d].

    Args:
        features: (n_timepoints, n_features) per-TR LLM features.
        delay_trs: TR delays to include. TR=1 is immediate, TR=2 is 1 TR later, etc.

    Returns:
        (n_timepoints - max(delay_trs), n_features * len(delay_trs)) FIR matrix.
    """
    delays = sorted(delay_trs)
    max_delay = delays[-1]
    n_tp = features.shape[0] - max_delay
    n_feat = features.shape[1]

    fir = np.zeros((n_tp, n_feat * len(delays)), dtype=features.dtype)
    for i, d in enumerate(delays):
        fir[:, i * n_feat:(i + 1) * n_feat] = features[
            max_delay - d:max_delay - d + n_tp
        ]
    return fir


def voxel_encoding(
    llm_features: np.ndarray,     # (n_timepoints, n_feature_dims)
    fmri_data: np.ndarray,        # (n_timepoints, n_voxels)
    *,
    delay_trs: Sequence[int] = (1, 2, 3, 4),
    alpha: float = 100.0,
    cv: int = 5,
    scale: bool = True,
    max_voxels: int | None = None,
    random_state: int = 42,
    progress: bool = True,
) -> EncodingResult:
    """Train voxel-wise ridge encoding model with FIR features.

    For each voxel independently: Ridge(llm_features) → BOLD.
    Cross-validated prediction r reported per voxel.

    Args:
        llm_features: (n_timepoints, n_feature_dims) per-TR LLM features.
            These should already be aligned to fMRI TR resolution.
        fmri_data: (n_timepoints, n_voxels) BOLD responses.
        delay_trs: TR delays for FIR model.
        alpha: Ridge regularization strength.
        cv: Number of CV folds.
        scale: StandardScaler before regression.
        max_voxels: Limit voxels for testing (None = all).
        random_state: CV fold seed.
        progress: Show tqdm progress bar.

    Returns:
        EncodingResult with per-voxel prediction r.
    """
    # Build FIR matrix
    X = build_fir_features(llm_features, delay_trs)
    n_tp = X.shape[0]
    n_voxels = fmri_data.shape[1]

    if max_voxels is not None:
        n_voxels = min(n_voxels, max_voxels)

    # Align BOLD to FIR output (shifted by max_delay)
    max_delay = max(delay_trs)
    y = fmri_data[max_delay:max_delay + n_tp, :n_voxels]

    # Allocate output
    r_per_voxel = np.zeros(n_voxels, dtype=np.float32)
    predictions = np.zeros((n_tp, n_voxels), dtype=np.float32)

    kf = KFold(n_splits=cv, shuffle=True, random_state=random_state)
    voxel_range = range(n_voxels)
    if progress:
        voxel_range = tqdm(voxel_range, desc="voxel encoding")

    for v in voxel_range:
        y_v = y[:, v]
        if y_v.std() < 1e-8:
            continue

        pred_v = np.zeros(n_tp, dtype=np.float64)
        fold_scores = []

        for train_idx, test_idx in kf.split(X):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y_v[train_idx], y_v[test_idx]

            if scale:
                scaler = StandardScaler()
                X_train = scaler.fit_transform(X_train)
                X_test = scaler.transform(X_test)

            model = Ridge(alpha=alpha)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            pred_v[test_idx] = y_pred

            if y_test.std() > 1e-8:
                r, _ = pearsonr(y_test, y_pred)
                if not np.isnan(r):
                    fold_scores.append(r)

        predictions[:, v] = pred_v.astype(np.float32)

        # Overall r
        if y_v.std() > 1e-8 and pred_v.std() > 1e-8:
            r, _ = pearsonr(y_v, pred_v)
            r_per_voxel[v] = float(r) if not np.isnan(r) else 0.0

    return EncodingResult(
        subject_id="",
        r_map=r_per_voxel,
        r_per_voxel=r_per_voxel,
        predictions=predictions,
        best_alpha=alpha,
        delay_trs=list(delay_trs),
        n_voxels=n_voxels,
        n_timepoints=n_tp,
    )


def map_voxels_to_atlas(
    r_map: np.ndarray,            # (n_voxels,) prediction r
    atlas_labels: np.ndarray,     # (n_voxels,) integer atlas labels
    atlas_names: dict[int, str],  # label → region name
) -> dict[str, float]:
    """Compute mean encoding r per atlas region.

    Args:
        r_map: Per-voxel prediction r.
        atlas_labels: Per-voxel atlas region label.
        atlas_names: Mapping from label integer to region name.

    Returns:
        dict mapping region name → mean r.
    """
    region_rs: dict[str, list[float]] = {}
    for v, r in enumerate(r_map):
        label = int(atlas_labels[v])
        if label == 0:
            continue  # background
        name = atlas_names.get(label, f"region_{label}")
        if name not in region_rs:
            region_rs[name] = []
        region_rs[name].append(r)

    return {name: float(np.mean(rs)) for name, rs in region_rs.items()}


def group_level_ttest(
    subject_r_maps: list[np.ndarray],  # list of (n_voxels,) per subject
) -> tuple[np.ndarray, np.ndarray]:
    """One-sample t-test across subjects per voxel.

    Args:
        subject_r_maps: List of per-subject r_maps (same voxel space).

    Returns:
        (t_values, p_values) each (n_voxels,).
    """
    from scipy.stats import ttest_1samp

    n_subjects = len(subject_r_maps)
    n_voxels = subject_r_maps[0].shape[0]
    t_vals = np.zeros(n_voxels)
    p_vals = np.ones(n_voxels)

    for v in range(n_voxels):
        vals = [s[v] for s in subject_r_maps if not np.isnan(s[v])]
        if len(vals) < 2:
            continue
        t, p = ttest_1samp(vals, 0.0)
        t_vals[v] = t
        p_vals[v] = p

    return t_vals, p_vals
