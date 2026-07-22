"""Ridge probing with efficient cross-validation for Act 1.

======================================================================
PROBING

1. Linear probing: Ridge regression/classification from hidden states
   to human cognitive-dimension labels.
2. Uses simple K-fold CV with fixed alpha (no inner loop) for speed,
   since per-layer trends matter more than precise alpha tuning.
3. Per-layer probing produces probing curves showing where cognitive
   information enters the model's representations.

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
    Copyright © 2026, Zi Liang, all rights reserved.
    Created: 20 July 2026
======================================================================
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from sklearn.linear_model import Ridge, RidgeClassifier
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from scipy.stats import pearsonr
from tqdm import tqdm


# ── Data structures ─────────────────────────────────────────────────


@dataclass
class ProbeResult:
    """Result of probing a single layer for a single dimension."""
    r: float
    r_per_fold: list[float]
    best_alpha: float
    weights: np.ndarray
    predictions: np.ndarray
    layer: int
    dimension: str


@dataclass
class LayerProbeResult:
    """Per-layer probing results for one dimension."""
    dimension: str
    task_type: str
    per_layer: list[ProbeResult]
    best_layer: int
    best_r: float


# ── Core probing (optimized for speed) ──────────────────────────────


def probe_layer(
    X: np.ndarray,                  # (n_items, hidden_dim)
    y: np.ndarray,                  # (n_items,)
    *,
    cv: int = 5,
    alpha: float = 1.0,
    scale: bool = True,
    classification: bool = False,
    random_state: int = 42,
) -> ProbeResult:
    """Ridge probing with simple K-fold CV (fixed alpha).

    Uses a single alpha to keep per-layer probing fast. Per-layer
    patterns are robust to alpha choice within reasonable ranges.

    Args:
        X: Feature matrix (n_items, hidden_dim).
        y: Target values. Continuous or binary.
        cv: CV folds.
        alpha: Ridge regularization strength.
        scale: StandardScaler before regression.
        classification: Use RidgeClassifier + AUC.
        random_state: Fold split seed.

    Returns:
        ProbeResult with CV metric and weights.
    """
    n_items, hidden_dim = X.shape

    # Check viability
    if classification:
        y_int = y.astype(int)
        unique = np.unique(y_int)
        if len(unique) < 2:
            return _empty_result(hidden_dim, n_items)
        outer = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
        y_for_split = y_int
    else:
        outer = KFold(n_splits=cv, shuffle=True, random_state=random_state)
        y_for_split = y

    predictions = np.full(n_items, np.nan, dtype=np.float64)
    fold_scores: list[float] = []

    for train_idx, test_idx in outer.split(X, y_for_split):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        if scale:
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)

        if classification:
            model = RidgeClassifier(alpha=alpha)
            model.fit(X_train, y_train.astype(int))
            try:
                y_pred = model.decision_function(X_test)
            except Exception:
                y_pred = model.predict(X_test).astype(float)
        else:
            model = Ridge(alpha=alpha)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

        score = _metric(y_test, y_pred, classification)
        fold_scores.append(score)
        predictions[test_idx] = y_pred

    # Overall score
    valid = ~np.isnan(predictions)
    overall = _metric(y[valid], predictions[valid], classification)

    # Fit final model for weights
    if scale:
        scaler = StandardScaler()
        X_full = scaler.fit_transform(X)
    else:
        X_full = X

    if classification:
        final = RidgeClassifier(alpha=alpha)
        final.fit(X_full, y.astype(int))
        weights = final.coef_.ravel().astype(np.float32)
    else:
        final = Ridge(alpha=alpha)
        final.fit(X_full, y)
        weights = final.coef_.ravel().astype(np.float32)

    return ProbeResult(
        r=overall,
        r_per_fold=fold_scores,
        best_alpha=alpha,
        weights=weights,
        predictions=predictions.astype(np.float32),
        layer=-1,
        dimension="",
    )


def _metric(y_true: np.ndarray, y_pred: np.ndarray,
            classification: bool) -> float:
    """Pearson r for regression, AUC for classification."""
    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    if valid.sum() < 2:
        return float("nan")
    y_t, y_p = y_true[valid], y_pred[valid]

    if classification:
        unique = np.unique(y_t)
        if len(unique) < 2:
            return float("nan")
        try:
            return float(roc_auc_score(y_t, y_p))
        except Exception:
            r, _ = pearsonr(y_t, y_p)
            return float(r) if not np.isnan(r) else 0.0
    else:
        r, _ = pearsonr(y_t, y_p)
        return float(r) if not np.isnan(r) else 0.0


def _empty_result(hidden_dim: int, n_items: int) -> ProbeResult:
    return ProbeResult(
        r=float("nan"), r_per_fold=[], best_alpha=float("nan"),
        weights=np.zeros(hidden_dim, dtype=np.float32),
        predictions=np.full(n_items, np.nan, dtype=np.float32),
        layer=-1, dimension="",
    )


# ── Per-layer probing ───────────────────────────────────────────────


def probe_all_layers(
    hidden_states: np.ndarray,      # (n_items, n_layers, hidden_dim)
    y: np.ndarray,
    *,
    n_layers: int | None = None,
    classification: bool = False,
    **kwargs,
) -> list[ProbeResult]:
    """Run probing on each layer independently."""
    if n_layers is None:
        n_layers = hidden_states.shape[1]

    results = []
    for layer in tqdm(range(n_layers), desc="probing layers", leave=False):
        X = hidden_states[:, layer, :].astype(np.float64)
        result = probe_layer(X, y, classification=classification, **kwargs)
        result.layer = layer
        results.append(result)
    return results


def probe_dataset(
    hidden_states: np.ndarray,     # (n_items, n_layers, hidden_dim)
    labels: dict[str, np.ndarray],  # dim_name → (n_items,)
    label_types: dict[str, str],    # dim_name → "continuous" | "binary"
    *,
    dims: list[str] | None = None,
    **kwargs,
) -> dict[str, LayerProbeResult]:
    """Run per-layer probing for all specified dimensions.

    Returns: dict mapping dim_name → LayerProbeResult.
    """
    if dims is None:
        dims = list(labels.keys())

    results: dict[str, LayerProbeResult] = {}

    for dim in dims:
        if dim not in labels:
            continue
        y = labels[dim]
        valid = np.isfinite(y)
        if valid.sum() < 10:
            continue

        is_class = label_types.get(dim, "continuous") == "binary"
        y_valid = y[valid]
        unique = np.unique(y_valid)
        if is_class and len(unique) < 2:
            continue

        print(f"  {dim} ({'cls' if is_class else 'reg'}, n={valid.sum()})")

        per_layer = probe_all_layers(
            hidden_states[valid], y_valid,
            classification=is_class, **kwargs,
        )

        for pr in per_layer:
            pr.dimension = dim

        valid_rs = [(i, pr.r) for i, pr in enumerate(per_layer)
                     if not np.isnan(pr.r)]
        if valid_rs:
            best_layer, best_r = max(valid_rs, key=lambda x: x[1])
        else:
            best_layer, best_r = -1, float("nan")

        lpr = LayerProbeResult(
            dimension=dim,
            task_type="classification" if is_class else "regression",
            per_layer=per_layer,
            best_layer=best_layer,
            best_r=best_r,
        )
        results[dim] = lpr
        print(f"    best L{best_layer:02d} r={best_r:.4f}")

    return results
