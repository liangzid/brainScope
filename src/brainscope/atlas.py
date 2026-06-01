"""BrainScope functional atlas: from token-level MoE routing to brain-area maps.

Builds per-unit expert-path signatures from benchmark routing data and
computes layer × expert × cognitive-dimension selectivity maps.
"""

from __future__ import annotations

from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from tqdm import tqdm


def _read_routing(file_path: str | Path) -> pd.DataFrame:
    """Read a single routing parquet and return token-level expert activation lists."""
    return pd.read_parquet(file_path)


def build_unit_activation_matrices(
    routing_dir: str | Path,
    manifest: pd.DataFrame,
    id_column: str = "unit_id",
    n_layers: int = 40,
    n_experts: int = 256,
    limit: int | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Build per-unit binary activation matrices from routing files.

    For each unit, builds a (n_layers × n_experts) binary matrix where
    M[l][e] = 1 iff expert *e* appears in layer *l* for any token in the unit.

    Returns
    -------
    matrices : ndarray of shape (n_units, n_layers, n_experts), dtype bool
    unit_ids : ordered list of unit identifiers
    """
    routing_dir = Path(routing_dir)
    existing_ids = {p.stem.replace(".routing", "") for p in routing_dir.glob("*.routing.parquet")}

    unit_ids = []
    for row in manifest.itertuples():
        uid = str(getattr(row, id_column))
        if uid in existing_ids:
            unit_ids.append(uid)
    if limit:
        unit_ids = unit_ids[:limit]

    matrices = np.zeros((len(unit_ids), n_layers, n_experts), dtype=bool)
    for i, uid in enumerate(tqdm(unit_ids, desc="building activation mats")):
        fpath = routing_dir / f"{uid}.routing.parquet"
        df = _read_routing(fpath)
        for (layer, tidx), g in df.groupby(["layer", "token_index"]):
            for _, r in g.iterrows():
                for eid in r.top_expert_ids:
                    matrices[i, int(layer), int(eid)] = True
    return matrices, unit_ids


def build_quartile_contrast(
    routing_dir: str | Path,
    manifest: pd.DataFrame,
    dimension: str,
    n_layers: int = 40,
    n_experts: int = 256,
    id_column: str = "unit_id",
) -> dict:
    """Build high vs low contrast on a cognitive dimension.

    Selects top-25% and bottom-25% units by *dimension* score, builds
    per-group aggregated layer × expert activation frequency matrices.

    Returns dict with keys:
    - ``high_mat``, ``low_mat``: (n_layers, n_experts) float frequency matrices
    - ``high_ids``, ``low_ids``: unit id lists
    - ``high_n``, ``low_n``: unit counts
    """
    valid = manifest[manifest[dimension].notna()].copy()
    threshold_high = valid[dimension].quantile(0.75)
    threshold_low = valid[dimension].quantile(0.25)

    high = valid[valid[dimension] >= threshold_high]
    low = valid[valid[dimension] <= threshold_low]

    print(f"Dimension: {dimension}")
    print(f"  High threshold: {threshold_high:.1f}, units: {len(high)}")
    print(f"  Low  threshold: {threshold_low:.1f}, units: {len(low)}")

    for label, subset in [("high", high), ("low", low)]:
        mat, ids = build_unit_activation_matrices(
            routing_dir, subset, id_column=id_column, n_layers=n_layers, n_experts=n_experts
        )
        freq = mat.mean(axis=0)  # (n_layers, n_experts) activation frequency
        if label == "high":
            high_mat, high_ids = freq, ids
        else:
            low_mat, low_ids = freq, ids

    return {
        "high_mat": high_mat,
        "low_mat": low_mat,
        "high_ids": high_ids,
        "low_ids": low_ids,
        "high_n": len(high_ids),
        "low_n": len(low_ids),
    }


def compute_selectivity_map(
    routing_dir: str | Path,
    manifest: pd.DataFrame,
    dimensions: list[str],
    n_layers: int = 40,
    n_experts: int = 256,
    id_column: str = "unit_id",
    limit: int | None = None,
) -> dict[str, np.ndarray]:
    """Compute per-(layer, expert) Spearman r against each cognitive dimension.

    Returns dict mapping dimension name → (n_layers, n_experts) float array of
    Spearman r values.
    """
    routing_dir = Path(routing_dir)
    existing_ids = {p.stem.replace(".routing", "") for p in routing_dir.glob("*.routing.parquet")}

    manifest = manifest[manifest[id_column].isin(existing_ids)].copy()
    if limit:
        manifest = manifest.head(limit)

    unit_ids = [str(uid) for uid in manifest[id_column]]
    n_units = len(unit_ids)

    print(f"Computing selectivity for {n_units} units × {len(dimensions)} dims ...")
    all_mats = np.zeros((n_units, n_layers, n_experts), dtype=bool)
    for i, uid in enumerate(tqdm(unit_ids, desc="loading routing")):
        fpath = routing_dir / f"{uid}.routing.parquet"
        df = _read_routing(fpath)
        for (layer, _tidx), g in df.groupby(["layer", "token_index"]):
            for _, r in g.iterrows():
                for eid in r.top_expert_ids:
                    all_mats[i, int(layer), int(eid)] = True

    selectivity = {}
    for dim in tqdm(dimensions, desc="spearman per dim"):
        scores = manifest[dim].values[:n_units].astype(float)
        valid_mask = ~np.isnan(scores)
        mats_valid = all_mats[valid_mask]
        scores_valid = scores[valid_mask]

        r_map = np.full((n_layers, n_experts), np.nan, dtype=np.float32)
        for l in range(n_layers):
            for e in range(n_experts):
                activations = mats_valid[:, l, e].astype(float)
                if activations.std() == 0:
                    continue
                r, _ = spearmanr(activations, scores_valid)
                r_map[l, e] = r

        selectivity[dim] = r_map

    return selectivity
