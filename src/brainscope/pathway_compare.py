"""BrainScope pathway comparison across taxonomy classes.

Groups benchmark units by cognitive taxonomy and compares MoE routing
pathways between classes. Computes per-class expert-path signatures,
pairwise similarity, and distinctive expert identification.
"""

from __future__ import annotations

from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.spatial.distance import jaccard
from tqdm import tqdm


def _unit_expert_matrix(routing_file: Path, n_layers: int = 40, n_experts: int = 256) -> np.ndarray:
    """Read one routing file, return (n_layers, n_experts) binary activation matrix.

    Only reads the two columns needed (layer, top_expert_ids) to minimise I/O.
    """
    df = pd.read_parquet(routing_file, columns=["layer", "top_expert_ids"])
    mat = np.zeros((n_layers, n_experts), dtype=bool)
    for layer, g in df.groupby("layer"):
        all_ids = np.unique(np.concatenate(g["top_expert_ids"].values))
        mat[int(layer), all_ids] = True
    return mat


def class_pathway_signatures(
    routing_dir: Path,
    manifest: pd.DataFrame,
    class_column: str,
    min_units: int = 30,
    max_units_per_class: int = 300,
    id_column: str = "unit_id",
    n_layers: int = 40,
    n_experts: int = 256,
) -> dict[str, dict]:
    """Build per-class expert-pathway signatures.

    For each class in *class_column*, reads up to *max_units_per_class* routing
    files and aggregates into a class-level activation frequency matrix.

    Returns dict mapping class_name → {
        "freq": (n_layers, n_experts) float activation frequency,
        "n_units": int,
    }
    """
    routing_dir = Path(routing_dir)
    existing = {p.stem.replace(".routing", "") for p in routing_dir.glob("*.routing.parquet")}
    manifest = manifest[manifest[id_column].isin(existing)].copy()

    classes = manifest[class_column].value_counts()
    classes = classes[classes >= min_units]

    results = {}
    for cls_name in tqdm(classes.index, desc="classes"):
        subset = manifest[manifest[class_column] == cls_name]
        if len(subset) > max_units_per_class:
            subset = subset.sample(max_units_per_class, random_state=42)
        unit_ids = [str(uid) for uid in subset[id_column]]

        mats = []
        for uid in unit_ids:
            fpath = routing_dir / f"{uid}.routing.parquet"
            mats.append(_unit_expert_matrix(fpath, n_layers, n_experts))

        freq = np.stack(mats).mean(axis=0)  # (n_layers, n_experts)
        results[cls_name] = {"freq": freq, "n_units": len(unit_ids)}
        print(f"  {cls_name}: {len(unit_ids)} units, mean activation {freq.mean():.3f}")

    return results


def class_similarity_matrix(
    signatures: dict[str, dict],
    metric: str = "cosine",
) -> pd.DataFrame:
    """Compute pairwise similarity between class pathway signatures.

    Parameters
    ----------
    metric : str
        ``"cosine"``: 1 - cosine distance between flattened frequency vectors.
        ``"jaccard"``: 1 - Jaccard distance on thresholded (>50% activation) matrices.
    """
    class_names = sorted(signatures.keys())
    n = len(class_names)

    sim = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            a = signatures[class_names[i]]["freq"].flatten()
            b = signatures[class_names[j]]["freq"].flatten()
            if metric == "cosine":
                s = 1 - np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
                s = 1 - (s / 2)  # rescale: cosine dist ∈ [0,2] → [0,1]
            elif metric == "jaccard":
                a_bin = a > a.mean() + a.std()
                b_bin = b > b.mean() + b.std()
                s = 1 - jaccard(a_bin, b_bin)
            else:
                raise ValueError(f"Unknown metric: {metric}")
            sim[i, j] = sim[j, i] = s

    return pd.DataFrame(sim, index=class_names, columns=class_names)


def class_distinctive_experts(
    signatures: dict[str, dict],
    top_k: int = 20,
) -> dict[str, pd.DataFrame]:
    """Find experts most distinctive for each class vs all others.

    For each class, compares its activation frequency against the mean of all
    other classes. Returns experts with largest positive delta.
    """
    class_names = sorted(signatures.keys())
    n_layers, n_experts = next(iter(signatures.values()))["freq"].shape

    results = {}
    for cls in class_names:
        my_freq = signatures[cls]["freq"]
        other_freqs = np.stack([signatures[c]["freq"] for c in class_names if c != cls])
        other_mean = other_freqs.mean(axis=0)

        delta = my_freq - other_mean  # (n_layers, n_experts)

        # Flatten and find top (layer, expert) pairs
        flat_indices = np.argsort(delta.flatten())[::-1][:top_k]
        rows = []
        for idx in flat_indices:
            l = idx // n_experts
            e = idx % n_experts
            rows.append({
                "layer": l,
                "expert": e,
                "freq_self": float(my_freq[l, e]),
                "freq_other": float(other_mean[l, e]),
                "delta": float(delta[l, e]),
            })
        results[cls] = pd.DataFrame(rows)

    return results
