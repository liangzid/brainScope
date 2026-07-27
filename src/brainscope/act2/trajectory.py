"""
======================================================================
TRAJECTORY

1. Per-sample expert trajectory analysis for Act 2.
   Builds cross-layer routing pathways from the frequency cache,
   then computes: consensus trajectories per cognitive dimension,
   trajectory-based classification, clustering, motif mining,
   and shuffle-null validation.
2. Calling chain:
   config.py -> trajectory.py
   trajectory.build_trajs() -> trajectory.consensus_paths()
   -> trajectory.classify_from_traj() -> trajectory.cluster_trajs()
   -> trajectory.mine_motifs() -> trajectory.shuffle_null()
3. 2026-07-22: Initial version -- trajectory-based brain-region analysis.

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
    Copyright (c) 2026, Zi Liang, all rights reserved.
    Created: 22 July 2026
======================================================================
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Optional

import numpy as np
import pandas as pd
import scipy.spatial.distance as spdist
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from brainscope.act2.config import (
    MANIFEST_PATH,
    FREQ_CACHE,
    ATLAS_DIR,
    ALL_DIMS,
    N_LAYERS,
    N_EXPERTS,
)

# -- output paths ------------------------------------------------------
TRAJ_MATRIX  = ATLAS_DIR / "trajectory_matrix.npy"
TRAJ_DIST    = ATLAS_DIR / "trajectory_distance.npy"
TRAJ_RESULTS = ATLAS_DIR / "trajectory_results.npz"
TRAJ_MOTIFS  = ATLAS_DIR / "trajectory_motifs.json"


# ===================================================================
# 1. Build trajectory signatures
# ===================================================================

def _load_freq_cache() -> np.ndarray:
    """Load the raw float16 frequency memmap."""
    return np.memmap(
        str(FREQ_CACHE), dtype=np.float16, mode="r",
        shape=(9388, N_LAYERS, N_EXPERTS),
    )


def build_trajs(
    cache: Optional[np.ndarray] = None,
    save: bool = True,
) -> np.ndarray:
    """Build per-sample per-layer modal expert signatures.

    For each of 9388 samples, for each of 40 layers,
    find the expert with the highest activation frequency
    (from the top-8 frequency counts in the cache).

    Returns:
        (9388, 40) int32 array of modal expert IDs [0..255].
    """
    if cache is None:
        cache = _load_freq_cache()

    trajs = np.argmax(cache, axis=2).astype(np.int32)  # (9388, 40)
    if save:
        np.save(TRAJ_MATRIX, trajs)
    return trajs


def load_trajs() -> np.ndarray:
    """Load or build trajectory signatures."""
    if TRAJ_MATRIX.exists():
        return np.load(TRAJ_MATRIX)
    return build_trajs()


# ===================================================================
# 2. Trajectory distance
# ===================================================================

def trajectory_distance(
    trajs: Optional[np.ndarray] = None,
    save: bool = True,
) -> np.ndarray:
    """Compute pairwise Hamming distance between sample trajectories.

    Hamming: fraction of layers where the modal expert differs.
    Uses fast pdist with 'hamming' metric.

    Returns:
        (9388, 9388) condensed distance matrix, squared-form.
    """
    if trajs is None:
        trajs = load_trajs()

    # Normalise expert IDs to [0,1] for hamming metric
    # pdist hamming works on binary/one-hot; for integer labels,
    # we compute agreement fraction and subtract from 1.
    # More efficient: compute directly.
    n_samples = trajs.shape[0]
    # Round-trip via pdist with custom metric is slow for 9388.
    # Use chunked approach.
    chunk = 1000
    dist = np.zeros((n_samples, n_samples), dtype=np.float32)

    for i in range(0, n_samples, chunk):
        i_end = min(i + chunk, n_samples)
        block_i = trajs[i:i_end]  # (chunk, 40)
        for j in range(i, n_samples, chunk):
            j_end = min(j + chunk, n_samples)
            block_j = trajs[j:j_end]  # (chunk, 40)
            # (chunk_i, chunk_j, 40) -> mean mismatch over layers
            mismatch = np.mean(block_i[:, None, :] != block_j[None, :, :], axis=2)
            dist[i:i_end, j:j_end] = mismatch.astype(np.float32)
            if i != j:
                dist[j:j_end, i:i_end] = mismatch.T.astype(np.float32)

    if save:
        np.save(TRAJ_DIST, dist)
    return dist


def load_traj_distance() -> np.ndarray:
    """Load or compute trajectory distance matrix."""
    if TRAJ_DIST.exists():
        return np.load(TRAJ_DIST)
    return trajectory_distance()


# ===================================================================
# 3. Per-dimension consensus trajectory analysis
# ===================================================================

def _split_quartiles(
    manifest: pd.DataFrame, dim: str
) -> tuple[np.ndarray, np.ndarray]:
    """Split sample indices into top and bottom quartiles on `dim`."""
    scores = manifest[dim].values
    lo = np.percentile(scores, 25)
    hi = np.percentile(scores, 75)
    idx_lo = np.where(scores <= lo)[0]
    idx_hi = np.where(scores >= hi)[0]
    return idx_lo, idx_hi


def consensus_path(
    trajs: np.ndarray, indices: np.ndarray
) -> np.ndarray:
    """Compute per-layer modal expert across a group of samples.

    Returns:
        (40,) int array: most common expert at each layer.
    """
    sub = trajs[indices]  # (n_group, 40)
    # For each layer, find mode
    consensus = np.zeros(N_LAYERS, dtype=np.int32)
    for layer in range(N_LAYERS):
        counts = np.bincount(sub[:, layer], minlength=N_EXPERTS)
        consensus[layer] = np.argmax(counts)
    return consensus


def path_divergence(cons_hi: np.ndarray, cons_lo: np.ndarray) -> float:
    """Fraction of layers where high and low consensus paths differ."""
    return np.mean(cons_hi != cons_lo)


def per_dim_consensus(
    trajs: Optional[np.ndarray] = None,
    manifest: Optional[pd.DataFrame] = None,
    dims: Optional[list[str]] = None,
    n_perm: int = 1000,
    seed: int = 42,
) -> dict:
    """Compute consensus trajectories and divergence for each dimension.

    For each cognitive dimension:
    - Split samples into top vs bottom quartile.
    - Compute consensus path for each group.
    - Measure path divergence (fraction of layers where paths differ).
    - Permutation test: shuffle dim labels, recompute divergence.

    Returns:
        dict with keys:
        - cons_hi: (n_dims, 40) consensus paths for high group
        - cons_lo: (n_dims, 40) consensus paths for low group
        - divergence: (n_dims,) raw divergence scores
        - p_values: (n_dims,) permutation p-values
        - dim_names: list of dimension names
    """
    if trajs is None:
        trajs = load_trajs()
    if manifest is None:
        manifest = pd.read_parquet(MANIFEST_PATH)
    if dims is None:
        dims = ALL_DIMS

    rng = np.random.default_rng(seed)
    n_dims = len(dims)
    cons_hi = np.zeros((n_dims, N_LAYERS), dtype=np.int32)
    cons_lo = np.zeros((n_dims, N_LAYERS), dtype=np.int32)
    divergence = np.zeros(n_dims)
    p_values = np.ones(n_dims)
    null_divs = np.zeros((n_dims, n_perm))

    scores_all = np.column_stack([manifest[d].values for d in dims])  # (9388, n_dims)

    for i, dim in enumerate(dims):
        idx_lo, idx_hi = _split_quartiles(manifest, dim)
        cons_hi[i] = consensus_path(trajs, idx_hi)
        cons_lo[i] = consensus_path(trajs, idx_lo)
        divergence[i] = path_divergence(cons_hi[i], cons_lo[i])

        # Permutation null
        scores = scores_all[:, i].copy()
        for p in range(n_perm):
            rng.shuffle(scores)
            lo_perm = np.percentile(scores, 25)
            hi_perm = np.percentile(scores, 75)
            p_lo = np.where(scores <= lo_perm)[0]
            p_hi = np.where(scores >= hi_perm)[0]
            c_hi_perm = consensus_path(trajs, p_hi)
            c_lo_perm = consensus_path(trajs, p_lo)
            null_divs[i, p] = path_divergence(c_hi_perm, c_lo_perm)

        p_values[i] = (np.sum(null_divs[i] >= divergence[i]) + 1) / (n_perm + 1)

    return {
        "cons_hi": cons_hi,
        "cons_lo": cons_lo,
        "divergence": divergence,
        "p_values": p_values,
        "null_divs": null_divs,
        "dim_names": dims,
    }


# ===================================================================
# 4. Trajectory-based prediction (distance correlation)
# ===================================================================

def classify_from_traj(
    trajs: Optional[np.ndarray] = None,
    dist: Optional[np.ndarray] = None,
    manifest: Optional[pd.DataFrame] = None,
    dims: Optional[list[str]] = None,
    n_samples: int = 2000,
    seed: int = 42,
) -> dict:
    """Measure trajectory-dimension association via distance correlation.

    Uses the precomputed trajectory distance matrix. For each
    dimension, computes Spearman r between pairwise trajectory
    distance and pairwise absolute dim-score difference.
    Positive r = trajectory-similar samples share dim scores.

    Subsamples to `n_samples` for speed (pairwise is O(n^2)).
    """
    import scipy.stats as _stats

    if trajs is None:
        trajs = load_trajs()
    if dist is None:
        dist = load_traj_distance()
    if manifest is None:
        manifest = pd.read_parquet(MANIFEST_PATH)
    if dims is None:
        dims = ALL_DIMS

    rng = np.random.default_rng(seed)
    n_total = trajs.shape[0]
    n_sub = min(n_samples, n_total)
    idx = rng.choice(n_total, size=n_sub, replace=False)

    sub_dist = dist[idx][:, idx]
    triu_idx = np.triu_indices(n_sub, k=1)
    d_flat = sub_dist[triu_idx]

    n_dims = len(dims)
    distance_corr = np.zeros(n_dims)
    p_values = np.ones(n_dims)

    for i, dim in enumerate(dims):
        scores = manifest[dim].values[idx]
        score_diffs = np.abs(scores[:, None] - scores[None, :])
        s_flat = score_diffs[triu_idx]
        r, p = _stats.spearmanr(d_flat, s_flat)
        distance_corr[i] = r
        p_values[i] = p if not np.isnan(p) else 1.0

    return {
        "distance_corr": distance_corr,
        "p_values": p_values,
        "dim_names": dims,
    }


# ===================================================================
# 5. Trajectory clustering (UMAP + per-cluster dim enrichment)
# ===================================================================

def cluster_trajs(
    trajs: Optional[np.ndarray] = None,
    dist: Optional[np.ndarray] = None,
    n_clusters: int = 30,
    seed: int = 42,
) -> dict:
    """Cluster trajectories and compute per-cluster dimension enrichment.

    Steps:
    1. Compute trajectory distance (or load).
    2. UMAP embedding from distance matrix.
    3. KMeans clustering on UMAP coords (or spectral on distance).
    4. Per-cluster mean dimension score → enrichment z-score.

    Returns:
        dict with:
        - labels: (9388,) cluster assignments
        - umap_coords: (9388, 2) for plotting
        - enrichment: (n_clusters, n_dims) z-scores
        - cluster_sizes: (n_clusters,)
    """
    if trajs is None:
        trajs = load_trajs()
    if dist is None:
        dist = load_traj_distance()

    import umap
    from sklearn.cluster import KMeans

    reducer = umap.UMAP(
        n_components=2, metric="precomputed",
        random_state=seed, n_jobs=1,
    )
    coords = reducer.fit_transform(dist)  # (9388, 2)

    km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
    labels = km.fit_predict(coords)

    # Enrichment
    manifest = pd.read_parquet(MANIFEST_PATH)
    n_dims = len(ALL_DIMS)
    enrichment = np.zeros((n_clusters, n_dims))
    cluster_sizes = np.bincount(labels, minlength=n_clusters)

    global_mean = np.array([manifest[d].mean() for d in ALL_DIMS])
    global_std  = np.array([manifest[d].std()  for d in ALL_DIMS])

    for k in range(n_clusters):
        mask = labels == k
        if mask.sum() < 5:
            continue
        cluster_mean = np.array([manifest[d][mask].mean() for d in ALL_DIMS])
        # z-score of cluster mean vs global
        enrichment[k] = (cluster_mean - global_mean) / (global_std / np.sqrt(mask.sum()))

    return {
        "labels": labels,
        "umap_coords": coords,
        "enrichment": enrichment,
        "cluster_sizes": cluster_sizes,
    }


# ===================================================================
# 6. Frequent trajectory motif mining
# ===================================================================

def _traj_to_str(traj: np.ndarray) -> str:
    """Encode a 40-length trajectory as a string for pattern mining."""
    return "|".join(str(e) for e in traj)


def _str_to_traj(s: str) -> np.ndarray:
    return np.array([int(x) for x in s.split("|")], dtype=np.int32)


def mine_motifs(
    trajs: Optional[np.ndarray] = None,
    manifest: Optional[pd.DataFrame] = None,
    dims: Optional[list[str]] = None,
    motif_len: list[int] = [3, 5, 8],
    min_count: int = 50,
    top_k: int = 20,
    seed: int = 42,
    n_perm: int = 500,
) -> dict:
    """Mine frequent contiguous sub-trajectories (motifs) per dimension.

    For each cognitive dimension:
    - Split into high vs low quartile.
    - Count contiguous segment frequencies of length L in each group.
    - Report motifs enriched in high group (Fisher exact / enrichment ratio).
    - Permutation test for significance.

    Args:
        motif_len: lengths of contiguous segments to mine.
        min_count: minimum occurrence in the high group.
        top_k: report top-k most enriched motifs per dimension.

    Returns:
        dict keyed by dimension, each containing list of
        {motif, layers, enrichment_ratio, p_value, count_hi, count_lo}
    """
    if trajs is None:
        trajs = load_trajs()
    if manifest is None:
        manifest = pd.read_parquet(MANIFEST_PATH)
    if dims is None:
        dims = ALL_DIMS

    rng = np.random.default_rng(seed)
    n_total = trajs.shape[0]
    results = {}

    for dim in dims:
        idx_lo, idx_hi = _split_quartiles(manifest, dim)
        n_hi = len(idx_hi)
        dim_results = []

        for L in motif_len:
            # Count all motifs of length L
            counter_hi: Counter = Counter()
            counter_lo: Counter = Counter()
            counter_all: Counter = Counter()

            for start in range(N_LAYERS - L + 1):
                end = start + L
                for idx in idx_hi:
                    seg = tuple(trajs[idx, start:end].tolist())
                    key = (start, seg)
                    counter_hi[key] += 1
                    counter_all[key] += 1
                for idx in idx_lo:
                    seg = tuple(trajs[idx, start:end].tolist())
                    key = (start, seg)
                    counter_lo[key] += 1
                    counter_all[key] += 1

            # Prune to motifs appearing at least min_count in high group
            candidates = [
                (start, seg) for (start, seg), c in counter_hi.items()
                if c >= min_count
            ]

            for start, seg in candidates:
                key = (start, seg)
                c_hi = counter_hi.get(key, 0)
                c_lo = counter_lo.get(key, 0)
                c_all = counter_all.get(key, 0)

                # Enrichment: ratio of (c_hi / n_hi) / (c_all / n_total)
                rate_hi = c_hi / n_hi
                rate_total = c_all / n_total
                enrichment = rate_hi / rate_total if rate_total > 0 else 1.0

                # Permutation null for enrichment
                null_enrich = np.zeros(n_perm)
                for p in range(n_perm):
                    perm_hi = rng.choice(n_total, size=n_hi, replace=False)
                    c_hi_perm = sum(
                        1 for i in perm_hi
                        if tuple(trajs[i, start:start+L].tolist()) == seg
                    )
                    rate_hi_perm = c_hi_perm / n_hi
                    null_enrich[p] = (
                        rate_hi_perm / rate_total if rate_total > 0 else 1.0
                    )
                p_val = (np.sum(null_enrich >= enrichment) + 1) / (n_perm + 1)

                dim_results.append({
                    "motif": list(seg),
                    "start_layer": start,
                    "length": L,
                    "enrichment_ratio": float(enrichment),
                    "p_value": float(p_val),
                    "count_hi": c_hi,
                    "count_lo": c_lo,
                })

        # Sort by enrichment ratio, take top_k
        dim_results.sort(key=lambda x: -x["enrichment_ratio"])
        results[dim] = dim_results[:top_k]

    return results


# ===================================================================
# 7. Shuffle-null validation
# ===================================================================

def shuffle_null(
    trajs: Optional[np.ndarray] = None,
    manifest: Optional[pd.DataFrame] = None,
    dims: Optional[list[str]] = None,
    seed: int = 42,
) -> dict:
    """Shuffle-null test for trajectory-based selectivity.

    Two null models:
    a) Within-layer shuffle: randomly permute expert IDs within each
       layer across samples — destroys any sample-specific trajectory
       structure while preserving marginal expert frequencies.
    b) Independent reference: compute distribution of pairwise
       trajectory distances under null.

    Then compare:
    - Mean within-high-group trajectory distance vs null.
    - Classification R^2 vs null.

    Returns:
        dict with null statistics.
    """
    if trajs is None:
        trajs = load_trajs()
    if manifest is None:
        manifest = pd.read_parquet(MANIFEST_PATH)
    if dims is None:
        dims = ALL_DIMS

    rng = np.random.default_rng(seed)

    # Build null trajectories: per-layer shuffle expert IDs
    null_trajs = trajs.copy()
    for layer in range(N_LAYERS):
        null_trajs[:, layer] = rng.permutation(trajs[:, layer])

    # For each dimension: within-high distance real vs null
    real_wdist = np.zeros(len(dims))
    null_wdist = np.zeros(len(dims))

    for i, dim in enumerate(dims):
        _, idx_hi = _split_quartiles(manifest, dim)
        if len(idx_hi) < 2:
            real_wdist[i] = 0
            null_wdist[i] = 0
            continue
        # Mean hamming distance within high group
        sub = trajs[idx_hi]  # (n, 40)
        dmat = spdist.pdist(sub, metric="hamming")
        real_wdist[i] = dmat.mean()

        sub_null = null_trajs[idx_hi]
        dmat_null = spdist.pdist(sub_null, metric="hamming")
        null_wdist[i] = dmat_null.mean()

    # Ratio: real / null (less than 1 means real trajectories are more similar)
    coherence_ratio = real_wdist / (null_wdist + 1e-10)

    return {
        "real_within_hi_dist": real_wdist,
        "null_within_hi_dist": null_wdist,
        "coherence_ratio": coherence_ratio,
        "dim_names": dims,
    }


# ===================================================================
# 8. Master pipeline
# ===================================================================

def run_all(
    save: bool = True,
    seed: int = 42,
) -> dict:
    """Run the complete trajectory analysis pipeline.

    Returns:
        dict with all results keyed by analysis name.
    """
    print("=" * 60)
    print("ACT 2 TRAJECTORY ANALYSIS PIPELINE")
    print("=" * 60)

    # 1. Build trajectories
    print("\n[1/7] Building trajectory signatures...")
    trajs = build_trajs(save=save)
    print(f"  Shape: {trajs.shape}, dtype: {trajs.dtype}")

    # 2. Distance matrix
    print("\n[2/7] Computing trajectory distance matrix...")
    dist = trajectory_distance(trajs, save=save)
    mean_dist = dist[np.triu_indices_from(dist, k=1)].mean()
    print(f"  Mean pairwise Hamming distance: {mean_dist:.4f}")

    # 3. Consensus paths
    print("\n[3/7] Computing per-dimension consensus paths...")
    manifest = pd.read_parquet(MANIFEST_PATH)
    cons = per_dim_consensus(trajs, manifest, seed=seed)

    sig_count = np.sum(cons["p_values"] < 0.05)
    print(f"  Dimensions with significant path divergence (p<0.05): {sig_count}/{len(ALL_DIMS)}")
    top_idx = np.argsort(cons["divergence"])[::-1][:5]
    print("  Top-5 dimensions by divergence:")
    for idx in top_idx:
        print(f"    {cons['dim_names'][idx]:25s}  div={cons['divergence'][idx]:.4f}  "
              f"p={cons['p_values'][idx]:.4f}")

    # 4. Distance correlation (trajectory vs dim score)
    print("\n[4/7] Trajectory-dimension distance correlation...")
    clf = classify_from_traj(trajs, dist=dist, manifest=manifest, n_samples=2000, seed=seed)
    valid = ~np.isnan(clf["distance_corr"])
    sig_dc = np.sum(clf["p_values"][valid] < 0.05)
    top_dc = np.argsort(np.abs(clf["distance_corr"]))[::-1][:5]
    print(f"  Dims with significant distance corr: {sig_dc}/{len(ALL_DIMS)}")
    print(f"  Mean |r|: {np.abs(clf['distance_corr'][valid]).mean():.4f}")
    print("  Top-5 dims by |r| (traj-dist ~ score-dist):")
    for idx in top_dc:
        print(f"    {clf['dim_names'][idx]:25s}  r={clf['distance_corr'][idx]:+.4f}  "
              f"p={clf['p_values'][idx]:.4f}")

    # 5. Clustering
    print("\n[5/7] Trajectory clustering (UMAP + KMeans)...")
    clust = cluster_trajs(trajs, dist, seed=seed)
    print(f"  Cluster sizes: min={clust['cluster_sizes'].min()}, "
          f"max={clust['cluster_sizes'].max()}, "
          f"median={np.median(clust['cluster_sizes']):.0f}")

    # 6. Motif mining
    print("\n[6/7] Mining trajectory motifs...")
    motifs = mine_motifs(trajs, manifest, seed=seed)
    n_motifs = sum(len(v) for v in motifs.values())
    print(f"  Total enriched motifs found: {n_motifs}")

    # 7. Shuffle null
    print("\n[7/7] Shuffle-null validation...")
    null = shuffle_null(trajs, manifest, dims=ALL_DIMS, seed=seed)
    mean_cr = null["coherence_ratio"].mean()
    print(f"  Mean coherence ratio (real/null): {mean_cr:.4f} "
          f"({'< 1 = real more coherent' if mean_cr < 1 else '> 1 = null more coherent'})")

    # Save combined results
    results = {
        "consensus": cons,
        "classification": clf,
        "clustering": clust,
        "motifs": motifs,
        "shuffle_null": null,
    }
    if save:
        np.savez_compressed(
            TRAJ_RESULTS,
            cons_hi=cons["cons_hi"],
            cons_lo=cons["cons_lo"],
            divergence=cons["divergence"],
            cons_p_values=cons["p_values"],
            distance_corr=clf["distance_corr"],
            dc_p_values=clf["p_values"],
            cluster_labels=clust["labels"],
            cluster_umap=clust["umap_coords"],
            cluster_enrichment=clust["enrichment"],
            null_real_wdist=null["real_within_hi_dist"],
            null_shuffle_wdist=null["null_within_hi_dist"],
            coherence_ratio=null["coherence_ratio"],
        )
        # Save motifs as JSON (complex nested dict)
        with open(TRAJ_MOTIFS, "w") as f:
            json.dump(motifs, f, indent=2, default=str)

    print("\n" + "=" * 60)
    print("DONE. Results saved to:")
    print(f"  Trajectory matrix:   {TRAJ_MATRIX}")
    print(f"  Distance matrix:     {TRAJ_DIST}")
    print(f"  Analysis results:    {TRAJ_RESULTS}")
    print(f"  Motifs:              {TRAJ_MOTIFS}")
    print("=" * 60)

    return results
