"""
COMMUNITIES_GRAPH

1. Graph-based community detection on co-occurrence residual adjacency.
   Uses spectral clustering (Laplacian eigenmap + KMeans) as the
   primary method, with comparison against category-first communities.
2. detect_graph_communities() -> GraphCommunities
   compare_communities() -> CommunityComparison
3. 2026-07-20: Initial version.

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
    Copyright (c) 2026, Zi Liang, all rights reserved.
    Created: 20 July 2026
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.metrics import adjusted_mutual_info_score, silhouette_score

from .config import (
    N_LAYERS, N_EXPERTS, N_NODES, N_TRANSITIONS,
    COOC_REFINED, COMM_FILE,
)


@dataclass
class GraphCommunities:
    """Graph-based community detection result."""
    hard_labels: np.ndarray        # (n_nodes,) integer community ids
    n_communities: int
    method: str = "spectral"
    modularity: float = 0.0
    silhouette: float = 0.0
    layer_distribution: np.ndarray | None = None  # (n_communities, n_layers)


@dataclass
class CommunityComparison:
    """Comparison between two community assignments."""
    ami: float                     # Adjusted Mutual Information
    n_communities_a: int
    n_communities_b: int
    per_node_agreement: float      # fraction of nodes with same label (after alignment)
    method_a: str = "category_first"
    method_b: str = "graph_spectral"


def load_residual_adjacency(
    residual_threshold: float = 5.0,
    cooc_refined_path: str | None = None,
) -> np.ndarray:
    """Load co-occurrence residual and build adjacency matrix.
    
    Builds an undirected graph where nodes = (layer, expert) and edges
    exist between consecutive-layer experts with residual > threshold.
    
    Parameters
    ----------
    residual_threshold : float
        Minimum standardized residual for edge inclusion.
    cooc_refined_path : str, optional
        Path to cooccurrence_refined.npz.
    
    Returns
    -------
    adj : (n_nodes, n_nodes) float32
        Adjacency matrix with residual weights.
    """
    path = cooc_refined_path or str(COOC_REFINED)
    data = np.load(path, allow_pickle=True)
    residual = data["residual"]  # (39, 256, 256)
    
    adj = np.zeros((N_NODES, N_NODES), dtype=np.float32)
    
    for t in range(N_TRANSITIONS):
        l_from = t
        l_to = t + 1
        for i in range(N_EXPERTS):
            src = l_from * N_EXPERTS + i
            for j in range(N_EXPERTS):
                tgt = l_to * N_EXPERTS + j
                val = float(residual[t, i, j])
                if val > residual_threshold:
                    adj[src, tgt] = max(adj[src, tgt], val)
                    adj[tgt, src] = max(adj[tgt, src], val)
    
    return adj


def detect_graph_communities(
    adj: np.ndarray | None = None,
    *,
    n_components: int | None = None,
    residual_threshold: float = 5.0,
    method: str = "spectral",
    random_state: int = 42,
) -> GraphCommunities:
    """Detect communities via spectral clustering on adjacency.
    
    Parameters
    ----------
    adj : (n_nodes, n_nodes) array, optional
        Pre-computed adjacency; if None, loaded from COOC_REFINED.
    n_components : int, optional
        Number of communities. If None, auto-scan 10-50 range.
    residual_threshold : float
        Threshold for edge inclusion if loading from file.
    method : str
        "spectral" or "kmeans" (kmeans on adjacency rows as features).
    random_state : int
    
    Returns
    -------
    GraphCommunities
    """
    if adj is None:
        adj = load_residual_adjacency(residual_threshold=residual_threshold)
    
    # Remove isolated nodes (no edges at all)
    degrees = adj.sum(axis=1)
    connected = degrees > 0
    n_connected = connected.sum()
    print(f"Connected nodes: {n_connected}/{N_NODES} "
          f"({100 * n_connected / N_NODES:.1f}%)")
    
    if n_components is None:
        # Auto-select: scan range and pick by silhouette
        candidates = [10, 15, 20, 25, 30, 40, 50]
        best_n = 20
        best_sil = -1
        
        # Use a subset for silhouette computation (too slow on 10K)
        n_sample = min(3000, n_connected)
        rng = np.random.default_rng(random_state)
        sample_idx = rng.choice(np.where(connected)[0], size=n_sample, replace=False)
        adj_sample = adj[np.ix_(sample_idx, sample_idx)]
        
        for nc in candidates:
            labels = _spectral_cluster(adj, nc, random_state=random_state)
            if len(set(labels)) < 2:
                continue
            try:
                sil = silhouette_score(adj, labels, metric='precomputed',
                                       sample_size=min(1000, n_connected))
                print(f"  n={nc:3d}: silhouette={sil:.4f}")
                if sil > best_sil:
                    best_sil = sil
                    best_n = nc
            except Exception:
                continue
        
        n_components = best_n
        print(f"Selected n_components={n_components} (silhouette={best_sil:.4f})")
    
    # Run spectral clustering
    labels = _spectral_cluster(adj, n_components, random_state=random_state)
    
    # Assign isolated nodes to community -1
    full_labels = np.full(N_NODES, -1, dtype=np.int32)
    full_labels[connected] = labels
    
    # Layer distribution
    layer_dist = np.zeros((n_components, N_LAYERS), dtype=np.int32)
    for c in range(n_components):
        mask = full_labels == c
        for l in range(N_LAYERS):
            layer_dist[c, l] = mask[l * N_EXPERTS:(l + 1) * N_EXPERTS].sum()
    
    # Silhouette on full (sample)
    n_sil_sample = min(2000, n_connected)
    sil_idx = rng.choice(np.where(connected)[0], size=n_sil_sample, replace=False)
    try:
        sil = silhouette_score(adj, labels, metric='precomputed',
                               sample_size=n_sil_sample)
    except Exception:
        sil = 0.0
    
    return GraphCommunities(
        hard_labels=full_labels,
        n_communities=n_components,
        method=method,
        silhouette=float(sil),
        layer_distribution=layer_dist,
    )


def _spectral_cluster(
    adj: np.ndarray,
    n_components: int,
    random_state: int = 42,
) -> np.ndarray:
    """Run spectral clustering. Falls back to KMeans on adjacency rows
    if the graph is too large for sklearn's SpectralClustering."""
    try:
        sc = SpectralClustering(
            n_clusters=n_components,
            affinity='precomputed',
            random_state=random_state,
            assign_labels='kmeans',
            n_init=10,
        )
        return sc.fit_predict(adj)
    except Exception as e:
        print(f"  SpectralClustering failed ({e}), falling back to KMeans on rows")
        kmeans = KMeans(
            n_clusters=n_components,
            random_state=random_state,
            n_init=10,
        )
        return kmeans.fit_predict(adj)


def load_category_first_labels() -> np.ndarray:
    """Load existing category-first community assignments.
    
    Returns (n_nodes,) int32 array of community labels (0..29).
    """
    data = np.load(str(COMM_FILE), allow_pickle=True)
    return data["primary_comm"].astype(np.int32)


def compare_communities(
    cat_labels: np.ndarray | None = None,
    graph_communities: GraphCommunities | None = None,
) -> CommunityComparison:
    """Compare category-first vs graph-based community assignments.
    
    Parameters
    ----------
    cat_labels : (n_nodes,) array, optional
        Category-first community labels. Loaded from COMM_FILE if None.
    graph_communities : GraphCommunities, optional
    
    Returns
    -------
    CommunityComparison
    """
    if cat_labels is None:
        cat_labels = load_category_first_labels()
    
    if graph_communities is None:
        graph_communities = detect_graph_communities()
    
    graph_labels = graph_communities.hard_labels
    
    # Filter nodes with valid labels in both
    valid = (cat_labels >= 0) & (graph_labels >= 0)
    cat_v = cat_labels[valid]
    graph_v = graph_labels[valid]
    
    ami = adjusted_mutual_info_score(cat_v, graph_v)
    agreement = float(np.mean(cat_v == graph_v))  # naive, before alignment
    
    print(f"Community comparison:")
    print(f"  Category-first: {len(set(cat_v))} communities")
    print(f"  Graph-spectral: {graph_communities.n_communities} communities")
    print(f"  AMI: {ami:.4f}")
    print(f"  Valid nodes: {valid.sum()}/{N_NODES}")
    
    return CommunityComparison(
        ami=float(ami),
        n_communities_a=len(set(cat_v)),
        n_communities_b=graph_communities.n_communities,
        per_node_agreement=float(agreement),
        method_a="category_first",
        method_b=f"graph_{graph_communities.method}",
    )
