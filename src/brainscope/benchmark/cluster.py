"""Embedding-based topic clustering for narrative units.

Uses all-MiniLM-L6-v2 (384-dim) via sentence-transformers for local inference.
Target: 50-100 topic clusters via HDBSCAN or k-means.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

DEFAULT_MODEL = "all-MiniLM-L6-v2"


def compute_embeddings(
    texts: list[str],
    model_name: str = DEFAULT_MODEL,
    batch_size: int = 64,
) -> np.ndarray:
    """Compute sentence embeddings for a list of texts.

    Returns a (n_texts, 384) float32 array.
    """
    model = SentenceTransformer(model_name)
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return embeddings


def cluster_kmeans(
    embeddings: np.ndarray,
    n_clusters: int = 70,
    random_state: int = 42,
) -> np.ndarray:
    """Cluster embeddings with k-means."""
    from sklearn.cluster import KMeans

    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = kmeans.fit_predict(embeddings)
    return labels


def cluster_hdbscan(
    embeddings: np.ndarray,
    min_cluster_size: int = 30,
    min_samples: int = 5,
) -> np.ndarray:
    """Cluster embeddings with HDBSCAN.

    Unclustered points get label -1.
    """
    from sklearn.cluster import HDBSCAN

    clusterer = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric="euclidean",
    )
    labels = clusterer.fit_predict(embeddings)
    return labels


def _label_clusters(df: pd.DataFrame, cluster_col: str = "topic_cluster") -> dict[int, str]:
    """Generate human-readable cluster labels from top texts."""
    labels = {}
    for cid in sorted(df[cluster_col].unique()):
        if cid < 0:
            labels[cid] = "unclustered"
            continue
        sub = df[df[cluster_col] == cid]
        # Take first 80 chars of first 3 texts as representative
        samples = sub["text"].head(3).apply(lambda t: t[:80].replace("\n", " ")).tolist()
        labels[cid] = samples[0][:60] if samples else f"cluster_{cid}"
    return labels


def cluster_narratives(
    df: pd.DataFrame,
    text_col: str = "text",
    n_clusters: int = 70,
    method: str = "kmeans",
    model_name: str = DEFAULT_MODEL,
    cache_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Cluster narrative units by semantic content.

    Args:
        df: DataFrame with a text column.
        text_col: column containing narrative text.
        n_clusters: target number of clusters (for k-means).
        method: "kmeans" or "hdbscan".
        model_name: sentence-transformers model name.
        cache_dir: if provided, save/load embeddings from this directory.

    Returns:
        DataFrame with added "topic_cluster" and "embedding" columns.
    """
    texts = df[text_col].tolist()

    # Compute or load embeddings
    if cache_dir:
        cache_path = Path(cache_dir) / "embeddings.npy"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        if cache_path.exists():
            print(f"Loading cached embeddings from {cache_path}")
            embeddings = np.load(cache_path)
        else:
            embeddings = compute_embeddings(texts, model_name=model_name)
            np.save(cache_path, embeddings)
    else:
        embeddings = compute_embeddings(texts, model_name=model_name)

    # Cluster
    if method == "hdbscan":
        labels = cluster_hdbscan(embeddings)
    else:
        labels = cluster_kmeans(embeddings, n_clusters=n_clusters)

    n_found = len(set(labels)) - (1 if -1 in labels else 0)
    print(f"Clustering found {n_found} clusters ({len(labels)} units)")

    # Report cluster sizes
    from collections import Counter

    size_counts = Counter(labels)
    for cid in sorted(size_counts.keys()):
        print(f"  Cluster {cid}: {size_counts[cid]} units")

    # Add to DataFrame
    df = df.copy()
    df["topic_cluster"] = labels

    # Generate labels
    cluster_labels = _label_clusters(df)
    df["topic_label"] = df["topic_cluster"].map(cluster_labels)

    return df
