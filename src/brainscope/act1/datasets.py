"""Dataset loaders for Act 1: Social Chemistry 101, GoEmotions, MFTC.

======================================================================
DATASETS

1. Standardized loading for three external cognitive-dimension datasets:
   Social Chemistry 101 (moral foundations), GoEmotions (28 emotions),
   and MFTC (moral foundations in tweets).
2. Each loader returns a DatasetProtocol-like object with .texts, .labels,
   .label_types, and .metadata.
3. 2026-07-20: Created for Act 1 infrastructure.

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
    Copyright © 2026, Zi Liang, all rights reserved.
    Created: 20 July 2026
======================================================================
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from brainscope.act1.config import (
    DATA_DIR,
    SOCIAL_CHEM_DIMS,
    GOEMOTIONS_EMOTIONS,
    MFTC_DIMS,
)

# ── Protocol ────────────────────────────────────────────────────────


class Dataset(Protocol):
    """Standardized dataset interface for Act 1 probing."""

    name: str
    texts: list[str]
    labels: dict[str, np.ndarray]    # dim_name → (n_items,) array
    label_types: dict[str, str]      # dim_name → "continuous" | "binary"
    metadata: pd.DataFrame


@dataclass
class DatasetImpl:
    """Concrete dataset container."""

    name: str
    texts: list[str]
    labels: dict[str, np.ndarray] = field(default_factory=dict)
    label_types: dict[str, str] = field(default_factory=dict)
    metadata: pd.DataFrame = field(default_factory=pd.DataFrame)


# ── Social Chemistry 101 ────────────────────────────────────────────

SOCIAL_CHEM_TSV: Path = DATA_DIR / "social_chem" / "social-chem-101" / "social-chem-101.v1.0.tsv"

# Map from rot-moral-foundations to our dimension names
MORAL_FOUNDATION_MAP: dict[str, str] = {
    "care-harm": "care",
    "fairness-cheating": "fairness",
    "loyalty-betrayal": "loyalty",
    "authority-subversion": "authority",
    "sanctity-degradation": "sanctity",
    "purity-degradation": "purity",
    "liberty-oppression": "purity",  # mapped to nearest
}


def load_social_chem(tsv_path: str | Path | None = None) -> DatasetImpl:
    """Load Social Chemistry 101 dataset.

    Each row is a rule-of-thumb (ROT) with moral foundation annotations.
    Labels are binarized from the categorical `rot-moral-foundations` column.
    Continuous social norm dimensions (action-moral-judgment, action-agree,
    action-pressure) are also included when available.

    Args:
        tsv_path: Path to social-chem-101.v1.0.tsv. Defaults to DATA_DIR.

    Returns:
        DatasetImpl with texts = rot column, labels = per-foundation binary masks.
    """
    path = Path(tsv_path) if tsv_path else SOCIAL_CHEM_TSV
    df = pd.read_csv(path, sep="\t", low_memory=False)

    # Sanity check
    if "rot" not in df.columns:
        raise KeyError(f"Expected 'rot' column in {path}. Found: {df.columns.tolist()}")

    texts = df["rot"].astype(str).tolist()

    # Binarize moral foundations from rot-moral-foundations column
    labels: dict[str, np.ndarray] = {}
    label_types: dict[str, str] = {}

    for dim in SOCIAL_CHEM_DIMS:
        labels[dim] = np.zeros(len(df), dtype=np.float32)
        label_types[dim] = "binary"

    # Map each ROT's moral foundation to binary labels
    foundation_col = df.get("rot-moral-foundations", pd.Series(dtype=str))
    for i, val in enumerate(foundation_col):
        if isinstance(val, str):
            dim_name = MORAL_FOUNDATION_MAP.get(val.lower().strip())
            if dim_name is not None and dim_name in labels:
                labels[dim_name][i] = 1.0

    # Also extract continuous social norm dimensions where available
    continuous_cols = {
        "action-moral-judgment": "action_moral_judgment",
        "action-agree": "action_agree",
        "action-pressure": "action_pressure",
        "rot-agree": "rot_agree",
        "rot-bad": "rot_bad",
    }

    for src_col, dest_name in continuous_cols.items():
        if src_col in df.columns:
            vals = pd.to_numeric(df[src_col], errors="coerce").to_numpy(dtype=np.float32)
            # Normalize to [0, 1] range when possible
            finite_mask = np.isfinite(vals)
            if finite_mask.sum() > 0:
                vmin, vmax = vals[finite_mask].min(), vals[finite_mask].max()
                if vmax > vmin:
                    vals = (vals - vmin) / (vmax - vmin)
            labels[dest_name] = vals
            label_types[dest_name] = "continuous"

    # Metadata
    metadata = df[["area", "split", "rot-categorization", "situation-short-id"]].copy()
    metadata.columns = ["area", "split", "categorization", "situation_id"]

    return DatasetImpl(
        name="social_chem",
        texts=texts,
        labels=labels,
        label_types=label_types,
        metadata=metadata,
    )


# ── GoEmotions ──────────────────────────────────────────────────────


def load_goemotions() -> DatasetImpl:
    """Load GoEmotions dataset via HuggingFace datasets.

    Returns the 'train' split as primary data for probing (43K samples).
    Each comment can have multiple emotion labels (multi-label classification).
    Labels are binarized: 1.0 if emotion present, 0.0 otherwise.
    'neutral' samples are excluded.

    Returns:
        DatasetImpl with 28-dim binary labels (excluding neutral).
    """
    from datasets import load_dataset as hf_load

    ds = hf_load("google-research-datasets/go_emotions")

    texts: list[str] = []
    labels: dict[str, list[float]] = {emotion: [] for emotion in GOEMOTIONS_EMOTIONS}

    for split_name in ["train", "validation", "test"]:
        if split_name not in ds:
            continue
        for item in ds[split_name]:
            # Skip neutral-only samples
            emotions_present = item["labels"]
            if not emotions_present:
                continue

            texts.append(item["text"])

            # Convert label indices to emotion names
            emotion_names = [ds[split_name].features["labels"].feature.int2str(idx) for idx in emotions_present]

            for emotion in GOEMOTIONS_EMOTIONS:
                labels[emotion].append(1.0 if emotion in emotion_names else 0.0)

    # Convert to numpy
    label_arrays: dict[str, np.ndarray] = {}
    for emotion in GOEMOTIONS_EMOTIONS:
        label_arrays[emotion] = np.array(labels[emotion], dtype=np.float32)

    label_types = {emotion: "binary" for emotion in GOEMOTIONS_EMOTIONS}

    return DatasetImpl(
        name="goemotions",
        texts=texts,
        labels=label_arrays,
        label_types=label_types,
        metadata=pd.DataFrame({"text": texts}),
    )


# ── MFTC (Moral Foundations Twitter Corpus) ─────────────────────────


def load_mftc() -> DatasetImpl:
    """Load MFTC dataset via HuggingFace datasets.

    Labels are annotator counts (0 to ~126 per dimension). Converted to
    binary (presence/absence) and optionally as continuous proportion scores.

    Returns:
        DatasetImpl with per-foundation binary labels.
    """
    from datasets import load_dataset as hf_load

    ds = hf_load("maciejskorski/morality-MFTC-onehot")
    split_data = ds["train"]

    texts = [item["text"] for item in split_data]

    labels: dict[str, np.ndarray] = {}
    label_types: dict[str, str] = {}

    for dim in MFTC_DIMS:
        if dim not in split_data.features:
            continue
        counts = np.array([item[dim] for item in split_data], dtype=np.float32)

        # Binary version (any annotator marked this foundation)
        labels[f"{dim}_binary"] = (counts > 0).astype(np.float32)
        label_types[f"{dim}_binary"] = "binary"

        # Continuous version (proportion of annotators, using total count proxy)
        # Total annotators vary per item; use raw count as continuous proxy
        labels[f"{dim}_continuous"] = counts
        label_types[f"{dim}_continuous"] = "continuous"

    return DatasetImpl(
        name="mftc",
        texts=texts,
        labels=labels,
        label_types=label_types,
        metadata=pd.DataFrame({"text": texts, "corpus": [item.get("Corpus", "") for item in split_data]}),
    )


# ── Utility ─────────────────────────────────────────────────────────


def load_all() -> dict[str, DatasetImpl]:
    """Load all three datasets.

    Returns:
        dict mapping dataset name to DatasetImpl.
    """
    return {
        "social_chem": load_social_chem(),
        "goemotions": load_goemotions(),
        "mftc": load_mftc(),
    }
