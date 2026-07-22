"""Act 1 global constants: paths, model IDs, dimension mappings.

======================================================================
CONFIG

1. Central configuration for Act 1 experiments — paths, model identity,
   cognitive dimension mappings between external dataset labels and
   our internal taxonomy.
2. Imported by datasets, features, probing, attribution, cross_validate.
3. 2026-07-20: Created for Act 1 infrastructure.

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
    Copyright © 2026, Zi Liang, all rights reserved.
    Created: 20 July 2026
======================================================================
"""

from __future__ import annotations

from pathlib import Path

# ── Model ──────────────────────────────────────────────────────────
MODEL_ID: str = "Qwen/Qwen3.6-35B-A3B"
DTYPE: str = "bfloat16"

# Qwen3.6-35B-A3B architecture constants
N_LAYERS: int = 40
N_EXPERTS: int = 256
TOP_K: int = 8

# ── Directories ─────────────────────────────────────────────────────
DATA_DIR: Path = Path.home() / "data_brainScope" / "act1"
RESULTS_DIR: Path = DATA_DIR
ACT1_PACKAGE: Path = Path(__file__).resolve().parent


def ensure_dir(path: str | Path) -> Path:
    resolved = Path(path).expanduser().resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


# ── Dimension mapping: external label → our taxonomy label ──────────
# For cross-validation between probing results and selectivity maps.
DIMENSION_MAP: dict[str, dict[str, str]] = {
    "social_chem": {
        "care": "care_harm",
        "fairness": "fairness",
        "loyalty": "loyalty",
        "authority": "authority",
        "sanctity": "sanctity",
        "purity": "sanctity",  # mapped to nearest dimension
    },
    "goemotions": {
        "admiration": "joy",          # closest taxonomy dim
        "amusement": "joy",
        "anger": "anger",
        "annoyance": "anger",
        "approval": "joy",
        "caring": "care_harm",
        "confusion": "uncertainty",
        "curiosity": "uncertainty",
        "desire": "joy",
        "disappointment": "sadness",
        "disapproval": "anger",
        "disgust": "disgust",
        "embarrassment": "fear",
        "excitement": "joy",
        "fear": "fear",
        "gratitude": "joy",
        "grief": "sadness",
        "joy": "joy",
        "love": "joy",
        "nervousness": "fear",
        "optimism": "joy",
        "pride": "joy",
        "realization": "uncertainty",
        "relief": "joy",
        "remorse": "sadness",
        "sadness": "sadness",
        "surprise": "surprise",
        "neutral": None,  # skipped in probing
    },
    "mftc": {
        "care": "care_harm",
        "fairness": "fairness",
        "loyalty": "loyalty",
        "authority": "authority",
        "sanctity": "sanctity",
    },
}

# ── Dimension lists for probing ─────────────────────────────────────
SOCIAL_CHEM_DIMS: list[str] = [
    "care", "fairness", "loyalty", "authority", "sanctity", "purity"
]

GOEMOTIONS_DIMS: list[str] = [
    "admiration", "amusement", "anger", "annoyance", "approval",
    "caring", "confusion", "curiosity", "desire", "disappointment",
    "disapproval", "disgust", "embarrassment", "excitement", "fear",
    "gratitude", "grief", "joy", "love", "nervousness",
    "optimism", "pride", "realization", "relief", "remorse",
    "sadness", "surprise", "neutral",
]

MFTC_DIMS: list[str] = [
    "care", "fairness", "loyalty", "authority", "sanctity",
]

# All GoEmotions emotions excluding neutral (for probing signal)
GOEMOTIONS_EMOTIONS: list[str] = [
    d for d in GOEMOTIONS_DIMS if d != "neutral"
]

DIMENSION_LIST: dict[str, list[str]] = {
    "social_chem": SOCIAL_CHEM_DIMS,
    "goemotions": GOEMOTIONS_DIMS,
    "goemotions_emotions": GOEMOTIONS_EMOTIONS,
    "mftc": MFTC_DIMS,
}
