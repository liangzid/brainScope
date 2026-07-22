"""Act 1: Discovery — Qwen internal representations encode human cognitive dimensions.

Prong A: Hidden state probing + Expert attribution on external datasets.
Prong B: fMRI neural encoding (Narratives dataset).
"""

from brainscope.act1.config import (
    MODEL_ID,
    DATA_DIR,
    RESULTS_DIR,
    DIMENSION_MAP,
    N_LAYERS,
    N_EXPERTS,
    TOP_K,
    DIMENSION_LIST,
)

__all__ = [
    "MODEL_ID",
    "DATA_DIR",
    "RESULTS_DIR",
    "DIMENSION_MAP",
    "N_LAYERS",
    "N_EXPERTS",
    "TOP_K",
    "DIMENSION_LIST",
]
