"""
CONFIG

1. Constants for Act 2: paths, dimension lists, taxonomy, category map.
2. Imported by all act2 modules; single source of truth for dimensions
   and their cognitive category assignments.
3. 2026-07-20: Initial version -- ported from communities.py cooccurrence.py.

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
    Copyright (c) 2026, Zi Liang, all rights reserved.
    Created: 20 July 2026
"""


from __future__ import annotations

import os
from pathlib import Path

# -- paths -----------------------------------------------------------
DATA_DIR_BASE   = Path(os.path.expanduser("~/data_brainScope"))
MANIFEST_PATH   = DATA_DIR_BASE / "benchmark_full" / "manifest_annotated.parquet"
ROUTING_DIR     = DATA_DIR_BASE / "routing" / "Qwen3.6-35B-A3B_benchmark_full"
ATLAS_DIR       = DATA_DIR_BASE / "atlas"
VALIDATION_DIR  = DATA_DIR_BASE / "validation"
OUTPUT_DIR      = Path(os.path.expanduser("~/brainScope/outputs"))

# Input assets
FREQ_CACHE      = ATLAS_DIR / "unit_freq_cache.npy"
SEL_MAPS        = ATLAS_DIR / "selectivity_maps.npz"
SEL_MAPS_FULL   = ATLAS_DIR / "selectivity_maps_full.npz"
COOC_FILE       = ATLAS_DIR / "cooccurrence.npz"
COMM_FILE       = ATLAS_DIR / "communities.npz"
COMM_LABELS     = ATLAS_DIR / "communities.labels.json"

# Output assets
SEL_REFINED     = ATLAS_DIR / "selectivity_refined.npz"
COOC_REFINED    = ATLAS_DIR / "cooccurrence_refined.npz"
COMM_GRAPH      = ATLAS_DIR / "communities_graph.npz"
COMM_GRAPH_LBL  = ATLAS_DIR / "communities_graph.labels.json"
BRAIN_ATLAS     = ATLAS_DIR / "brain_atlas.npz"
CAUSAL_RESULTS  = ATLAS_DIR / "causal_results.npz"

# -- model dimensions ------------------------------------------------
N_LAYERS     = 40
N_EXPERTS    = 256
N_NODES      = N_LAYERS * N_EXPERTS  # 10,240
N_TRANSITIONS = N_LAYERS - 1         # 39

# -- cognitive dimensions --------------------------------------------
ALL_DIMS: list[str] = [
    "tom_overall", "tom_emotion", "tom_deception",
    "social_presence", "conflict", "cooperation",
    "fear", "anger", "sadness", "joy",
    "care_harm", "fairness",
    "causality", "narrative_complexity", "factual_density",
    "uncertainty",
    "social_hierarchy", "ingroup_outgroup",
    "valence", "arousal", "disgust", "surprise",
    "loyalty", "authority", "sanctity", "liberty",
    "temporal_structure", "dialogue_ratio", "character_density",
    "logical_reasoning", "planning",
]

# -- category taxonomy -----------------------------------------------
CATEGORY_MAP: dict[str, str] = {
    "social_presence": "social_cognition",
    "social_hierarchy": "social_cognition",
    "cooperation": "social_cognition",
    "conflict": "social_cognition",
    "ingroup_outgroup": "social_cognition",
    "tom_overall": "theory_of_mind",
    "tom_emotion": "theory_of_mind",
    "tom_deception": "theory_of_mind",
    "causality": "theory_of_mind",
    "valence": "emotion",
    "arousal": "emotion",
    "fear": "emotion",
    "anger": "emotion",
    "joy": "emotion",
    "sadness": "emotion",
    "disgust": "emotion",
    "surprise": "emotion",
    "care_harm": "moral_judgment",
    "fairness": "moral_judgment",
    "loyalty": "moral_judgment",
    "authority": "moral_judgment",
    "sanctity": "moral_judgment",
    "liberty": "moral_judgment",
    "narrative_complexity": "narrative_structure",
    "temporal_structure": "narrative_structure",
    "dialogue_ratio": "narrative_structure",
    "character_density": "narrative_structure",
    "factual_density": "epistemic",
    "logical_reasoning": "epistemic",
    "uncertainty": "epistemic",
    "planning": "epistemic",
}

CATEGORY_ORDER: list[str] = [
    "social_cognition", "theory_of_mind", "emotion",
    "moral_judgment", "narrative_structure", "epistemic",
]

CATEGORY_COLORS: dict[str, str] = {
    "social_cognition":    "#E41A1C",
    "theory_of_mind":      "#377EB8",
    "emotion":             "#4DAF4A",
    "moral_judgment":      "#984EA3",
    "narrative_structure": "#FF7F00",
    "epistemic":           "#A65628",
}

# Dimensions grouped by category
DIMS_BY_CATEGORY: dict[str, list[str]] = {
    cat: [d for d in ALL_DIMS if CATEGORY_MAP.get(d) == cat]
    for cat in CATEGORY_ORDER
}
