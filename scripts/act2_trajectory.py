"""
======================================================================
ACT2_TRAJECTORY

1. Run the complete Act 2 trajectory analysis pipeline:
   - Build per-sample modal-expert trajectory signatures from freq cache
   - Consensus trajectory analysis per cognitive dimension
   - Trajectory-based classification
   - Trajectory clustering (UMAP + KMeans)
   - Frequent motif mining
   - Shuffle-null validation
2. Usage: python scripts/act2_trajectory.py
3. 2026-07-22: Initial version.

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
    Copyright (c) 2026, Zi Liang, all rights reserved.
    Created: 22 July 2026
======================================================================
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brainscope.act2.trajectory import run_all

if __name__ == "__main__":
    run_all(save=True, seed=42)
