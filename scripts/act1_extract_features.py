#!/usr/bin/env python3
"""Batch feature extraction for Act 1 datasets.

Usage:
    uv run python scripts/act1_extract_features.py --dataset social_chem --limit 5000
    uv run python scripts/act1_extract_features.py --dataset goemotions
    uv run python scripts/act1_extract_features.py --dataset mftc
    uv run python scripts/act1_extract_features.py --dataset all

======================================================================
ACT1_EXTRACT_FEATURES

1. Loads each dataset via brainscope.act1.datasets, extracts hidden
   states and routing metadata from Qwen3.6-35B-A3B, saves to disk.
2. Supports --limit for quick smoke tests, --pooling for token
   aggregation strategy, --batch_size for GPU memory control.
3. 2026-07-20: Created for Act 1 Phase 2.

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
    Copyright © 2026, Zi Liang, all rights reserved.
    Created: 20 July 2026
======================================================================
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure src/ is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from brainscope.act1.datasets import load_social_chem, load_goemotions, load_mftc
from brainscope.act1.features import extract_and_save
from brainscope.act1.config import DATA_DIR


def main():
    parser = argparse.ArgumentParser(description="Extract Qwen features for Act 1 probing")
    parser.add_argument("--dataset", required=True,
                        choices=["social_chem", "goemotions", "mftc", "all"])
    parser.add_argument("--limit", type=int, default=None,
                        help="Max texts to process (None=all)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--pooling", default="last", choices=["last", "mean"])
    args = parser.parse_args()

    datasets_to_run: list[str] = (
        ["social_chem", "goemotions", "mftc"]
        if args.dataset == "all"
        else [args.dataset]
    )

    for ds_name in datasets_to_run:
        print(f"\n{'='*60}")
        print(f"Loading {ds_name}...")

        if ds_name == "social_chem":
            ds = load_social_chem()
        elif ds_name == "goemotions":
            ds = load_goemotions()
        elif ds_name == "mftc":
            ds = load_mftc()
        else:
            raise ValueError(f"Unknown dataset: {ds_name}")

        texts = ds.texts
        if args.limit:
            texts = texts[:args.limit]

        print(f"  Texts: {len(texts)} (limit={args.limit})")

        out_dir = DATA_DIR / ds_name
        out_dir.mkdir(parents=True, exist_ok=True)

        extract_and_save(
            texts=texts,
            out_dir=str(out_dir),
            prefix="features",
            batch_size=args.batch_size,
            max_length=args.max_length,
            pooling=args.pooling,
            limit=None,  # already sliced
        )

        print(f"  Features saved to {out_dir}")

    print("\nDone.")


if __name__ == "__main__":
    main()
