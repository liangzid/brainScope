#!/usr/bin/env python3
"""Sequential feature extraction for all Act 1 datasets in one process.

Runs all three datasets sequentially, loading the model once to avoid
GPU memory contention from multiple simultaneous model loads.

Usage:
    uv run python scripts/act1_extract_all.py
    uv run python scripts/act1_extract_all.py --limit 10000
"""

import sys, os, argparse, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from brainscope.act1.features import load_model, extract_features_batch, save_features
from brainscope.act1.datasets import load_social_chem, load_goemotions, load_mftc
from brainscope.act1.config import DATA_DIR

DATASETS = [
    ("social_chem", load_social_chem, 50000),
    ("goemotions", load_goemotions, None),
    ("mftc", load_mftc, None),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None,
                        help="Override item limit for all datasets")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=64)
    args = parser.parse_args()

    print("Loading model (once)...")
    tokenizer, model = load_model()
    print(f"Model on {next(model.parameters()).device}")

    for ds_name, loader, default_limit in DATASETS:
        limit = args.limit if args.limit else default_limit
        print(f"\n{'='*60}")
        print(f"Processing {ds_name}...")

        ds = loader()
        texts = ds.texts[:limit] if limit else ds.texts
        print(f"  Texts: {len(texts)}")

        t0 = time.time()
        features = extract_features_batch(
            model, tokenizer, texts,
            pooling="last", batch_size=args.batch_size,
            max_length=args.max_length,
        )
        elapsed = time.time() - t0
        rate = elapsed / len(texts) * 1000 if texts else 0

        out_dir = DATA_DIR / ds_name
        save_features(features, out_dir, prefix="features")
        print(f"  Done in {elapsed:.0f}s ({rate:.0f}ms/item)")

    print("\nAll done.")


if __name__ == "__main__":
    main()
