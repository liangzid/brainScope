#!/usr/bin/env python3
"""Per-model selectivity maps for the cross-architecture replication.

Parameterized version of compute_selectivity.py. Given a routing
directory and an output atlas dir, this builds the expert activation
frequency cache (unless already present) and computes per-dimension
Spearman selectivity maps for the 31 cognitive dimensions.

Dimension order and manifest alignment mirror compute_selectivity.py so
that outputs are comparable across models.

Correctness gate (REVIEW POINT, run once): with --dims limited to a few
names and the ORIGINAL Qwen cache passed via --freq-cache, the recomputed
maps must match ~/data_brainScope/atlas/selectivity_maps_full.npz to
float tolerance. Do not trust cross-architecture numbers before this
check passes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from tqdm import tqdm

DATA_BASE = Path.home() / "data_brainScope"
MANIFEST_PATH = DATA_BASE / "benchmark_full" / "manifest_annotated.parquet"

ALL_DIMS = [
    "social_presence", "social_hierarchy", "cooperation", "conflict", "ingroup_outgroup",
    "tom_overall", "tom_emotion", "tom_deception",
    "valence", "arousal",
    "fear", "anger", "joy", "sadness", "disgust", "surprise",
    "care_harm", "fairness", "loyalty", "authority", "sanctity", "liberty",
    "narrative_complexity", "temporal_structure", "dialogue_ratio", "character_density", "causality",
    "factual_density", "logical_reasoning", "uncertainty", "planning",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-key", required=True, help="Short name used for the output atlas subdir.")
    p.add_argument("--routing-dir", required=True)
    p.add_argument("--atlas-dir", default=None, help="Output dir. Default: ~/data_brainScope/atlas/<model-key>")
    p.add_argument("--freq-cache", default=None, help="Existing freq cache to reuse (skips building).")
    p.add_argument("--n-layers", type=int, default=None, help="Model MoE layers. Inferred from routing parquet if omitted.")
    p.add_argument("--n-experts", type=int, default=None, help="Experts per layer. Inferred if omitted.")
    p.add_argument("--dims", nargs="*", default=None, help="Subset of dimensions. Default: all 31.")
    p.add_argument("--manifest", default=None,
                   help="Manifest parquet override, e.g. manifest_final_v3.parquet.")
    p.add_argument("--dims-file", default=None,
                   help="Newline-separated dimension list overriding the default 31.")
    p.add_argument("--limit", type=int, default=None, help="Debug: first N units only.")
    return p.parse_args()


def infer_dims_from_routing(routing_dir: Path) -> tuple[int, int]:
    """Read one routing parquet and return (n_layers, n_experts)."""
    sample = next(routing_dir.glob("*.routing.parquet"))
    df = pd.read_parquet(sample, columns=["layer", "top_expert_ids"])
    n_layers = int(df["layer"].max()) + 1
    n_experts = int(np.concatenate(df["top_expert_ids"].values).max()) + 1
    return n_layers, n_experts


def ensure_freq_cache(args: argparse.Namespace, atlas_dir: Path, manifest: pd.DataFrame) -> Path:
    """Return a path to the per-model freq cache, building it if needed."""
    cache_path = (
        Path(args.freq_cache)
        if args.freq_cache
        else atlas_dir / "unit_freq_cache.npy"
    )
    meta_path = cache_path.with_suffix(".meta.json")
    if cache_path.exists() and meta_path.exists():
        print(f"reusing freq cache {cache_path}")
        return cache_path

    # REPO NOTE: imports the repo-root builder; keep sys.path line in sync
    # if the builder ever moves into the brainscope package.
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from build_freq_cache import build_frequency_cache

    n_layers, n_experts = args.n_layers, args.n_experts
    if n_layers is None or n_experts is None:
        n_layers, n_experts = infer_dims_from_routing(Path(args.routing_dir))
    freq, _ = build_frequency_cache(
        args.routing_dir, manifest, cache_path,
        n_layers=n_layers, n_experts=n_experts, limit=args.limit,
    )
    print(f"built freq cache {cache_path} shape {freq.shape}")
    return cache_path


def compute_selectivity(
    cache_path: Path, manifest: pd.DataFrame, dims: list[str],
) -> dict[str, np.ndarray]:
    """Spearman selectivity map per dimension, mirroring compute_selectivity.py."""
    with open(cache_path.with_suffix(".meta.json")) as f:
        meta = json.load(f)
    n_units, n_layers, n_experts = meta["n_units"], meta["n_layers"], meta["n_experts"]
    freq = np.memmap(str(cache_path), dtype=np.float16, mode="r",
                     shape=(n_units, n_layers, n_experts))

    maps = {}
    for dim in tqdm(dims, desc="selectivity"):
        scores = manifest[dim].values[:n_units].astype(np.float64)
        valid = ~np.isnan(scores)
        freq_valid = freq[valid].astype(np.float32)
        scores_valid = scores[valid]

        r_map = np.full((n_layers, n_experts), np.nan, dtype=np.float32)
        for l in range(n_layers):
            for e in range(n_experts):
                acts = freq_valid[:, l, e]
                if acts.std() == 0:
                    continue
                r_map[l, e] = spearmanr(acts, scores_valid)[0]
        maps[dim] = r_map
    return maps


def main() -> None:
    args = parse_args()
    atlas_dir = (
        Path(args.atlas_dir)
        if args.atlas_dir
        else DATA_BASE / "atlas" / args.model_key
    )
    atlas_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = Path(args.manifest) if args.manifest else MANIFEST_PATH
    manifest = pd.read_parquet(manifest_path)
    if args.dims_file:
        dims = [line.strip() for line in Path(args.dims_file).read_text().splitlines() if line.strip()]
    else:
        dims = args.dims if args.dims else ALL_DIMS
    missing = [d for d in dims if d not in manifest.columns]
    if missing:
        raise SystemExit(f"dimensions absent from manifest: {missing}")

    cache_path = ensure_freq_cache(args, atlas_dir, manifest)
    maps = compute_selectivity(cache_path, manifest, dims)

    out_npz = atlas_dir / "selectivity_maps_full.npz"
    np.savez_compressed(out_npz, **maps)
    print(f"saved {out_npz} with {len(maps)} dims")

    # Top-3 experts per dimension for quick eyeballing across models.
    rows = []
    for dim, r_map in maps.items():
        flat = np.nan_to_num(np.abs(r_map).flatten())
        for idx in np.argsort(flat)[::-1][:3]:
            l, e = np.unravel_index(idx, r_map.shape)
            rows.append({"dimension": dim, "layer": int(l), "expert": int(e),
                         "r": float(r_map[l, e])})
    pd.DataFrame(rows).to_csv(atlas_dir / "top_experts.csv", index=False)
    print(f"saved {atlas_dir / 'top_experts.csv'}")


if __name__ == "__main__":
    main()
