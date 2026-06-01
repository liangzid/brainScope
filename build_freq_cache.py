"""Build per-unit expert activation frequency matrices and save as cache.

Frequency = (tokens activating expert e in layer l) / total tokens.
This replaces binary activation and eliminates the ceiling effect.
"""

from __future__ import annotations

from pathlib import Path
import os, json
import numpy as np
import pandas as pd
from tqdm import tqdm


def build_frequency_cache(
    routing_dir: str | Path,
    manifest: pd.DataFrame,
    out_path: str | Path,
    id_column: str = "unit_id",
    n_layers: int = 40,
    n_experts: int = 256,
    dtype: str = "float16",
    limit: int | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Build (n_units, n_layers, n_experts) frequency matrix, save to disk.

    Returns (freq_matrix, unit_ids).
    """
    routing_dir = Path(routing_dir)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    existing = {p.stem.replace(".routing", "") for p in routing_dir.glob("*.routing.parquet")}
    manifest = manifest[manifest[id_column].isin(existing)].copy()
    if limit:
        manifest = manifest.head(limit)

    unit_ids = [str(uid) for uid in manifest[id_column]]
    n_units = len(unit_ids)
    npy_dtype = np.float16 if dtype == "float16" else np.float32

    freq = np.memmap(
        str(out_path), dtype=npy_dtype, mode="w+",
        shape=(n_units, n_layers, n_experts),
    )

    for i, uid in enumerate(tqdm(unit_ids, desc="freq mats")):
        fpath = routing_dir / f"{uid}.routing.parquet"
        df = pd.read_parquet(fpath, columns=["layer", "token_index", "top_expert_ids"])
        n_tokens = df["token_index"].nunique()
        if n_tokens == 0:
            continue

        mat = np.zeros((n_layers, n_experts), dtype=np.float32)
        for layer, g in df.groupby("layer"):
            all_ids = np.concatenate(g["top_expert_ids"].values)
            expert_counts = np.bincount(all_ids, minlength=n_experts)
            mat[int(layer)] = expert_counts.astype(np.float32) / n_tokens  # frequency

        freq[i] = mat.astype(npy_dtype)

    freq.flush()

    # Save metadata
    meta_path = out_path.with_suffix(".meta.json")
    with open(meta_path, "w") as f:
        json.dump({
            "n_units": n_units,
            "n_layers": n_layers,
            "n_experts": n_experts,
            "dtype": dtype,
        }, f)

    print(f"Saved: {out_path} ({out_path.stat().st_size / 1024 / 1024:.1f} MB)")
    print(f"       {meta_path}")
    return freq, unit_ids


if __name__ == "__main__":
    MANIFEST = Path(os.path.expanduser("~/data_brainScope/benchmark_full/manifest_annotated.parquet"))
    ROUTING  = Path(os.path.expanduser("~/data_brainScope/routing/Qwen3.6-35B-A3B_benchmark_full"))
    CACHE    = Path(os.path.expanduser("~/data_brainScope/atlas/unit_freq_cache.npy"))

    manifest = pd.read_parquet(MANIFEST)
    freq, ids = build_frequency_cache(ROUTING, manifest, CACHE)
    print(f"\nDone. {len(ids)} units.")
