"""Build cross-layer expert co-occurrence matrices from routing parquet files.

Multiprocessing-accelerated: splits 9,388 files across CPU cores, each worker
accumulates co-occurrence counts. Fully vectorized per-file processing.

Output: cooccurrence.npz with per-transition expert co-occurrence matrices.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

# ── config ──────────────────────────────────────────────────────────
ROUTING_DIR  = Path(os.path.expanduser("~/data_brainScope/routing/Qwen3.6-35B-A3B_benchmark_full"))
MANIFEST     = Path(os.path.expanduser("~/data_brainScope/benchmark_full/manifest_annotated.parquet"))
OUT_DIR      = Path(os.path.expanduser("~/data_brainScope/atlas"))
OUT_FILE     = OUT_DIR / "cooccurrence.npz"

N_LAYERS     = 40
N_EXPERTS    = 256
N_TRANSITIONS = N_LAYERS - 1  # 39
TOP_K        = 8

ALL_DIMS = [
    "social_presence", "social_hierarchy", "cooperation", "conflict", "ingroup_outgroup",
    "tom_overall", "tom_emotion", "tom_deception",
    "valence", "arousal",
    "fear", "anger", "joy", "sadness", "disgust", "surprise",
    "care_harm", "fairness", "loyalty", "authority", "sanctity", "liberty",
    "narrative_complexity", "temporal_structure", "dialogue_ratio", "character_density", "causality",
    "factual_density", "logical_reasoning", "uncertainty", "planning",
]


def _build_cooccur_flat(experts_flat: np.ndarray, n_tokens: int) -> np.ndarray:
    """Build (N_TRANSITIONS, N_EXPERTS, N_EXPERTS) co-occurrence from flat expert array.

    Args:
        experts_flat: (n_tokens * N_LAYERS, TOP_K) int32 array, padded with -1 for missing experts.
        n_tokens: number of tokens.

    Returns:
        cooc: (N_TRANSITIONS, N_EXPERTS, N_EXPERTS) uint32 matrix.
    """
    experts = experts_flat.reshape(n_tokens, N_LAYERS, TOP_K)  # (N, 40, 8)
    cooc = np.zeros((N_TRANSITIONS, N_EXPERTS, N_EXPERTS), dtype=np.uint32)

    for L in range(N_TRANSITIONS):
        A = experts[:, L, :]      # (N, 8)
        B = experts[:, L + 1, :]  # (N, 8)

        # Create all (e_i, e_j) pairs per token: (N, 8, 8)
        # A_expanded[t, i, j] = A[t, i], B_expanded[t, i, j] = B[t, j]
        A_exp = np.repeat(A, TOP_K, axis=1).reshape(n_tokens, TOP_K, TOP_K)
        B_exp = np.tile(B, (1, 1, TOP_K)).reshape(n_tokens, TOP_K, TOP_K)

        # Filter out padding (-1)
        valid = (A_exp >= 0) & (B_exp >= 0)
        idx_i = A_exp[valid]
        idx_j = B_exp[valid]
        np.add.at(cooc[L], (idx_i, idx_j), 1)

    return cooc


def _worker(args: tuple) -> tuple[np.ndarray, dict[str, np.ndarray], int, int]:
    """Process a chunk of unit IDs. Returns (global_cooc, dim_cooc_dict, n_tokens, n_units)."""
    unit_ids, routing_dir, manifest_path, q75, all_dims = args
    routing_dir = Path(routing_dir)

    manifest = pd.read_parquet(manifest_path)
    manifest = manifest.set_index("unit_id")

    global_cooc = np.zeros((N_TRANSITIONS, N_EXPERTS, N_EXPERTS), dtype=np.uint32)
    dim_cooc: dict[str, np.ndarray] = {}
    for dim in all_dims:
        if dim in q75:
            dim_cooc[dim] = np.zeros((N_TRANSITIONS, N_EXPERTS, N_EXPERTS), dtype=np.uint32)

    n_tokens_total = 0
    n_processed = 0

    for unit_id in unit_ids:
        fpath = routing_dir / f"{unit_id}.routing.parquet"
        if not fpath.exists():
            continue

        df = pd.read_parquet(fpath, columns=["layer", "token_index", "top_expert_ids"])
        n_tokens = df["token_index"].nunique()
        if n_tokens == 0:
            continue

        # Build flat expert array: (n_tokens * 40, TOP_K), padded with -1
        # Sort ensures (token, layer) ordering
        df = df.sort_values(["token_index", "layer"])
        expert_lists = df["top_expert_ids"].values  # array of lists
        experts_flat = np.full((n_tokens * N_LAYERS, TOP_K), -1, dtype=np.int32)
        for i, lst in enumerate(expert_lists):
            arr = np.array(lst, dtype=np.int32)
            experts_flat[i, :len(arr)] = arr

        unit_cooc = _build_cooccur_flat(experts_flat, n_tokens)

        # Accumulate global
        global_cooc += unit_cooc

        # Per-dimension (top-quartile only)
        if unit_id in manifest.index:
            unit_row = manifest.loc[unit_id]
            for dim in all_dims:
                if dim not in q75 or dim not in dim_cooc:
                    continue
                val = unit_row.get(dim)
                if pd.notna(val) and val >= q75[dim]:
                    dim_cooc[dim] += unit_cooc

        n_tokens_total += n_tokens
        n_processed += 1

    return global_cooc, dim_cooc, n_tokens_total, n_processed


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    n_workers = min(mp.cpu_count(), 16)

    # Load manifest
    manifest = pd.read_parquet(MANIFEST)
    existing_ids = sorted({p.stem.replace(".routing", "") for p in ROUTING_DIR.glob("*.routing.parquet")})
    manifest = manifest[manifest["unit_id"].isin(existing_ids)].copy()
    unit_ids = sorted(manifest["unit_id"].tolist())
    n_units = len(unit_ids)
    print(f"Units: {n_units}, Workers: {n_workers}")

    # Compute quartile thresholds
    q75 = {}
    for dim in ALL_DIMS:
        if dim in manifest.columns:
            q75[dim] = float(manifest[dim].quantile(0.75))
    print(f"Quartile thresholds for {len(q75)} dims")

    # Split unit IDs into chunks
    chunk_size = (n_units + n_workers - 1) // n_workers
    chunks = [unit_ids[i:i + chunk_size] for i in range(0, n_units, chunk_size)]
    print(f"Chunks: {len(chunks)}, chunk size ~{chunk_size}")

    # Run workers
    args_list = [
        (chunk, str(ROUTING_DIR), str(MANIFEST), q75, ALL_DIMS)
        for chunk in chunks
    ]

    t0 = time.time()
    with mp.Pool(n_workers) as pool:
        results = list(tqdm(
            pool.imap_unordered(_worker, args_list),
            total=len(args_list),
            desc="cooccurrence",
        ))

    # Merge results
    global_cooc = np.zeros((N_TRANSITIONS, N_EXPERTS, N_EXPERTS), dtype=np.uint32)
    dim_cooc: dict[str, np.ndarray] = {}
    for dim in ALL_DIMS:
        if dim in q75:
            dim_cooc[dim] = np.zeros((N_TRANSITIONS, N_EXPERTS, N_EXPERTS), dtype=np.uint32)

    n_total_tokens = 0
    n_processed = 0
    for g_cooc, d_cooc, n_tok, n_proc in results:
        global_cooc += g_cooc
        for dim, mat in d_cooc.items():
            dim_cooc[dim] += mat
        n_total_tokens += n_tok
        n_processed += n_proc

    elapsed = time.time() - t0
    print(f"\nProcessed {n_processed} units, {n_total_tokens} tokens in {elapsed:.1f}s ({elapsed/60:.1f} min)")

    # Save
    print("Saving...")
    save_dict = {"global": global_cooc}
    for dim, mat in dim_cooc.items():
        save_dict[dim] = mat

    np.savez_compressed(OUT_FILE, **save_dict)
    size_mb = OUT_FILE.stat().st_size / 1024 / 1024
    print(f"Saved: {OUT_FILE} ({size_mb:.1f} MB)")

    # Summary
    print("\n=== CO-OCCURRENCE SUMMARY ===")
    for key in ["global"] + [d for d in ALL_DIMS if d in save_dict]:
        mat = save_dict[key]
        nonzero = np.count_nonzero(mat)
        total = mat.size
        sparsity = 1.0 - nonzero / max(1, total)
        print(f"  {key:25s}: {nonzero:>10,d} edges, sparsity={sparsity:.4f}, max={mat.max()}")


if __name__ == "__main__":
    main()
