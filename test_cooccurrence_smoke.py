"""Smoke test: build co-occurrence on first 200 units only, validate correctness."""
import os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from brainscope.cooccurrence import _build_cooccur_for_df

ROUTING_DIR = Path(os.path.expanduser("~/data_brainScope/routing/Qwen3.6-35B-A3B_benchmark_full"))
MANIFEST = Path(os.path.expanduser("~/data_brainScope/benchmark_full/manifest_annotated.parquet"))

manifest = pd.read_parquet(MANIFEST)
existing_ids = {p.stem.replace(".routing", "") for p in ROUTING_DIR.glob("*.routing.parquet")}
manifest = manifest[manifest["unit_id"].isin(existing_ids)].head(200)

N_LAYERS = 40
N_EXPERTS = 256
N_TRANSITIONS = N_LAYERS - 1

# Accumulate
global_cooc = np.zeros((N_TRANSITIONS, N_EXPERTS, N_EXPERTS), dtype=np.uint32)
n_tokens_total = 0

t0 = time.time()
for unit_id in tqdm(manifest["unit_id"], desc="smoke"):
    fpath = ROUTING_DIR / f"{unit_id}.routing.parquet"
    df = pd.read_parquet(fpath, columns=["layer", "token_index", "top_expert_ids"])
    unit_cooc = _build_cooccur_for_df(df)
    global_cooc += unit_cooc
    n_tokens_total += df["token_index"].nunique()

elapsed = time.time() - t0
print(f"\n200 units, {n_tokens_total} tokens in {elapsed:.1f}s")
print(f"Nonzero edges: {np.count_nonzero(global_cooc):,} / {global_cooc.size:,}")
print(f"Sparsity: {1 - np.count_nonzero(global_cooc) / global_cooc.size:.4f}")
print(f"Max co-occurrence count: {global_cooc.max()}")

# Per-transition edge density
print("\n=== PER-TRANSITION DENSITY ===")
for L in range(N_TRANSITIONS):
    nz = np.count_nonzero(global_cooc[L])
    print(f"  L{L:02d}→L{L+1:02d}: {nz:>8,d} edges ({100*nz/(N_EXPERTS*N_EXPERTS):.1f}%)")

# Estimated full time
est_per_unit = elapsed / 200
est_full = est_per_unit * 9388 / 60
print(f"\nEstimated full runtime: {est_full:.1f} minutes")
