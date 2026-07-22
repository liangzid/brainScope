"""Smoke test: co-occurrence on 500 units with multiprocessing."""
import os, sys, time
from pathlib import Path
sys.path.insert(0, 'src')

import numpy as np
import pandas as pd
import multiprocessing as mp
from brainscope.cooccurrence import (
    _build_cooccur_flat, _worker,
    N_LAYERS, N_EXPERTS, N_TRANSITIONS, TOP_K,
    ROUTING_DIR, MANIFEST, ALL_DIMS,
)

# Test single-file performance first
ROUTING = Path(os.path.expanduser('~/data_brainScope/routing/Qwen3.6-35B-A3B_benchmark_full'))
f = sorted(ROUTING.glob('*.routing.parquet'))[0]
df = pd.read_parquet(f, columns=["layer","token_index","top_expert_ids"])
n_tokens = df['token_index'].nunique()
df = df.sort_values(["token_index", "layer"])
expert_lists = df["top_expert_ids"].values

t0 = time.time()
experts_flat = np.full((n_tokens * N_LAYERS, TOP_K), -1, dtype=np.int32)
for i, lst in enumerate(expert_lists):
    arr = np.array(lst, dtype=np.int32)
    experts_flat[i, :len(arr)] = arr
cooc = _build_cooccur_flat(experts_flat, n_tokens)
t1 = time.time()
print(f"Single file: {t1-t0:.3f}s, {n_tokens} tokens, {np.count_nonzero(cooc)} edges")

# Estimate full runtime with parallelism
est_per_file = (t1 - t0)
est_total = est_per_file * 9388
n_cpus = mp.cpu_count()
print(f"Est per file: {est_per_file:.3f}s")
print(f"Est total (serial): {est_total/60:.1f} min")
print(f"Est total ({n_cpus} workers): {est_total/n_cpus/60:.1f} min")
