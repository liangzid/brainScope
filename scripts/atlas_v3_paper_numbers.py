#!/usr/bin/env python3
"""Paper-facing statistics of the thresholded final-v3 atlas.

Produces the numbers cited in Results 2 (Findings 4-6) on the final
corpus so the text matches the v3 atlas figure:

  1. FDR pass rate of expert-dimension selectivity pairs (Finding 4);
  2. per-dimension peak |r| (Finding 4, order-of-magnitude claim);
  3. adjusted Rand index of hierarchical clustering of the dimension
     correlation matrix against the 15-system labels (Finding 5);
  4. grey-stratum share and per-system shares at R_MIN (Finding 6).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.stats import false_discovery_control, t as tdist
from sklearn.metrics import adjusted_rand_score

FINAL_DIR = Path("~/data_brainScope/atlas/final_v3").expanduser()
SEL_FILE = FINAL_DIR / "qwen" / "selectivity_maps_full.npz"
COMM_FILE = FINAL_DIR / "qwen" / "communities_final_v3.npz"
MANIFEST = Path(
    "~/data_brainScope/benchmark_full/manifest_final_v3.parquet"
).expanduser()
SYS_FILE = FINAL_DIR / "dim_systems.json"

N_UNITS = 12438


def main() -> None:
    sel = np.load(SEL_FILE)
    dims = sorted(sel.files)
    rs = np.stack(
        [np.nan_to_num(sel[d].ravel(), nan=0.0) for d in dims], axis=1
    )  # (10240, 68) signed

    # -- 1. FDR pass rate over all expert-dimension pairs ------------
    t = np.abs(rs) * np.sqrt((N_UNITS - 2) / np.maximum(1e-9, 1 - rs ** 2))
    pvals = 2 * tdist.sf(t, df=N_UNITS - 2)
    adjusted = false_discovery_control(pvals.ravel(), method="bh")
    pass_rate = float((adjusted <= 0.05).mean())
    print(f"expert-dim pairs passing BH FDR q=0.05: {100 * pass_rate:.1f}%")

    # -- 2. per-dimension peak |r| ------------------------------------
    abs_rs = np.abs(rs)
    peaks = abs_rs.max(axis=0)
    print(f"per-dim peak |r|: min {peaks.min():.3f} median {np.median(peaks):.3f} "
          f"max {peaks.max():.3f}")
    print(f"dims with peak |r| >= 0.8: {(peaks >= 0.8).sum()}/{len(dims)}")

    # -- 3. clustering recovery of the 15 systems (Finding 5) ---------
    with SYS_FILE.open() as f:
        dim_to_sys = json.load(f)
    manifest = pd.read_parquet(MANIFEST)
    dims_ordered = [d for d in dims if d in manifest.columns]
    scores = manifest[dims_ordered]
    corr = np.corrcoef(scores.to_numpy(), rowvar=False)
    sys_labels = np.array([dim_to_sys[d] for d in dims_ordered])
    dist = 1.0 - np.abs(corr)
    link = linkage(dist[np.triu_indices(len(dims_ordered), 1)], method="average")
    clusters = fcluster(link, t=15, criterion="maxclust")
    ari = adjusted_rand_score(sys_labels, clusters)
    print(f"ARI of 15-cluster cut vs system labels (raw |r|): {ari:.3f}")

    corr_par = np.corrcoef(
        scores.to_numpy() - scores.mean(axis=0).to_numpy()[None, :],
        rowvar=False,
    )
    dist_par = 1.0 - np.abs(corr_par)
    link_par = linkage(
        dist_par[np.triu_indices(len(dims_ordered), 1)], method="average"
    )
    clusters_par = fcluster(link_par, t=15, criterion="maxclust")
    ari_par = adjusted_rand_score(sys_labels, clusters_par)
    print(f"ARI of 15-cluster cut vs system labels (mean-residualized): {ari_par:.3f}")

    # -- 4. grey stratum and system shares at R_MIN -------------------
    comm = np.load(COMM_FILE, allow_pickle=True)
    sys_assignments = comm["sys_assignments"]
    systems = [str(s) for s in comm["systems"]]
    best_r = comm["best_r"]
    grey = float((sys_assignments < 0).mean())
    print(f"\nR_MIN={float(comm['r_min'])}: grey stratum {100 * grey:.1f}%")
    for i, s in enumerate(systems):
        n = int((sys_assignments == i).sum())
        print(f"  {s:22s} {100 * n / len(sys_assignments):5.1f}%")
    for t_ in [0.10, 0.15, 0.20, 0.25, 0.30]:
        print(f"  grey share at r_min={t_:.2f}: {100 * (best_r < t_).mean():.1f}%")


if __name__ == "__main__":
    main()
