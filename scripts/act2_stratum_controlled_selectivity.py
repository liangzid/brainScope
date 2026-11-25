#!/usr/bin/env python3
"""Stratum-controlled selectivity of the final-v3 Qwen atlas.

Header
------
Purpose : answer the referee objection that pooled Spearman selectivity
          over the 14 heterogeneous corpus sources could be driven by
          between-source differences (e.g. Wikipedia is both high in
          factual density and routed differently from fanfiction), so
          that atlas cells would be "source detectors".
Input   : ~/data_brainScope/atlas/final_v3/qwen/unit_freq_cache.npy
          (12,438 x 40 x 256 activation frequency, manifest row order)
          ~/data_brainScope/benchmark_full/manifest_final_v3.parquet
          ~/data_brainScope/atlas/final_v3/dim_systems.json
          ~/data_brainScope/atlas/final_v3/qwen/selectivity_maps_full.npz
Output  : ~/data_brainScope/atlas/final_v3/qwen/stratum_control/
          stratum_controlled_maps.npz, stratum_control_summary.json

Estimator (REVIEW POINT for 团长)
---------------------------------
Within-stratum Spearman: frequencies and scores are ranked inside each
source, the ranks are z-scored inside each source, and the pooled
Pearson correlation of these z-ranks is taken. This equals the
size-weighted mean of the per-source Spearman correlations, so ALL
between-source variance is removed by construction. Sources where a
column is constant contribute zero for that column.

Two scopes are reported:
  * all     : all 14 sources (12,438 units);
  * narrative: narrative sources only (gutenberg*, fanfiction, reddit),
    which excludes the reasoning and scholarly strata entirely.
Null: one within-source shuffle of the scores per dimension gives the
peak |r| expected without any association under the same estimator.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

BASE = Path.home() / "data_brainScope"
ATLAS = BASE / "atlas" / "final_v3"
QWEN = ATLAS / "qwen"
MANIFEST = BASE / "benchmark_full" / "manifest_final_v3.parquet"
OUT_DIR = QWEN / "stratum_control"
R_MIN = 0.30
NARRATIVE_PREFIXES = ("gutenberg", "fanfiction", "reddit")
RNG_SEED = 20261125


def load_frequency_matrix() -> np.ndarray:
    """Load the (units, layers*experts) activation frequency matrix as float32."""
    meta = json.loads((QWEN / "unit_freq_cache.meta.json").read_text())
    shape = (meta["n_units"], meta["n_layers"], meta["n_experts"])
    freq = np.memmap(str(QWEN / "unit_freq_cache.npy"), dtype=np.float16,
                     mode="r", shape=shape)
    return np.asarray(freq, dtype=np.float32).reshape(shape[0], -1)


def zscore_columns_safely(x: np.ndarray) -> np.ndarray:
    """Column z-score where constant columns become zeros instead of NaN."""
    x = x - x.mean(axis=0, keepdims=True)
    sd = x.std(axis=0, keepdims=True)
    return np.divide(x, sd, out=np.zeros_like(x), where=sd > 0)


def within_group_zranks(x: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Rank every column inside each group, then z-score inside the group."""
    out = np.zeros_like(x, dtype=np.float32)
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        ranks = rankdata(x[idx], axis=0).astype(np.float32)
        out[idx] = zscore_columns_safely(ranks)
    return out


def pooled_zranks(x: np.ndarray) -> np.ndarray:
    """Global rank + z-score: pooled Pearson of these equals pooled Spearman."""
    return zscore_columns_safely(rankdata(x, axis=0).astype(np.float32))


def correlation_from_zscores(zf: np.ndarray, zs: np.ndarray) -> np.ndarray:
    """(cells x dims) Pearson correlation of already z-scored matrices."""
    return (zf.T @ zs) / zf.shape[0]


def shuffle_scores_within_groups(scores: np.ndarray, groups: np.ndarray,
                                 rng: np.random.Generator) -> np.ndarray:
    """Permute unit rows of the score matrix inside each group (null)."""
    out = scores.copy()
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        out[idx] = scores[rng.permutation(idx)]
    return out


def assignment_of_cells(r: np.ndarray, dim_system: np.ndarray) -> np.ndarray:
    """System label of the best |r| dimension, '' for cells below R_MIN."""
    best = np.abs(r).argmax(axis=1)
    claimed = np.abs(r).max(axis=1) >= R_MIN
    return np.where(claimed, dim_system[best], "")


def summarize_against_pooled(r_pooled: np.ndarray, r_ctrl: np.ndarray,
                             r_null: np.ndarray, dims: list[str],
                             dim_system: np.ndarray) -> dict:
    """Map-level comparison of the controlled atlas with the pooled atlas."""
    map_agreement = [float(np.corrcoef(r_pooled[:, j], r_ctrl[:, j])[0, 1])
                     for j in range(len(dims))]
    peak_pooled = np.abs(r_pooled).max(axis=0)
    peak_ctrl = np.abs(r_ctrl).max(axis=0)
    peak_null = np.abs(r_null).max(axis=0)
    top20_retention = []
    for j in range(len(dims)):
        top_pool = np.argsort(-np.abs(r_pooled[:, j]))[:20]
        top_ctrl = set(np.argsort(-np.abs(r_ctrl[:, j]))[:20].tolist())
        top20_retention.append(len(top_ctrl.intersection(top_pool.tolist())))
    sign_kept_top20 = [
        float(np.mean(np.sign(r_ctrl[np.argsort(-np.abs(r_pooled[:, j]))[:20], j])
                      == np.sign(r_pooled[np.argsort(-np.abs(r_pooled[:, j]))[:20], j])))
        for j in range(len(dims))
    ]
    assign_pool = assignment_of_cells(r_pooled, dim_system)
    assign_ctrl = assignment_of_cells(r_ctrl, dim_system)
    both = (assign_pool != "") & (assign_ctrl != "")
    best_pool = np.abs(r_pooled).argmax(axis=1)
    best_ctrl = np.abs(r_ctrl).argmax(axis=1)
    return {
        "map_agreement_r_median": float(np.median(map_agreement)),
        "map_agreement_r_min": float(np.min(map_agreement)),
        "map_agreement_r_per_dim": dict(zip(dims, map_agreement)),
        "peak_abs_r_pooled_median": float(np.median(peak_pooled)),
        "peak_abs_r_controlled_median": float(np.median(peak_ctrl)),
        "peak_abs_r_controlled_min": float(peak_ctrl.min()),
        "peak_abs_r_controlled_max": float(peak_ctrl.max()),
        "peak_abs_r_null_median": float(np.median(peak_null)),
        "peak_abs_r_null_max": float(peak_null.max()),
        "dims_peak_above_null_max": int((peak_ctrl > peak_null.max()).sum()),
        "peak_controlled_per_dim": dict(zip(dims, peak_ctrl.tolist())),
        "top20_overlap_median": float(np.median(top20_retention)),
        "top20_sign_kept_mean": float(np.mean(sign_kept_top20)),
        "claimed_share_controlled": float((assign_ctrl != "").mean()),
        "system_agreement_among_jointly_claimed": float(
            (assign_pool[both] == assign_ctrl[both]).mean()) if both.any() else None,
        "system_agreement_all_cells_best_dim": float(
            (dim_system[best_pool] == dim_system[best_ctrl]).mean()),
        "system_agreement_chance": float(np.sum(
            (pd.Series(dim_system[best_pool]).value_counts(normalize=True)
             * pd.Series(dim_system[best_ctrl]).value_counts(normalize=True)
             ).fillna(0))),
        "n_jointly_claimed": int(both.sum()),
    }


def source_variance_share(scores: np.ndarray, groups: np.ndarray,
                          dims: list[str]) -> dict:
    """Eta squared of source for every dimension score (descriptive)."""
    df = pd.DataFrame(scores, columns=dims)
    total = df.var(ddof=0)
    between = df.groupby(groups).transform("mean").var(ddof=0)
    return (between / total).to_dict()


def run_scope(name: str, mask: np.ndarray, freq: np.ndarray, scores: np.ndarray,
              groups: np.ndarray, dims: list[str], dim_system: np.ndarray,
              rng: np.random.Generator) -> tuple[dict, np.ndarray]:
    """Pooled vs within-stratum selectivity for one subset of units."""
    f, s, g = freq[mask], scores[mask], groups[mask]
    zf_pool = pooled_zranks(f)
    r_pooled = correlation_from_zscores(zf_pool, pooled_zranks(s))
    del zf_pool
    zf_ctrl = within_group_zranks(f, g)
    r_ctrl = correlation_from_zscores(zf_ctrl, within_group_zranks(s, g))
    s_null = shuffle_scores_within_groups(s, g, rng)
    r_null = correlation_from_zscores(zf_ctrl, within_group_zranks(s_null, g))
    summary = summarize_against_pooled(r_pooled, r_ctrl, r_null, dims, dim_system)
    summary["n_units"] = int(mask.sum())
    summary["sources"] = sorted(np.unique(g).tolist())
    summary["source_eta2"] = source_variance_share(s, g, dims)
    print(f"[{name}] n={summary['n_units']} map agreement median "
          f"{summary['map_agreement_r_median']:.3f} | peak pooled "
          f"{summary['peak_abs_r_pooled_median']:.3f} -> controlled "
          f"{summary['peak_abs_r_controlled_median']:.3f} (null max "
          f"{summary['peak_abs_r_null_max']:.3f}) | claimed "
          f"{summary['claimed_share_controlled']:.3f} | system agreement "
          f"{summary['system_agreement_all_cells_best_dim']:.3f} "
          f"(chance {summary['system_agreement_chance']:.3f})")
    return summary, r_ctrl


def check_pooled_reproduces_stored_atlas(freq: np.ndarray, scores: np.ndarray,
                                         dims: list[str]) -> float:
    """Correctness gate: our pooled estimator must reproduce the stored maps."""
    stored = np.load(QWEN / "selectivity_maps_full.npz")
    cols = [0, len(dims) // 2, len(dims) - 1]
    r_ours = correlation_from_zscores(pooled_zranks(freq),
                                      pooled_zranks(scores[:, cols]))
    diffs = []
    for k, j in enumerate(cols):
        ref = np.asarray(stored[dims[j]], dtype=np.float32).ravel()
        ok = ~np.isnan(ref)
        diffs.append(float(np.abs(ref[ok] - r_ours[ok, k]).max()))
    return max(diffs)


def main() -> None:
    manifest = pd.read_parquet(MANIFEST)
    dim_to_sys = json.loads((ATLAS / "dim_systems.json").read_text())
    dims = [d for d in (ATLAS / "dims_v3.txt").read_text().split() if d]
    dim_system = np.array([dim_to_sys[d] for d in dims])
    scores = manifest[dims].to_numpy(dtype=np.float32)
    assert not np.isnan(scores).any(), "NaN scores: estimator assumes complete data"
    groups = manifest["source"].to_numpy()
    freq = load_frequency_matrix()
    assert freq.shape[0] == len(manifest)

    gate = check_pooled_reproduces_stored_atlas(freq, scores, dims)
    print(f"correctness gate: max |r_ours - r_stored| = {gate:.2e}")
    assert gate < 5e-3, "pooled estimator does not reproduce stored atlas"

    rng = np.random.default_rng(RNG_SEED)
    narrative = np.array([s.startswith(NARRATIVE_PREFIXES) for s in groups])
    results, maps = {"correctness_gate_max_abs_diff": gate}, {}
    for name, mask in [("all", np.ones(len(groups), bool)), ("narrative", narrative)]:
        results[name], maps[name] = run_scope(name, mask, freq, scores, groups,
                                              dims, dim_system, rng)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_DIR / "stratum_controlled_maps.npz", dims=np.array(dims),
                        **{f"r_{k}": v for k, v in maps.items()})
    (OUT_DIR / "stratum_control_summary.json").write_text(json.dumps(results, indent=1))
    print(f"wrote {OUT_DIR}")


if __name__ == "__main__":
    main()
