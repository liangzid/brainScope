#!/usr/bin/env python3
"""Experiment D: LLM Annotation Validation.

Validates DeepSeek-V4-Flash's 29-dimension cognitive annotations:
  D1 — Miao2025 LLM-human correlations (raw, partial, per-narrative meta)
  D2 — Convergent/discriminant validity (29×29 & 6×6 correlation structure)
  D3 — Face validity (top/bottom excerpt inspection)
  D4 — Cluster coherence (within/between similarity, silhouette)

All outputs → ~/data_brainScope/validation/

Usage:
    uv run python validate_annotations.py
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
from scipy.stats import pearsonr, spearmanr, ttest_1samp

# Bootstrap samples of discrete LLM scores (7-9 unique values) with n=9
# can occasionally be constant — suppress the scipy warning.
warnings.filterwarnings("ignore", category=UserWarning, message=".*constant.*")

# ──────────────────────────────────────────────────────────────────────
# §0 — Config
# ──────────────────────────────────────────────────────────────────────

DATA = Path.home() / "data_brainScope"
MIAO_PATH = DATA / "benchmark_full" / "miao2025_annotated_v4.parquet"
BENCH_PATH = DATA / "benchmark_full" / "manifest_annotated.parquet"
EMBED_PATH = DATA / "benchmark_full" / "embeddings.npy"
OUT_DIR = DATA / "validation"

# LLM dimensions paired with their human targets (Miao2025 only)
SOCIAL_PAIRS = [
    ("social_presence", "mean_social"),
    ("social_hierarchy", "mean_social"),
    ("conflict", "mean_social"),
    ("cooperation", "mean_social"),
    ("ingroup_outgroup", "mean_social"),
]
TOM_PAIRS = [
    ("tom_overall", "mean_tom"),
    ("tom_emotion", "mean_tom"),
    ("tom_deception", "mean_tom"),
]
ALL_PAIRS = SOCIAL_PAIRS + TOM_PAIRS

# 29 dimensions organised by theoretical taxonomy
TAXONOMY: dict[str, list[str]] = {
    "Social": [
        "social_presence", "social_hierarchy", "conflict",
        "cooperation", "ingroup_outgroup",
    ],
    "ToM": ["tom_overall", "tom_emotion", "tom_deception"],
    "Emotion": [
        "valence", "arousal", "fear", "anger", "joy",
        "sadness", "disgust", "surprise",
    ],
    "Moral": [
        "care_harm", "fairness", "loyalty", "authority",
        "sanctity", "liberty",
    ],
    "Narrative": [
        "narrative_complexity", "temporal_structure",
        "dialogue_ratio", "character_density", "causality",
    ],
    "Epistemic": [
        "factual_density", "logical_reasoning",
        "uncertainty", "planning",
    ],
}
ALL_29_DIMS = [dim for dims in TAXONOMY.values() for dim in dims]
CATEGORY_ORDER = list(TAXONOMY.keys())

CATEGORY_COLORS = {
    "Social": "#E41A1C",
    "ToM": "#377EB8",
    "Emotion": "#4DAF4A",
    "Moral": "#984EA3",
    "Narrative": "#FF7F00",
    "Epistemic": "#A65628",
}

N_BOOTSTRAP = 10_000
SEED = 42

# ──────────────────────────────────────────────────────────────────────
# §1 — Data loading
# ──────────────────────────────────────────────────────────────────────

def load_data() -> tuple[pd.DataFrame, pd.DataFrame, Optional[np.ndarray]]:
    """Load Miao2025, benchmark, and optional embeddings."""
    miao = pd.read_parquet(MIAO_PATH)
    bench = pd.read_parquet(BENCH_PATH)
    embeddings = None
    if EMBED_PATH.exists():
        embeddings = np.load(EMBED_PATH)
    return miao, bench, embeddings


# ──────────────────────────────────────────────────────────────────────
# §2 — D1: Miao2025 LLM-human correlations
# ──────────────────────────────────────────────────────────────────────

def _pearson_plus(x: np.ndarray, y: np.ndarray) -> dict:
    """Pearson r with bootstrap 95% CI."""
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 4:
        return {"n": len(x), "r": np.nan, "p": np.nan, "ci_lower": np.nan, "ci_upper": np.nan}
    r, p = pearsonr(x, y)
    rng = np.random.default_rng(SEED)
    n = len(x)
    idx = np.arange(n)
    boot_rs = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(N_BOOTSTRAP):
            bi = rng.choice(idx, size=n, replace=True)
            br, _ = pearsonr(x[bi], y[bi])
            if not np.isnan(br):
                boot_rs.append(br)
    boot_rs_arr = np.array(boot_rs) if boot_rs else np.array([r])
    ci_lower, ci_upper = np.percentile(boot_rs_arr, [2.5, 97.5])
    return {"n": n, "r": round(float(r), 4), "p": float(p),
            "ci_lower": round(float(ci_lower), 4), "ci_upper": round(float(ci_upper), 4)}


def raw_correlations(df: pd.DataFrame) -> pd.DataFrame:
    """Raw Pearson r + Spearman ρ for each (LLM dim, human target) pair."""
    rows = []
    for llm, human in ALL_PAIRS:
        pair = df[[llm, human]].dropna()
        r, rp = pearsonr(pair[llm], pair[human])
        s, sp = spearmanr(pair[llm], pair[human])
        rows.append({
            "dimension": llm, "target": human,
            "raw_r": round(float(r), 4), "raw_p": float(rp),
            "spearman_rho": round(float(s), 4), "spearman_p": float(sp),
            "n": len(pair),
        })
    return pd.DataFrame(rows)


def partial_correlations(df: pd.DataFrame) -> pd.DataFrame:
    """Partial correlation: regress out narrative dummies, then correlate residuals."""
    base = raw_correlations(df)
    # Build dummy matrix (drop first dummy)
    nar_dummies = pd.get_dummies(df["narrative"], prefix="nar").astype(float)
    X = np.column_stack([np.ones(len(df)), nar_dummies.values[:, 1:]])
    XtX_inv = np.linalg.inv(X.T @ X)
    H = X @ XtX_inv @ X.T  # hat matrix
    I_minus_H = np.eye(len(df)) - H

    partial_rows = []
    for _, row in base.iterrows():
        llm, human = row["dimension"], row["target"]
        pair = df[[llm, human]].dropna()
        idx = pair.index.values.astype(int)
        # Residualise on the subset
        X_sub = X[idx]
        XtX_sub = X_sub.T @ X_sub
        beta_llm = np.linalg.solve(XtX_sub, X_sub.T @ pair[llm].values)
        beta_human = np.linalg.solve(XtX_sub, X_sub.T @ pair[human].values)
        resid_llm = pair[llm].values - X_sub @ beta_llm
        resid_human = pair[human].values - X_sub @ beta_human
        r, p = pearsonr(resid_llm, resid_human)
        partial_rows.append({
            "dimension": llm, "target": human,
            "partial_r": round(float(r), 4), "partial_p": float(p),
        })
    return base.merge(pd.DataFrame(partial_rows), on=["dimension", "target"])


def per_narrative_meta(df: pd.DataFrame) -> pd.DataFrame:
    """Per-narrative Pearson r + Fisher-z meta-analysis."""
    meta_rows = []
    for llm, human in ALL_PAIRS:
        per_nar = []
        for nar in sorted(df["narrative"].unique()):
            sub = df[df["narrative"] == nar][[llm, human]].dropna()
            if len(sub) < 5:
                continue
            result = _pearson_plus(sub[llm].values, sub[human].values)
            per_nar.append({
                "narrative": int(nar), **result,
            })
        # Fisher-z meta
        zs = np.arctanh(np.clip([r["r"] for r in per_nar], -0.9999, 0.9999))
        mean_z = np.mean(zs)
        meta_r = float(np.tanh(mean_z))
        t_stat, p_val = ttest_1samp(zs, 0.0)
        for r in per_nar:
            r["dimension"] = llm
            r["target"] = human
            r["meta_r"] = meta_r
            r["meta_t"] = round(float(t_stat), 4)
            r["meta_p"] = float(p_val)
            meta_rows.append(r)
    return pd.DataFrame(meta_rows)


def _ols(X: np.ndarray, y: np.ndarray, names: list[str] | None = None) -> dict:
    """Minimal OLS returning R², coefficients, SE, t, p."""
    n, k = X.shape
    beta = np.linalg.solve(X.T @ X, X.T @ y)
    y_hat = X @ beta
    resid = y - y_hat
    ss_res = float(resid @ resid)
    ss_tot = float((y - y.mean()) @ (y - y.mean()))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    adj_r2 = 1 - (ss_res / (n - k)) / (ss_tot / (n - 1)) if n > k else r2
    sigma2 = ss_res / (n - k)
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ X) * sigma2))
    t_vals = beta / se
    from scipy.stats import t as tdist
    p_vals = 2 * tdist.sf(np.abs(t_vals), n - k)
    from scipy.stats import f as fdist
    f_stat = float((ss_tot - ss_res) / (k - 1) / sigma2) if k > 1 else float(t_vals[1] ** 2)
    f_p = float(fdist.sf(f_stat, k - 1, n - k)) if k > 1 else float(
        2 * tdist.sf(np.abs(t_vals[1]), n - k)
    )
    if names is None:
        names = ["intercept"] + [f"predictor_{i}" for i in range(k - 1)]
    else:
        names = ["intercept"] + list(names)
    return {
        "r2": round(float(r2), 4), "adj_r2": round(float(adj_r2), 4),
        "f_stat": round(f_stat, 4), "f_p": round(f_p, 6),
        "n": n, "k": k - 1,
        "predictors": [
            {"name": nm, "beta": round(float(b), 4), "se": round(float(s), 4),
             "t": round(float(tv), 4), "p": float(pv)}
            for nm, b, s, tv, pv in zip(names, beta, se, t_vals, p_vals)
        ],
    }


def multivariate_regression(df: pd.DataFrame) -> dict:
    """Multivariate regression: 5 social dims → mean_social, 3 ToM dims → mean_tom."""
    results = {}

    # Social model
    social_dims = [d for d, t in SOCIAL_PAIRS]
    social_df = df[["mean_social"] + social_dims].dropna()
    if len(social_df) > 0:
        y = social_df["mean_social"].values
        X = np.column_stack([np.ones(len(social_df))] +
                            [social_df[d].values for d in social_dims])
        result = _ols(X, y, names=social_dims)
        results["social"] = result

    # ToM model
    tom_dims = [d for d, t in TOM_PAIRS]
    tom_df = df[["mean_tom"] + tom_dims].dropna()
    if len(tom_df) > 0:
        y = tom_df["mean_tom"].values
        X = np.column_stack([np.ones(len(tom_df))] +
                            [tom_df[d].values for d in tom_dims])
        result = _ols(X, y, names=tom_dims)
        results["tom"] = result

    return results


def compute_scatter_data(df: pd.DataFrame) -> pd.DataFrame:
    """Export per-row data for Figure 2a scatter plot."""
    cols = ["sample_id", "narrative", "situation",
            "mean_social", "mean_tom",
            "social_presence", "tom_emotion", "tom_overall"]
    available = [c for c in cols if c in df.columns]
    return df[available].copy()


# ──────────────────────────────────────────────────────────────────────
# §3 — D2: Convergent/discriminant validity
# ──────────────────────────────────────────────────────────────────────

def full_29x29_corr(bench_df: pd.DataFrame) -> pd.DataFrame:
    """29×29 Pearson correlation matrix from benchmark (n=9,388)."""
    available_dims = [d for d in ALL_29_DIMS if d in bench_df.columns]
    sub = bench_df[available_dims].dropna()
    print(f"  29×29 corr: {len(sub)} units, {len(available_dims)} dims")
    corr = sub.corr()
    return corr


def hierarchical_cluster_order(corr_matrix: pd.DataFrame) -> list[str]:
    """Return dimension names in dendrogram leaf order (Ward's method)."""
    # Distance = 1 - |r|
    dist = 1 - np.abs(corr_matrix.values)
    np.fill_diagonal(dist, 0)
    condensed = squareform(dist, checks=False)
    Z = linkage(condensed, method="ward")
    order = leaves_list(Z)
    return [corr_matrix.index[i] for i in order]


def block_average_6x6(corr_matrix: pd.DataFrame) -> pd.DataFrame:
    """Block-average |r| into 6×6 matrix by category."""
    dim_to_cat = {}
    for cat, dims in TAXONOMY.items():
        for d in dims:
            dim_to_cat[d] = cat

    cats = CATEGORY_ORDER
    n = len(cats)
    block = pd.DataFrame(np.zeros((n, n)), index=cats, columns=cats)

    for i, cat_i in enumerate(cats):
        dims_i = [d for d in TAXONOMY[cat_i] if d in corr_matrix.columns]
        for j, cat_j in enumerate(cats):
            dims_j = [d for d in TAXONOMY[cat_j] if d in corr_matrix.columns]
            vals = []
            for di in dims_i:
                for dj in dims_j:
                    if di == dj:
                        continue
                    vals.append(abs(corr_matrix.loc[di, dj]))
            block.iloc[i, j] = round(float(np.mean(vals)), 4) if vals else 0.0

    return block


# ──────────────────────────────────────────────────────────────────────
# §4 — D3: Face validity
# ──────────────────────────────────────────────────────────────────────

def face_validity(bench_df: pd.DataFrame, n: int = 3) -> pd.DataFrame:
    """Top-n and bottom-n text excerpts per dimension."""
    rows = []
    for dim in ALL_29_DIMS:
        if dim not in bench_df.columns:
            continue
        sub = bench_df[["text", dim]].dropna()
        sub = sub.sort_values(dim)
        # Bottom n
        for rank, (_, row_data) in enumerate(sub.head(n).iterrows()):
            excerpt = str(row_data["text"])[:120].replace("\n", " ")
            rows.append({
                "dimension": dim, "rank": rank + 1, "position": "bottom",
                "score": float(row_data[dim]),
                "excerpt": excerpt,
            })
        # Top n
        for rank, (_, row_data) in enumerate(sub.tail(n).iterrows()):
            excerpt = str(row_data["text"])[:120].replace("\n", " ")
            rows.append({
                "dimension": dim, "rank": n - rank, "position": "top",
                "score": float(row_data[dim]),
                "excerpt": excerpt,
            })
    return pd.DataFrame(rows)


# ──────────────────────────────────────────────────────────────────────
# §5 — D4: Cluster coherence
# ──────────────────────────────────────────────────────────────────────

def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two vectors."""
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def within_between_similarity(
    bench_df: pd.DataFrame,
    embeddings: np.ndarray,
) -> pd.DataFrame:
    """Within vs between category cosine similarity using text embeddings."""
    # Assign dominant category per unit
    dominant = {}
    for cat, dims in TAXONOMY.items():
        available = [d for d in dims if d in bench_df.columns]
        if not available:
            continue
        # Dominant dimension = highest scoring in this category
        best_dim = bench_df[available].idxmax(axis=1)
        dominant[cat] = best_dim

    rows = []
    for cat in CATEGORY_ORDER:
        if cat not in dominant:
            continue
        labels = dominant[cat]
        unique_labels = [l for l in labels.unique() if isinstance(l, str)]
        within_sims = []
        between_sims = []

        for label in unique_labels:
            idx_same = np.where(labels == label)[0]
            idx_other = np.where(labels != label)[0]
            if len(idx_same) < 2:
                continue
            # Within: mean pairwise cosine similarity
            same_emb = embeddings[idx_same]
            w_sims = []
            for i in range(min(len(same_emb), 50)):  # subsample for speed
                for j in range(i + 1, min(len(same_emb), 50)):
                    w_sims.append(_cosine_sim(same_emb[i], same_emb[j]))
            if w_sims:
                within_sims.append(np.mean(w_sims))

            # Between: to random other-class units
            if len(idx_other) > 0:
                b_sims = []
                for i in range(min(len(idx_same), 20)):
                    other_sample = embeddings[np.random.choice(idx_other, min(20, len(idx_other)), replace=False)]
                    s = np.mean([_cosine_sim(embeddings[idx_same[i]], eo) for eo in other_sample])
                    b_sims.append(s)
                if b_sims:
                    between_sims.append(np.mean(b_sims))

        rows.append({
            "category": cat,
            "within_similarity": round(float(np.mean(within_sims)), 4) if within_sims else None,
            "between_similarity": round(float(np.mean(between_sims)), 4) if between_sims else None,
            "ratio": round(float(np.mean(within_sims) / np.mean(between_sims)), 4)
            if within_sims and between_sims and np.mean(between_sims) > 0 else None,
        })
    return pd.DataFrame(rows)


def silhouette_scores(bench_df: pd.DataFrame) -> pd.DataFrame:
    """Silhouette scores using 29-dim score vectors as feature space."""
    from sklearn.metrics import silhouette_score as sil

    # Build feature matrix from 29 dims
    available_dims = [d for d in ALL_29_DIMS if d in bench_df.columns]
    X = bench_df[available_dims].dropna().values
    idx_valid = bench_df[available_dims].dropna().index

    rows = []
    for cat in CATEGORY_ORDER:
        dims = [d for d in TAXONOMY[cat] if d in bench_df.columns]
        if not dims:
            continue
        # Cluster label = dominant dimension index
        best_dim = bench_df.loc[idx_valid, dims].idxmax(axis=1)
        # Map dimension names to integers
        dim_to_int = {d: i for i, d in enumerate(dims)}
        labels = best_dim.map(dim_to_int).values
        # Only compute if more than 1 cluster with data
        unique_labels = set(labels)
        if len(unique_labels) < 2:
            rows.append({"category": cat, "silhouette": None})
            continue
        # Filter out clusters with single member
        label_counts = pd.Series(labels).value_counts()
        valid_labels = label_counts[label_counts >= 2].index
        mask = np.isin(labels, valid_labels)
        if mask.sum() < 4 or len(valid_labels) < 2:
            rows.append({"category": cat, "silhouette": None})
            continue
        try:
            score = sil(X[mask], labels[mask])
            rows.append({"category": cat, "silhouette": round(float(score), 4)})
        except Exception:
            rows.append({"category": cat, "silhouette": None})
    return pd.DataFrame(rows)


# ──────────────────────────────────────────────────────────────────────
# §6 — Write outputs
# ──────────────────────────────────────────────────────────────────────

class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def write_all():
    """Main entry point: compute everything and write output files."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading data...")
    miao, bench, embeddings = load_data()
    print(f"  Miao2025: {len(miao)} situations, {len(miao['narrative'].unique())} narratives")
    print(f"  Benchmark: {len(bench)} units")
    print(f"  Embeddings: {embeddings.shape if embeddings is not None else 'N/A'}")

    # ── D1: Correlations ──
    print("\n[D1] Computing correlations...")
    raw_df = raw_correlations(miao)
    raw_df.to_csv(OUT_DIR / "miao_correlations_raw.csv", index=False)
    print(f"  → {OUT_DIR / 'miao_correlations_raw.csv'}")

    partial_df = partial_correlations(miao)
    partial_df.to_csv(OUT_DIR / "miao_correlations.csv", index=False)
    print(f"  → {OUT_DIR / 'miao_correlations.csv'}")

    meta_df = per_narrative_meta(miao)
    meta_df.to_csv(OUT_DIR / "per_narrative_rs.csv", index=False)
    print(f"  → {OUT_DIR / 'per_narrative_rs.csv'}")

    scatter_df = compute_scatter_data(miao)
    scatter_df.to_csv(OUT_DIR / "miao_scatter_data.csv", index=False)
    print(f"  → {OUT_DIR / 'miao_scatter_data.csv'}")

    reg_results = multivariate_regression(miao)
    with open(OUT_DIR / "regression_results.json", "w") as f:
        json.dump(reg_results, f, indent=2, cls=NpEncoder)
    print(f"  → {OUT_DIR / 'regression_results.json'}")

    # ── D2: Convergent validity ──
    print("\n[D2] Computing convergent/discriminant validity...")
    corr_29 = full_29x29_corr(bench)
    corr_29.to_csv(OUT_DIR / "corr_matrix_29.csv")
    print(f"  → {OUT_DIR / 'corr_matrix_29.csv'}")

    dendro_order = hierarchical_cluster_order(corr_29)
    with open(OUT_DIR / "dendrogram_order.json", "w") as f:
        json.dump(dendro_order, f, indent=2)
    print(f"  → {OUT_DIR / 'dendrogram_order.json'}")

    block_6 = block_average_6x6(corr_29)
    block_6.to_csv(OUT_DIR / "block_corr_matrix_6.csv")
    print(f"  → {OUT_DIR / 'block_corr_matrix_6.csv'}")

    # Print within/between summary
    within_vals = []
    between_vals = []
    for i, cat_i in enumerate(CATEGORY_ORDER):
        for j, cat_j in enumerate(CATEGORY_ORDER):
            if i == j:
                within_vals.append(block_6.iloc[i, j])
            elif i < j:
                between_vals.append(block_6.iloc[i, j])
    mean_within = np.mean(within_vals) if within_vals else 0
    mean_between = np.mean(between_vals) if between_vals else 0
    print(f"  Mean |r| within categories: {mean_within:.4f}")
    print(f"  Mean |r| between categories: {mean_between:.4f}")
    print(f"  Ratio (within/between): {mean_within/mean_between:.2f}" if mean_between > 0 else "")

    # ── D3: Face validity ──
    print("\n[D3] Computing face validity excerpts...")
    face_df = face_validity(bench)
    face_df.to_csv(OUT_DIR / "face_validity.csv", index=False)
    print(f"  → {OUT_DIR / 'face_validity.csv'}")

    # ── D4: Cluster coherence ──
    print("\n[D4] Computing cluster coherence...")
    if embeddings is not None:
        wb_df = within_between_similarity(bench, embeddings)
        wb_df.to_csv(OUT_DIR / "cluster_coherence.csv", index=False)
        print(f"  → {OUT_DIR / 'cluster_coherence.csv'}")
    else:
        print("  Skipped (no embeddings file)")

    sil_df = silhouette_scores(bench)
    sil_df.to_csv(OUT_DIR / "silhouette_scores.csv", index=False)
    print(f"  → {OUT_DIR / 'silhouette_scores.csv'}")

    # ── Print key numbers ──
    print("\n" + "=" * 60)
    print("KEY RESULTS SUMMARY")
    print("=" * 60)
    # Social presence
    sp = partial_df[(partial_df["dimension"] == "social_presence") &
                    (partial_df["target"] == "mean_social")]
    if len(sp):
        row = sp.iloc[0]
        print(f"social_presence → mean_social:")
        print(f"  raw r      = {row['raw_r']:.4f}  (p={row['raw_p']:.6f})")
        print(f"  partial r  = {row['partial_r']:.4f}  (p={row['partial_p']:.6f})")

    sp_meta = meta_df[(meta_df["dimension"] == "social_presence") &
                       (meta_df["target"] == "mean_social")]
    if len(sp_meta):
        print(f"  meta r     = {sp_meta.iloc[0]['meta_r']:.4f}  (p={sp_meta.iloc[0]['meta_p']:.6f})")

    # ToM emotion
    te = partial_df[(partial_df["dimension"] == "tom_emotion") &
                    (partial_df["target"] == "mean_tom")]
    if len(te):
        row = te.iloc[0]
        print(f"tom_emotion → mean_tom:")
        print(f"  raw r      = {row['raw_r']:.4f}  (p={row['raw_p']:.6f})")
        print(f"  partial r  = {row['partial_r']:.4f}  (p={row['partial_p']:.6f})")

    print(f"\nRegression R²:")
    for model_name in ["social", "tom"]:
        if model_name in reg_results:
            r = reg_results[model_name]
            print(f"  {model_name}: R²={r['r2']}, adj R²={r['adj_r2']}, F({r['k']},{r['n']-r['k']-1})={r['f_stat']}, p={r['f_p']}")

    print(f"\nAll outputs → {OUT_DIR}")


if __name__ == "__main__":
    write_all()
