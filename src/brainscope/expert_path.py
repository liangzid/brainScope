"""Systematic expert-path pipeline for BrainScope.

Builds per-timepoint expert activation vectors from token-level MoE routing,
selects functionally selective experts, and validates cross-narrative
generalization of routing pathways.
"""

from __future__ import annotations

from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from scipy.stats import t as tdist
from sklearn.linear_model import RidgeCV, LinearRegression
from sklearn.preprocessing import StandardScaler


def build_expert_vectors(
    routing_dir: str | Path,
    timepoints_path: str | Path,
) -> pd.DataFrame:
    """Build 256-dim expert activation vectors per rating timepoint.

    For each timepoint, aggregates token-level expert activations across
    all prefix tokens (narrative start to current word). Returns a DataFrame
    with columns sample_id, narrative, situation, social, tom, and e0...e255.
    """
    routing_dir = Path(routing_dir)
    timepoints = pd.read_parquet(timepoints_path)
    timepoints = timepoints[timepoints["has_text_alignment"]].copy()

    # Load routing
    all_dfs = [pd.read_parquet(f) for f in sorted(routing_dir.glob("*.routing.parquet"))]
    routing = pd.concat(all_dfs, ignore_index=True)

    # Build token-level expert sets
    token_paths: dict[tuple, dict] = {}
    for (sid, nar, sit, tidx), g in routing.groupby(
        ["sample_id", "narrative", "situation", "token_index"]
    ):
        path = {}
        for row in g.itertuples():
            path[row.layer] = set(row.top_expert_ids)
        token_paths[(sid, nar, sit, tidx)] = path

    # Token char_end lookup
    token_info = (
        routing.groupby(["sample_id", "narrative", "situation", "token_index"])
        .agg(char_end=("char_end", "first"))
        .reset_index()
    )

    rows = []
    for tp in timepoints.itertuples():
        nar_tok = token_info[token_info["narrative"] == int(tp.narrative)]
        prev = nar_tok[nar_tok["situation"] < int(tp.situation)]
        curr = nar_tok[
            (nar_tok["situation"] == int(tp.situation))
            & (nar_tok["char_end"].astype(float) <= float(tp.prefix_char_end))
        ]
        prefix = pd.concat([prev, curr], ignore_index=True)
        if prefix.empty:
            continue

        vec = np.zeros(256, dtype=np.float32)
        for trow in prefix.itertuples():
            key = (trow.sample_id, trow.narrative, trow.situation, trow.token_index)
            if key in token_paths:
                for layer_experts in token_paths[key].values():
                    for eid in layer_experts:
                        vec[eid] += 1
        vec /= max(len(prefix), 1)

        row = {
            "sample_id": tp.sample_id,
            "narrative": int(tp.narrative),
            "situation": int(tp.situation),
            "social": float(tp.social_ratings) if pd.notna(tp.social_ratings) else np.nan,
            "tom": float(tp.tom_ratings) if pd.notna(tp.tom_ratings) else np.nan,
            "n_tokens": len(prefix),
        }
        for eid in range(256):
            row[f"e{eid}"] = float(vec[eid])
        rows.append(row)

    df = pd.DataFrame(rows).dropna(subset=["social", "tom"])
    return df


def _expert_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("e") and c[1:].isdigit()]


def select_experts(
    df: pd.DataFrame,
    target: str = "social",
    n_experts: int | None = 40,
    alpha: float = 1.0,
) -> tuple[list[int], np.ndarray]:
    """Select the most predictive experts via Ridge regression.

    Fits a Ridge model on the full dataset and returns the top experts
    ranked by absolute coefficient magnitude. This is a descriptive selection,
    not cross-validated — use `cross_narrative_validate` for evaluation.

    Returns (expert_indices_sorted_by_importance, coefficients).
    """
    ecols = _expert_cols(df)
    X = df[ecols].values.astype(float)
    y = df[target].values.astype(float)

    scaler = StandardScaler()
    X_s = scaler.fit_transform(X)

    ridge = RidgeCV(alphas=[alpha] if alpha else [0.1, 1.0, 10.0, 100.0])
    ridge.fit(X_s, y)
    coefs = ridge.coef_

    top_idx = np.argsort(np.abs(coefs))[::-1]
    if n_experts is not None:
        top_idx = top_idx[:n_experts]

    return [int(ecols[i][1:]) for i in top_idx], coefs


def cross_narrative_validate(
    df: pd.DataFrame,
    target: str = "social",
    expert_indices: list[int] | None = None,
    alpha: float = 1.0,
) -> pd.DataFrame:
    """Leave-one-narrative-out validation.

    For each narrative, trains on the other three and tests on the held-out one.
    Compares expert-path prediction against lexical baseline (prefix token count).

    Returns DataFrame with columns: test_narrative, r_expert, r_lex, delta, n_test.
    """
    narratives = sorted(df["narrative"].unique())
    ecols = _expert_cols(df)

    if expert_indices is not None:
        selected_cols = [f"e{eid}" for eid in expert_indices]
    else:
        selected_cols = ecols

    results = []
    for test_nar in narratives:
        train_nar = [n for n in narratives if n != test_nar]
        train = df[df["narrative"].isin(train_nar)]
        test = df[df["narrative"] == test_nar]

        X_train = train[selected_cols].values.astype(float)
        y_train = train[target].values.astype(float)
        X_test = test[selected_cols].values.astype(float)
        y_test = test[target].values.astype(float)

        X_train_lex = train[["n_tokens"]].values.astype(float)
        X_test_lex = test[["n_tokens"]].values.astype(float)

        scaler = StandardScaler()
        ridge = RidgeCV(alphas=[alpha] if alpha else [0.1, 1.0, 10.0, 100.0])
        ridge.fit(scaler.fit_transform(X_train), y_train)
        pred_exp = ridge.predict(scaler.transform(X_test))

        lr = LinearRegression()
        lr.fit(X_train_lex, y_train)
        pred_lex = lr.predict(X_test_lex)

        r_exp, _ = pearsonr(pred_exp, y_test)
        r_lex, _ = pearsonr(pred_lex, y_test)

        results.append(
            {
                "test_narrative": test_nar,
                "r_expert": float(r_exp),
                "r_lex": float(r_lex),
                "delta": float(r_exp - r_lex),
                "n_test": len(test),
            }
        )

    return pd.DataFrame(results)


def summarize_cross_narrative(results: pd.DataFrame) -> dict[str, float]:
    """Fisher-z summary of leave-one-narrative-out results."""
    z_exp = np.arctanh(np.clip(results["r_expert"].values, -0.9999, 0.9999))
    z_lex = np.arctanh(np.clip(results["r_lex"].values, -0.9999, 0.9999))
    z_delta = z_exp - z_lex
    n = len(z_delta)
    t_stat = float(np.mean(z_delta) / (np.std(z_delta, ddof=1) / np.sqrt(n)))
    p_val = float(2 * tdist.sf(abs(t_stat), n - 1))
    return {
        "mean_r_expert": float(np.tanh(np.mean(z_exp))),
        "mean_r_lex": float(np.tanh(np.mean(z_lex))),
        "mean_delta": float(np.tanh(np.mean(z_delta))),
        "t_stat": t_stat,
        "p_val": p_val,
    }


def path_similarity_matrix(
    df: pd.DataFrame,
    expert_indices: list[int],
    target: str = "social",
    quantile: float = 0.67,
) -> pd.DataFrame:
    """Cross-narrative path similarity in high-target moments.

    For each narrative, computes the mean expert activation vector in the
    top `quantile` moments, then correlates these vectors across narratives.
    Returns a symmetric similarity matrix.
    """
    narratives = sorted(df["narrative"].unique())
    selected_cols = [f"e{eid}" for eid in expert_indices]

    nar_paths = {}
    for nar in narratives:
        nf = df[df["narrative"] == nar]
        threshold = nf[target].quantile(quantile)
        high = nf[nf[target] >= threshold]
        nar_paths[nar] = high[selected_cols].mean().values

    rows = []
    for nar1 in narratives:
        row = {"narrative": nar1}
        for nar2 in narratives:
            r, _ = pearsonr(nar_paths[nar1], nar_paths[nar2])
            row[f"narrative{nar2}"] = float(r)
        rows.append(row)

    return pd.DataFrame(rows)


def layer_expert_map(
    routing_dir: str | Path,
    expert_indices: list[int],
    target: str = "social",
    timepoints_path: str | Path | None = None,
) -> pd.DataFrame:
    """Compute which layers each selected expert belongs to.

    In Qwen MoE, experts are layer-specific. This returns a DataFrame
    mapping expert_id -> dominant_layer, activation_count.
    """
    routing_dir = Path(routing_dir)
    all_dfs = [pd.read_parquet(f) for f in sorted(routing_dir.glob("*.routing.parquet"))]
    routing = pd.concat(all_dfs, ignore_index=True)

    rows = []
    for eid in expert_indices:
        mask = routing["top_expert_ids"].apply(lambda ids: eid in ids)
        layer_counts = routing[mask]["layer"].value_counts()
        if len(layer_counts) > 0:
            dominant_layer = int(layer_counts.index[0])
            rows.append(
                {
                    "expert": eid,
                    "dominant_layer": dominant_layer,
                    "activation_count": int(layer_counts.iloc[0]),
                }
            )
    return pd.DataFrame(rows).sort_values("dominant_layer")
