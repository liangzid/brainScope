"""
ACT1_MIAO_PATH_SIMILARITY_CONTROL

1. Compute cross-narrative expert-path similarity for Miao2025 at
   high-rating moments (top 67%) and at low-rating moments (bottom 33%),
   using the same top-40 experts and the same algorithm as the existing
   path_similarity_*.csv outputs.
2. The low-rating control answers whether the high similarity observed at
   top-67% moments is specific to cognitive load or a generic property of
   routing (e.g. marginal expert-frequency dominance).
3. 2026-08-01: Initial version, based on expert_path.path_similarity_matrix.

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
    Copyright (c) 2026, Zi Liang, all rights reserved.
    Created: 01 August 2026
"""


from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, ttest_rel


TOP_QUANTILE = 0.67
BOTTOM_QUANTILE = 0.33
N_EXPECTED_EXPERTS = 40


def load_expert_vectors(data_dir: Path) -> pd.DataFrame:
    """Load the per-timepoint expert activation vectors for Miao2025."""
    path = data_dir / "expert_vectors.parquet"
    df = pd.read_parquet(path)
    required = ["narrative", "social", "tom"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"expert_vectors.parquet missing columns: {missing}")
    return df


def load_expert_list(data_dir: Path, target: str) -> list[int]:
    """Load the top-40 expert list used for the existing similarity outputs.

    Social experts come from selected_experts_social.csv (with coefficients);
    ToM experts are recovered from layer_map_tom.csv, which was generated
    from the same expert list. Returns local expert IDs (0-255).
    """
    if target == "social":
        path = data_dir / "selected_experts_social.csv"
        col = "expert"
    elif target == "tom":
        path = data_dir / "layer_map_tom.csv"
        col = "expert"
    else:
        raise ValueError(f"Unknown target: {target}")
    if not path.exists():
        raise FileNotFoundError(path)
    experts = pd.read_csv(path)[col].astype(int).tolist()
    if len(experts) != N_EXPECTED_EXPERTS:
        raise ValueError(
            f"{path.name}: expected {N_EXPECTED_EXPERTS} experts, got {len(experts)}"
        )
    return experts


def path_similarity_matrix(
    df: pd.DataFrame,
    target: str,
    expert_indices: list[int],
    *,
    quantile: float,
    take_high: bool,
) -> pd.DataFrame:
    """Pairwise cross-narrative similarity at high or low rating moments.

    For each narrative, keep moments with rating >= the 67th percentile
    (take_high=True) or <= the 33rd percentile (take_high=False), average
    the selected expert activation vector over those moments, then compute
    Pearson r between every pair of narratives.
    """
    selected_cols = [f"e{eid}" for eid in expert_indices]
    narratives = sorted(df["narrative"].unique())
    paths: dict[int, np.ndarray] = {}
    n_moments: dict[int, int] = {}

    for nar in narratives:
        nf = df[df["narrative"] == nar]
        threshold = nf[target].quantile(quantile)
        if take_high:
            subset = nf[nf[target] >= threshold]
        else:
            subset = nf[nf[target] <= threshold]
        paths[nar] = subset[selected_cols].mean().values
        n_moments[nar] = len(subset)

    rows = []
    for nar1 in narratives:
        row = {"narrative": nar1}
        for nar2 in narratives:
            r, _ = pearsonr(paths[nar1], paths[nar2])
            row[f"narrative{nar2}"] = float(r)
        rows.append(row)

    matrix = pd.DataFrame(rows)
    matrix.attrs["n_moments"] = {int(k): int(v) for k, v in n_moments.items()}
    return matrix


def pairwise_upper_triangle(matrix: pd.DataFrame) -> np.ndarray:
    """Return the pairwise similarity values above the diagonal."""
    vals = matrix.drop(columns=["narrative"]).values.astype(float)
    return vals[np.triu_indices_from(vals, k=1)]


def fisher_z_mean(r_vals: np.ndarray) -> float:
    """Mean pairwise r back-transformed from Fisher-z space."""
    z = np.arctanh(np.clip(r_vals, -0.9999, 0.9999))
    return float(np.tanh(np.mean(z)))


def summarize_pairwise(
    top_vals: np.ndarray,
    bottom_vals: np.ndarray,
    n_pairs: int,
) -> dict[str, float]:
    """Paired summary of top-67% vs bottom-33% pairwise similarities."""
    top_z = np.arctanh(np.clip(top_vals, -0.9999, 0.9999))
    bottom_z = np.arctanh(np.clip(bottom_vals, -0.9999, 0.9999))
    t_stat, p_val = ttest_rel(top_z, bottom_z)
    return {
        "n_pairs": n_pairs,
        "top_mean_r": fisher_z_mean(top_vals),
        "top_min_r": float(top_vals.min()),
        "top_max_r": float(top_vals.max()),
        "bottom_mean_r": fisher_z_mean(bottom_vals),
        "bottom_min_r": float(bottom_vals.min()),
        "bottom_max_r": float(bottom_vals.max()),
        "paired_t": float(t_stat),
        "paired_p": float(p_val),
        "n_pairs_top_gt_bottom": int(np.sum(top_vals > bottom_vals)),
        "n_pairs_total": n_pairs,
    }


def run_control(data_dir: Path, out_dir: Path) -> None:
    """Compute and save the high-vs-low moment path similarity control."""
    df = load_expert_vectors(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []

    for target in ["social", "tom"]:
        experts = load_expert_list(data_dir, target)
        top = path_similarity_matrix(
            df, target, experts, quantile=TOP_QUANTILE, take_high=True
        )
        bottom = path_similarity_matrix(
            df, target, experts, quantile=BOTTOM_QUANTILE, take_high=False
        )

        top_vals = pairwise_upper_triangle(top)
        bottom_vals = pairwise_upper_triangle(bottom)
        summary = summarize_pairwise(top_vals, bottom_vals, len(top_vals))
        summary["target"] = target
        summary_rows.append(summary)

        top.to_csv(out_dir / f"path_similarity_control_top67_{target}.csv", index=False)
        bottom.to_csv(
            out_dir / f"path_similarity_control_bottom33_{target}.csv", index=False
        )

        print(f"\n=== {target.upper()} ===")
        print(f"  top-67%   : mean r = {summary['top_mean_r']:.3f} "
              f"({summary['top_min_r']:.3f} - {summary['top_max_r']:.3f})")
        print(f"  bottom-33%: mean r = {summary['bottom_mean_r']:.3f} "
              f"({summary['bottom_min_r']:.3f} - {summary['bottom_max_r']:.3f})")
        print(f"  paired t({summary['n_pairs'] - 1}) = {summary['paired_t']:.3f}, "
              f"p = {summary['paired_p']:.2e}")
        print(f"  pairs where top > bottom: "
              f"{summary['n_pairs_top_gt_bottom']}/{summary['n_pairs_total']}")
        print(f"  moments per narrative (top): {top.attrs['n_moments']}")
        print(f"  moments per narrative (bottom): {bottom.attrs['n_moments']}")

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "path_similarity_control_summary.csv", index=False)
    print(f"\nSaved matrices and summary to {out_dir}")


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="High-vs-low moment path similarity control for Miao2025."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path.home()
        / "data_brainScope"
        / "expert_path"
        / "Qwen3.6-35B-A3B_full72",
        help="Directory containing expert_vectors.parquet and expert lists.",
    )
    args = parser.parse_args()
    run_control(args.data_dir, args.data_dir)


if __name__ == "__main__":
    main()
