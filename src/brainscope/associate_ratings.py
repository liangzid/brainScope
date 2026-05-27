from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, ttest_1samp


def summarize_routing_file(path: str | Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    grouped = df.groupby(["sample_id", "narrative", "situation", "token_index"], as_index=False).agg(
        mean_entropy=("routing_entropy", "mean"),
        mean_margin=("routing_margin", "mean"),
        max_margin=("routing_margin", "max"),
    )
    return grouped


def build_situation_routing_summary(routing_dir: str | Path) -> pd.DataFrame:
    frames = [summarize_routing_file(path) for path in sorted(Path(routing_dir).glob("*.routing.parquet"))]
    if not frames:
        raise FileNotFoundError(f"No routing parquet files found in {routing_dir}")
    token_summary = pd.concat(frames, ignore_index=True)
    return token_summary.groupby(["sample_id", "narrative", "situation"], as_index=False).agg(
        route_entropy_mean=("mean_entropy", "mean"),
        route_entropy_std=("mean_entropy", "std"),
        route_margin_mean=("mean_margin", "mean"),
        route_margin_max=("max_margin", "max"),
        n_tokens=("token_index", "nunique"),
    )


def situation_rating_summary(alignment_path: str | Path) -> pd.DataFrame:
    df = pd.read_parquet(alignment_path)
    return df[
        [
            "sample_id",
            "narrative",
            "situation",
            "mean_social",
            "mean_tom",
            "included_social_timepoints",
            "included_tom_timepoints",
        ]
    ].copy()


def association_table(features: pd.DataFrame) -> pd.DataFrame:
    rows = []
    predictors = [
        "route_entropy_mean",
        "route_entropy_std",
        "route_margin_mean",
        "route_margin_max",
        "n_tokens",
    ]
    targets = ["mean_social", "mean_tom"]
    for predictor in predictors:
        if predictor not in features.columns:
            continue
        for target in targets:
            if target not in features.columns:
                continue
            pair = features[[predictor, target]].replace([np.inf, -np.inf], np.nan).dropna()
            if len(pair) < 4:
                continue
            pearson = pearsonr(pair[predictor], pair[target])
            spearman = spearmanr(pair[predictor], pair[target])
            rows.append(
                {
                    "predictor": predictor,
                    "target": target,
                    "n": len(pair),
                    "pearson_r": pearson.statistic,
                    "pearson_p": pearson.pvalue,
                    "spearman_r": spearman.statistic,
                    "spearman_p": spearman.pvalue,
                }
            )
    return pd.DataFrame(rows)


def within_situation_association_table(features: pd.DataFrame) -> pd.DataFrame:
    predictors = [
        "route_entropy_mean",
        "route_entropy_std",
        "route_margin_mean",
    ]
    targets = ["mean_social", "mean_tom"]
    effect_rows = []
    for keys, group in features.groupby(["sample_id", "narrative", "situation"], dropna=False):
        sample_id, narrative, situation = keys
        for predictor in predictors:
            if predictor not in group.columns:
                continue
            for target in targets:
                if target not in group.columns:
                    continue
                pair = group[[predictor, target]].replace([np.inf, -np.inf], np.nan).dropna()
                if len(pair) < 4 or pair[predictor].nunique() < 2 or pair[target].nunique() < 2:
                    continue
                pearson = pearsonr(pair[predictor], pair[target])
                spearman = spearmanr(pair[predictor], pair[target])
                effect_rows.append(
                    {
                        "sample_id": sample_id,
                        "narrative": int(narrative),
                        "situation": int(situation),
                        "predictor": predictor,
                        "target": target,
                        "n_timepoints": len(pair),
                        "pearson_r": pearson.statistic,
                        "spearman_r": spearman.statistic,
                    }
                )
    effects = pd.DataFrame(effect_rows)
    if effects.empty:
        return effects

    summary_rows = []
    for (predictor, target), group in effects.groupby(["predictor", "target"], dropna=False):
        pearson_z = np.arctanh(group["pearson_r"].clip(-0.999999, 0.999999))
        spearman_z = np.arctanh(group["spearman_r"].clip(-0.999999, 0.999999))
        pearson_t = ttest_1samp(pearson_z, 0.0, nan_policy="omit")
        spearman_t = ttest_1samp(spearman_z, 0.0, nan_policy="omit")
        summary_rows.append(
            {
                "predictor": predictor,
                "target": target,
                "n_situations": int(group["sample_id"].nunique()),
                "mean_pearson_r": float(np.tanh(pearson_z.mean())),
                "pearson_t": float(pearson_t.statistic),
                "pearson_p": float(pearson_t.pvalue),
                "mean_spearman_r": float(np.tanh(spearman_z.mean())),
                "spearman_t": float(spearman_t.statistic),
                "spearman_p": float(spearman_t.pvalue),
            }
        )
    return pd.DataFrame(summary_rows)


def run_situation_association(routing_dir: str | Path, alignment_path: str | Path, out_dir: str | Path) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    routing = build_situation_routing_summary(routing_dir)
    ratings = situation_rating_summary(alignment_path)
    merged = routing.merge(ratings, on=["sample_id", "narrative", "situation"], how="inner")
    assoc = association_table(merged)
    paths = {
        "features": out / "situation_features.parquet",
        "association": out / "situation_associations.csv",
    }
    merged.to_parquet(paths["features"], index=False)
    assoc.to_csv(paths["association"], index=False)
    return paths


def build_token_summary(routing_dir: str | Path) -> pd.DataFrame:
    frames = []
    for path in sorted(Path(routing_dir).glob("*.routing.parquet")):
        df = pd.read_parquet(path)
        frames.append(
            df.groupby(
                ["sample_id", "narrative", "situation", "token_index", "char_start", "char_end", "text_word_index"],
                as_index=False,
                dropna=False,
            ).agg(
                token_entropy=("routing_entropy", "mean"),
                token_margin=("routing_margin", "mean"),
                n_layers=("layer", "nunique"),
            )
        )
    if not frames:
        raise FileNotFoundError(f"No routing parquet files found in {routing_dir}")
    tokens = pd.concat(frames, ignore_index=True)
    tokens = tokens.sort_values(["narrative", "situation", "token_index"]).reset_index(drop=True)
    tokens["narrative_token_pos"] = tokens.groupby("narrative").cumcount()
    return tokens


def build_timepoint_prefix_features(routing_dir: str | Path, timepoints_path: str | Path, out_dir: str | Path) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tokens = build_token_summary(routing_dir)
    timepoints = pd.read_parquet(timepoints_path)
    timepoints = timepoints[timepoints["has_text_alignment"]].copy()

    rows = []
    for tp in timepoints.itertuples():
        narrative_tokens = tokens[tokens["narrative"] == int(tp.narrative)]
        previous = narrative_tokens[narrative_tokens["situation"] < int(tp.situation)]
        current = narrative_tokens[
            (narrative_tokens["situation"] == int(tp.situation))
            & (pd.to_numeric(narrative_tokens["char_end"], errors="coerce") <= float(tp.prefix_char_end))
        ]
        prefix = pd.concat([previous, current], ignore_index=True)
        if prefix.empty:
            continue
        rows.append(
            {
                "sample_id": tp.sample_id,
                "narrative": int(tp.narrative),
                "situation": int(tp.situation),
                "time_sec": float(tp.time_sec),
                "word": tp.word,
                "text_word_index": int(tp.text_word_index),
                "prefix_char_end": int(tp.prefix_char_end),
                "prefix_tokens": int(prefix["token_index"].count()),
                "prefix_entropy_mean": float(prefix["token_entropy"].mean()),
                "prefix_entropy_std": float(prefix["token_entropy"].std(ddof=0)),
                "prefix_margin_mean": float(prefix["token_margin"].mean()),
                "current_social": float(tp.social_ratings) if pd.notna(tp.social_ratings) else np.nan,
                "current_tom": float(tp.tom_ratings) if pd.notna(tp.tom_ratings) else np.nan,
                "social_included": float(tp.social_included) if pd.notna(tp.social_included) else np.nan,
                "tom_included": float(tp.tom_included) if pd.notna(tp.tom_included) else np.nan,
            }
        )
    features = pd.DataFrame(rows)
    assoc = association_table(
        features_for_assoc := features.rename(
            columns={
                "prefix_entropy_mean": "route_entropy_mean",
                "prefix_entropy_std": "route_entropy_std",
                "prefix_margin_mean": "route_margin_mean",
                "current_social": "mean_social",
                "current_tom": "mean_tom",
            }
        )
    )
    within_assoc = within_situation_association_table(features_for_assoc)
    paths = {
        "features": out / "timepoint_prefix_features.parquet",
        "association": out / "timepoint_prefix_associations.csv",
        "within_situation_association": out / "timepoint_within_situation_associations.csv",
    }
    features.to_parquet(paths["features"], index=False)
    assoc.to_csv(paths["association"], index=False)
    within_assoc.to_csv(paths["within_situation_association"], index=False)
    return paths
