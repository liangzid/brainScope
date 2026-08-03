"""Cross-model within-situation routing-rating summary for Figure 1 panel b.

Reads each model's timepoint prefix features and prints a Fisher-z summary
for every routing feature x target. Run after all model timepoints exist.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from brainscope.routing import _router_probs  # noqa: F401  (kept for context)


FEATS = ["prefix_entropy_mean", "prefix_entropy_std", "prefix_margin_mean"]
FEAT_LABELS = {"prefix_entropy_mean": "entropy_mean", "prefix_entropy_std": "entropy_std", "prefix_margin_mean": "margin_mean"}
TARGETS = [("current_tom", "ToM"), ("current_social", "Social")]

MODELS = {
    "Qwen3.6-35B-A3B": Path.home() / "data_brainScope" / "stage1" / "Qwen3.6-35B-A3B_direct36_timepoints",
    "StdMoE-1b4b": Path.home() / "data_brainScope" / "stage1" / "StdMoE_1b4b_130B_direct36_timepoints_v2",
    "Gemma-4-26B-A4B": Path.home() / "data_brainScope" / "stage1" / "Gemma-4-26B-A4B_direct36_timepoints",
    "gpt-oss-120b": Path.home() / "data_brainScope" / "stage1" / "gpt-oss-120b_direct36_timepoints",
    "Mistral-Small-4": Path.home() / "data_brainScope" / "stage1" / "Mistral-Small-4-119B-2603_direct36_timepoints",
}


def per_situation_r(df: pd.DataFrame, feat: str, target: str) -> pd.DataFrame:
    """Within-situation Pearson r between one routing feature and one rating."""
    from scipy.stats import pearsonr

    import numpy as np

    rows = []
    for (nar, sit), g in df.groupby(["narrative", "situation"]):
        x = g[feat].values.astype(float)
        y = g[target].values.astype(float)
        m = np.isfinite(x) & np.isfinite(y)
        if m.sum() < 5:
            continue
        r, _ = pearsonr(x[m], y[m])
        rows.append((int(nar), int(sit), float(r)))
    return pd.DataFrame(rows, columns=["narrative", "situation", "r"])


def fisher_summary(r_vals) -> dict:
    """Fisher-z mean, CI, one-sample t-test on per-situation r values."""
    import numpy as np
    from scipy.stats import norm, ttest_1samp

    z = np.arctanh(np.clip(r_vals, -0.9999, 0.9999))
    n = len(z)
    z_mean = z.mean()
    z_se = z.std(ddof=1) / np.sqrt(n)
    t_stat, p_val = ttest_1samp(z, 0.0)
    zcrit = norm.ppf(0.975)
    return {
        "r": float(np.tanh(z_mean)),
        "ci_lo": float(np.tanh(z_mean - zcrit * z_se)),
        "ci_hi": float(np.tanh(z_mean + zcrit * z_se)),
        "t": float(t_stat),
        "p": float(p_val),
        "n": n,
    }


def main() -> None:
    rows = []
    for model, stage_dir in MODELS.items():
        fpath = stage_dir / "timepoint_prefix_features.parquet"
        if not fpath.exists():
            print(f"# {model}: MISSING {fpath}")
            continue
        df = pd.read_parquet(fpath)
        for feat in FEATS:
            for target_col, target_name in TARGETS:
                if target_col not in df.columns:
                    continue
                rs = per_situation_r(df, feat, target_col)["r"].values
                s = fisher_summary(rs)
                rows.append((model, FEAT_LABELS[feat], target_name, s))
        print(f"# {model}: done, {len(df)} timepoints")

    out = []
    for model, feat, target, s in rows:
        stars = "" if s["p"] >= 0.05 else ("*" if s["p"] >= 0.01 else ("**" if s["p"] >= 0.001 else "***"))
        out.append(
            f"{model:22s} {feat:14s} {target:6s} r={s['r']:+.3f} [{s['ci_lo']:+.3f},{s['ci_hi']:+.3f}] "
            f"t({s['n'] - 1})={s['t']:+.2f} p={s['p']:.2e} {stars}"
        )
    print("\n".join(out))


if __name__ == "__main__":
    main()
