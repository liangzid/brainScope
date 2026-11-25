#!/usr/bin/env python3
"""External human-label validation of the v3 annotation protocol.

Header
------
Purpose : the 68-dim Final Fantasy annotation is validated against human
          ratings only on the two Miao2025 dimensions. This script runs
          the IDENTICAL v3 per-system protocol (DeepSeek-V4-Flash,
          temperature 0, shuffled dimension order, annotate_v3.run_system)
          on the same 1,000 items per external dataset that Result 1 and
          the granularity comparison use, for the emotion and moral
          systems, and correlates every matched dimension with the human
          labels.
Datasets: Social Chemistry 101 (binary rot-moral-foundation labels),
          MFTC (continuous annotator counts), GoEmotions (binary).
Mapping : care->care_harm, fairness, loyalty, authority, sanctity;
          GoEmotions anger, joy, sadness, fear, disgust, surprise.
Usage   : --annotate  (OFF-PEAK ONLY, DEEPSEEK_API_KEY in env, official
                       DeepSeek API; refuses to start in peak hours)
          --analyze   (offline; writes the summary json)
Output  : ~/data_brainScope/validation/external_v3/

REVIEW POINTS (团长):
  * The prompt calls every text a "narrative fragment", as in the corpus
    run. Kept unchanged on purpose: the point is to validate the protocol
    that produced the atlas, not a better prompt for tweets.
  * Statistic: Spearman r per matched dimension (point-biserial in spirit
    for binary labels), plus AUROC for binary labels.
  * Budget: 3 datasets x 1,000 items x 2 systems = 6,000 calls.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from brainscope.act1.datasets import load_goemotions, load_mftc, load_social_chem

OUT_DIR = Path.home() / "data_brainScope" / "validation" / "external_v3"
N_ITEMS = 1000
SYSTEMS_USED = ["emotion", "moral"]
MORAL_MAP = {"care": "care_harm", "fairness": "fairness", "loyalty": "loyalty",
             "authority": "authority", "sanctity": "sanctity"}
EMOTION_MAP = {e: e for e in ["anger", "joy", "sadness", "fear", "disgust", "surprise"]}
DATASETS = {
    "social_chem": (load_social_chem, "", MORAL_MAP),
    "mftc": (load_mftc, "_continuous", MORAL_MAP),
    "goemotions": (load_goemotions, "", EMOTION_MAP),
}


def is_off_peak_beijing(now: datetime | None = None) -> bool:
    """Off-peak = weekend, or weekday at or after 18:00 Beijing time."""
    now = now or datetime.now(ZoneInfo("Asia/Shanghai"))
    return now.weekday() >= 5 or now.hour >= 18


def load_items(name: str) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """First N_ITEMS texts (same slice as Result 1) and their matched labels."""
    loader, suffix, mapping = DATASETS[name]
    ds = loader()
    units = pd.DataFrame({"unit_id": [f"{name}_{i:04d}" for i in range(N_ITEMS)],
                          "text": ds.texts[:N_ITEMS]})
    labels = {human: np.asarray(ds.labels[human + suffix][:N_ITEMS], dtype=float)
              for human in mapping}
    return units, labels


def annotate_all(api_key: str, workers: int) -> None:
    """Resumable v3 annotation of every dataset on the two systems."""
    from brainscope.benchmark.annotate_v3 import run_system
    for name in DATASETS:
        units, _ = load_items(name)
        for system in SYSTEMS_USED:
            run_system(system, units, OUT_DIR / name, api_key, workers=workers)


def score_dimension(human: np.ndarray, llm: np.ndarray) -> dict:
    """Spearman r (and AUROC for binary labels) on rows with both values."""
    ok = np.isfinite(human) & np.isfinite(llm)
    h, a = human[ok], llm[ok]
    out = {"n": int(ok.sum()), "n_positive": int((h > 0).sum())}
    if np.std(h) == 0 or np.std(a) == 0:
        return out
    r, p = spearmanr(h, a)
    out.update(spearman_r=float(r), p=float(p))
    if set(np.unique(h)) <= {0.0, 1.0}:
        out["auroc"] = float(roc_auc_score(h, a))
    return out


def analyze_all() -> dict:
    """Correlate every matched LLM dimension with its human label."""
    result = {}
    for name, (_, _, mapping) in DATASETS.items():
        units, labels = load_items(name)
        merged = units[["unit_id"]]
        for system in SYSTEMS_USED:
            path = OUT_DIR / name / f"{system}.parquet"
            part = pd.read_parquet(path).drop(columns=["error"], errors="ignore")
            merged = merged.merge(part, on="unit_id", how="left")
        result[name] = {human: score_dimension(labels[human],
                                               merged[llm].to_numpy(dtype=float))
                        for human, llm in mapping.items()}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotate", action="store_true")
    parser.add_argument("--analyze", action="store_true")
    parser.add_argument("--workers", type=int, default=20)
    args = parser.parse_args()
    if args.annotate:
        if not is_off_peak_beijing():
            sys.exit("peak hours in Beijing: bulk annotation refused")
        api_key = os.environ.get("DEEPSEEK_API_KEY")
        if not api_key:
            sys.exit("DEEPSEEK_API_KEY not set")
        annotate_all(api_key, args.workers)
    if args.analyze:
        result = analyze_all()
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "external_validation_summary.json").write_text(json.dumps(result, indent=1))
        print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
