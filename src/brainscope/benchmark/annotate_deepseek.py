"""DeepSeek-V4-Flash annotation backend for BrainScope benchmark.

Calls DeepSeek API (OpenAI-compatible format) to score narrative units
on 29 cognitive dimensions.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

from brainscope.benchmark.annotate import DIMENSIONS, build_prompt

DEEPSEEK_BASE = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-v4-flash"


def _call_deepseek(
    prompt: str,
    api_key: str | None = None,
    model: str = DEEPSEEK_MODEL,
    max_retries: int = 3,
) -> dict[str, float]:
    """Call DeepSeek API with OpenAI-compatible endpoint."""
    import requests

    api_key = api_key or os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise ValueError("DEEPSEEK_API_KEY not set")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "You are a precise cognitive science annotator. Return only valid JSON.",
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.0,
        "max_tokens": 1000,
        "response_format": {"type": "json_object"},
        "thinking": {"type": "disabled"},
    }

    for attempt in range(max_retries):
        try:
            resp = requests.post(
                f"{DEEPSEEK_BASE}/v1/chat/completions",
                headers=headers,
                json=payload,
                timeout=60,
            )
            if resp.status_code == 200:
                data = resp.json()
                content = data["choices"][0]["message"]["content"]
                scores = json.loads(content)
                # Validate all dimensions present
                result = {}
                for dim in DIMENSIONS:
                    val = scores.get(dim)
                    if isinstance(val, (int, float)):
                        result[dim] = float(max(0, min(100, val)))
                    else:
                        result[dim] = None
                return result
            elif resp.status_code == 429:
                time.sleep(2**attempt)
            else:
                print(f"  API error {resp.status_code}: {resp.text[:200]}")
                time.sleep(1)
        except Exception as e:
            print(f"  Request failed: {e}")
            time.sleep(1)

    raise RuntimeError(f"DeepSeek API call failed after {max_retries} retries")


def annotate_dataframe(
    df: pd.DataFrame,
    text_col: str = "text",
    api_key: str | None = None,
    model: str = DEEPSEEK_MODEL,
    max_workers: int = 20,
) -> pd.DataFrame:
    """Annotate all rows in a DataFrame with cognitive dimension scores.

    Uses parallel requests via ThreadPoolExecutor for speed.
    Adds columns for each of the 29 dimensions.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    df = df.copy()
    scores_dict: dict[int, dict] = {}

    def _annotate_one(idx: int, text: str) -> tuple[int, dict]:
        if not isinstance(text, str) or not text.strip():
            return idx, {dim: None for dim in DIMENSIONS}
        prompt = build_prompt(text)
        try:
            scores = _call_deepseek(prompt, api_key=api_key, model=model)
        except Exception as e:
            scores = {dim: None for dim in DIMENSIONS}
        return idx, scores

    futures = {}
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for idx, row in df.iterrows():
            futures[executor.submit(_annotate_one, idx, row[text_col])] = idx

        for future in tqdm(
            as_completed(futures),
            total=len(df),
            desc="annotating",
        ):
            idx, scores = future.result()
            scores_dict[idx] = scores

    # Attach in order
    scores_list = [scores_dict.get(i, {dim: None for dim in DIMENSIONS}) for i in df.index]
    scores_df = pd.DataFrame(scores_list, index=df.index)
    for col in scores_df.columns:
        df[col] = scores_df[col]

    return df


def validate_annotation(
    df_annotated: pd.DataFrame,
    human_social_col: str = "mean_social",
    human_tom_col: str = "mean_tom",
) -> dict[str, Any]:
    """Validate LLM annotation against human ratings.

    Args:
        df_annotated: DataFrame with both LLM scores and human ratings.
        human_social_col: column name for human social ratings.
        human_tom_col: column name for human ToM ratings.

    Returns:
        dict with correlation results.
    """
    from scipy.stats import pearsonr, spearmanr

    results = {}

    for human_col, llm_col, label in [
        (human_social_col, "social_presence", "social"),
        (human_tom_col, "tom_intention", "ToM (intention)"),
        (human_tom_col, "tom_belief", "ToM (belief)"),
        (human_tom_col, "tom_emotion", "ToM (emotion)"),
        (human_tom_col, "tom_perspective", "ToM (perspective)"),
    ]:
        pair = df_annotated[[human_col, llm_col]].dropna()
        if len(pair) < 5:
            results[label] = {"pearson_r": None, "pearson_p": None, "n": len(pair)}
            continue

        pr, pp = pearsonr(pair[human_col], pair[llm_col])
        sr, sp = spearmanr(pair[human_col], pair[llm_col])
        results[label] = {
            "pearson_r": float(pr),
            "pearson_p": float(pp),
            "spearman_r": float(sr),
            "spearman_p": float(sp),
            "n": len(pair),
        }

    return results
