"""Per-system v3 annotation backend (DeepSeek-V4-Flash, 2026-11-05).

Protocol change versus v1 (single 29/31-dim call per unit): each unit is
scored by 15 independent calls, one per v3 system, with the dimension
order shuffled per (unit, system) to break single-pass halo, the response
style otherwise identical to the v1 prompt that won the Miao2025
agreement comparison (temperature 0, JSON output, thinking disabled, no
calibration anchors).

Review keypoints (for 团长):
  * SHUFFLE: dimension order is seeded by (unit_id, system) so runs are
    reproducible but no dimension keeps a fixed salient slot.
  * CHECKPOINT: one parquet per system under v3_dir, saved every
    SAVE_EVERY calls, resume skips already-scored unit_ids.
  * API budget: 20 workers as in the v1 run; 9,388 units x 15 systems
    is ~141k calls total.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
import zlib
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

from brainscope.benchmark.ontology_v3 import SYSTEMS, DIMENSIONS_V3, ALL_DIMS_V3, check_ontology

DEEPSEEK_BASE = os.environ.get("DEEPSEEK_BASE", "https://api.deepseek.com")
DEEPSEEK_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-v4-flash")
V3_DIR = Path.home() / "data_brainScope" / "benchmark_full" / "v3"
SAVE_EVERY = 200


def build_system_prompt(text: str, system: str, seed: int) -> str:
    """Prompt for one system's dimensions, order shuffled by seed."""
    dims = list(SYSTEMS[system]["dims"])
    rng = random.Random(seed)
    rng.shuffle(dims)
    dim_list = "\n".join(f"- {name}: {DIMENSIONS_V3[name]}" for name in dims)
    names = ",".join(f'  "{name}": <score>' for name in dims)
    return f"""You are a cognitive science annotator. Read the following narrative fragment
and score it on each of the listed cognitive dimensions.

For each dimension, provide an integer score from 0 (not present at all)
to 100 (maximally present). Be precise and consistent.

Dimensions:
{dim_list}

Narrative fragment:
---
{text}
---

Return your scores in this exact JSON format:
{{
{names}
}}

Only return the JSON object, no other text."""


def _call_deepseek(prompt: str, api_key: str, max_retries: int = 4) -> dict[str, float]:
    """One API call, clipped to [0, 100], raising after max_retries."""
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": DEEPSEEK_MODEL,
        "messages": [
            {"role": "system",
             "content": "You are a precise cognitive science annotator. Return only valid JSON."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.0,
        "max_tokens": 1000,
        "response_format": {"type": "json_object"},
        "thinking": {"type": "disabled"},
    }
    # REVIEW: on the OpenRouter gateway the DeepSeek-native 'thinking'
    # field is ignored (model emits ~700 hidden reasoning tokens, 6x the
    # latency and cost); OR's own 'reasoning' switch actually disables it.
    # The direct api.deepseek.com rejects unknown fields, hence the guard.
    if "openrouter" in DEEPSEEK_BASE:
        payload["reasoning"] = {"enabled": False}
    for attempt in range(max_retries):
        try:
            resp = requests.post(f"{DEEPSEEK_BASE}/v1/chat/completions",
                                 headers=headers, json=payload, timeout=90)
            if resp.status_code == 429:
                time.sleep(min(60, 2 ** attempt))
                continue
            resp.raise_for_status()
            scores = json.loads(resp.json()["choices"][0]["message"]["content"])
            out = {}
            for dim, val in scores.items():
                if dim in DIMENSIONS_V3 and isinstance(val, (int, float)):
                    out[dim] = float(max(0.0, min(100.0, val)))
            return out
        except Exception as e:
            if attempt == max_retries - 1:
                raise RuntimeError(f"API call failed: {e}") from e
            time.sleep(2 ** attempt)
    raise RuntimeError("unreachable")


def run_system(system: str, units: pd.DataFrame, out_dir: Path,
               api_key: str, workers: int = 20, limit: int | None = None) -> Path:
    """Annotate every unit on one system's dims, checkpointed, resumable."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{system}.parquet"
    dims = SYSTEMS[system]["dims"]
    done: set[str] = set()
    rows: list[dict] = []
    if out_path.exists():
        prev = pd.read_parquet(out_path)
        rows = prev.to_dict("records")
        # NOTE: parquet round-trips missing scores as NaN, not None, so a
        # plain `is not None` test silently counts gap rows as done.
        done = {r["unit_id"] for r in rows if pd.notna(r.get(dims[0]))}

    todo = units[~units["unit_id"].isin(done)]
    if limit:
        todo = todo.head(limit)
    print(f"[{system}] {len(done)} done, {len(todo)} to annotate")
    if len(todo) == 0:
        return out_path

    def _one(row) -> dict:
        # Stable seed across processes (unlike builtin hash, which is salted)
        seed = zlib.crc32(f"{row['unit_id']}::{system}".encode())
        prompt = build_system_prompt(row["text"], system, seed)
        try:
            scores = _call_deepseek(prompt, api_key)
        except Exception as e:
            return {"unit_id": row["unit_id"], "error": str(e)[:120],
                    **{d: None for d in dims}}
        return {"unit_id": row["unit_id"], **{d: scores.get(d) for d in dims}}

    buf: list[dict] = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_one, row) for row in todo.to_dict("records")]
        for fut in tqdm(as_completed(futures), total=len(futures), desc=system):
            buf.append(fut.result())
            if len(buf) >= SAVE_EVERY:
                rows.extend(buf)
                pd.DataFrame(rows).to_parquet(out_path)
                buf = []
    rows.extend(buf)
    df = pd.DataFrame(rows).drop_duplicates("unit_id", keep="last")
    df.to_parquet(out_path)
    n_err = int(df["error"].notna().sum()) if "error" in df else 0
    print(f"[{system}] saved {len(df)} rows to {out_path} ({n_err} errors)")
    return out_path


def merge_v3(v3_dir: Path, manifest: pd.DataFrame) -> pd.DataFrame:
    """Merge the 15 system parquets onto the manifest, all 68 dims."""
    out = manifest.copy()
    for system in SYSTEMS:
        p = v3_dir / f"{system}.parquet"
        if not p.exists():
            print(f"[merge] missing {p}, skipped")
            continue
        sys_df = pd.read_parquet(p).drop(columns=["error"], errors="ignore")
        out = out.merge(sys_df, on="unit_id", how="left")
    present = [d for d in ALL_DIMS_V3 if d in out.columns]
    print(f"[merge] {len(present)}/68 dims merged, "
          f"complete rows: {int(out[present].notna().all(axis=1).sum())}")
    return out


def main() -> None:
    check_ontology()
    ap = argparse.ArgumentParser(description="v3 per-system annotation")
    ap.add_argument("--manifest", default=str(
        Path.home() / "data_brainScope" / "benchmark_full" / "manifest.parquet"))
    ap.add_argument("--out-dir", default=str(V3_DIR))
    ap.add_argument("--systems", nargs="*", default=list(SYSTEMS))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()

    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise SystemExit("DEEPSEEK_API_KEY not set")

    units = pd.read_parquet(args.manifest)[["unit_id", "text"]]
    v3_dir = Path(args.out_dir)
    for system in args.systems:
        run_system(system, units, v3_dir, api_key, args.workers, args.limit)
    if len(args.systems) == len(SYSTEMS):
        merge_v3(v3_dir, pd.read_parquet(args.manifest))


if __name__ == "__main__":
    main()
