#!/usr/bin/env python3
"""Final-corpus (manifest_final_v3, 12,438-unit) routing extraction.

Tier A new-version corpus switch per 团长 (2026-11-14): the 9,388-unit
benchmark manifest is the OLD experiment version; all cross-model
experiments move to the frozen final corpus manifest_final_v3.parquet.
The 9,388 benchmark units already have routing parquets in the existing
benchmark_full directories (their unit_ids are a subset of the final
corpus), so this script is resume-capable: it skips units whose parquet
exists and extracts only the 3,050 new units into the SAME directory,
giving every model full 12,438-unit coverage.

One script serves all three architectures via the unified
brainscope.routing loader (native output_router_logits for Qwen3.6 and
gpt-oss, forward-hook capture for Gemma-4).

GPU plan (REVIEW POINT 团长): one model per GPU pair, run three
processes concurrently:
  qwen      CUDA_VISIBLE_DEVICES=1,4
  gemma4    CUDA_VISIBLE_DEVICES=5,6
  gptoss20b CUDA_VISIBLE_DEVICES=0,2
(GPU 3 hosts a labmate process and is left alone.)

Usage:
  CUDA_VISIBLE_DEVICES=1,4 uv run python scripts/act2_extract_final_corpus.py --model qwen

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

from brainscope.routing import load_causal_lm, extract_text_routing

DATA_BASE = Path.home() / "data_brainScope"
MANIFEST_PATH = DATA_BASE / "benchmark_full" / "manifest_final_v3.parquet"

MODELS = {
    "qwen": {
        "model_id": "Qwen/Qwen3.6-35B-A3B",
        "out_dir": DATA_BASE / "routing" / "Qwen3.6-35B-A3B_benchmark_full",
    },
    "gemma4": {
        "model_id": str(DATA_BASE / "models" / "Gemma-4-26B-A4B-it"),
        "out_dir": DATA_BASE / "routing" / "Gemma-4-26B-A4B_benchmark_full",
    },
    "gptoss20b": {
        "model_id": str(DATA_BASE / "models" / "gpt-oss-20b"),
        "out_dir": DATA_BASE / "routing" / "gpt-oss-20b_benchmark_full",
    },
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, choices=list(MODELS))
    p.add_argument("--limit", type=int, default=None,
                   help="Debug: extract at most N new units.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = MODELS[args.model]
    out_dir = cfg["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_parquet(MANIFEST_PATH, columns=["unit_id", "text", "source"])
    manifest = manifest[manifest["text"].notna()].copy()

    done = {p.name.replace(".routing.parquet", "")
            for p in out_dir.glob("*.routing.parquet")}
    todo = manifest[~manifest["unit_id"].isin(done)]
    if args.limit:
        todo = todo.head(args.limit)
    print(f"[{args.model}] {len(done)} units already done, "
          f"{len(todo)} to extract for final corpus")

    if todo.empty:
        print(f"DONE {out_dir}")
        return

    tokenizer, model = load_causal_lm(cfg["model_id"], device_map="auto")
    model.eval()

    metadata_path = out_dir / "metadata_final_v3.json"
    metadata = (
        json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata_path.exists()
        else {"model_id": cfg["model_id"], "manifest": str(MANIFEST_PATH),
              "samples": []}
    )
    for row in tqdm(list(todo.itertuples()), desc=f"routing-{args.model}"):
        df, sample_meta = extract_text_routing(
            tokenizer, model, text=row.text, sample_id=row.unit_id,
            extra_meta={"source": str(row.source)},
        )
        df.to_parquet(out_dir / f"{row.unit_id}.routing.parquet", index=False)
        metadata["samples"].append(sample_meta)
        if len(metadata["samples"]) % 50 == 0:
            metadata_path.write_text(json.dumps(metadata, indent=2),
                                     encoding="utf-8")
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"DONE {out_dir}")


if __name__ == "__main__":
    main()
