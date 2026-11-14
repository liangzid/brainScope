#!/usr/bin/env python3
"""Benchmark-scale (9,388-unit) routing extraction for gpt-oss-120b.

gpt-oss-120b ships MXFP4 weights, and transformers' direct GPU loading of
MXFP4 triggers a CUDA illegal memory access on Ada (RTX 4090). This script
uses the workaround validated in Act 1 (scripts/act1_extract_gptoss.py):
load on CPU, then dispatch layers across GPUs with accelerate.

REVIEW POINT (团长): runs on GPUs 2 and 3 with a 44 GiB cap per GPU. Edit
GPUS / MAX_GIB below if those GPUs become occupied. Resumable: existing
per-unit parquet files are skipped, so re-running continues where it left
off. Queue this AFTER the Gemma-4 full extraction releases GPUs 2 and 3.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import torch
from accelerate import dispatch_model, infer_auto_device_map
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from brainscope.routing import extract_text_routing

MODEL_ID = "/home/zi/data_brainScope/models/gpt-oss-20b"
MANIFEST_PATH = Path.home() / "data_brainScope" / "benchmark_full" / "manifest_final_v3.parquet"
# 2026-11-14: switched to the final-corpus manifest per 团长 (the 9,388
# benchmark manifest is the old experiment version). Same OUT_DIR, so the
# run resumes and extracts only the 3,050 new units.
OUT_DIR = Path.home() / "data_brainScope" / "routing" / "gpt-oss-20b_benchmark_full"

# REVIEW POINT (团长 decision 2026-10-06): lineup pivoted from gpt-oss-120b
# to gpt-oss-20b. Second launch fix: GPU 6 gained a labmate job mid-run and
# the 2x28GiB plan OOMed during dispatch, so the run is now single-GPU on
# GPU 2 (dedicated 48 GiB card, ~42 GiB bf16 weights + activations fit).
# Revisit if GPU 2 becomes occupied.
GPUS = [0, 2]  # 2026-11-13: single-GPU run OOMed on a long unit; two cards halve the weight footprint
MAX_GIB = 24  # 2026-11-13: must stay below half the model footprint so infer_auto_device_map actually splits across both cards


def main() -> None:
    out_dir = OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_parquet(MANIFEST_PATH, columns=["unit_id", "text", "source"])
    manifest = manifest[manifest["text"].notna()].copy()

    # Resume support: skip units whose parquet already exists.
    done = {p.stem.replace(".routing", "") for p in out_dir.glob("*.routing.parquet")}
    manifest = manifest[~manifest["unit_id"].isin(done)]
    print(f"{len(done)} units already done, {len(manifest)} to go")

    if not manifest.empty:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        print("Loading model on CPU (takes a while for 120B)...")
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.bfloat16,
            device_map="cpu",
            low_cpu_mem_usage=False,
        )
        max_memory = {i: f"{MAX_GIB}GiB" for i in GPUS}
        device_map = infer_auto_device_map(
            model,
            max_memory=max_memory,
            no_split_module_classes=["GptOssDecoderLayer"],
        )
        dispatch_model(model, device_map=device_map)
        print("Dispatched to GPUs", GPUS)

        metadata_path = out_dir / "metadata.json"
        metadata = (
            json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata_path.exists()
            else {"model_id": MODEL_ID, "samples": []}
        )

        for row in tqdm(list(manifest.itertuples()), desc="routing"):
            df, sample_meta = extract_text_routing(
                tokenizer,
                model,
                text=row.text,
                sample_id=row.unit_id,
                extra_meta={"source": str(row.source)},
            )
            df.to_parquet(out_dir / f"{row.unit_id}.routing.parquet", index=False)
            metadata["samples"].append(sample_meta)
            # Periodic metadata flush so a crash loses little bookkeeping.
            if len(metadata["samples"]) % 50 == 0:
                metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("DONE", out_dir)


if __name__ == "__main__":
    main()
