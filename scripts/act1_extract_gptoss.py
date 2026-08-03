"""Full direct36 routing extraction for gpt-oss-120b.

Uses the CPU-load + accelerate dispatch path that avoids the CUDA illegal
memory access triggered by transformers' direct MXFP4 GPU loading on Ada.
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


def main() -> None:
    model_id = "/home/zi/data_brainScope/models/gpt-oss-120b"
    manifest_path = Path.home() / "data_brainScope" / "miao2025" / "inspection" / "situation_manifest.parquet"
    out_dir = Path.home() / "data_brainScope" / "routing" / "gpt-oss-120b_direct36"
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=False,
    )
    print("CPU loaded")
    max_memory = {i: "44GiB" for i in range(torch.cuda.device_count())}
    device_map = infer_auto_device_map(
        model,
        max_memory=max_memory,
        no_split_module_classes=["GptOssDecoderLayer"],
    )
    dispatch_model(model, device_map=device_map)
    print("dispatched")

    manifest = pd.read_parquet(manifest_path)
    manifest = manifest[manifest["has_direct_text_file"] & manifest["text"].notna()].copy()
    metadata = {"model_id": model_id, "samples": []}
    for row in tqdm(list(manifest.itertuples()), desc="routing"):
        df, sample_meta = extract_text_routing(
            tokenizer,
            model,
            text=row.text,
            sample_id=row.sample_id,
            extra_meta={"narrative": int(row.narrative), "situation": int(row.situation)},
        )
        df.to_parquet(out_dir / f"{row.sample_id}.routing.parquet", index=False)
        metadata["samples"].append(sample_meta)
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("DONE", out_dir)


if __name__ == "__main__":
    main()
