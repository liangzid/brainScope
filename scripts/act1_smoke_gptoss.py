"""Smoke test for gpt-oss-120b on Ada GPUs.

The default transformers loading path crashes with a CUDA illegal memory access
when MXFP4 dequantization is combined with parallel CUDA copies. Loading on CPU
first and then dispatching with accelerate avoids the faulty path.
"""

from __future__ import annotations

import torch
from accelerate import dispatch_model, infer_auto_device_map
from transformers import AutoModelForCausalLM, AutoTokenizer

from brainscope.routing import extract_text_routing


def main() -> None:
    model_id = "/home/zi/data_brainScope/models/gpt-oss-120b"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    print("CPU loaded")
    max_memory = {i: "44GiB" for i in range(torch.cuda.device_count())}
    device_map = infer_auto_device_map(
        model,
        max_memory=max_memory,
        no_split_module_classes=["GptOssDecoderLayer"],
    )
    dispatch_model(model, device_map=device_map)
    print("dispatched:", device_map)

    import pandas as pd

    manifest = pd.read_parquet("/home/zi/data_brainScope/miao2025/inspection/situation_manifest.parquet")
    sample = manifest[manifest["has_direct_text_file"] & manifest["text"].notna()].iloc[0]
    df, meta = extract_text_routing(
        tokenizer,
        model,
        text=sample.text,
        sample_id=sample.sample_id,
        extra_meta={"narrative": int(sample.narrative), "situation": int(sample.situation)},
    )
    print("n_tokens:", meta["n_tokens"], "n_router_layers:", meta["n_router_layers"], "rows:", len(df))
    assert len(df) > 0
    print("SMOKE OK")


if __name__ == "__main__":
    main()
