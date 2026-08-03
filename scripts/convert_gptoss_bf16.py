"""Convert the MXFP4 gpt-oss-120b checkpoint into a pure bf16 checkpoint.

Transformers crashes with CUDA illegal memory access when loading MXFP4
weights directly to Ada GPUs, so we load on CPU, clear the quantization
config, and save plain bf16 safetensors. Subsequent loads use the standard
bf16 path.
"""

from __future__ import annotations

import torch
from collections import Counter
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> None:
    src = "/home/zi/data_brainScope/models/gpt-oss-120b"
    dst = "/home/zi/data_brainScope/models/gpt-oss-120b-bf16"
    tokenizer = AutoTokenizer.from_pretrained(src)
    model = AutoModelForCausalLM.from_pretrained(
        src,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=False,
    )
    devices = Counter(p.device.type for p in model.parameters())
    n_meta = sum(p.numel() for p in model.parameters() if p.device.type == "meta")
    print("device distribution:", dict(devices), "meta params GB:", round(n_meta / 1e9, 1))
    if n_meta > 1e6:
        raise RuntimeError("model contains meta parameters; refusing to save")
    print("CPU loaded; saving bf16 checkpoint")
    model.config.quantization_config = None
    model.save_pretrained(dst, safe_serialization=True, max_shard_size="10GB")
    tokenizer.save_pretrained(dst)
    print("SAVED", dst)


if __name__ == "__main__":
    main()
