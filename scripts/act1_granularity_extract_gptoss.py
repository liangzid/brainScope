#!/usr/bin/env python3
"""Cross-model granularity extraction: gpt-oss-20b routing + residual features.

Sibling of act1_granularity_extract_gemma.py, for the SAME Table-1 units
(first 1,000 texts of Social Chemistry 101, MFTC, GoEmotions, verified
against features_test_texts.txt). Captures at the final real token:

  - top-k expert identities and gate probabilities per router layer
    (24 layers x 32 experts, top-4 for gpt-oss-20b),
  - residual-stream hidden states of all layers.

gpt-oss cannot be loaded with device_map="auto" on this machine (CUDA
illegal memory access, same failure as gpt-oss-120b MXFP4), so the model
is loaded on CPU and dispatched with accelerate, mirroring
act2_extract_gptoss_benchmark.py. Router logits come from the native
output_router_logits output rather than capture hooks.

Output: ~/data_brainScope/act1/<dataset>/features_granularity_gptoss.npz

REVIEW POINT (团长): GPUS/MAX_GIB below; adjust if occupancy changes.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from accelerate import dispatch_model, infer_auto_device_map
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from brainscope.routing import _router_probs, _as_layer_router_list

MODEL_ID = "/home/zi/data_brainScope/models/gpt-oss-20b"
DATA_BASE = Path.home() / "data_brainScope" / "act1"
DATASETS = ["social_chem", "mftc", "goemotions"]
N_ITEMS = 1000
MAX_LENGTH = 128
GPUS = [1, 4]
MAX_GIB = 28


def read_aligned_texts(dataset: str) -> list[str]:
    """Read the exact Table-1 unit list from the stored verification file."""
    path = DATA_BASE / dataset / "features_test_texts.txt"
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) < N_ITEMS:
        raise SystemExit(f"{path}: expected >= {N_ITEMS} rows, found {len(lines)}")
    return lines[:N_ITEMS]


def extract_dataset(model, tokenizer, dataset: str) -> dict[str, np.ndarray]:
    """Final-token routing + hidden-state features for one dataset."""
    texts = read_aligned_texts(dataset)
    ids_all, probs_all, hidden_all = [], [], []
    top_k = int(model.config.num_experts_per_tok or 4)

    for text in tqdm(texts, desc=dataset):
        encoded = tokenizer(
            text, return_tensors="pt", truncation=True, max_length=MAX_LENGTH,
            return_token_type_ids=False,
        )
        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in encoded.items()}
        with torch.inference_mode():
            outputs = model(
                **inputs, use_cache=False, return_dict=True,
                output_hidden_states=True, output_router_logits=True,
            )
        hidden = torch.stack(
            [h[0, -1, :].float().cpu() for h in outputs.hidden_states[1:]]
        ).numpy()
        hidden_all.append(hidden)

        router_layers = _as_layer_router_list(outputs.router_logits)
        n_layers = len(router_layers)
        ids_row = np.zeros((n_layers, top_k), dtype=np.int64)
        probs_row = np.zeros((n_layers, top_k), dtype=np.float32)
        for li, logits in enumerate(router_layers):
            # logits is (batch, seq, n_experts) for gpt-oss output stacking.
            row = logits[-1, :] if logits.dim() == 2 else logits[0, -1, :]
            probs = _router_probs(row.float().cpu())
            top = torch.topk(probs, k=min(top_k, probs.shape[-1]))
            ids_row[li, :len(top.indices)] = top.indices.numpy()
            probs_row[li, :len(top.values)] = top.values.numpy()
        ids_all.append(ids_row)
        probs_all.append(probs_row)

    return {
        "top_expert_ids": np.stack(ids_all),
        "top_expert_probs": np.stack(probs_all),
        "hidden_last": np.stack(hidden_all),
    }


def main() -> None:
    import os
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, device_map="cpu",
        low_cpu_mem_usage=False, attn_implementation="eager",
    )
    max_memory = {i: f"{MAX_GIB}GiB" for i in GPUS}
    device_map = infer_auto_device_map(
        model, max_memory=max_memory,
        no_split_module_classes=["GptOssDecoderLayer"],
    )
    dispatch_model(model, device_map=device_map)
    model.eval()
    print("Dispatched to GPUs", GPUS)

    for dataset in DATASETS:
        out_dir = DATA_BASE / dataset
        feats = extract_dataset(model, tokenizer, dataset)
        meta = {
            "model_id": MODEL_ID,
            "n_items": int(feats["top_expert_ids"].shape[0]),
            "n_layers": int(feats["top_expert_ids"].shape[1]),
            "n_experts": int(feats["top_expert_ids"].max()) + 1,
            "hidden_dim": int(feats["hidden_last"].shape[2]),
            "max_length": MAX_LENGTH,
            "pooling": "last real token",
            "top_k": int(feats["top_expert_ids"].shape[2]),
        }
        np.savez(out_dir / "features_granularity_gptoss.npz", **feats)
        (out_dir / "features_granularity_gptoss_meta.json").write_text(
            json.dumps(meta, indent=2))
        print(dataset, meta)


if __name__ == "__main__":
    main()
