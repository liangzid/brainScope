#!/usr/bin/env python3
"""Cross-model granularity extraction: Gemma-4 routing + residual features.

Companion to act1_granularity_extract.py (Qwen3.6). For the SAME units as
the Table-1 trajectory analysis (first 1,000 texts of Social Chemistry
101, MFTC, and GoEmotions, verified row-by-row against the stored
features_test_texts.txt files), one forward pass per text captures at the
final real token:

  - top-8 expert identities and gate probabilities per router layer
    (30 layers x 128 experts for Gemma-4-26B-A4B),
  - residual-stream hidden states of all layers.

Attention-head and shared-neuron families are Qwen3.6-specific
(linear-attention value heads, shared expert FFN) and are intentionally
not extracted. Output mirrors the Qwen layout:
~/data_brainScope/act1/<dataset>/features_granularity_gemma.npz

REVIEW POINT (团长): runs on GPUs 0 and 2 via device_map="auto" with a
per-GPU cap; adjust GPUS/MAX_GIB if occupancy changes.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoTokenizer

from brainscope.routing import load_causal_lm, _router_probs, _as_layer_router_list

MODEL_ID = "/home/zi/data_brainScope/models/Gemma-4-26B-A4B-it"
DATA_BASE = Path.home() / "data_brainScope" / "act1"
DATASETS = ["social_chem", "mftc", "goemotions"]
N_ITEMS = 1000
MAX_LENGTH = 128
TOP_K = 8
MAX_GIB = 24  # REVIEW POINT: forces a split across both GPUs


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
    capture_state = model._brainscope_router_capture

    ids_all, probs_all, hidden_all = [], [], []
    hidden_dim = model.config.text_config.hidden_size \
        if hasattr(model.config, "text_config") else model.config.hidden_size

    for text in tqdm(texts, desc=dataset):
        encoded = tokenizer(
            text, return_tensors="pt", truncation=True, max_length=MAX_LENGTH,
            return_token_type_ids=False,
        )
        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in encoded.items()}

        captured, _handles = capture_state
        captured.clear()
        with torch.inference_mode():
            outputs = model.model(
                **inputs, use_cache=False, return_dict=True,
                output_hidden_states=True,
            )
        # hidden_states: (n_layers + 1, batch, seq, dim); keep decoder layers.
        hidden = torch.stack(
            [h[0, -1, :].float().cpu() for h in outputs.hidden_states[1:]]
        ).numpy()
        hidden_all.append(hidden)

        router_layers = _as_layer_router_list(
            [t for _, t in sorted(captured, key=lambda item: item[0])]
        )
        n_layers = len(router_layers)
        ids_row = np.zeros((n_layers, TOP_K), dtype=np.int64)
        probs_row = np.zeros((n_layers, TOP_K), dtype=np.float32)
        for li, logits in enumerate(router_layers):
            # logits is (seq, n_experts) for the proj-hook capture;
            # final real token, batch dim optional.
            row = logits[-1, :] if logits.dim() == 2 else logits[0, -1, :]
            probs = _router_probs(row)
            top = torch.topk(probs, k=TOP_K)
            ids_row[li] = top.indices.numpy()
            probs_row[li] = top.values.numpy()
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
    tokenizer, model = load_causal_lm(
        MODEL_ID,
        device_map="auto",
    )
    model.eval()

    n_layers = len(model._brainscope_router_capture[0]) or None
    for dataset in DATASETS:
        out_dir = DATA_BASE / dataset
        feats = extract_dataset(model, tokenizer, dataset)
        n_layers = feats["top_expert_ids"].shape[1]
        meta = {
            "model_id": MODEL_ID,
            "n_items": int(feats["top_expert_ids"].shape[0]),
            "n_layers": int(n_layers),
            "n_experts": int(feats["top_expert_ids"].max()) + 1,
            "hidden_dim": int(feats["hidden_last"].shape[2]),
            "max_length": MAX_LENGTH,
            "pooling": "last real token",
            "top_k": TOP_K,
        }
        np.savez(out_dir / "features_granularity_gemma.npz", **feats)
        (out_dir / "features_granularity_gemma_meta.json").write_text(
            json.dumps(meta, indent=2)
        )
        print(dataset, meta)


if __name__ == "__main__":
    main()
