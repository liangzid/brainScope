"""Qwen forward pass + feature extraction for Act 1 probing.

======================================================================
FEATURES

1. Extracts per-layer hidden states and MoE routing metadata from
   Qwen3.6-35B-A3B for large-scale probing experiments.
2. Uses output_hidden_states + output_router_logits for single-pass
   extraction of both representation and routing signals.
3. Saves features incrementally to memmap-backed npz files for
   memory-efficient analysis.

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
    Copyright © 2026, Zi Liang, all rights reserved.
    Created: 20 July 2026
======================================================================
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig

from brainscope.act1.config import MODEL_ID, DTYPE, N_LAYERS, TOP_K, DATA_DIR


# ── Data structures ─────────────────────────────────────────────────


@dataclass
class Features:
    """Extracted features for a set of inputs."""
    hidden_states: np.ndarray       # (n_items, n_layers, hidden_dim)
    routing_entropy: np.ndarray     # (n_items, n_layers)
    routing_margin: np.ndarray      # (n_items, n_layers)
    top_expert_ids: np.ndarray      # (n_items, n_layers, top_k)
    top_expert_probs: np.ndarray    # (n_items, n_layers, top_k)
    n_items: int
    n_layers: int
    hidden_dim: int
    texts: list[str] | None = None


# ── Model loading ───────────────────────────────────────────────────


def load_model():
    """Load Qwen3.6-35B-A3B with bfloat16 and auto device mapping.

    Returns:
        (tokenizer, model) tuple.
    """
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    torch_dtype = getattr(torch, DTYPE)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        trust_remote_code=True,
        torch_dtype=torch_dtype,
        device_map="auto",
    )
    _set_output_flags(model.config)
    model.eval()
    return tokenizer, model


def _set_output_flags(config) -> None:
    """Set output flags on config and text_config if present."""
    config.output_hidden_states = True
    config.output_router_logits = True
    try:
        tc = config.get_text_config()
    except Exception:
        tc = getattr(config, "text_config", None)
    if tc is not None:
        tc.output_hidden_states = True
        tc.output_router_logits = True


# ── Feature extraction core ─────────────────────────────────────────


@torch.inference_mode()
def extract_features_batch(
    model,
    tokenizer,
    texts: list[str],
    *,
    pooling: str = "last",
    batch_size: int = 16,
    max_length: int = 128,
) -> Features:
    """Extract hidden states and routing metadata for a batch of texts.

    Args:
        model: Loaded Qwen model (eval mode).
        tokenizer: Tokenizer.
        texts: List of input texts.
        pooling: "last" (last non-pad token) or "mean" (mean over tokens).
        batch_size: Forward pass batch size.
        max_length: Max token length (truncates longer inputs).

    Returns:
        Features with hidden_states, routing entropy/margin/top experts.
    """
    hidden_dim = _resolve_hidden_dim(model)
    n_texts = len(texts)

    # Allocate output arrays
    hidden_states = np.zeros((n_texts, N_LAYERS, hidden_dim), dtype=np.float32)
    routing_entropy = np.zeros((n_texts, N_LAYERS), dtype=np.float32)
    routing_margin = np.zeros((n_texts, N_LAYERS), dtype=np.float32)
    top_expert_ids = np.zeros((n_texts, N_LAYERS, TOP_K), dtype=np.int16)
    top_expert_probs = np.zeros((n_texts, N_LAYERS, TOP_K), dtype=np.float32)

    for batch_start in tqdm(range(0, n_texts, batch_size), desc="extract"):
        batch_end = min(batch_start + batch_size, n_texts)
        batch_texts = texts[batch_start:batch_end]

        encoded = tokenizer(
            list(batch_texts),
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
            padding=True,
            return_token_type_ids=False,
        )
        device = next(model.parameters()).device
        encoded = {k: v.to(device) for k, v in encoded.items()}

        outputs = model(
            **encoded,
            output_hidden_states=True,
            output_router_logits=True,
            return_dict=True,
        )

        # hidden_states: tuple of (n_layers+1), each (batch, seq, hidden)
        hs_all = outputs.hidden_states
        # router_logits: list, each (batch*seq, n_experts) flattened
        rl_list = outputs.router_logits
        batch_sz = encoded["input_ids"].shape[0]
        max_seq = encoded["input_ids"].shape[1]

        for j, idx in enumerate(range(batch_start, batch_end)):
            actual_len = (encoded["attention_mask"][j] == 1).sum().item()

            for layer in range(N_LAYERS):
                # Hidden state: last-token or mean pooling
                layer_hs = hs_all[layer + 1][j]  # (seq, hidden)
                if pooling == "last":
                    h = layer_hs[actual_len - 1].float().cpu().numpy()
                else:
                    h = layer_hs[:actual_len].float().mean(dim=0).cpu().numpy()
                hidden_states[idx, layer] = h

                # Routing from last token
                if rl_list is not None and layer < len(rl_list):
                    rl_flat = rl_list[layer].float()  # (batch*seq, n_experts)
                    rl = rl_flat.reshape(batch_sz, max_seq, -1)
                    logits = rl[j, actual_len - 1].cpu()
                    probs = torch.softmax(logits, dim=-1)
                    routing_entropy[idx, layer] = _entropy(probs)
                    top_vals, top_ids = torch.topk(
                        probs, k=min(TOP_K, len(probs)))
                    routing_margin[idx, layer] = float(
                        top_vals[0] - top_vals[1]
                    ) if len(top_vals) > 1 else float(top_vals[0])
                    top_expert_ids[idx, layer, :len(top_ids)] = (
                        top_ids.numpy().astype(np.int16))
                    top_expert_probs[idx, layer, :len(top_vals)] = (
                        top_vals.numpy().astype(np.float32))

    return Features(
        hidden_states=hidden_states,
        routing_entropy=routing_entropy,
        routing_margin=routing_margin,
        top_expert_ids=top_expert_ids,
        top_expert_probs=top_expert_probs,
        n_items=n_texts,
        n_layers=N_LAYERS,
        hidden_dim=hidden_dim,
        texts=list(texts),
    )


def _resolve_hidden_dim(model) -> int:
    """Get hidden dimension from model config."""
    try:
        tc = model.config.get_text_config()
    except Exception:
        tc = getattr(model.config, "text_config", model.config)
    return getattr(tc, "hidden_size", 2048)


def _entropy(probs: torch.Tensor) -> float:
    """Shannon entropy of a probability distribution."""
    return float(-(probs * probs.clamp_min(1e-12).log()).sum().item())


# ── Incremental save/load ───────────────────────────────────────────


def save_features(features: Features, out_dir: str | Path,
                  prefix: str = "features") -> Path:
    """Save features to compressed npz + metadata json.

    For large datasets, hidden_states saved as float16 memmap.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Hidden states as memmap for large arrays
    hs_path = out / f"{prefix}_hidden.npy"
    fp = np.memmap(str(hs_path), dtype=np.float16, mode="w+",
                   shape=features.hidden_states.shape)
    fp[:] = features.hidden_states.astype(np.float16)
    fp.flush()

    # Routing data as compressed npz
    np.savez_compressed(
        out / f"{prefix}_routing.npz",
        routing_entropy=features.routing_entropy,
        routing_margin=features.routing_margin,
        top_expert_ids=features.top_expert_ids,
        top_expert_probs=features.top_expert_probs,
    )

    # Metadata
    meta = {
        "n_items": features.n_items,
        "n_layers": features.n_layers,
        "hidden_dim": features.hidden_dim,
        "model_id": MODEL_ID,
        "dtype": "float16",
    }
    with open(out / f"{prefix}_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    # Texts (optional)
    if features.texts:
        with open(out / f"{prefix}_texts.txt", "w") as f:
            for t in features.texts:
                f.write(t.replace("\n", " ") + "\n")

    return out


def load_features(features_dir: str | Path,
                  prefix: str = "features") -> Features:
    """Load saved features from disk."""
    d = Path(features_dir)

    with open(d / f"{prefix}_meta.json") as f:
        meta = json.load(f)

    # Load hidden states as memmap (read-only)
    hs_path = d / f"{prefix}_hidden.npy"
    hs = np.memmap(str(hs_path), dtype=np.float16, mode="r",
                   shape=(meta["n_items"], meta["n_layers"],
                          meta["hidden_dim"]))

    # Load routing data
    routing = np.load(d / f"{prefix}_routing.npz")

    # Load texts if present
    texts = None
    texts_path = d / f"{prefix}_texts.txt"
    if texts_path.exists():
        with open(texts_path) as f:
            texts = [line.rstrip("\n") for line in f]

    return Features(
        hidden_states=np.array(hs, dtype=np.float32),
        routing_entropy=routing["routing_entropy"],
        routing_margin=routing["routing_margin"],
        top_expert_ids=routing["top_expert_ids"],
        top_expert_probs=routing["top_expert_probs"],
        n_items=meta["n_items"],
        n_layers=meta["n_layers"],
        hidden_dim=meta["hidden_dim"],
        texts=texts,
    )


# ── Convenience: extract + save for a dataset ───────────────────────


def extract_and_save(
    texts: list[str],
    out_dir: str | Path,
    prefix: str = "features",
    *,
    batch_size: int = 16,
    max_length: int = 128,
    pooling: str = "last",
    limit: int | None = None,
    model=None,
    tokenizer=None,
) -> Features:
    """Extract features from texts and save to disk.

    Args:
        texts: Input texts.
        out_dir: Output directory.
        prefix: File prefix for saved features.
        batch_size: Forward pass batch size.
        max_length: Max token length.
        pooling: "last" or "mean".
        limit: If set, only process first N texts.
        model: Pre-loaded model (loads fresh if None).
        tokenizer: Pre-loaded tokenizer.

    Returns:
        Extracted Features.
    """
    if limit is not None:
        texts = texts[:limit]

    should_release = False
    if model is None or tokenizer is None:
        tokenizer, model = load_model()
        should_release = True

    try:
        features = extract_features_batch(
            model, tokenizer, texts,
            pooling=pooling, batch_size=batch_size, max_length=max_length,
        )
        save_features(features, out_dir, prefix=prefix)
    finally:
        if should_release:
            del model, tokenizer
            torch.cuda.empty_cache()

    return features
