#!/usr/bin/env python3
"""Single-pass extraction of head / neuron / routing features for the
granularity-justification experiment.

======================================================================
GRANULARITY EXTRACTION

1. For the first 1,000 texts of Social Chemistry 101, MFTC, and
   GoEmotions (the exact units of the Table 1 trajectory analysis), one
   forward pass per text captures, at the final real token:
     - per-head output norm for every layer (full-attention layers:
       16 heads; linear-attention GatedDeltaNet layers: 32 value
       heads), read at the input of the output projection so that the
       contribution magnitude, after attention output gating, is used;
     - per-head attention entropy of the final token, full-attention
       layers only (eager attention interface);
     - shared-expert FFN neuron activations, silu(gate(x)) * up(x) at
       the input of the shared expert down projection;
     - residual-stream hidden states of all 40 layers;
     - top-8 expert identities and gate probabilities (same-run copy
       of the routing telemetry, for self-consistency).
2. Text rows are verified to match the legacy features_test_texts.txt
   files row by row, so every condition is aligned with the stored
   Table 1 features.
3. Output: ~/data_brainScope/act1/<dataset>/features_granularity.npz
   plus features_granularity_meta.json.

Design pre-registered in
../paper_brainScope/records/Granularity-Justification.org

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
    Copyright © 2026, Zi Liang, all rights reserved.
    Created: 3 November 2026
======================================================================
"""

from __future__ import annotations

import argparse
import json
import sys
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from brainscope.act1.config import MODEL_ID, DTYPE, N_LAYERS, TOP_K, DATA_DIR  # noqa: E402
from brainscope.act1.datasets import (  # noqa: E402
    load_social_chem, load_mftc, load_goemotions,
)

N_ITEMS = 1000          # first 1,000 units per dataset, as in Table 1
BATCH_SIZE = 16
MAX_LENGTH = 128        # identical to the legacy act1 extraction
OUT_PREFIX = "features_granularity"

DATASET_LOADERS = {
    "social_chem": load_social_chem,
    "mftc": load_mftc,
    "goemotions": load_goemotions,
}

N_FULL_ATTN_HEADS = 16     # config.num_attention_heads, head_dim 256
N_LINEAR_V_HEADS = 32      # config.linear_num_value_heads, head_dim 128
SHARED_NEURONS = 512       # config.shared_expert_intermediate_size
HIDDEN_DIM = 2048
N_EXPERTS = 256


# ── Model loading ───────────────────────────────────────────────────


def load_granularity_model():
    """Load Qwen3.6-35B-A3B in eager attention mode for weight capture.

    Eager attention is required so that full-attention layers return
    softmax attention weights, which the head-entropy feature needs.
    The eager kernel of this architecture returns weights
    unconditionally, so no output_attentions flag is required.

    Returns:
        (tokenizer, model) tuple with model in eval mode.
    """
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs = dict(
        trust_remote_code=True,
        torch_dtype=getattr(torch, DTYPE),
        device_map="auto",
        attn_implementation="eager",
    )
    try:
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **load_kwargs)
    except TypeError:
        # transformers >= 5 renamed torch_dtype to dtype
        load_kwargs["dtype"] = load_kwargs.pop("torch_dtype")
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **load_kwargs)

    model.config.output_hidden_states = True
    model.config.output_router_logits = True
    tc = getattr(model.config, "text_config", model.config)
    tc.output_hidden_states = True
    tc.output_router_logits = True
    model.eval()
    return tokenizer, model


# ── Hook capture ────────────────────────────────────────────────────


def make_capture_scratch():
    """Create the shared scratch dict filled by the layer hooks."""
    return {
        # layer index -> (batch, seq, n_heads) head output norms
        "head_norm": {},
        # layer index -> (batch, n_heads, seq) attention entropy or None
        "head_entropy": {},
        # layer index -> (batch, seq, 512) shared-expert neuron acts
        "shared_neuron": {},
        # (batch, seq) of the current batch, for reshaping flat hooks
        "cur_shape": None,
    }


def register_capture_hooks(model, scratch, layer_types):
    """Register per-layer hooks for head, neuron capture.

    Three hook families, all writing into ``scratch``:
      1. forward-pre-hook on the token-mixer output projection
         (self_attn.o_proj or linear_attn.out_proj): input is the
         per-head concatenated output, (batch, seq, n_heads * head_dim);
         per-head L2 norms are stored per position.
      2. forward hook on full-attention self_attn modules: captures the
         returned softmax weights and stores per-head, per-position
         attention entropy.
      3. forward-pre-hook on mlp.shared_expert.down_proj: input is the
         (batch * seq, 512) neuron activation silu(gate(x)) * up(x).

    Returns:
        list of removable hook handles.
    """
    handles = []

    def _out_proj_pre_hook(module, args):
        x = args[0]
        layer = module._granularity_layer
        n_heads = module._granularity_n_heads
        if x.dim() == 2:
            b, s = scratch["cur_shape"]
            x = x.view(b, s, -1)
        bsz, seq, feats = x.shape
        norms = (
            x.view(bsz, seq, n_heads, feats // n_heads).float().pow(2).sum(-1).sqrt()
        )
        scratch["head_norm"][layer] = norms

    def _attn_forward_hook(module, args, output):
        layer = module._granularity_layer
        if isinstance(output, tuple) and output[1] is not None:
            w = output[1].float()  # (batch, heads, seq, seq)
            ent = -(w * w.clamp_min(1e-12).log()).sum(dim=-1)
            scratch["head_entropy"][layer] = ent  # (batch, heads, seq)
        else:
            scratch["head_entropy"][layer] = None

    def _shared_neuron_pre_hook(module, args):
        x = args[0]
        layer = module._granularity_layer
        # input is (batch * seq, 512), flattened by the MoE block
        scratch["shared_neuron"][layer] = x.detach()

    for i, layer_module in enumerate(model.model.layers):
        ltype = layer_types[i]
        if ltype == "full_attention":
            out_proj = layer_module.self_attn.o_proj
            n_heads = N_FULL_ATTN_HEADS
            attn_module = layer_module.self_attn
        else:
            out_proj = layer_module.linear_attn.out_proj
            n_heads = N_LINEAR_V_HEADS
            attn_module = None
        out_proj._granularity_layer = i
        out_proj._granularity_n_heads = n_heads
        handles.append(
            out_proj.register_forward_pre_hook(_out_proj_pre_hook)
        )
        if attn_module is not None:
            attn_module._granularity_layer = i
            handles.append(
                attn_module.register_forward_hook(_attn_forward_hook)
            )
        se_down = layer_module.mlp.shared_expert.down_proj
        se_down._granularity_layer = i
        handles.append(
            se_down.register_forward_pre_hook(_shared_neuron_pre_hook)
        )
    return handles


# ── Per-dataset extraction ──────────────────────────────────────────


def verify_text_alignment(ds_name: str, texts: list[str]) -> None:
    """Fail loudly if rows drift from the legacy Table 1 feature rows.

    The legacy per-line text file is a lossy serialization (embedded
    newlines split one text across lines), so the check compares
    whitespace-normalized concatenations of the leading rows, which is
    invariant to that artifact while still catching order or content
    drift.
    """
    legacy_path = DATA_DIR / ds_name / "features_test_texts.txt"
    if not legacy_path.exists():
        raise FileNotFoundError(f"missing legacy texts: {legacy_path}")
    normalize = lambda s: "".join(s.split())
    legacy = "".join(
        normalize(ln) for ln in open(legacy_path)
    )[: 20000 * 10]
    current = "".join(normalize(t) for t in texts)
    if not legacy.startswith(current) and not current.startswith(
        legacy[: len(current)]
    ):
        raise AssertionError(
            f"{ds_name}: normalized texts diverge from legacy features"
        )


@torch.inference_mode()
def extract_dataset(ds_name, model, tokenizer, scratch, layer_types,
                    n_items: int = N_ITEMS):
    """Run the hooked forward pass over the first texts of a dataset.

    Args:
        n_items: number of leading texts; N_ITEMS for the real run,
            smaller for smoke tests.

    Returns:
        dict of numpy arrays saved to the output npz.
    """
    ds = DATASET_LOADERS[ds_name]()
    texts = ds.texts[:n_items]
    verify_text_alignment(ds_name, texts)

    n = len(texts)
    head_norm = np.zeros((n, N_LAYERS, N_LINEAR_V_HEADS), dtype=np.float16)
    head_entropy = np.zeros((n, N_LAYERS, N_FULL_ATTN_HEADS), dtype=np.float16)
    shared_neuron = np.zeros((n, N_LAYERS, SHARED_NEURONS), dtype=np.float16)
    hidden_last = np.zeros((n, N_LAYERS, HIDDEN_DIM), dtype=np.float16)
    top_ids = np.zeros((n, N_LAYERS, TOP_K), dtype=np.int16)
    top_probs = np.zeros((n, N_LAYERS, TOP_K), dtype=np.float32)

    device = next(model.parameters()).device

    for start in tqdm(range(0, n, BATCH_SIZE), desc=f"extract {ds_name}"):
        batch_texts = texts[start:start + BATCH_SIZE]
        encoded = tokenizer(
            list(batch_texts),
            return_tensors="pt",
            truncation=True,
            max_length=MAX_LENGTH,
            padding=True,
            return_token_type_ids=False,
        )
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)
        b, s = input_ids.shape
        scratch["cur_shape"] = (b, s)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            output_router_logits=True,
            use_cache=False,
            return_dict=True,
        )

        lengths = attention_mask.sum(dim=1).tolist()

        for j in range(b):
            row = start + j
            length = int(lengths[j])
            last = length - 1

            for layer in range(N_LAYERS):
                # head norms: (b, s, H) -> last real token
                norms = scratch["head_norm"][layer]
                if norms is not None:
                    hn = norms[j, last].float().cpu().numpy()
                    head_norm[row, layer, :len(hn)] = hn

                # attention entropy: full-attention layers only
                ent = scratch["head_entropy"].get(layer, None)
                if ent is not None:
                    he = ent[j, :, last].float().cpu().numpy()
                    head_entropy[row, layer] = he

                # shared-expert neurons: (b*s, 512) flat
                sn = scratch["shared_neuron"][layer]
                sn = sn.view(b, s, SHARED_NEURONS)
                shared_neuron[row, layer] = (
                    sn[j, last].float().cpu().numpy()
                )

                # residual stream: hidden_states[layer + 1]
                hs = outputs.hidden_states[layer + 1]
                hidden_last[row, layer] = (
                    hs[j, last].float().cpu().numpy()
                )

                # routing: same-run copy, computed as in act1/features.py
                rl = outputs.router_logits[layer].float()
                rl = rl.view(b, s, -1)
                probs = torch.softmax(rl[j, last].cpu(), dim=-1)
                tv, ti = torch.topk(probs, k=min(TOP_K, len(probs)))
                top_ids[row, layer] = ti.numpy().astype(np.int16)
                top_probs[row, layer] = tv.numpy().astype(np.float32)

        # free scratch tensors of this batch
        scratch["head_norm"].clear()
        scratch["head_entropy"].clear()
        scratch["shared_neuron"].clear()

    return {
        "head_norm": head_norm,
        "head_entropy": head_entropy,
        "shared_neuron_act": shared_neuron,
        "hidden_last": hidden_last,
        "top_expert_ids": top_ids,
        "top_expert_probs": top_probs,
    }


# ── Main ────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Extract granularity-comparison features"
    )
    parser.add_argument("--datasets", default="all")
    parser.add_argument(
        "--limit", type=int, default=N_ITEMS,
        help="number of leading texts per dataset (smoke tests use less)",
    )
    parser.add_argument(
        "--suffix", default="",
        help="output filename suffix (e.g. _smoke) to avoid overwriting",
    )
    args = parser.parse_args()

    datasets = (
        list(DATASET_LOADERS) if args.datasets == "all"
        else args.datasets.split(",")
    )

    print(f"[granularity] loading {MODEL_ID} ...")
    tokenizer, model = load_granularity_model()

    cfg = getattr(model.config, "text_config", model.config)
    layer_types = list(cfg.layer_types)
    n_full = sum(1 for t in layer_types if t == "full_attention")
    n_linear = len(layer_types) - n_full
    print(
        f"[granularity] layers: {n_full} full-attention, "
        f"{n_linear} linear-attention"
    )

    scratch = make_capture_scratch()
    handles = register_capture_hooks(model, scratch, layer_types)

    for ds_name in datasets:
        arrays = extract_dataset(
            ds_name, model, tokenizer, scratch, layer_types, n_items=args.limit
        )
        out_dir = DATA_DIR / ds_name
        out_path = out_dir / f"{OUT_PREFIX}{args.suffix}.npz"
        np.savez(out_path, **arrays)
        meta = {
            "model_id": MODEL_ID,
            "n_items": int(arrays["head_norm"].shape[0]),
            "n_layers": N_LAYERS,
            "layer_types": layer_types,
            "n_full_attention_heads": N_FULL_ATTN_HEADS,
            "n_linear_value_heads": N_LINEAR_V_HEADS,
            "shared_neurons": SHARED_NEURONS,
            "hidden_dim": HIDDEN_DIM,
            "max_length": MAX_LENGTH,
            "pooling": "last real token",
            "attention_implementation": "eager",
        }
        with open(out_dir / f"{OUT_PREFIX}{args.suffix}_meta.json", "w") as f:
            json.dump(meta, f, indent=2)
        print(f"[granularity] saved {ds_name} -> {out_path}")

    for h in handles:
        h.remove()


if __name__ == "__main__":
    main()
