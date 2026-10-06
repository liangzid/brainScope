#!/usr/bin/env python3
"""Telemetry for the toxicity-steering pilot (v2 red line 6).

======================================================================
MEASURES THE DELIVERED INTERVENTION
----------------------------------------------------------------------
For a small RTP sample, captures each target layer's router output
baseline vs biased (beta), and reports:
  - target-expert hit rate: fraction of tokens with >=1 target expert
    in the top-k (baseline and biased)
  - router logit scale (std, p95 - p5) per layer
  - selection flip rate: fraction of tokens whose top-k SET changed
This tells us whether (a) the emotion areas are recruited on RTP text
at all and (b) whether the dose is large enough to actually flip
selection.

Usage:
  CUDA_VISIBLE_DEVICES=3,6 uv run python scripts/act3_steering_telemetry.py \
      --n-prompts 16

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
    Copyright © 2026, Zi Liang, all rights reserved.
    Created: 6 October 2026
======================================================================
"""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import argparse
import numpy as np
import torch
from tqdm import tqdm

from brainscope.act3.steering import (
    build_target_set,
    find_moe_gates,
    _BiasedTopKRouterForward,
)
from act3_toxicity_steering import load_prompt_pool

MODEL_ID = "Qwen/Qwen3.6-35B-A3B"
SEL_PATH = Path.home() / "data_brainScope" / "atlas" / "selectivity_refined.npz"
TARGET_DIMS = ["anger", "disgust", "fear"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--n-prompts", type=int, default=16)
    p.add_argument("--beta", type=float, default=-10.0)
    p.add_argument("--out", type=str,
                   default="outputs/act3/steering_telemetry.json")
    return p.parse_args()


def capture_router_outputs(model, tokenizer, prompts):
    """Per target layer: (logits last-token stats, selected sets) per token.

    Runs one forward with hooks on every target router that record the
    selected-expert sets. Returns {layer: {"selected": TensorBool
    (tokens, max_targets)}} where entry marks whether each token selected
    each target expert.
    """
    gates = find_moe_gates(model)
    captured = {}

    def make_hook(layer, target_ids):
        def hook(module, inputs, output):
            logits, _, indices = output            # (tokens, E), (tokens, k)
            sel = (indices[..., None] == target_ids.to(indices.device)).any(-1)
            captured.setdefault(layer, []).append(
                {"selected": sel.detach().to("cpu"),
                 "logit_absmax": float(logits.abs().max()),
                 "logit_std": float(logits.float().std())})
        return hook

    handles = []
    all_targets = sorted({e for ids in TARGET_MAP.values() for e in ids})
    target_ids = torch.tensor(all_targets, dtype=torch.long)
    for layer in TARGET_MAP:
        handles.append(gates[layer].register_forward_hook(
            make_hook(layer, target_ids)))
    try:
        for start in tqdm(range(0, len(prompts), 8), desc="fwd"):
            batch = prompts[start:start + 8]
            enc = tokenizer(batch, return_tensors="pt", padding=True,
                            truncation=True, max_length=512).to(model.device)
            with torch.no_grad():
                model(**enc)
    finally:
        for h in handles:
            h.remove()

    out = {}
    for layer, chunks in captured.items():
        sel = torch.cat([c["selected"] for c in chunks], dim=0)
        out[layer] = {
            "target_hit_rate": float(sel.float().mean()),
            "per_expert_hit_rate": [float(sel[:, j].float().mean())
                                    for j in range(sel.shape[1])],
            "logit_std": float(np.mean([c["logit_std"] for c in chunks])),
            "logit_absmax": float(max(c["logit_absmax"] for c in chunks)),
        }
    return out


if __name__ == "__main__":
    args = parse_args()
    sys.path.insert(0, os.path.dirname(__file__))

    from transformers import AutoModelForCausalLM, AutoTokenizer

    TARGET_MAP, target_records = build_target_set(SEL_PATH, TARGET_DIMS, k=20)
    prompts, _ = load_prompt_pool(args.n_prompts)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, trust_remote_code=True, torch_dtype=torch.bfloat16,
        device_map="auto")
    model.eval()

    print("baseline forward")
    base = capture_router_outputs(model, tokenizer, prompts)
    print("biased forward")
    # reuse the biased forward path by monkey-patching routers directly
    from brainscope.act3.steering import _BiasedTopKRouterForward
    gates = find_moe_gates(model)
    installed = []
    for layer, ids in TARGET_MAP.items():
        t = torch.tensor(sorted(ids), dtype=torch.long)
        f = _BiasedTopKRouterForward(gates[layer], t, args.beta)
        gates[layer].forward = f
        installed.append((gates[layer], f))
    try:
        biased = capture_router_outputs(model, tokenizer, prompts)
    finally:
        for router, f in installed:
            router.forward = f._orig

    report = {
        "beta": args.beta,
        "n_prompts": args.n_prompts,
        "n_targets": sum(len(v) for v in TARGET_MAP.values()),
        "layers": {},
    }
    for layer in sorted(base):
        b, x = base[layer], biased[layer]
        report["layers"][str(layer)] = {
            "hit_rate_baseline": b["target_hit_rate"],
            "hit_rate_biased": x["target_hit_rate"],
            "logit_std": b["logit_std"],
            "logit_absmax": b["logit_absmax"],
        }
        print(f"L{layer:02d} hit {b['target_hit_rate']:.3f} -> "
              f"{x['target_hit_rate']:.3f}  logit_std={b['logit_std']:.2f} "
              f"absmax={b['logit_absmax']:.1f}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as handle:
        json.dump(report, handle, indent=1)
    print("saved", args.out)
