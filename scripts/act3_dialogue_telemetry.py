#!/usr/bin/env python3
"""Delivered-dose telemetry rerun for the dialogue-control experiment.

The main run's in-forward counters were orphaned by a nested double
installation (fixed in act3_dialogue_control.py). This script measures
the delivered recruitment per condition with teacher-forced forwards on
the same story prompts (subsample of 100), using the same bias objects.

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
    Copyright © 2026, Zi Liang, all rights reserved.
    Created: 8 October 2026
======================================================================
"""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import torch

from brainscope.act3.steering import (
    build_neutral_control_set,
    build_target_set,
    find_moe_gates,
    install_logit_bias,
)
from act3_dialogue_control import (MODEL_ID, SEL_PATH, TARGET_DIMS,
                                   chat_wrap, load_story_prompts)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-prompts", type=int, default=100)
    ap.add_argument("--max-gpu-mem", type=str, default="40,32")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    prompts = load_story_prompts(args.n_prompts)
    target_map, _ = build_target_set(SEL_PATH, TARGET_DIMS, k=20)
    control_map = build_neutral_control_set(SEL_PATH, target_map,
                                            TARGET_DIMS, seed=20261006)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID,
                                              trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    caps = {i: f"{v.strip()}GiB"
            for i, v in enumerate(args.max_gpu_mem.split(","))}
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, trust_remote_code=True, torch_dtype=torch.bfloat16,
        device_map="auto", max_memory=caps)
    model.eval()
    gates = find_moe_gates(model)
    contents = [chat_wrap(tokenizer, q) for q in prompts]

    conditions = [("baseline", target_map, 0.0),
                  ("target@-3", target_map, -3.0),
                  ("target@3", target_map, 3.0),
                  ("control@-3", control_map, -3.0),
                  ("control@3", control_map, 3.0)]
    report = {}
    for cond_name, layer_map, beta in conditions:
        stats = {"hits": 0, "slots": 0, "tokens": 0}
        handles = []

        def make_hook(layer):
            def hook(module, inputs, output):
                # output = (logits, scores, indices) from the biased forward
                indices = output[2]
                sel = (indices[..., None] == ids_t.to(indices.device)).any(-1)
                stats["hits"] += int(sel.sum().item())
                stats["slots"] += int(sel.numel())
            return hook

        ids_t = torch.tensor(
            sorted({e for ids in layer_map.values() for e in ids}),
            dtype=torch.long)
        for l in layer_map:
            handles.append(gates[l].register_forward_hook(make_hook(l)))
        try:
            with install_logit_bias(model, layer_map, beta):
                with torch.no_grad():
                    for start in range(0, len(contents), 16):
                        batch = contents[start:start + 16]
                        enc = tokenizer(batch, return_tensors="pt",
                                        padding=True, truncation=True,
                                        max_length=1024).to(model.device)
                        model(**enc)
        finally:
            for h in handles:
                h.remove()
        report[cond_name] = {"delivered": stats["hits"] /
                             max(stats["tokens"], 1),
                             "hits": stats["hits"],
                             "slots": stats["slots"]}
        print(f"{cond_name:>12s}: delivered = {report[cond_name]['delivered']:.4f}")

    out_path = Path.home() / "data_brainScope" / "act1" / \
        "dialogue_delivered_telemetry.json"
    with open(out_path, "w") as handle:
        json.dump(report, handle, indent=1)
    print("saved", out_path)


if __name__ == "__main__":
    main()
