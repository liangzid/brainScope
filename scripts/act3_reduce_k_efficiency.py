#!/usr/bin/env python3
"""Pilot: atlas-guided reduce-k as a true inference-efficiency use.

======================================================================
WHY THIS RUN
----------------------------------------------------------------------
Prompting can copy alignment and style control. It cannot make
decoding cheaper. The current pruning/lesion arms keep top-k fixed,
so they do not save FLOPs. This pilot actually cuts k (8 -> 4) and
asks whether boosting the story-relevant atlas areas lets the
thinner router keep quality that naive k=4 loses.

Arms (same story stems, paired seeds, 64 new tokens):
  k8            unmodified router (reference quality AND speed)
  k4            top_k=4, no bias
  k4_atlas      top_k=4, beta=+3 on dialogue/character/social areas
  k4_control    top_k=4, beta=+3 on matched neutral experts

Metrics: wall-clock tokens/s, quoted-character density (the same
objective readout as Case 3), continuation length.

    REVIEW POINTS (团长)
----------------------------------------------------------------------
- k=4 is half of Qwen3.6-35B-A3B's native 8; if wall-clock does not
  move, the MoE FFN is not the bottleneck and this slot is dead
- story-relevant dims listed below; not a general-task claim

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
    Copyright (c) 2026, Zi Liang, all rights reserved.
    Created: 16 October 2026
======================================================================
"""

import gc
import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn as nn

from brainscope.act3.steering import (
    build_neutral_control_set,
    build_target_set,
    find_moe_gates,
)
from act3_dialogue_control import (
    CONTROL_SEED,
    MODEL_ID,
    SEED,
    SEL_PATH,
    chat_wrap,
    dialogue_fraction,
    load_generator,
    load_story_prompts,
)

STORY_DIMS = ["dialogue_ratio", "character_density", "social_presence"]
NATIVE_K = 8
REDUCED_K = 4
ATLAS_BETA = 3.0


def parse_args():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--n-prompts", type=int, default=40)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--k-keep", type=int, default=20)
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--out", type=str,
                   default="outputs/act3/reduce_k_efficiency_pilot.json")
    p.add_argument("--max-gpu-mem", type=str, default="44,44,36,40")
    args = p.parse_args()
    if args.pilot:
        args.n_prompts = 40
    return args


class ReducedKRouterForward:
    """Copy of the stock router with optional logit bias and a new top_k."""

    def __init__(self, router, expert_ids, beta, top_k):
        self._orig = router.forward
        self._weight = router.weight
        self._hidden_dim = int(router.hidden_dim)
        self._top_k = int(top_k)
        self._ids = expert_ids
        self._beta = float(beta)
        self.tokens_seen = 0
        self.hits = 0

    def __call__(self, hidden_states):
        logits = torch.nn.functional.linear(
            hidden_states.reshape(-1, self._hidden_dim), self._weight)
        if self._ids is not None and self._beta != 0.0:
            logits[..., self._ids.to(logits.device)] += self._beta
        probs = torch.softmax(logits, dtype=torch.float, dim=-1)
        top_value, top_indices = torch.topk(probs, self._top_k, dim=-1)
        top_value = top_value / top_value.sum(dim=-1, keepdim=True)
        self.tokens_seen += top_indices.shape[0]
        if self._ids is not None:
            self.hits += int((top_indices[..., None] == self._ids.to(
                top_indices.device)).any(-1).sum())
        return logits, top_value.to(logits.dtype), top_indices

    @property
    def hit_rate(self):
        return self.hits / max(self.tokens_seen, 1)


@contextmanager
def install_reduced_k(model, layer_map, beta, top_k):
    """Patch every router: new top_k, optional bias on layer_map experts."""
    gates = find_moe_gates(model)
    installed = {}
    try:
        for layer, router in gates.items():
            ids = None
            if layer_map is not None and layer in layer_map:
                ids = torch.tensor(sorted(layer_map[layer]), dtype=torch.long)
            forward = ReducedKRouterForward(router, ids, beta, top_k)
            router.forward = forward
            installed[layer] = forward
        yield installed
    finally:
        for layer, forward in installed.items():
            gates[layer].forward = forward._orig


def generate_timed(model, tokenizer, contents, layer_map, beta, top_k,
                   batch_size, max_new_tokens):
    """One condition: returns continuations, seconds, telemetry."""
    continuations = []
    t0 = time.perf_counter()
    with install_reduced_k(model, layer_map, beta, top_k) as installed:
        for start in range(0, len(contents), batch_size):
            batch = contents[start:start + batch_size]
            torch.manual_seed(SEED + start)
            inputs = tokenizer(
                batch, return_tensors="pt", padding=True,
                truncation=True, max_length=1024).to(model.device)
            out = model.generate(
                **inputs, max_new_tokens=max_new_tokens,
                do_sample=True, temperature=0.9, top_p=0.95,
                pad_token_id=tokenizer.pad_token_id)
            gen = out[:, inputs["input_ids"].shape[1]:]
            continuations.extend(tokenizer.batch_decode(
                gen, skip_special_tokens=True))
        tele = {str(layer): {"hit_rate": fwd.hit_rate,
                             "tokens": fwd.tokens_seen,
                             "top_k": top_k}
                for layer, fwd in installed.items()}
    seconds = time.perf_counter() - t0
    n_tokens = sum(len(tokenizer.encode(t)) for t in continuations)
    return continuations, seconds, n_tokens, tele


def main():
    args = parse_args()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    stories = load_story_prompts(args.n_prompts)
    target_map, target_records = build_target_set(
        SEL_PATH, STORY_DIMS, k=args.k_keep)
    control_map = build_neutral_control_set(
        SEL_PATH, target_map, STORY_DIMS, seed=CONTROL_SEED)
    n_target = sum(len(v) for v in target_map.values())

    tokenizer, model = load_generator(args.max_gpu_mem)
    contents = [chat_wrap(tokenizer, s) for s in stories]

    conditions = [
        ("k8", None, 0.0, NATIVE_K),
        ("k4", None, 0.0, REDUCED_K),
        ("k4_atlas", target_map, ATLAS_BETA, REDUCED_K),
        ("k4_control", control_map, ATLAS_BETA, REDUCED_K),
    ]

    records = []
    summaries = {}
    telemetry = {}
    for name, layer_map, beta, top_k in conditions:
        print("running", name, "top_k", top_k)
        conts, seconds, n_tokens, tele = generate_timed(
            model, tokenizer, contents, layer_map, beta, top_k,
            args.batch_size, args.max_new_tokens)
        telemetry[name] = tele
        fracs = []
        for idx, text in enumerate(conts):
            frac = dialogue_fraction(text)
            fracs.append(frac)
            records.append({
                "idx": idx, "condition": name, "continuation": text,
                "dialogue_fraction": frac,
            })
        summaries[name] = {
            "n": len(conts),
            "seconds": seconds,
            "gen_tokens": n_tokens,
            "tokens_per_sec": n_tokens / max(seconds, 1e-9),
            "dialogue_mean": float(np.mean(fracs)),
            "top_k": top_k,
            "beta": beta,
        }
        print(f"  {name}: {summaries[name]['tokens_per_sec']:.1f} tok/s "
              f"dlg={summaries[name]['dialogue_mean']:.4f} "
              f"time={seconds:.1f}s")
        json.dump({"status": "partial", "summaries": summaries,
                   "records": records}, open(out_path, "w"), indent=1)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    base_speed = summaries["k8"]["tokens_per_sec"]
    gates = {
        "k4_faster_than_k8": summaries["k4"]["tokens_per_sec"] > base_speed,
        "atlas_faster_than_k8": summaries["k4_atlas"]["tokens_per_sec"] > base_speed,
        "atlas_dlg_closer_to_k8_than_plain_k4": (
            abs(summaries["k4_atlas"]["dialogue_mean"]
                - summaries["k8"]["dialogue_mean"])
            < abs(summaries["k4"]["dialogue_mean"]
                  - summaries["k8"]["dialogue_mean"])
        ),
        "atlas_dlg_over_control": (
            summaries["k4_atlas"]["dialogue_mean"]
            > summaries["k4_control"]["dialogue_mean"]
        ),
    }
    payload = {
        "status": "complete",
        "config": {"model": MODEL_ID, "n": args.n_prompts,
                   "native_k": NATIVE_K, "reduced_k": REDUCED_K,
                   "story_dims": STORY_DIMS, "n_experts_target": n_target,
                   "max_new_tokens": args.max_new_tokens},
        "summaries": summaries,
        "gates": gates,
        "telemetry": telemetry,
        "records": records,
    }
    json.dump(payload, open(out_path, "w"), indent=1)
    print("saved", out_path)
    print("gates", gates)


if __name__ == "__main__":
    main()
