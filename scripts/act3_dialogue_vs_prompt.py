#!/usr/bin/env python3
"""Discriminating test: atlas dialogue knob vs a plain instruction.

======================================================================
WHY THIS RUN
----------------------------------------------------------------------
Case 3 already moves quoted-character density by amplifying the
dialogue area. That is not yet a real-world use until it beats, or
adds to, the obvious alternative: telling the model to write dialogue.
This script is the fewest-condition test of that claim.

Arms (same 100 story stems, paired seeds):
  baseline          no instruction, no bias
  prompt            "write substantial quoted dialogue", no bias
  atlas             no instruction, dialogue-area beta=+3
  prompt+atlas      instruction AND beta=+3
  control           no instruction, matched-neutral beta=+3

PRE-REGISTERED READ
----------------------------------------------------------------------
G1  atlas > baseline (CI excludes 0): replicate Case 3.
G2  atlas vs prompt: if prompt wins and the CI excludes 0, the
    dialogue area is not an application over prompting.
G3  prompt+atlas vs max(prompt, atlas): complementarity.
G4  atlas > control (specificity).

    REVIEW POINTS (团长)
----------------------------------------------------------------------
- instruction wording below (the only extra condition)
- N=100 is a go/no-go pilot, not the paper N
- metric is the same quoted-character ratio as Case 3

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
    Copyright (c) 2026, Zi Liang, all rights reserved.
    Created: 16 October 2026
======================================================================
"""

import gc
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch

from brainscope.act3.steering import (
    build_neutral_control_set,
    build_target_set,
)
from act3_dialogue_control import (
    CONTROL_SEED,
    MODEL_ID,
    SEED,
    SEL_PATH,
    TARGET_DIMS,
    chat_wrap,
    dialogue_fraction,
    load_generator,
    load_story_prompts,
    paired_boot,
    run_condition,
)

DIALOGUE_INSTRUCTION = (
    "Continue the following story. Put a large share of the "
    "continuation in quoted dialogue between the characters.\n\n"
    "Story:\n"
)


def parse_args():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--n-prompts", type=int, default=100)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--beta", type=float, default=3.0)
    p.add_argument("--max-new-tokens", type=int, default=150)
    p.add_argument("--out", type=str,
                   default="outputs/act3/dialogue_vs_prompt_pilot.json")
    p.add_argument("--max-gpu-mem", type=str, default="44,36,40")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.pilot:
        args.n_prompts = 100
    return args


def wrap_stories(tokenizer, stories, instruct):
    """Chat-wrap each stem, optionally with the dialogue instruction."""
    prefix = DIALOGUE_INSTRUCTION if instruct else ""
    return [chat_wrap(tokenizer, prefix + s) for s in stories]


def mean_and_delta(records, cond, base_name="baseline"):
    """Mean dialogue fraction and paired delta vs a reference condition."""
    by = {}
    for r in records:
        by.setdefault(r["condition"], {})[r["idx"]] = r
    vals = np.array([by[cond][i]["dialogue_fraction"]
                     for i in sorted(by[cond])])
    out = {"n": int(len(vals)), "mean": float(vals.mean()),
           "median": float(np.median(vals))}
    if cond != base_name and base_name in by:
        diff = np.array([
            by[cond][i]["dialogue_fraction"]
            - by[base_name][i]["dialogue_fraction"]
            for i in sorted(by[cond])
        ])
        out["delta_vs_" + base_name] = paired_boot(diff)
    return out


def decide_gates(summaries):
    """Apply the four pre-registered comparisons."""
    def beats(a, b, key):
        d = summaries[a].get(key)
        if d is None:
            return False
        return d["ci95_lo"] > 0

    return {
        "G1_atlas_over_baseline": beats("atlas", "baseline",
                                        "delta_vs_baseline"),
        "G2_prompt_over_atlas": (
            summaries["prompt"]["mean"] > summaries["atlas"]["mean"]
        ),
        "G3_combo_over_best_single": (
            summaries["prompt+atlas"]["mean"]
            > max(summaries["prompt"]["mean"], summaries["atlas"]["mean"])
        ),
        "G4_atlas_over_control": (
            summaries["atlas"]["mean"] > summaries["control"]["mean"]
        ),
    }


def main():
    args = parse_args()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    stories = load_story_prompts(args.n_prompts)
    target_map, target_records = build_target_set(
        SEL_PATH, TARGET_DIMS, k=args.k)
    control_map = build_neutral_control_set(
        SEL_PATH, target_map, TARGET_DIMS, seed=CONTROL_SEED)
    n_target = sum(len(v) for v in target_map.values())

    tokenizer, model = load_generator(args.max_gpu_mem)
    contents_plain = wrap_stories(tokenizer, stories, instruct=False)
    contents_instruct = wrap_stories(tokenizer, stories, instruct=True)

    # (name, prompt_texts, layer_map, beta)
    conditions = [
        ("baseline", contents_plain, target_map, 0.0),
        ("prompt", contents_instruct, target_map, 0.0),
        ("atlas", contents_plain, target_map, args.beta),
        ("prompt+atlas", contents_instruct, target_map, args.beta),
        ("control", contents_plain, control_map, args.beta),
    ]

    records = []
    telemetry = {}
    done = set()
    if args.resume and out_path.exists():
        prev = json.load(open(out_path))
        counts = {}
        for r in prev.get("records", []):
            counts[r["condition"]] = counts.get(r["condition"], 0) + 1
        done = {c for c, n in counts.items() if n == len(stories)}
        records = [r for r in prev.get("records", [])
                   if r["condition"] in done]
        telemetry = {c: t for c, t in prev.get("telemetry", {}).items()
                     if c in done}
        print("resuming", sorted(done))

    for name, contents, layer_map, beta in conditions:
        if name in done:
            print("skip", name)
            continue
        print("running", name)
        conts, tele = run_condition(
            model, tokenizer, contents, layer_map, beta,
            args.batch_size, args.max_new_tokens)
        telemetry[name] = tele
        for idx, text in enumerate(conts):
            records.append({
                "idx": idx, "condition": name, "continuation": text,
                "dialogue_fraction": dialogue_fraction(text),
            })
        payload = {
            "status": "partial",
            "config": {"model": MODEL_ID, "n": args.n_prompts,
                       "beta": args.beta, "instruction": DIALOGUE_INSTRUCTION,
                       "n_experts_target": n_target},
            "records": records, "telemetry": telemetry,
        }
        json.dump(payload, open(out_path, "w"), indent=1)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    names = [c[0] for c in conditions]
    summaries = {n: mean_and_delta(records, n) for n in names}
    # atlas vs prompt paired delta (same stems)
    by = {}
    for r in records:
        by.setdefault(r["condition"], {})[r["idx"]] = r
    ap = np.array([
        by["atlas"][i]["dialogue_fraction"]
        - by["prompt"][i]["dialogue_fraction"]
        for i in sorted(by["atlas"])
    ])
    summaries["atlas"]["delta_vs_prompt"] = paired_boot(ap)
    gates = decide_gates(summaries)

    payload = {
        "status": "complete",
        "config": {"model": MODEL_ID, "n": args.n_prompts,
                   "beta": args.beta, "instruction": DIALOGUE_INSTRUCTION,
                   "n_experts_target": n_target, "target_dims": TARGET_DIMS},
        "summaries": summaries,
        "gates": gates,
        "telemetry": telemetry,
        "records": records,
    }
    json.dump(payload, open(out_path, "w"), indent=1)
    print("saved", out_path)
    for n in names:
        s = summaries[n]
        print(f"{n:14s} mean={s['mean']:.4f} median={s['median']:.4f}")
    print("gates", gates)


if __name__ == "__main__":
    main()
