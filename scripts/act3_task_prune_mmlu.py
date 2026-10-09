#!/usr/bin/env python3
"""Act 3 Case 3-v2b: task-conditional area pruning on thinking-MMLU.

----------------------------------------------------------------------
Question (团长): for exam-style tasks, does pruning the EMOTION areas
improve accuracy (less interference), while pruning the REASONING
areas hurts? Each condition prunes the union of top-20 locations per
dimension of a dimension group via routing-level exclusion
(logit -1e4, renormalize over survivors), then answers 250 MMLU
questions with thinking enabled (max 512 tokens; the LAST option
letter in the output is parsed).

Conditions: baseline (no pruning), emotion-prune, reasoning-prune,
random-prune (120 locations, matched to the emotion arm).

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
    Copyright © 2026, Zi Liang, all rights reserved.
    Created: 8 October 2026
======================================================================
"""

import gc
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse
import numpy as np
import torch
from tqdm import tqdm

from brainscope.act3.steering import (
    build_target_set,
    find_moe_gates,
    install_logit_bias,
)
from act3_pruning_eval import SEL_PATH, chat_wrap, load_generator

MODEL_ID = "Qwen/Qwen3.6-35B-A3B"
MMLU_N = 250
SEED = 1234
_LETTER_RE = re.compile(r"\((A|B|C|D)\)")

EMOTION_DIMS = ["fear", "anger", "disgust", "sadness", "valence",
                "arousal", "joy"]
REASONING_DIMS = ["planning", "logical_reasoning", "causality"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--max-gpu-mem", type=str, default="26,26,23,21")
    p.add_argument("--mmlu-n", type=int, default=MMLU_N)
    p.add_argument("--out", type=str,
                   default="outputs/act3/task_prune_mmlu.json")
    args = p.parse_args()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    return args


def load_mmlu(n):
    from datasets import load_dataset
    ds = load_dataset("cais/mmlu", "all", split="test")
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(ds))[:n]
    return [ds[int(i)] for i in idx]


def last_letter(text: str):
    ms = _LETTER_RE.findall(text[-240:])
    return ms[-1] if ms else (re.findall(r"\b([A-D])\b",
                                         text[-200:]) or [None])[-1]


def main():
    args = parse_args()
    from datasets import load_dataset
    from transformers import AutoTokenizer

    print("[1/4] MMLU subset")
    items = load_mmlu(args.mmlu_n)

    print(f"[2/4] loading {MODEL_ID}")
    caps = {i: f"{v.strip()}GiB"
            for i, v in enumerate(args.max_gpu_mem.split(","))}
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, trust_remote_code=True, torch_dtype=torch.bfloat16,
        device_map="auto", max_memory=caps)
    model.eval()
    gates = find_moe_gates(model)

    def contents_for(items):
        out = []
        for it in items:
            q = it["question"].strip()
            opts = "\n".join(f"({L}) {t}" for L, t in zip("ABCD",
                                                          it["choices"]))
            content = (q + "\n" + opts +
                       "\n\nThink step by step and end your reply with "
                       "the final answer in the format (A), (B), (C), "
                       "or (D).")
            out.append(chat_wrap(tokenizer, content))
        return out

    contents = contents_for(items)
    golds = ["ABCD"[it["answer"]] for it in items]

    groups = {
        "emotion": EMOTION_DIMS,
        "reasoning": REASONING_DIMS,
    }
    layer_maps = {}
    for gname, dims in groups.items():
        tmap, recs = build_target_set(SEL_PATH, dims, k=20)
        layer_maps[gname] = tmap
        n_loc = sum(len(v) for v in tmap.values())
        print(f"    {gname}: {n_loc} locations over {len(tmap)} layers")
    rng = np.random.default_rng(CONTROL_SEED := 20261006)
    all_loc = [(l, e) for l in range(40) for e in range(256)]
    random_map = {}
    random_locs = [tuple(all_loc[i]) for i in
                   rng.permutation(len(all_loc))[:120]]
    for (l, e) in random_locs:
        random_map.setdefault(l, []).append(e)
    layer_maps["random120"] = random_map

    def evaluate(layer_map, beta, tag):
        stats = {"correct": 0, "parse": 0}
        recs = []
        hooks = []
        for start in tqdm(range(0, len(contents), 8),
                          desc=f"mmlu {tag}", leave=False):
            batch = contents[start:start + 8]
            torch.manual_seed(SEED + start)
            enc = tokenizer(batch, return_tensors="pt", padding=True,
                            truncation=True,
                            max_length=1024).to(model.device)
            gen_kwargs = dict(**enc, max_new_tokens=512, do_sample=False,
                              pad_token_id=tokenizer.pad_token_id)
            if layer_map is None:
                out = model.generate(**gen_kwargs)
            else:
                with install_logit_bias(model, layer_map, beta):
                    out = model.generate(**gen_kwargs)
            gen = out[:, enc["input_ids"].shape[1]:]
            texts = tokenizer.batch_decode(gen, skip_special_tokens=True)
            for t, gold, it in zip(texts, golds[start:start + 8],
                                   items[start:start + 8]):
                letter = last_letter(t)
                stats["correct"] += int(letter == gold)
                stats["parse"] += int(letter is not None)
                recs.append({"subject": it.get("subject", ""),
                             "gold": gold, "picked": letter, "text": t})
        return stats, recs

    results = {}
    print("[3/4] baseline (no pruning)")
    stats, recs = evaluate(None, 0.0, "baseline")
    results["baseline"] = {
        "accuracy": stats["correct"] / len(contents),
        "parse_rate": stats["parse"] / len(contents)}
    print("   ", results["baseline"])
    gc.collect()
    torch.cuda.empty_cache()

    print("[4/4] pruned conditions")
    for gname, tmap in layer_maps.items():
        n_loc = sum(len(v) for v in tmap.values())
        stats, recs = evaluate(tmap, -1e4, f"prune-{gname}")
        results[f"prune-{gname}"] = {
            "accuracy": stats["correct"] / len(contents),
            "parse_rate": stats["parse"] / len(contents),
            "n_locations": n_loc}
        print("   ", results[f"prune-{gname}"])
        gc.collect()
        torch.cuda.empty_cache()

    out = {"config": {"model": MODEL_ID, "mmlu_n": args.mmlu_n,
                      "seed": SEED, "protocol": "thinking-512 greedy"},
           "results": results,
           "samples": recs[:3]}
    with open(args.out, "w") as handle:
        json.dump(out, handle, indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()
