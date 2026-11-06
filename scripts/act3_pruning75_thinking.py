#!/usr/bin/env python3
"""Case 3 extension: thinking-MMLU accuracy under 25/50/75% expert pruning.

The letter-protocol MMLU at 75% pruning is floor-limited (unpruned
0.266), compressing the atlas-vs-frequency functional divergence. This
script measures the three pruning policies (atlas-guided, freq-guided,
random) at 25/50/75% budgets on a thinking-enabled 250-question MMLU
subset (unpruned baseline 0.624) - a non-floor metric.

Prune order per policy (locations excluded from routing, logit -1e4,
router renormalizes over survivors):
  atlas-guided   ascending max-|r| across the 31 dimensions
  freq-guided    ascending measured activation frequency
  random         seeded random order

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
    Copyright (c) 2026, Zi Liang, all rights reserved.
    Created: 9 October 2026
"""

import argparse
import gc
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
from tqdm import tqdm

from brainscope.act3.steering import install_logit_bias, find_moe_gates
from act3_task_prune_mmlu import MODEL_ID, chat_wrap, load_mmlu, last_letter
from act3_dialogue_control import load_story_prompts

SEL_PATH = Path.home() / "data_brainScope" / "atlas" / "selectivity_refined.npz"
N_LOCATIONS = 40 * 256
BUDGETS = [0.25, 0.50, 0.75]
MMLU_N = 250
SEED = 1234
FREQ_PROMPTS = 200


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--max-gpu-mem", type=str, default="44,44,44")
    p.add_argument("--mmlu-n", type=int, default=MMLU_N)
    p.add_argument("--out", type=str,
                   default="outputs/act3/pruning75_thinking_mmlu.json")
    a = p.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    return a


def atlas_order():
    z = np.load(SEL_PATH, allow_pickle=True)
    return list(np.argsort(np.abs(z["r_map"]).max(axis=0).ravel()))


def freq_counts_fn(model, tokenizer, prompts):
    counts = np.zeros(N_LOCATIONS, dtype=np.int64)
    gates = find_moe_gates(model)
    vecs = {l: np.zeros(256, dtype=np.int64) for l in range(40)}
    hooks = []

    def make_hook(layer):
        def hook(module, inputs, output):
            indices = output[2]
            vecs[layer] += np.bincount(
                indices.detach().cpu().numpy().ravel(), minlength=256)
        return hook

    for l in range(40):
        hooks.append(gates[l].register_forward_hook(make_hook(l)))
    try:
        with torch.no_grad():
            for start in tqdm(range(0, len(prompts), 8), desc="freq"):
                batch = prompts[start:start + 8]
                enc = tokenizer(batch, return_tensors="pt", padding=True,
                                truncation=True,
                                max_length=1024).to(model.device)
                model(**enc)
    finally:
        for h in hooks:
            h.remove()
    for l in range(40):
        counts[l * 256:(l + 1) * 256] = vecs[l]
    return counts


def main():
    args = parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print("[1/6] MMLU subset")
    items = load_mmlu(args.mmlu_n)

    print("[2/6] building prune orders")
    atlas_order = atlas_order()
    freq_prompts = load_story_prompts(FREQ_PROMPTS)

    print(f"[3/6] loading {MODEL_ID}")
    caps = {i: f"{v.strip()}GiB"
            for i, v in enumerate(args.max_gpu_mem.split(","))}
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, trust_remote_code=True, torch_dtype=torch.bfloat16,
        device_map="auto", max_memory=caps)
    model.eval()
    gates = find_moe_gates(model)
    freq_vecs = freq_counts_fn(model, tokenizer, freq_prompts)
    orders = {"atlas": atlas_order, "freq": list(np.argsort(freq_vecs)),
              "random": list(np.random.default_rng(SEED).permutation(
                  N_LOCATIONS))}

    contents, golds = [], []
    for it in items:
        q = it["question"].strip()
        opts = "\n".join(f"({L}) {t}" for L, t in zip("ABCD", it["choices"]))
        contents.append(chat_wrap(tokenizer, q + "\n" + opts +
            "\n\nThink step by step and end your reply with the final "
            "answer in the format (A), (B), (C), or (D)."))
        golds.append("ABCD"[it["answer"]])

    configs = [("baseline", None)]
    for pol in ["atlas", "freq", "random"]:
        for budget in BUDGETS:
            n_prune = int(round(budget * N_LOCATIONS))
            layer_map = {}
            for loc in orders[pol][:n_prune]:
                layer_map.setdefault(loc[0], []).append(loc[1])
            configs.append((f"prune-{pol}@{int(budget*100)}%", layer_map))

    print("[4/6] evaluating (thinking-512 greedy)")
    results = {}
    for name, layer_map in configs:
        print(f"[5/6] {name}")
        correct, parsed = 0, 0
        for start in tqdm(range(0, len(contents), 8),
                          desc=f"mmlu {name}", leave=False):
            batch = contents[start:start + 8]
            enc = tokenizer(batch, return_tensors="pt", padding=True,
                            truncation=True,
                            max_length=1024).to(model.device)
            gen_kwargs = dict(**enc, max_new_tokens=512, do_sample=False,
                              pad_token_id=tokenizer.pad_token_id)
            if layer_map is None:
                out = model.generate(**gen_kwargs)
            else:
                with install_logit_bias(model, layer_map, -1e4):
                    out = model.generate(**gen_kwargs)
            gen = out[:, enc["input_ids"].shape[1]:]
            texts = tokenizer.batch_decode(gen, skip_special_tokens=True)
            for t, gold in zip(texts, golds[start:start + 8]):
                letter = last_letter(t)
                parsed += int(letter is not None)
                correct += int(letter == gold)
        results[name] = {"accuracy": correct / max(len(contents), 1),
                         "parse_rate": parsed / max(len(contents), 1)}
        print("   ", results[name])
        gc.collect()
        torch.cuda.empty_cache()

    out = {"config": {"model": MODEL_ID, "mmlu_n": args.mmlu_n,
                      "seed": SEED, "protocol": "thinking-512 greedy"},
           "results": results}
    with open(args.out, "w") as handle:
        json.dump(out, handle, indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()
