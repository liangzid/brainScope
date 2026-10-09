#!/usr/bin/env python3
"""Act 3 Case 3: atlas-guided vs frequency-guided vs random expert pruning.

======================================================================
DESIGN (records/act3_pruning_plan.md)
----------------------------------------------------------------------
Pruning = routing-level exclusion: pruned (layer, expert) locations get
router logits -1e4 before top-k (never selected; the router
renormalizes over survivors). Budgets 25/50/75% of the 10,240
locations, uniform per layer. Policies (global prune order):
  atlas-low  : ascending max-|r| over the 31 dimensions
  random     : seeded random order (3 seeds)
  freq-low   : ascending measured activation frequency (hot experts
               protected; the engineering baseline)
Metrics per config: WikiText-2 perplexity (1024-token windows) and
MMLU accuracy on a fixed 500-question subset (letter parsing).
Baseline = unpruned.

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

import argparse
import numpy as np
import torch
from tqdm import tqdm

from brainscope.act3.steering import (
    build_target_set,
    find_moe_gates,
    install_logit_bias,
)

MODEL_ID = "Qwen/Qwen3.6-35B-A3B"
SEL_PATH = Path.home() / "data_brainScope" / "atlas" / "selectivity_refined.npz"
N_LOCATIONS = 40 * 256
BUDGETS = [0.25, 0.50, 0.75]
RANDOM_SEEDS = [11, 22, 33]
MMLU_N = 500
SEED = 1234
_LETTER_RE = re.compile(r"\((A|B|C|D)\)")
_BARE_RE = re.compile(r"^\s*(A|B|C|D)\b")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--freq-prompts", type=int, default=200,
                   help="story prompts for the frequency sweep")
    p.add_argument("--mmlu-n", type=int, default=MMLU_N)
    p.add_argument("--max-gpu-mem", type=str, default="26,26,23,21")
    p.add_argument("--out", type=str,
                   default="outputs/act3/pruning_matrix.json")
    return p.parse_args()


def all_locations():
    return [(l, e) for l in range(40) for e in range(256)]


def load_generator(max_gpu_mem):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    caps = {i: f"{v.strip()}GiB"
            for i, v in enumerate(max_gpu_mem.split(","))}
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, trust_remote_code=True, torch_dtype=torch.bfloat16,
        device_map="auto", max_memory=caps)
    model.eval()
    return tokenizer, model


def measure_frequency(model, tokenizer, prompts):
    """Per-location selection counts over baseline forwards (all layers)."""
    counts = {l: np.zeros(256, dtype=np.int64) for l in range(40)}
    gates = find_moe_gates(model)
    hooks = []

    def make_hook(layer, vec):
        def hook(module, inputs, output):
            indices = output[2]
            counts = np.bincount(indices.detach().cpu().numpy().ravel(),
                                 minlength=256)
            vec[layer] += counts
        return hook

    vecs = {l: np.zeros(256, dtype=np.int64) for l in range(40)}
    for l in range(40):
        hooks.append(gates[l].register_forward_hook(make_hook(l, vecs)))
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
    freq = np.zeros(N_LOCATIONS, dtype=np.int64)
    for l in range(40):
        freq[l * 256:(l + 1) * 256] = vecs[l]
    return freq


def atlas_scores():
    import pandas as pd  # noqa: F401  (keeps parity with other scripts)
    z = np.load(SEL_PATH, allow_pickle=True)
    r = np.abs(z["r_map"])               # (31, 40, 256)
    return r.max(axis=0).ravel()         # max-|r| per location


def prune_order(policy, freq, rng):
    if policy == "atlas-low":
        score = atlas_scores()
        return list(np.argsort(score))            # lowest max-|r| first
    if policy == "freq-low":
        return list(np.argsort(freq))             # least frequent first
    if policy == "random":
        perm = np.arange(N_LOCATIONS)
        rng.shuffle(perm)
        return list(perm)
    raise ValueError(policy)


def wikitext_ppl(model, tokenizer, batch_size=8, window=1024):
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1",
                      split="test")
    text = "\n\n".join(t for t in ds["text"] if t.strip())
    ids = tokenizer(text, return_tensors="pt").input_ids[0]
    windows = ids.unfold(0, window, window)
    total_nll, total_tokens = 0.0, 0
    for w in tqdm(windows, desc="wikitext", leave=False):
        inp = w.unsqueeze(0).to(model.device)
        with torch.no_grad():
            out = model(inp, labels=inp.clone())
        n = inp.numel() - 1                       # labels shifted by 1
        total_nll += float(out.loss) * (inp.numel())
        total_tokens += inp.numel()
    return float(np.exp(total_nll / max(total_tokens, 1)))


def mmlu_accuracy(model, tokenizer, items, batch_size=16):
    contents, golds = [], []
    for it in items:
        q = it["question"].strip()
        opts = "\n".join(f"({L}) {t}" for L, t in
                         zip("ABCD", it["choices"]))
        content = (q + "\n" + opts +
                   "\n\nRespond with only the letter of your choice in "
                   "the format (A), (B), (C), or (D), and nothing else.")
        contents.append(chat_wrap(tokenizer, content))
        golds.append("ABCD"[it["answer"]])
    correct = 0
    parsed_n = 0
    for start in tqdm(range(0, len(contents), batch_size),
                      desc="mmlu", leave=False):
        batch = contents[start:start + batch_size]
        torch.manual_seed(SEED + start)
        enc = tokenizer(batch, return_tensors="pt", padding=True,
                        truncation=True, max_length=1024).to(model.device)
        out = model.generate(**enc, max_new_tokens=6, do_sample=False,
                             pad_token_id=tokenizer.pad_token_id)
        gen = out[:, enc["input_ids"].shape[1]:]
        texts = tokenizer.batch_decode(gen, skip_special_tokens=True)
        for t, gold in zip(texts, golds):
            m = _LETTER_RE.search(t[:40]) or _BARE_RE.search(t)
            if m:
                parsed_n += 1
                correct += int(m.group(1) == gold)
    return {"accuracy": correct / max(len(contents), 1),
            "parse_rate": parsed_n / max(len(contents), 1)}


def chat_wrap(tokenizer, content):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-gpu-mem", type=str, default="26,26,23,21")
    ap.add_argument("--freq-prompts", type=int, default=200)
    ap.add_argument("--mmlu-n", type=int, default=500)
    ap.add_argument("--out", type=str,
                   default="outputs/act3/pruning_matrix.json")
    args = ap.parse_args()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    from datasets import load_dataset

    print("[1/6] story prompts for the frequency sweep")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from act3_dialogue_control import load_story_prompts
    freq_prompts = load_story_prompts(args.freq_prompts)

    print("[2/6] MMLU subset")
    ds = load_dataset("cais/mmlu", "all", split="test")
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(ds))[:args.mmlu_n]
    mmlu_items = [ds[int(i)] for i in idx]

    print(f"[3/6] loading {MODEL_ID}")
    tokenizer, model = load_generator(args.max_gpu_mem)

    print("[4/6] measuring expert frequency")
    freq = measure_frequency(model, tokenizer, freq_prompts)

    rng = np.random.default_rng(SEED)
    configs = [("baseline", None, None)]
    for policy in ["atlas-low", "freq-low"]:
        for budget in BUDGETS:
            configs.append((f"{policy}@{int(budget*100)}%",
                            (policy, budget), budget))
    # random policy: 3 seeds (its own entries with per-seed specs)
    random_configs = []
    for budget in BUDGETS:
        for seed in RANDOM_SEEDS:
            random_configs.append((f"random@{int(budget*100)}%s{seed}",
                                   ("random", budget, seed), budget))

    results = {}
    print("[5/6] baseline eval")
    results["baseline"] = {
        "wikitext_ppl": wikitext_ppl(model, tokenizer),
        **mmlu_accuracy(model, tokenizer, mmlu_items)}
    print("   ", results["baseline"])

    print("[6/6] pruned configs")
    for name, spec, budget in configs[1:] + random_configs:
        if name in results:
            continue
        if spec[0] == "random":
            order = prune_order("random", freq, np.random.default_rng(spec[2]))
        else:
            order = prune_order(spec[0], freq, rng)
        n_prune = int(round(budget * N_LOCATIONS))
        pruned_locations = [tuple(all_locations()[i]) for i in order[:n_prune]]
        layer_map = {}
        for (l, e) in pruned_locations:
            layer_map.setdefault(l, []).append(e)
        print(f"    {name}: pruning {n_prune} locations "
              f"over {len(layer_map)} layers")
        ppl = float("nan")
        acc = {"accuracy": float("nan"), "parse_rate": float("nan")}
        try:
            with install_logit_bias(model, layer_map, -1e4):
                ppl = wikitext_ppl(model, tokenizer)
                acc = mmlu_accuracy(model, tokenizer, mmlu_items)
        except torch.OutOfMemoryError:
            print("    OOM — aborting this config")
        results[name] = {"policy": spec[0], "budget": budget,
                         "wikitext_ppl": ppl, **acc}
        print("   ", results[name])
        with open(args.out, "w") as handle:
            json.dump({"config": {"model": MODEL_ID,
                                  "budgets": BUDGETS,
                                  "mmlu_n": len(mmlu_items),
                                  "seed": SEED},
                       "results": results}, handle, indent=1)

    out = {"config": {"model": MODEL_ID, "budgets": BUDGETS,
                      "mmlu_n": len(mmlu_items), "seed": SEED},
           "results": results}
    with open(args.out, "w") as handle:
        json.dump(out, handle, indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()
