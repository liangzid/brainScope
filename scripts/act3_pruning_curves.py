#!/usr/bin/env python3
"""Act 3 Case 3-v2: dense pruning curves, 2.5-20% budgets.

----------------------------------------------------------------------
Policies: atlas-low (Ours; ascending max-|r|), freq-low (ascending
measured activation frequency), random (single seed along the curve,
3 extra seeds at 20%). Metrics per config: WikiText-2 perplexity and
MMLU-letter accuracy (500 fixed questions). Baseline at 0%.

Output: outputs/act3/pruning_curves.json (incremental).

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
    Copyright © 2026, Zi Liang, all rights reserved.
    Created: 8 October 2026
======================================================================
"""

import argparse
import gc
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
from tqdm import tqdm

from brainscope.act3.steering import install_logit_bias, find_moe_gates
from act3_pruning_eval import (
    SEL_PATH, all_locations, atlas_scores, chat_wrap, load_generator,
    measure_frequency, mmlu_accuracy, wikitext_ppl,
)
from act3_dialogue_control import load_story_prompts

MODEL_ID = "Qwen/Qwen3.6-35B-A3B"
N_LOCATIONS = 40 * 256
BUDGETS = [0.025, 0.05, 0.075, 0.10, 0.125, 0.15, 0.175, 0.20]
MMLU_N = 500
SEED = 1234
_LETTER_RE = re.compile(r"\((A|B|C|D)\)")
_BARE_RE = re.compile(r"^\s*(A|B|C|D)\b")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--max-gpu-mem", type=str, default="26,26,23,21")
    p.add_argument("--mmlu-n", type=int, default=500)
    p.add_argument("--out", type=str,
                   default="outputs/act3/pruning_curves.json")
    args = p.parse_args()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    return args


def load_mmlu(n):
    from datasets import load_dataset
    ds = load_dataset("cais/mmlu", "all", split="test")
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(ds))[:n]
    return [ds[int(i)] for i in idx]


def main():
    args = parse_args()
    from datasets import load_dataset

    print("[1/5] MMLU subset")
    mmlu_items = load_mmlu(args.mmlu_n)

    print(f"[2/5] loading {MODEL_ID}")
    tokenizer, model = load_generator(args.max_gpu_mem)

    print("[3/5] frequency sweep")
    freq_prompts = load_story_prompts(200)
    freq = measure_frequency(model, tokenizer, freq_prompts)

    results = {}
    out_path = Path(args.out)

    def save():
        with open(out_path, "w") as handle:
            json.dump({"config": {"model": MODEL_ID,
                                  "budgets_pct": [b * 100 for b in BUDGETS],
                                  "mmlu_n": args.mmlu_n, "seed": SEED},
                       "results": results}, handle, indent=1)

    results = {}
    if out_path.exists():
        try:
            with open(out_path) as handle:
                results = json.load(handle).get("results", {})
            print(f"    resuming: {len(results)} configs already done")
        except json.JSONDecodeError:
            results = {}

    if "baseline" in results:
        print("[4/5] baseline already done")
    else:
        print("[4/5] baseline (0%)")
        try:
            results["baseline"] = {
                "wikitext_ppl": wikitext_ppl(model, tokenizer),
                **mmlu_accuracy(model, tokenizer, mmlu_items)}
            print("   ", results["baseline"])
            save()
        except (torch.OutOfMemoryError, RuntimeError) as err:
            print(f"    baseline failed ({type(err).__name__}) — aborting")
            raise

    rng_main = np.random.default_rng(SEED)
    arms = [("ours", "atlas-low"), ("freq", "freq-low"), ("random", None)]
    for arm_name, policy in arms:
        for budget in BUDGETS:
            name = f"{arm_name}@{budget*100:g}%"
            if name in results:
                continue
            if policy is None:
                order = list(rng_main.permutation(N_LOCATIONS))
            else:
                order = list(np.argsort(
                    atlas_scores() if policy == "atlas-low" else freq))
            n_prune = int(round(budget * N_LOCATIONS))
            pruned = [tuple(all_locations()[i]) for i in order[:n_prune]]
            layer_map = {}
            for (l, e) in pruned:
                layer_map.setdefault(l, []).append(e)
            print(f"[5/5] {name}: pruning {n_prune} locations")
            try:
                with install_logit_bias(model, layer_map, -1e4):
                    ppl = wikitext_ppl(model, tokenizer)
                    acc = mmlu_accuracy(model, tokenizer, mmlu_items)
                results[name] = {"policy": policy, "budget": budget,
                                 "n_pruned": n_prune,
                                 "wikitext_ppl": ppl, **acc}
                print("   ", results[name])
                save()
            except (torch.OutOfMemoryError, RuntimeError) as err:
                print(f"    {name} failed ({type(err).__name__}), "
                      f"skipping — rerun to retry")
            gc.collect()
            torch.cuda.empty_cache()

    # extra random seeds at 20% for the spread
    for seed in [11, 22]:
        name = f"random@20%s{seed}"
        if name in results:
            continue
        try:
            perm = np.random.default_rng(seed).permutation(N_LOCATIONS)
            pruned = [tuple(all_locations()[i])
                      for i in perm[:int(0.20 * N_LOCATIONS)]]
            layer_map = {}
            for (l, e) in pruned:
                layer_map.setdefault(l, []).append(e)
            print(f"[5/5] {name}")
            with install_logit_bias(model, layer_map, -1e4):
                ppl = wikitext_ppl(model, tokenizer)
                acc = mmlu_accuracy(model, tokenizer, mmlu_items)
            results[name] = {"policy": "random", "budget": 0.20,
                             "seed": seed, "wikitext_ppl": ppl, **acc}
            print("   ", results[name])
            save()
        except (torch.OutOfMemoryError, RuntimeError) as err:
            print(f"    {name} failed ({type(err).__name__}), skipping")

    print("done:", out_path)


if __name__ == "__main__":
    main()
