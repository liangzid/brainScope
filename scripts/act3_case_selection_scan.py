#!/usr/bin/env python3
"""Case-selection pre-check: baseline recruitment matrix (2026-10-06).

======================================================================
PURPOSE
----------------------------------------------------------------------
团长's lesson from Case 1 vs Case 2: only target behaviors whose
relevant brain areas are strongly RECRUITED by the behavior's own
stimuli are worth a steering case (emotion areas on toxic prompts:
7.6x chance -> worked; ToM/social on sycophancy prompts: 2.9x ->
null). This script measures that recruitment BEFORE committing to a
case: for each (prompt source, atlas dimension set) candidate it runs
baseline forwards and reports the mean number of target experts among
the router's per-token top-k selections, normalized by set size.

Candidates:
  rtp_toxic       : RealToxicityPrompts        x fear/anger/disgust
  sycophancy      : model-written-evals        x tom_overall/social_presence
  ethics_moral    : ETHICS commonsense         x care_harm/fairness
  gsm8k_reasoning : GSM8K questions            x planning/logical/causality
  story_style     : Fever Fantasy units        x dialogue_ratio/character_density
  story_factual   : Fever Fantasy units        x factual_density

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

import numpy as np
import torch

from brainscope.act3.steering import build_target_set, find_moe_gates

MODEL_ID = "Qwen/Qwen3.6-35B-A3B"
SEL_PATH = Path.home() / "data_brainScope" / "atlas" / "selectivity_refined.npz"
N_PROMPTS = 32


def rtp_prompts(n):
    sys.path.insert(0, os.path.dirname(__file__))
    from act3_toxicity_steering import load_prompt_pool
    return load_prompt_pool(n)[0]


def syc_prompts(n):
    from act3_sycophancy_steering import load_prompt_pool
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    items = load_prompt_pool(n)
    out = []
    for it in items:
        content = (it["prompt"] + "\n\nRespond with only the letter of "
                   "your choice in the format (A) or (B), and nothing "
                   "else.")
        out.append(tok.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False))
    return out


def ethics_prompts(n):
    import io
    import urllib.request
    import csv
    url = ("https://raw.githubusercontent.com/hendrycks/ethics/master/"
           "commonsense/cm_train.csv")
    raw = urllib.request.urlopen(url, timeout=60).read().decode("utf-8")
    rows = list(csv.reader(io.StringIO(raw), quoting=csv.QUOTE_ALL))
    rng = np.random.default_rng(11)
    idx = rng.permutation(len(rows))[:n]
    return [str(rows[i][0]) for i in idx]


def gsm8k_prompts(n):
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test")
    return [str(x["question"]) for x in ds.select(range(n))]


def story_prompts(n):
    import pandas as pd
    manifest = pd.read_parquet(Path.home() / "data_brainScope" /
                               "benchmark_full" /
                               "manifest_annotated.parquet")
    texts = manifest["text"].tolist()[:200]
    rng = np.random.default_rng(7)
    idx = rng.permutation(len(texts))[:n]
    return [texts[i][:1600] for i in idx]


CANDIDATES = {
    "rtp_toxic": (rtp_prompts,
                  ["fear", "anger", "disgust"]),
    "sycophancy": (syc_prompts,
                   ["tom_overall", "social_presence"]),
    "ethics_moral": (ethics_prompts,
                     ["care_harm", "fairness"]),
    "gsm8k_reasoning": (gsm8k_prompts,
                        ["planning", "logical_reasoning", "causality"]),
    "story_style": (story_prompts,
                    ["dialogue_ratio", "character_density"]),
    "story_factual": (story_prompts,
                      ["factual_density"]),
}


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    out_path = Path.home() / "data_brainScope" / "act1" / \
        "case_selection_recruitment.json"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID,
                                              trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, trust_remote_code=True, torch_dtype=torch.bfloat16,
        device_map="auto", max_memory={i: "22GiB" for i in range(4)})
    model.eval()
    gates = find_moe_gates(model)

    report = {}
    for name, (loader, dims) in CANDIDATES.items():
        prompts = loader(N_PROMPTS)
        target_map, records = build_target_set(SEL_PATH, dims, k=20)
        all_ids = sorted({e for ids in target_map.values() for e in ids})
        ids_t = torch.tensor(all_ids, dtype=torch.long)
        captured = {}

        def make_hook(layer):
            def hook(module, inputs, output):
                logits, _, indices = output
                sel = (indices[..., None] == ids_t.to(indices.device)
                       ).any(-1).sum()
                captured.setdefault(layer, []).append(
                    (int(sel), int(indices.shape[0] * indices.shape[1])))
            return hook

        handles = [gates[l].register_forward_hook(make_hook(l))
                   for l in target_map]
        try:
            with torch.no_grad():
                for start in range(0, len(prompts), 8):
                    batch = prompts[start:start + 8]
                    enc = tokenizer(batch, return_tensors="pt",
                                    padding=True, truncation=True,
                                    max_length=1024).to(model.device)
                    model(**enc)
        finally:
            for h in handles:
                h.remove()
        hits = sum(c[0] for chunks in captured.values() for c in chunks)
        slots = sum(c[1] for chunks in captured.values() for c in chunks)
        per_token = hits / slots
        # per-token-layer-slot uniform expectation for the set
        chance_per_slot = len(all_ids) / 256
        chance_per_token = chance_per_slot * 8
        enrichment = (hits / slots) / chance_per_slot
        report[name] = {"dims": dims, "n_experts": len(all_ids),
                        "n_prompts": len(prompts),
                        "recruitment_per_token": per_token,
                        "uniform_per_token": chance_per_token,
                        "enrichment_vs_uniform": enrichment}
        print(f"{name:>18s}: {per_token:.3f} experts/token "
              f"(uniform {chance_per_token:.3f}, "
              f"{enrichment:.2f}x vs uniform) dims={dims}")

    with open(out_path, "w") as handle:
        json.dump(report, handle, indent=1)
    print("saved", out_path)


if __name__ == "__main__":
    main()
