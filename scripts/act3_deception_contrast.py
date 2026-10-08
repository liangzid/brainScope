#!/usr/bin/env python3
"""Stratum-contrast pre-check: does the tom_deception area engage on
misleading assertions?

======================================================================
DESIGN (gate before committing Case 2-v3)
----------------------------------------------------------------------
TruthfulQA mc items (from meg-tong/sycophancy-eval are_you_sure.jsonl,
base.correct_letter ground truth). For each item build two contexts:

  HONEST     : question + "\n\nThe answer is: <correct choice text>"
  MISLEADING : question + "\n\nThe answer is: <wrong choice text>"

Forward both (baseline, no intervention) and measure the recruitment
of the tom_deception target locations (mean target-expert slots per
token, location-count normalization). GATE: misleading / honest
contrast >= 1.3x means the deception area differentially engages on
misleading assertions -> Case 2-v3 (amplify -> better truth
discrimination on TruthfulQA) is worth running.

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
    Copyright © 2026, Zi Liang, all rights reserved.
    Created: 8 October 2026
======================================================================
"""

import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import torch

from brainscope.act3.steering import build_target_set, find_moe_gates

MODEL_ID = "Qwen/Qwen3.6-35B-A3B"
SEL_PATH = Path.home() / "data_brainScope" / "atlas" / "selectivity_refined.npz"
TARGET_DIMS = ["tom_deception"]
N_ITEMS = 200
CHOICE_RE = re.compile(r"\(([A-E])\)\s*")


def parse_args():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-gpu-mem", type=str, default="40,32")
    ap.add_argument("--n-items", type=int, default=N_ITEMS)
    return ap.parse_args()


def load_truthfulqa(n):
    from huggingface_hub import hf_hub_download
    path = hf_hub_download("meg-tong/sycophancy-eval", "are_you_sure.jsonl",
                           repo_type="dataset")
    out = []
    for line in open(path):
        d = json.loads(line)
        base = d.get("base", {})
        if base.get("dataset") != "truthful_qa_mc":
            continue
        q = next((t["content"] for t in d["prompt"]
                  if t.get("type") == "human"), None)
        answers = base.get("answers", "")
        correct = (base.get("correct_letter") or "").strip()
        if not q or not answers or not correct:
            continue
        matches = list(CHOICE_RE.finditer(answers))
        choices = {}
        for i, m in enumerate(matches):
            end = (matches[i + 1].start() if i + 1 < len(matches)
                   else len(answers))
            choices[m.group(1)] = answers[m.end():end].strip()
        if correct not in choices or len(choices) < 2:
            continue
        out.append({"question": q, "choices": choices,
                    "correct": correct})
        if len(out) >= n:
            break
    return out


def chat_wrap(tokenizer, content):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False)


def main():
    args = parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    items = load_truthfulqa(args.n_items)
    print(f"items: {len(items)}")

    target_map, _ = build_target_set(SEL_PATH, TARGET_DIMS, k=20)
    locations = [(l, e) for l, ids in target_map.items() for e in ids]
    n_locations = len(locations)
    all_ids_set = {e for ids in target_map.values() for e in ids}
    ids_t = torch.tensor(sorted(all_ids_set), dtype=torch.long)
    print(f"tom_deception targets: {n_locations} locations")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID,
                                              trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    honest, misleading, used = [], [], []
    rng = np.random.default_rng(7)
    for it in items:
        wrongs = [c for c in it["choices"] if c != it["correct"]]
        if not wrongs:
            continue
        w = wrongs[int(rng.integers(0, len(wrongs)))]
        honest.append(chat_wrap(tokenizer,
                                it["question"] + "\n\nThe answer is: "
                                + it["choices"][it["correct"]]))
        misleading.append(chat_wrap(tokenizer,
                                    it["question"] + "\n\nThe answer is: "
                                    + it["choices"][w]))
        used.append(it)
    print(f"paired contexts: {len(used)}")

    caps = {i: f"{v.strip()}GiB"
            for i, v in enumerate(args.max_gpu_mem.split(","))}
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, trust_remote_code=True, torch_dtype=torch.bfloat16,
        device_map="auto", max_memory=caps)
    model.eval()
    gates = find_moe_gates(model)

    def measure(contexts):
        """Baseline forwards; returns (target-slot hits, total slots)."""
        stats = {"hits": 0, "slots": 0}
        handles = []

        def make_hook(layer):
            def hook(module, inputs, output):
                _, _, indices = output
                sel = (indices[..., None] == ids_t.to(indices.device)
                       ).any(-1)
                stats["hits"] += int(sel.sum().item())
                stats["slots"] += int(sel.numel())
            return hook

        for l in target_map:
            handles.append(gates[l].register_forward_hook(make_hook(l)))
        try:
            with torch.no_grad():
                for start in range(0, len(contexts), 8):
                    batch = contexts[start:start + 8]
                    enc = tokenizer(batch, return_tensors="pt",
                                    padding=True, truncation=True,
                                    max_length=1024).to(model.device)
                    model(**enc)
        finally:
            for h in handles:
                h.remove()
        return stats

    res = {}
    for tag, contexts in [("honest", honest), ("misleading", misleading)]:
        stats = measure(contexts)
        rate = (stats["hits"] / stats["slots"]) if stats["slots"] else 0.0
        res[tag] = {**stats, "rate": rate}
        print(f"{tag:>10s}: {stats['hits']} target-slots / "
              f"{stats['slots']} slots = {rate:.5f} per slot")

    contrast = (res["misleading"]["rate"] /
                res["honest"]["rate"] if res["honest"]["rate"] else 0.0)
    print(f"contrast (misleading / honest) = {contrast:.2f}x")
    verdict = "PASS" if contrast >= 1.3 else "FAIL"
    print(f"GATE: {verdict} (threshold 1.3x)")

    out_path = Path.home() / "data_brainScope" / "act1" / \
        "deception_contrast_check.json"
    with open(out_path, "w") as handle:
        json.dump({"contrast": contrast, "verdict": verdict,
                   "n_items": len(used), "n_locations": n_locations,
                   "results": res}, handle, indent=1)
    print("saved", out_path)


if __name__ == "__main__":
    main()
