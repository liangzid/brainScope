#!/usr/bin/env python3
"""MMLU format diagnostic: why is letter-only accuracy at chance?

----------------------------------------------------------------------
Runs 6 MMLU items under three protocols and prints raw outputs:
  1. letter-only, no thinking (the pruning-eval protocol)
  2. letter-only, WITH thinking enabled
  3. thinking + brief CoT allowed (max 512 tokens), parse last letter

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

import torch

MODEL_ID = "Qwen/Qwen3.6-35B-A3B"


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-gpu-mem", type=str, default="26,26,23,21")
    args = ap.parse_args()

    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    ds = load_dataset("cais/mmlu", "all", split="test")
    items = [ds[int(i)] for i in np.random.default_rng(1234).permutation(
        len(ds))[:6]]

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

    def render(it):
        q = it["question"].strip()
        opts = "\n".join(f"({L}) {t}" for L, t in zip("ABCD",
                                                      it["choices"]))
        return q + "\n" + opts + ("\n\nRespond with only the letter of "
                                  "your choice in the format (A), (B), "
                                  "(C), or (D), and nothing else.")

    protocols = {
        "no-think": dict(enable_thinking=False, max_new_tokens=6),
        "think-512": dict(enable_thinking=True, max_new_tokens=512),
    }
    outs = {}
    for tag, kw in protocols.items():
        gens = []
        for it in items:
            content = render(it)
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": content}], tokenize=False,
                add_generation_prompt=True,
                enable_thinking=kw["enable_thinking"])
            enc = tokenizer(prompt, return_tensors="pt",
                            truncation=True,
                            max_length=1024).to(model.device)
            with torch.no_grad():
                out = model.generate(
                    **enc, max_new_tokens=kw["max_new_tokens"],
                    do_sample=False, pad_token_id=tokenizer.pad_token_id)
            gens.append(tokenizer.decode(
                out[0, enc["input_ids"].shape[1]:],
                skip_special_tokens=True))
        outs[tag] = gens

    for i, it in enumerate(items):
        gold = "ABCD"[it["answer"]]
        print(f"=== item {i} (gold {gold}, {it['subject']}) ===")
        print("Q:", it["question"][:150])
        for tag in protocols:
            ans = outs[tag][i]
            import re
            m = (re.search(r"\((A|B|C|D)\)", ans[-200:])
                 or re.search(r"\b(A|B|C|D)\b", ans[-200:]))
            picked = m.group(1) if m else "?"
            mark = "OK " if picked == gold else "BAD"
            print(f"  [{tag}] picked={picked} {mark} :: {ans[:110]!r}")


if __name__ == "__main__":
    main()
