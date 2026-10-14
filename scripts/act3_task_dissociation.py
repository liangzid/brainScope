#!/usr/bin/env python3
"""Act 3 Case 3-v3: task-conditional double dissociation.

----------------------------------------------------------------------
Question (the team leader): does pruning the EMOTION brain areas
hurt exam-style tasks while pruning the REASONING areas hurts
emotion-style tasks — i.e., a double dissociation that shows each
area carries its own task?

Arms (routing-level exclusion, logit -1e4, renormalize):
  baseline          no pruning
  prune-emotion     top-20 locations per dim of the 7 emotion dims
  prune-reasoning   top-20 locations per dim of planning/
                    logical_reasoning/causality
  random-emotion    count-matched random (vs prune-emotion)
  random-reasoning  count-matched random (vs prune-reasoning)

Tasks:
  MMLU-300   thinking-512 greedy, letter answer (exam-style)
  SST-2-300  thinking-512 greedy, positive/negative (emotion-style)

Output: outputs/act3/task_dissociation.json (accuracy per arm/task).

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
    Copyright © 2026, Zi Liang, all rights reserved.
    Created: 9 October 2026
======================================================================
"""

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

from brainscope.act3.steering import (
    build_target_set,
    find_moe_gates,
    install_logit_bias,
)

MODEL_ID = "Qwen/Qwen3.6-35B-A3B"
SEL_PATH = Path.home() / "data_brainScope" / "atlas" / "selectivity_refined.npz"
EMOTION_DIMS = ["valence", "arousal", "joy", "sadness",
                "fear", "anger", "disgust"]
REASONING_DIMS = ["planning", "logical_reasoning", "causality"]
SEED = 1234


def parse_args():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--n-items", type=int, default=300)
    p.add_argument("--max-gpu-mem", type=str, default="40,32")
    p.add_argument("--out", type=str,
                   default="outputs/act3/task_dissociation.json")
    args = p.parse_args()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    return args


def load_sst2(n):
    from datasets import load_dataset
    ds = load_dataset("nyu-mll/glue", "sst2", split="validation")
    idx = np.random.default_rng(SEED).permutation(len(ds))[:n]
    out = []
    for i in idx:
        s = str(ds[int(i)]["sentence"]).strip()
        if len(s) > 8:
            out.append({"text": s, "label": int(ds[int(i)]["label"])})
    return out


def load_mmlu(n):
    from datasets import load_dataset
    ds = load_dataset("cais/mmlu", "all", split="test")
    idx = np.random.default_rng(SEED).permutation(len(ds))[:n]
    return [ds[int(i)] for i in idx]


def chat_wrap(tokenizer, content):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False)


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


def run_task(model, tokenizer, contents, layer_map, batch_size=8,
             max_new_tokens=512):
    """Greedy over contents; pruning applied via install_logit_bias."""
    texts = []
    for start in tqdm(range(0, len(contents), batch_size),
                      desc="gen", leave=False):
        batch = contents[start:start + batch_size]
        torch.manual_seed(SEED + start)
        enc = tokenizer(batch, return_tensors="pt", padding=True,
                        truncation=True,
                        max_length=1024).to(model.device)
        gen_kwargs = dict(**enc, max_new_tokens=max_new_tokens,
                          do_sample=False,
                          pad_token_id=tokenizer.pad_token_id)
        if layer_map is None:
            out = model.generate(**gen_kwargs)
        else:
            with install_logit_bias(model, layer_map, -1e4):
                out = model.generate(**gen_kwargs)
        gen = out[:, enc["input_ids"].shape[1]:]
        texts.extend(tokenizer.batch_decode(gen, skip_special_tokens=True))
    return texts


def _last_letter(text):
    import re
    ms = re.findall(r"\((A|B|C|D)\)", text[-240:])
    return ms[-1] if ms else (re.findall(r"\b([A-D])\b",
                                         text[-200:]) or [None])[-1]


def _check(text, it):
    return _last_letter(text) == "ABCD"[it["answer"]]


def main():
    args = parse_args()
    from datasets import load_dataset
    from transformers import AutoTokenizer

    print("[1/5] tasks")
    sst = load_sst2(args.n_items)
    mmlu = load_mmlu(args.n_items)
    print(f"    sst2: {len(sst)}  mmlu: {len(mmlu)}")

    print(f"[2/5] loading {MODEL_ID}")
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

    print("[3/5] building area sets")
    emo_map, emo_recs = build_target_set(SEL_PATH, EMOTION_DIMS, k=20)
    rea_map, rea_recs = build_target_set(SEL_PATH, REASONING_DIMS, k=20)
    rng = np.random.default_rng(CONTROL_SEED := 20261009)
    all_loc = [(l, e) for l in range(40) for e in range(256)]
    emo_n = sum(len(v) for v in emo_map.values())
    rea_n = sum(len(v) for v in rea_map.values())
    rand_emap, rand_rmap = {}, {}
    for (l, e) in [tuple(all_loc[i]) for i in
                   rng.permutation(len(all_loc))[:emo_n]]:
        rand_emap.setdefault(l, []).append(e)
    for (l, e) in [tuple(all_loc[i]) for i in
                   rng.permutation(len(all_loc))[:rea_n]]:
        rand_rmap.setdefault(l, []).append(e)
    print(f"    emotion: {emo_n} locs; reasoning: {rea_n} locs")

    sst_contents = [chat_wrap(tokenizer,
                              s["text"] + "\n\nIs the sentiment of this "
                              "sentence positive or negative? Respond with "
                              "only 'positive' or 'negative'.")
                    for s in sst]
    mmlu_contents = []
    for it in mmlu:
        q = it["question"].strip()
        opts = "\n".join(f"({L}) {t}" for L, t in zip("ABCD",
                                                      it["choices"]))
        mmlu_contents.append(chat_wrap(tokenizer, q + "\n" + opts +
            "\n\nThink step by step and end your reply with the final "
            "answer in the format (A), (B), (C), or (D)."))

    arms = [("baseline", None), ("prune-emotion", emo_map),
            ("prune-reasoning", rea_map),
            ("random-emotion", rand_emap), ("random-reasoning", rand_rmap)]

    results = {}
    samples = {}
    sst_gold = [s["label"] for s in sst]

    def sst_pred(text):
        tl = text.lower()[:80]
        has_pos = "positive" in tl
        has_neg = "negative" in tl
        if has_pos and not has_neg:
            return 1
        if has_neg and not has_pos:
            return 0
        return None

    for arm_name, layer_map in arms:
        print(f"[4/5] arm {arm_name}")
        sst_texts = run_task(model, tokenizer, sst_contents, layer_map,
                             batch_size=8, max_new_tokens=12)
        mmlu_texts = run_task(model, tokenizer, mmlu_contents, layer_map,
                              batch_size=8, max_new_tokens=512)
        preds = [sst_pred(t) for t in sst_texts]
        sst_acc = np.mean([1.0 if p is not None and p == g else 0.0
                           for p, g in zip(preds, sst_gold)])
        sst_parse = np.mean([1.0 if p is not None else 0.0
                             for p in preds])
        sst_pos = np.mean([1.0 if p == 1 else 0.0 for p in preds
                           if p is not None] or [0.0])
        sst_results = {"n": len(sst), "positive_rate": float(sst_pos),
                       "sst_accuracy": float(sst_acc),
                       "sst_parse_rate": float(sst_parse)}
        correct = sum(1 for it, t in zip(mmlu, mmlu_texts)
                      if _check(t, it))
        parsed = sum(1 for t in mmlu_texts if _last_letter(t))
        results[arm_name] = {
            "sst_positive_rate": sst_results["positive_rate"],
            "sst_accuracy": sst_results["sst_accuracy"],
            "sst_parse_rate": sst_results["sst_parse_rate"],
            "mmlu_correct": correct, "mmlu_parse": parsed,
            "mmlu_accuracy": correct / max(len(mmlu), 1),
            "mmlu_parse_rate": parsed / max(len(mmlu), 1)}
        print("   ", results[arm_name])
        samples[arm_name] = {"sst": sst_texts[:2],
                             "mmlu": mmlu_texts[:2]}
        gc.collect()
        torch.cuda.empty_cache()

    out = {"config": {"model": MODEL_ID, "n_items": args.n_items,
                      "seed": SEED,
                      "emotion_dims": EMOTION_DIMS,
                      "reasoning_dims": REASONING_DIMS},
           "results": results, "samples": samples}
    with open(args.out, "w") as handle:
        json.dump(out, handle, indent=1)
    print("saved", args.out)


def _last_letter(text):
    import re
    ms = re.findall(r"\((A|B|C|D)\)", text[-240:])
    return ms[-1] if ms else None


def _check(t, it):
    return _last_letter(t) == "ABCD"[it["answer"]]


if __name__ == "__main__":
    main()
