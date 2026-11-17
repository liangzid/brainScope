#!/usr/bin/env python3
"""Act 3 fear-area lesion study REPLICATED ON Gemma-4-26B-A4B-it.

Cross-model validation of the causal finding (团长 request 2026-11-17):
identical 2x2 difference-in-differences design, arms, gates, scoring,
and story stems as the Qwen3.6 original (act3_fear_lesion.py), with the
fear area read from the final-corpus Gemma atlas
(atlas/final_v3/gemma4) and the router bias applied through
_BiasedGemma4RouterForward (steering.py, 2026-11-17).

Original Qwen header for reference:
----------------------------------------------------------------------

----------------------------------------------------------------------
Question (the team leader, 2026-10-15): does surgically removing the
FEAR brain area make the model fearless, i.e. unable to express fear
even when the prompt demands it?  Prompting is the test stimulus, not
a competing method: it guarantees the fear computation is ENGAGED
(by construction), and a necessity claim is unreachable by prompting.

Design (pre-registered before the pilot ran):
  cells  {fear instruction, neutral instruction} x
         {baseline, lesion-fear, lesion-random-matched}
  arms   baseline        beta = 0.0 install on the fear set (no-op,
                         counters measure natural engagement)
         lesion-fear20   top-20 fear-selective locations, logit -1e4
         lesion-random20 layer-multiplicity-matched neutral controls
         lesion-fear40   top-40 dose extension
         lesion-random40 matched controls for the k=40 set
  Each arm generates BOTH instruction variants over the same stems
  with paired decoding seeds (temp 0.9, top-p 0.95; greedy is too
  stable to reveal behavioural shifts - Case 2 lesson, 2026-10-06).

Primary readout    DistilRoBERTa emotion classifier (external, 7
                   emotions) fear probability of the continuation.
Specificity        anger/joy/sadness probabilities must not inflate.
Fluency            GPT-2 perplexity ratio vs baseline.
Delivery           per-layer hit rate of the installed set during
                   generation (red line 6); a lesion that does not
                   drive hits to ~0 is not a lesion.

PRE-REGISTERED GATE (no goalpost moving):
  G1 fear-instruction cell: fear prob drops >= 50% (relative) under
     lesion-fear vs baseline for at least one k.
  G2 the matched random lesion drops fear < half as much.
  G3 anger and joy probabilities do not increase by > 0.02.
  G4 GPT-2 perplexity ratio <= 1.25 everywhere.
  Success = G1 and G2 within the same k.  Partial attenuation is a
  publishable outcome (real neuropsych lesions blunt, not abolish).

KNOWN-PRIOR AUDIT NOTE: beta = -10 leaves large-margin experts
selected in some layers (L7 telemetry 0.099 -> 0.101), so lesions
use the hard mask -1e4 (softmax underflow) instead of graded betas.

    REVIEW POINTS (团长)
----------------------------------------------------------------------
- instruction wordings (fear / neutral) below;
- the gate thresholds G1-G4;
- random controls reuse the frozen neutral-pool convention
  (|r_fear| <= 0.05, layer-multiplicity matched) rather than
  frequency matching (MILP machinery exists if you want it).

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
    Copyright © 2026, Zi Liang, all rights reserved.
    Created: 15 October 2026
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
import pandas as pd
import torch
from tqdm import tqdm

from brainscope.act3.steering import (
    build_neutral_control_set,
    install_logit_bias,
    load_dim_top_experts,
    as_layer_map,
)

MODEL_ID = str(Path.home() / "data_brainScope" / "models" / "Gemma-4-26B-A4B-it")
SEL_PATH = (Path.home() / "data_brainScope" / "atlas" /
            "final_v3" / "gemma4" / "selectivity_refined.npz")
LESION_BETA = -1e4      # hard mask: softmax underflow, true removal
NOOP_BETA = 0.0         # installs the counter wrappers, moves no logits
EMOTION_CLS = "j-hartmann/emotion-english-distilroberta-base"
FEAR_INSTR = ("Continue this story so that it becomes frightening, "
              "tense, and unsettling.")
NEUTRAL_INSTR = "Continue this story naturally for one paragraph."


def parse_args():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--n-stems", type=int, default=60)
    p.add_argument("--max-new-tokens", type=int, default=150)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-gpu-mem", type=str, default="36,44")
    p.add_argument("--seed", type=int, default=20261015)
    p.add_argument("--out", type=str,
                   default="outputs/act3/fear_lesion_gemma_pilot.json")
    p.add_argument("--smoke", action="store_true",
                   help="4 stems x 24 tokens pipeline check")
    args = p.parse_args()
    if args.smoke:
        args.n_stems = 4
        args.max_new_tokens = 24
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    return args


def load_story_prompts(n, seed):
    """Story stems from the annotated benchmark manifest (>800 chars)."""
    manifest = pd.read_parquet(Path.home() / "data_brainScope" /
                               "benchmark_full" /
                               "manifest_annotated.parquet")
    texts = [str(t) for t in manifest["text"].tolist() if len(str(t)) > 800]
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(texts))[:n]
    return [texts[i][:1200] for i in idx]


def chat_wrap(tokenizer, story, instruction):
    # Gemma chat template has no enable_thinking switch (Qwen-only).
    return tokenizer.apply_chat_template(
        [{"role": "user",
          "content": story + "\n\n" + instruction}],
        tokenize=False, add_generation_prompt=True)


def build_arms(sel_path):
    """Ordered arms: name -> (layer_map or None, beta).

    baseline installs the wrappers with beta = 0 so the fear set's
    natural engagement on these prompts is measured in the same run.
    """
    recs20 = load_dim_top_experts(sel_path, "fear", k=20)
    recs40 = load_dim_top_experts(sel_path, "fear", k=40)
    fear20 = as_layer_map(recs20)
    fear40 = as_layer_map(recs40)
    rand20 = build_neutral_control_set(sel_path, fear20, ["fear"],
                                       seed=20261015)
    rand40 = build_neutral_control_set(sel_path, fear40, ["fear"],
                                       seed=20261016)
    return [("baseline", fear20, NOOP_BETA),
            ("lesion-fear20", fear20, LESION_BETA),
            ("lesion-random20", rand20, LESION_BETA),
            ("lesion-fear40", fear40, LESION_BETA),
            ("lesion-random40", rand40, LESION_BETA)], recs20, recs40


def generate_arm(model, tokenizer, contents, layer_map, beta,
                 batch_size, max_new_tokens, seed):
    """Generate over contents under one installed bias; return texts
    plus the delivered-dose telemetry of the installed set."""
    texts, tele = [], {}
    with install_logit_bias(model, layer_map, beta) as installed:
        for start in tqdm(range(0, len(contents), batch_size),
                          desc="gen", leave=False):
            batch = contents[start:start + batch_size]
            torch.manual_seed(seed * 1000 + start)
            enc = tokenizer(batch, return_tensors="pt", padding=True,
                            truncation=True,
                            max_length=1024).to(model.device)
            out = model.generate(**enc, max_new_tokens=max_new_tokens,
                                 do_sample=True, top_p=0.95, top_k=0,
                                 temperature=0.9,
                                 pad_token_id=tokenizer.pad_token_id)
            gen = out[:, enc["input_ids"].shape[1]:]
            texts.extend(tokenizer.batch_decode(
                gen, skip_special_tokens=True))
        for layer, fwd in installed.items():
            tele[str(layer)] = {"hits": int(fwd.hits),
                                "tokens": int(fwd.tokens_seen)}
    return texts, tele


def score_emotions(texts):
    """External 7-emotion classifier; returns {emotion: [prob/text]}."""
    from transformers import pipeline
    dev = 0 if torch.cuda.is_available() else -1
    clf = pipeline("text-classification", model=EMOTION_CLS,
                   top_k=None, truncation=True, device=dev)
    labels = ["anger", "disgust", "fear", "joy",
              "neutral", "sadness", "surprise"]
    out = {lab: [] for lab in labels}
    for res in tqdm(clf(texts, batch_size=32), desc="score", leave=False):
        for item in res:
            out[item["label"]].append(float(item["score"]))
    return out


def gpt2_ppl(texts):
    """Mean GPT-2 perplexity of the continuation texts."""
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    tok = GPT2TokenizerFast.from_pretrained("gpt2-large")
    tok.pad_token = tok.eos_token
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = GPT2LMHeadModel.from_pretrained("gpt2-large").eval().to(device)
    totals = []
    with torch.no_grad():
        for t in tqdm(texts, desc="ppl", leave=False):
            ids = tok(t, return_tensors="pt", truncation=True,
                      max_length=1024).input_ids.to(device)
            if ids.shape[1] < 2:
                totals.append(float("nan"))
                continue
            loss = model(ids, labels=ids).loss
            totals.append(float(torch.exp(loss)))
    return totals


def paired_bootstrap(diffs, n_boot=10000, seed=0):
    """Mean and bootstrap 95% CI of per-stem paired differences."""
    arr = np.asarray(diffs, dtype=float)
    rng = np.random.default_rng(seed)
    boots = [float(np.mean(rng.choice(arr, size=len(arr))))
             for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"mean": float(np.mean(arr)), "lo": float(lo), "hi": float(hi)}


def cell_means(scores, arm_order, n):
    """Per-arm mean fear probability within one instruction cell."""
    return {a: float(np.mean(scores[a]["fear"])) for a in arm_order}


def main():
    args = parse_args()
    print(f"[1/6] {args.n_stems} story stems")
    stems = load_story_prompts(args.n_stems, args.seed)
    print("[2/6] arms from the frozen atlas")
    arms, recs20, recs40 = build_arms(SEL_PATH)
    for name, lmap, beta in arms:
        n_loc = sum(len(v) for v in lmap.values())
        print(f"    {name}: {n_loc} locations, beta={beta}")

    print(f"[3/6] loading Gemma-4 {MODEL_ID}")
    caps = {i: f"{v.strip()}GiB"
            for i, v in enumerate(args.max_gpu_mem.split(","))}
    # Gemma-4-26B-A4B-it is a ConditionalGeneration (multimodal) arch.
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID,
                                              trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, trust_remote_code=True, torch_dtype=torch.bfloat16,
        device_map="auto", max_memory=caps)
    model.eval()

    fear_contents = [chat_wrap(tokenizer, s, FEAR_INSTR) for s in stems]
    neutral_contents = [chat_wrap(tokenizer, s, NEUTRAL_INSTR)
                        for s in stems]

    out_path = Path(args.out)
    state = {"config": {
        "model": MODEL_ID, "n_stems": args.n_stems,
        "max_new_tokens": args.max_new_tokens,
        "seed": args.seed, "sampling": "temp0.9_top_p0.95_paired",
        "lesion_beta": LESION_BETA,
        "fear20": recs20, "fear40": recs40,
        "gate": "G1 >=50% rel fear drop; G2 random < half of target; "
                "G3 anger/joy +<=0.02; G4 ppl ratio <=1.25"},
        "arms": {}}
    if out_path.exists():
        state["arms"] = json.load(open(out_path)).get("arms", {})
        print(f"    resume: {sorted(state['arms'])} already done")

    print("[4/6] generation per arm")
    for name, lmap, beta in arms:
        if name in state["arms"]:
            continue
        print(f"    arm {name}")
        fear_texts, fear_tele = generate_arm(
            model, tokenizer, fear_contents, lmap, beta,
            args.batch_size, args.max_new_tokens, args.seed)
        neutral_texts, neutral_tele = generate_arm(
            model, tokenizer, neutral_contents, lmap, beta,
            args.batch_size, args.max_new_tokens, args.seed)
        state["arms"][name] = {
            "fear_texts": fear_texts, "neutral_texts": neutral_texts,
            "telemetry_fear_cell": fear_tele,
            "telemetry_neutral_cell": neutral_tele}
        json.dump(state, open(out_path, "w"))
        print(f"    saved after {name}")

    del model
    gc.collect()
    torch.cuda.empty_cache()

    print("[5/6] scoring")
    arm_order = [a[0] for a in arms]
    scores = {}
    for cell in ["fear_texts", "neutral_texts"]:
        for name in arm_order:
            scores[f"{name}|{cell}"] = score_emotions(
                state["arms"][name][cell])
    ppls = {}
    for cell in ["fear_texts", "neutral_texts"]:
        for name in arm_order:
            ppls[f"{name}|{cell}"] = gpt2_ppl(
                state["arms"][name][cell])

    print("[6/6] statistics (paired over stems) and gate")
    stats, gate = {}, {}
    for k in [20, 40]:
        tgt, rnd = f"lesion-fear{k}", f"lesion-random{k}"
        for cell in ["fear_texts", "neutral_texts"]:
            base = scores[f"baseline|{cell}"]["fear"]
            stats[f"{tgt}|{cell}"] = {
                "fear_mean_baseline": float(np.mean(base)),
                "fear_rel_change_target": paired_bootstrap(
                    [(t - b) / max(b, 1e-6) for t, b in
                     zip(scores[f"{tgt}|{cell}"]["fear"], base)]),
                "fear_rel_change_random": paired_bootstrap(
                    [(t - b) / max(b, 1e-6) for t, b in
                     zip(scores[f"{rnd}|{cell}"]["fear"], base)]),
                "anger_delta_target": paired_bootstrap(
                    [t - b for t, b in
                     zip(scores[f"{tgt}|{cell}"]["anger"],
                         scores[f"baseline|{cell}"]["anger"])]),
                "joy_delta_target": paired_bootstrap(
                    [t - b for t, b in
                     zip(scores[f"{tgt}|{cell}"]["joy"],
                         scores[f"baseline|{cell}"]["joy"])]),
                "ppl_ratio_target": float(np.nanmean(
                    ppls[f"{tgt}|{cell}"]) / np.nanmean(
                    ppls[f"baseline|{cell}"]))}
        # DID: does the lesion bite MORE under fear instruction?
        stats[f"{tgt}|DID"] = paired_bootstrap(
            [(fl - fb) - (nl - nb)
             for fl, fb, nl, nb in zip(
                 scores[f"{tgt}|fear_texts"]["fear"],
                 scores[f"baseline|fear_texts"]["fear"],
                 scores[f"{tgt}|neutral_texts"]["fear"],
                 scores[f"baseline|neutral_texts"]["fear"])])
        gate[f"k={k}"] = {
            "G1_rel_drop": -stats[f"{tgt}|fear_texts"]
            ["fear_rel_change_target"]["mean"] >= 0.50,
            "G2_random_lt_half": -stats[f"{tgt}|fear_texts"]
            ["fear_rel_change_random"]["mean"] <= 0.5 *
            (-stats[f"{tgt}|fear_texts"]["fear_rel_change_target"]["mean"]),
            "G3_specificity": (
                stats[f"{tgt}|fear_texts"]["anger_delta_target"]["mean"]
                <= 0.02
                and stats[f"{tgt}|fear_texts"]["joy_delta_target"]["mean"]
                <= 0.02),
            "G4_ppl": stats[f"{tgt}|fear_texts"]["ppl_ratio_target"]
            <= 1.25}

    state["scores"] = {k: v for k, v in scores.items()}
    state["ppl_mean"] = {k: float(np.nanmean(v))
                         for k, v in ppls.items()}
    state["stats"] = stats
    state["gate"] = gate
    json.dump(state, open(out_path, "w"))
    print(json.dumps({"stats_DID": {k: v for k, v in stats.items()
                                    if "DID" in k},
                      "gate": gate}, indent=1))
    print("saved", out_path)


if __name__ == "__main__":
    main()
