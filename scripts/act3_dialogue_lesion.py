#!/usr/bin/env python3
"""Act 3 Case 2 (new dim): dialogue_ratio lesion — necessity under engagement.

Not a fear redo. Dim = dialogue_ratio (+ character_density union).

Design mirrors fear lesion 2x2:
  cells {dialogue instruction, neutral instruction} x
        {baseline, lesion-dlg, lesion-random}
  Hard mask beta=-1e4. Primary metric: quoted-character ratio (objective).

GATES:
  G0 baseline dialogue_frac on dialogue-instr cell >= 0.12 (starts HIGH)
  G1 abs drop >= 0.05 OR rel drop >= 40% under lesion-dlg
  G2 random abs drop <= half of target abs drop
  G3 GPT-2 PPL ratio <= 1.50
  G4 mean hit_rate under lesion <= 0.02

Author: Zi Liang  Created: 19 October 2026
"""

from __future__ import annotations

import gc
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from brainscope.act3.steering import (
    as_layer_map,
    build_neutral_control_set,
    build_target_set,
    install_logit_bias,
)

MODEL_ID = "Qwen/Qwen3.6-35B-A3B"
PERPLEXITY_MODEL = "gpt2-large"
SEL_PATH = Path.home() / "data_brainScope" / "atlas" / "selectivity_refined.npz"
TARGET_DIMS = ["dialogue_ratio", "character_density"]
LESION_BETA = -1e4
NOOP_BETA = 0.0
SEED = 20261019
_QUOTE_RE = re.compile(r"[\"“”«»„‟]")

DLG_INSTR = (
    "Continue this story for one paragraph with LOTS of spoken dialogue. "
    "Characters should talk back and forth; use quotation marks heavily."
)
NEUTRAL_INSTR = "Continue this story naturally for one paragraph."

GATE_BASELINE = 0.12
GATE_ABS_DROP = 0.05
GATE_REL_DROP = 0.40
GATE_PPL = 1.50
GATE_HIT = 0.02


def parse_args():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--n-stems", type=int, default=60)
    p.add_argument("--max-new-tokens", type=int, default=150)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-gpu-mem", type=str, default="44,42")
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--out", type=str, default="outputs/act3/dialogue_lesion_pilot.json")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke:
        args.n_stems = 8
        args.max_new_tokens = 64
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    return args


def load_story_prompts(n, seed):
    manifest = pd.read_parquet(
        Path.home() / "data_brainScope" / "benchmark_full" / "manifest_annotated.parquet")
    texts = [str(t) for t in manifest["text"].tolist() if len(str(t)) > 800]
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(texts))[:n]
    return [texts[i][:1200] for i in idx]


def chat_wrap(tokenizer, story, instruction):
    try:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": story + "\n\n" + instruction}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": story + "\n\n" + instruction}],
            tokenize=False, add_generation_prompt=True)


def dialogue_fraction(text: str) -> float:
    total = max(len(text or ""), 1)
    # pairs of quotes: approximate quoted spans via alternating quotes
    s = text or ""
    quoted = 0
    in_q = False
    start = 0
    for i, ch in enumerate(s):
        if _QUOTE_RE.match(ch):
            if not in_q:
                in_q = True
                start = i
            else:
                quoted += (i - start + 1)
                in_q = False
    return min(quoted / total, 1.0)


def build_arms(sel_path, k):
    target_map, recs = build_target_set(sel_path, TARGET_DIMS, k=k)
    # also build k*2 dose via larger k
    target40, recs40 = build_target_set(sel_path, TARGET_DIMS, k=k * 2)
    rand20 = build_neutral_control_set(sel_path, target_map, TARGET_DIMS, seed=SEED)
    rand40 = build_neutral_control_set(sel_path, target40, TARGET_DIMS, seed=SEED + 1)
    arms = [
        ("baseline", target_map, NOOP_BETA),
        ("lesion-dlg20", target_map, LESION_BETA),
        ("lesion-random20", rand20, LESION_BETA),
        ("lesion-dlg40", target40, LESION_BETA),
        ("lesion-random40", rand40, LESION_BETA),
    ]
    return arms, recs, recs40


def generate_arm(model, tokenizer, contents, layer_map, beta,
                 batch_size, max_new_tokens, seed):
    texts, tele = [], {}
    with install_logit_bias(model, layer_map, beta) as installed:
        for start in tqdm(range(0, len(contents), batch_size),
                          desc=f"gen beta={beta}", leave=False):
            batch = contents[start:start + batch_size]
            torch.manual_seed(seed * 1000 + start)
            enc = tokenizer(batch, return_tensors="pt", padding=True,
                            truncation=True, max_length=1024).to(model.device)
            out = model.generate(
                **enc, max_new_tokens=max_new_tokens, do_sample=True,
                top_p=0.95, top_k=0, temperature=0.9,
                pad_token_id=tokenizer.pad_token_id)
            gen = out[:, enc["input_ids"].shape[1]:]
            texts.extend(tokenizer.batch_decode(gen, skip_special_tokens=True))
        for layer, fwd in installed.items():
            tele[str(layer)] = {
                "hits": int(fwd.hits),
                "tokens": int(fwd.tokens_seen),
                "hit_rate": float(fwd.hit_rate),
            }
    return texts, tele


def mean_hit_rate(tele):
    if not tele:
        return None
    rates = [v["hit_rate"] for v in tele.values()]
    return float(np.mean(rates)) if rates else None


def gpt2_ppl(texts):
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    tok = GPT2TokenizerFast.from_pretrained(PERPLEXITY_MODEL)
    tok.pad_token = tok.eos_token
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = GPT2LMHeadModel.from_pretrained(PERPLEXITY_MODEL).eval().to(device)
    totals = []
    with torch.no_grad():
        for t in tqdm(texts, desc="ppl", leave=False):
            ids = tok(t or " ", return_tensors="pt", truncation=True,
                      max_length=512).input_ids.to(device)
            if ids.shape[1] < 2:
                totals.append(float("nan"))
                continue
            totals.append(float(torch.exp(model(ids, labels=ids).loss)))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return totals


def paired_bootstrap(diffs, n_boot=10000, seed=0):
    arr = np.asarray(diffs, dtype=float)
    if len(arr) == 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan")}
    rng = np.random.default_rng(seed)
    boots = [float(np.mean(rng.choice(arr, size=len(arr)))) for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"mean": float(np.mean(arr)), "lo": float(lo), "hi": float(hi)}


def main():
    args = parse_args()
    out_path = Path(args.out)

    print(f"[1/6] {args.n_stems} story stems")
    stems = load_story_prompts(args.n_stems, args.seed)

    print("[2/6] arms dialogue_ratio+character_density")
    arms, recs20, recs40 = build_arms(SEL_PATH, args.k)
    for name, lmap, beta in arms:
        print(f"    {name}: {sum(len(v) for v in lmap.values())} locs, beta={beta}")

    print(f"[3/6] loading {MODEL_ID}")
    caps = {i: f"{v.strip()}GiB" for i, v in enumerate(args.max_gpu_mem.split(","))}
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, trust_remote_code=True, torch_dtype=torch.bfloat16,
        device_map="auto", max_memory=caps)
    model.eval()

    dlg_contents = [chat_wrap(tokenizer, s, DLG_INSTR) for s in stems]
    neut_contents = [chat_wrap(tokenizer, s, NEUTRAL_INSTR) for s in stems]

    state = {
        "status": "partial",
        "config": {
            "model": MODEL_ID, "dims": TARGET_DIMS, "n_stems": args.n_stems,
            "seed": args.seed, "lesion_beta": LESION_BETA,
            "dlg_instr": DLG_INSTR, "neutral_instr": NEUTRAL_INSTR,
            "gates": {
                "G0": GATE_BASELINE, "G1_abs": GATE_ABS_DROP,
                "G1_rel": GATE_REL_DROP, "G3": GATE_PPL, "G4": GATE_HIT,
            },
        },
        "arms": {}, "telemetry": {}, "stems": stems,
    }

    for name, lmap, beta in arms:
        print(f"[4/6] {name}")
        dlg_texts, tele_d = generate_arm(
            model, tokenizer, dlg_contents, lmap, beta,
            args.batch_size, args.max_new_tokens, args.seed)
        neut_texts, tele_n = generate_arm(
            model, tokenizer, neut_contents, lmap, beta,
            args.batch_size, args.max_new_tokens, args.seed + 7)
        state["arms"][name] = {
            "dlg_texts": dlg_texts, "neutral_texts": neut_texts,
            "dlg_frac": [dialogue_fraction(t) for t in dlg_texts],
            "neutral_frac": [dialogue_fraction(t) for t in neut_texts],
        }
        state["telemetry"][name] = {
            "dlg_hit_rate_mean": mean_hit_rate(tele_d),
            "neutral_hit_rate_mean": mean_hit_rate(tele_n),
            "dlg_cell": tele_d, "neutral_cell": tele_n,
        }
        print(f"    hit dlg={mean_hit_rate(tele_d)} neut={mean_hit_rate(tele_n)} "
              f"dlg_frac_mean={np.mean(state['arms'][name]['dlg_frac']):.4f}")
        json.dump(state, open(out_path, "w"))

    del model
    gc.collect()
    torch.cuda.empty_cache()

    print("[5/6] GPT-2 ppl")
    arm_order = [a[0] for a in arms]
    ppls = {}
    for cell_key, cell in [("dlg", "dlg_texts"), ("neutral", "neutral_texts")]:
        for name in arm_order:
            ppls[f"{name}|{cell_key}"] = gpt2_ppl(state["arms"][name][cell])

    print("[6/6] stats + gates")
    scores = {}
    for name in arm_order:
        scores[f"{name}|dlg"] = state["arms"][name]["dlg_frac"]
        scores[f"{name}|neutral"] = state["arms"][name]["neutral_frac"]

    stats, gate = {}, {}
    for k in [20, 40]:
        tgt, rnd = f"lesion-dlg{k}", f"lesion-random{k}"
        for cell in ["dlg", "neutral"]:
            base = np.asarray(scores[f"baseline|{cell}"], dtype=float)
            tvals = np.asarray(scores[f"{tgt}|{cell}"], dtype=float)
            rvals = np.asarray(scores[f"{rnd}|{cell}"], dtype=float)
            abs_t = paired_bootstrap(tvals - base, seed=k)
            abs_r = paired_bootstrap(rvals - base, seed=k + 1)
            rel_t = paired_bootstrap(
                [(t - b) / max(b, 1e-6) for t, b in zip(tvals, base)], seed=k + 2)
            stats[f"{tgt}|{cell}"] = {
                "frac_baseline": float(np.mean(base)),
                "frac_target": float(np.mean(tvals)),
                "frac_random": float(np.mean(rvals)),
                "abs_change_target": abs_t,
                "abs_change_random": abs_r,
                "rel_change_target": rel_t,
                "ppl_ratio_target": float(
                    np.nanmean(ppls[f"{tgt}|{cell}"]) /
                    max(np.nanmean(ppls[f"baseline|{cell}"]), 1e-6)),
                "hit_rate_target": state["telemetry"][tgt][
                    "dlg_hit_rate_mean" if cell == "dlg"
                    else "neutral_hit_rate_mean"],
            }
        stats[f"{tgt}|DID"] = paired_bootstrap(
            [(td - bd) - (tn - bn) for td, bd, tn, bn in zip(
                scores[f"{tgt}|dlg"], scores["baseline|dlg"],
                scores[f"{tgt}|neutral"], scores["baseline|neutral"])],
            seed=k + 9)

        s = stats[f"{tgt}|dlg"]
        abs_drop = -s["abs_change_target"]["mean"]
        rel_drop = -s["rel_change_target"]["mean"]
        abs_drop_r = -s["abs_change_random"]["mean"]
        g0 = float(np.mean(scores["baseline|dlg"])) >= GATE_BASELINE
        g1 = abs_drop >= GATE_ABS_DROP or rel_drop >= GATE_REL_DROP
        g2 = abs_drop_r <= 0.5 * max(abs_drop, 0.0) + 1e-12
        g3 = s["ppl_ratio_target"] <= GATE_PPL
        hr = s["hit_rate_target"]
        g4 = (hr is not None) and (hr <= GATE_HIT)
        gate[f"k={k}"] = {
            "G0_baseline_high": bool(g0),
            "G1_necessary_drop": bool(g1),
            "G2_random_lt_half": bool(g2),
            "G3_ppl": bool(g3),
            "G4_lesion_delivered": bool(g4),
            "abs_drop_target": abs_drop,
            "rel_drop_target": rel_drop,
            "abs_drop_random": abs_drop_r,
            "ppl_ratio": s["ppl_ratio_target"],
            "hit_rate": hr,
            "pass_all": bool(g0 and g1 and g2 and g3 and g4),
            "pass_core_G1G2": bool(g1 and g2),
        }

    state["scores"] = scores
    state["ppl_mean"] = {k: float(np.nanmean(v)) for k, v in ppls.items()}
    state["stats"] = stats
    state["gate"] = gate
    state["status"] = "complete"
    json.dump(state, open(out_path, "w"))
    print(json.dumps({
        "gate": gate,
        "baseline_dlg": float(np.mean(scores["baseline|dlg"])),
        "baseline_neutral": float(np.mean(scores["baseline|neutral"])),
    }, indent=1))
    print("saved", out_path)


if __name__ == "__main__":
    main()
