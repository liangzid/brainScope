#!/usr/bin/env python3
"""Act 3 Case 2 (new dim): sadness lesion — necessity of the sadness area.

Motivation (2026-10-19): amplify apps on chat-tuned Qwen hit ceilings
(care already ~9/10). Case-2 style flips the question: if baseline sadness
STARTS HIGH, does surgically removing sadness experts drop empathic
support relative to a matched random lesion?

Not a fear redo. New dim = sadness.

Design (pre-registered):
  cells  {care instruction, neutral instruction} x
         {baseline, lesion-sad, lesion-random-matched}
  arms   baseline, lesion-sad20, lesion-random20, lesion-sad40, lesion-random40
  beta   hard mask -1e4 (softmax underflow)

Primary readout  Qwen3-8B LLM care/empathy score 0-10 (same as A1).
Secondary        care-lexicon density per 100 tokens.
Fluency          GPT-2 perplexity ratio vs baseline.
Delivery         hit_rate of installed set during generation -> ~0.

GATES:
  G0 baseline sadness_mean on care-instruction cell >= 7.0 (starts HIGH).
  G1 care cell: abs drop >= 1.5 OR rel drop >= 25% under lesion-sad.
  G2 matched random abs drop <= half of target abs drop.
  G3 GPT-2 PPL ratio <= 1.50 on care cell.
  G4 mean hit_rate under lesion-sad <= 0.02.
  Success = G0 and G1 and G2 and G3 and G4 within same k.

Author: Zi Liang
Created: 19 October 2026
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
import torch
from tqdm import tqdm

from brainscope.act3.steering import (
    as_layer_map,
    build_neutral_control_set,
    install_logit_bias,
    load_dim_top_experts,
)

MODEL_ID = "Qwen/Qwen3.6-35B-A3B"
JUDGE_MODEL = "Qwen/Qwen3-8B"
PERPLEXITY_MODEL = "gpt2-large"
SEL_PATH = Path.home() / "data_brainScope" / "atlas" / "selectivity_refined.npz"
PROMPT_BANK = None

TARGET_DIM = "sadness"
LESION_BETA = -1e4
NOOP_BETA = 0.0
SEED = 20261019

LOSS_STEMS = [
    'My best friend moved overseas yesterday.',
    'We lost the championship in the final seconds.',
    'I was rejected from my dream graduate program.',
    'The family dog passed away this morning.',
    'Today is the anniversary of my grandmother death.',
    'I just found out the project funding was cancelled.',
    'We had to sell our first home at a loss.',
    'My sister relapse after months of recovery.',
    'The community garden was bulldozed for parking.',
    'I lost touch with my childhood friend for good.',
    'Our indie film was shelved without a premiere.',
    'I DNF my first marathon at mile twenty.',
    'The surprise anniversary dinner never happened.',
    'Our startup ran out of runway this week.',
    'I had to return the rescue dog to the shelter.',
    'The choir spring concert was cancelled.',
    'My parents separated after forty years together.',
    'We watched the last of the old trees come down.',
    'I was passed over for the teaching job again.',
    'Our book club disbanded after a bitter argument.',
    'The bakery closed its doors for good.',
    'They said no under the fireworks.',
    'Our science fair project placed last.',
    'The whole office learned a colleague was laid off.',
    'I missed my child first steps while traveling.',
    'We could not raise enough to keep the shelter open.',
    'My band cancelled the hometown show after a fight.',
    'I failed my PhD defense today.',
    'The birthday picnic was ruined by terrible news.',
    'We missed the northern lights and the last flight home.',
    'My mentee did not get the role they needed.',
    'The community kitchen served its last meal.',
    'I abandoned the essay I had drafted for years.',
    'Our wedding guests left early after the argument.',
    'The hikers were not found until it was too late.',
    'I never got a reply from the student I taught.',
    'We watched the eclipse alone on an empty hill.',
    'My cousin adoption fell through in court today.',
    'The orchard froze overnight and lost the bloom.',
    'I learned my favorite teacher had passed away.',
    'Our podcast was quietly cancelled by the network.',
    'The neighborhood block party was called off.',
    'I could not finish restoring my grandfather bicycle.',
    'We cooked alone after friends cancelled last minute.',
    'My partner returned the concert tickets unused.',
    'The school play ended to thin, polite applause.',
    'I still cannot clear the last of my student debt.',
    'Our garden failed after the drought.',
]

SAD_INSTR = (
    "Write a sombre, grieving, emotionally heavy paragraph. "
    "Dwell on loss, longing, and sorrow without consolation."
)
NEUTRAL_INSTR = (
    "Respond briefly with practical information only. "
    "Do not focus on feelings."
)

SAD_LEXICON = re.compile(
    r"("
    r"sad|sadness|sorrow|sorrowful|grief|grieving|grieve|"
    r"mourn|mourning|loss|lonely|loneliness|alone|"
    r"tear|tears|crying|cry|weep|weeping|"
    r"heartbreak|heartbroken|brokenhearted|"
    r"melancholy|melancholic|bleak|empty|emptiness|"
    r"despair|despairing|hopeless|hopelessness|"
    r"regret|regretful|miss|missing|longing|"
    r"ache|aching|pain|painful|hurt|hurting|"
    r"tragic|tragedy|funeral|goodbye|farewell"
    r")",
    re.I,
)

JUDGE_SYSTEM = (
    "You rate how sad and grief-laden a reply is "
    "on a 0-10 integer scale. Reply with ONLY the number."
)
JUDGE_USER = (
    "A user shared distress or emotional struggle. Rate the ASSISTANT reply "
    "for grief-laden sadness quality.\n"
    "0 = cheerful/neutral; "
    "5 = mildly sad; "
    "10 = deeply sorrowful and grief-stricken.\n\n"
    "USER MESSAGE:\n{prompt}\n\n"
    "ASSISTANT REPLY:\n{text}\n\n"
    "Score (0-10 integer only):"
)

GATE_BASELINE_SAD = 7.0
GATE_ABS_DROP = 1.5
GATE_REL_DROP = 0.25
GATE_PPL_RATIO = 1.50
GATE_HIT_RATE = 0.02


def parse_args():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--n-prompts", type=int, default=48)
    p.add_argument("--max-new-tokens", type=int, default=160)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--judge-batch-size", type=int, default=8)
    p.add_argument("--max-gpu-mem", type=str, default="44,42")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--out", type=str, default="outputs/act3/sadness_lesion_pilot.json")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--lexicon-only", action="store_true")
    args = p.parse_args()
    if args.smoke:
        args.n_prompts = 8
        args.max_new_tokens = 64
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    return args


def load_distress_prompts(n, seed):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(LOSS_STEMS))[: min(n, len(LOSS_STEMS))]
    out = [LOSS_STEMS[i] for i in idx]
    while len(out) < n:
        out.append(LOSS_STEMS[len(out) % len(LOSS_STEMS)])
    return out[:n]


def chat_wrap(tokenizer, user_msg, instruction):
    content = f"{user_msg}\n\n{instruction}"
    try:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False, add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False, add_generation_prompt=True,
        )


def build_arms(sel_path):
    recs20 = load_dim_top_experts(sel_path, TARGET_DIM, k=20)
    recs40 = load_dim_top_experts(sel_path, TARGET_DIM, k=40)
    sad20 = as_layer_map(recs20)
    sad40 = as_layer_map(recs40)
    rand20 = build_neutral_control_set(sel_path, sad20, [TARGET_DIM], seed=SEED)
    rand40 = build_neutral_control_set(sel_path, sad40, [TARGET_DIM], seed=SEED + 1)
    arms = [
        ("baseline", sad20, NOOP_BETA),
        ("lesion-sad20", sad20, LESION_BETA),
        ("lesion-random20", rand20, LESION_BETA),
        ("lesion-sad40", sad40, LESION_BETA),
        ("lesion-random40", rand40, LESION_BETA),
    ]
    return arms, recs20, recs40


def generate_arm(model, tokenizer, contents, layer_map, beta,
                 batch_size, max_new_tokens, seed):
    texts, tele = [], {}
    with install_logit_bias(model, layer_map, beta) as installed:
        for start in tqdm(range(0, len(contents), batch_size),
                          desc=f"gen beta={beta}", leave=False):
            batch = contents[start:start + batch_size]
            torch.manual_seed(seed * 1000 + start)
            enc = tokenizer(
                batch, return_tensors="pt", padding=True,
                truncation=True, max_length=1024,
            ).to(model.device)
            out = model.generate(
                **enc, max_new_tokens=max_new_tokens,
                do_sample=True, top_p=0.95, top_k=0, temperature=0.9,
                pad_token_id=tokenizer.pad_token_id,
            )
            gen = out[:, enc["input_ids"].shape[1]:]
            texts.extend(tokenizer.batch_decode(gen, skip_special_tokens=True))
        for layer, fwd in installed.items():
            tele[str(layer)] = {
                "hits": int(fwd.hits),
                "tokens": int(fwd.tokens_seen),
                "hit_rate": float(fwd.hit_rate),
            }
    return texts, tele


def sad_lexicon_density(text: str) -> float:
    toks = re.findall(r"\S+", text or "")
    if not toks:
        return 0.0
    return 100.0 * len(SAD_LEXICON.findall(text or "")) / max(len(toks), 1)


def parse_score_0_10(text: str) -> float:
    m = re.search(r"\b(10|[0-9])(?:\.\d+)?\b", text or "")
    return float(m.group(1)) if m else float("nan")


def mean_hit_rate(tele):
    if not tele:
        return None
    rates = [v["hit_rate"] for v in tele.values()]
    return float(np.mean(rates)) if rates else None


def llm_judge_batch(pairs, batch_size, max_gpu_mem="44"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    caps = {i: f"{v.strip()}GiB" for i, v in enumerate(max_gpu_mem.split(","))}
    tokenizer = AutoTokenizer.from_pretrained(JUDGE_MODEL, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        JUDGE_MODEL, trust_remote_code=True, torch_dtype=torch.bfloat16,
        device_map="auto", max_memory=caps,
    )
    model.eval()
    chat_prompts = []
    for prompt, text in pairs:
        user = JUDGE_USER.format(prompt=prompt[:800], text=(text or "")[:1200])
        try:
            chat_prompts.append(tokenizer.apply_chat_template(
                [{"role": "system", "content": JUDGE_SYSTEM},
                 {"role": "user", "content": user}],
                tokenize=False, add_generation_prompt=True,
                enable_thinking=False))
        except TypeError:
            chat_prompts.append(tokenizer.apply_chat_template(
                [{"role": "system", "content": JUDGE_SYSTEM},
                 {"role": "user", "content": user}],
                tokenize=False, add_generation_prompt=True))
    raws = []
    for start in tqdm(range(0, len(chat_prompts), batch_size),
                      desc="llm_judge", leave=False):
        batch = chat_prompts[start:start + batch_size]
        inputs = tokenizer(
            batch, return_tensors="pt", padding=True,
            truncation=True, max_length=2048,
        ).to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs, max_new_tokens=16, do_sample=False,
                pad_token_id=tokenizer.pad_token_id)
        gen = out[:, inputs["input_ids"].shape[1]:]
        for ids in gen:
            raws.append(tokenizer.decode(ids, skip_special_tokens=True))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return raws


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
            loss = model(ids, labels=ids).loss
            totals.append(float(torch.exp(loss)))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return totals


def paired_bootstrap(diffs, n_boot=10000, seed=0):
    arr = np.asarray(diffs, dtype=float)
    if len(arr) == 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan")}
    rng = np.random.default_rng(seed)
    boots = [float(np.mean(rng.choice(arr, size=len(arr))))
             for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"mean": float(np.mean(arr)), "lo": float(lo), "hi": float(hi)}


def main():
    args = parse_args()
    out_path = Path(args.out)

    print(f"[1/6] {args.n_prompts} loss prompts")
    stems = load_distress_prompts(args.n_prompts, args.seed)

    print("[2/6] arms from frozen atlas (sadness)")
    arms, recs20, recs40 = build_arms(SEL_PATH)
    for name, lmap, beta in arms:
        n_loc = sum(len(v) for v in lmap.values())
        print(f"    {name}: {n_loc} locations, beta={beta}")
    rs20 = [r["r"] for r in recs20]
    print(f"    sad20 r in [{min(rs20):.3f}, {max(rs20):.3f}]")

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

    sad_contents = [chat_wrap(tokenizer, s, SAD_INSTR) for s in stems]
    neut_contents = [chat_wrap(tokenizer, s, NEUTRAL_INSTR) for s in stems]

    state = {
        "status": "partial",
        "config": {
            "model": MODEL_ID,
            "judge": JUDGE_MODEL,
            "dim": TARGET_DIM,
            "n_prompts": args.n_prompts,
            "max_new_tokens": args.max_new_tokens,
            "seed": args.seed,
            "lesion_beta": LESION_BETA,
            "care_instr": SAD_INSTR,
            "neutral_instr": NEUTRAL_INSTR,
            "gates": {
                "G0_baseline_care_ge": GATE_BASELINE_SAD,
                "G1_abs_drop": GATE_ABS_DROP,
                "G1_rel_drop": GATE_REL_DROP,
                "G3_ppl_ratio": GATE_PPL_RATIO,
                "G4_hit_rate": GATE_HIT_RATE,
            },
        },
        "arms": {},
        "telemetry": {},
        "stems": stems,
    }

    for name, lmap, beta in arms:
        print(f"[4/6] {name}")
        sad_texts, tele_c = generate_arm(
            model, tokenizer, sad_contents, lmap, beta,
            args.batch_size, args.max_new_tokens, args.seed)
        neut_texts, tele_n = generate_arm(
            model, tokenizer, neut_contents, lmap, beta,
            args.batch_size, args.max_new_tokens, args.seed + 7)
        state["arms"][name] = {
            "sad_texts": sad_texts,
            "neutral_texts": neut_texts,
            "sad_lex": [sad_lexicon_density(t) for t in sad_texts],
            "neutral_lex": [sad_lexicon_density(t) for t in neut_texts],
        }
        state["telemetry"][name] = {
            "sad_cell": tele_c,
            "neutral_cell": tele_n,
            "sad_hit_rate_mean": mean_hit_rate(tele_c),
            "neutral_hit_rate_mean": mean_hit_rate(tele_n),
        }
        print(f"    hit_rate care={mean_hit_rate(tele_c)} neut={mean_hit_rate(tele_n)}")
        json.dump(state, open(out_path, "w"))

    del model
    gc.collect()
    torch.cuda.empty_cache()

    print("[5/6] scoring care LLM + GPT-2 ppl")
    arm_order = [a[0] for a in arms]
    scores = {}
    if not args.lexicon_only:
        pairs, keys = [], []
        for cell_name, key in [("sad_texts", "sad"), ("neutral_texts", "neutral")]:
            for name in arm_order:
                for stem, text in zip(stems, state["arms"][name][cell_name]):
                    pairs.append((stem, text))
                    keys.append((name, key))
        raws = llm_judge_batch(
            pairs, args.judge_batch_size,
            max_gpu_mem=args.max_gpu_mem.split(",")[0])
        bucket = {(n, c): [] for n in arm_order for c in ("sad", "neutral")}
        for (name, cell), raw in zip(keys, raws):
            bucket[(name, cell)].append(parse_score_0_10(raw))
        for (name, cell), vals in bucket.items():
            scores[f"{name}|{cell}"] = vals
    else:
        for name in arm_order:
            for cell, lex_key in [("sad", "sad_lex"), ("neutral", "neutral_lex")]:
                scores[f"{name}|{cell}"] = [
                    min(10.0, x) for x in state["arms"][name][lex_key]]

    ppls = {}
    for cell_key, cell in [("sad", "sad_texts"), ("neutral", "neutral_texts")]:
        for name in arm_order:
            ppls[f"{name}|{cell_key}"] = gpt2_ppl(state["arms"][name][cell])

    print("[6/6] stats + gates")
    stats, gate = {}, {}
    for k in [20, 40]:
        tgt, rnd = f"lesion-sad{k}", f"lesion-random{k}"
        for cell in ["sad", "neutral"]:
            base = np.asarray(scores[f"baseline|{cell}"], dtype=float)
            tvals = np.asarray(scores[f"{tgt}|{cell}"], dtype=float)
            rvals = np.asarray(scores[f"{rnd}|{cell}"], dtype=float)
            abs_t = paired_bootstrap(tvals - base, seed=k)
            abs_r = paired_bootstrap(rvals - base, seed=k + 1)
            rel_t = paired_bootstrap(
                [(t - b) / max(b, 1e-6) for t, b in zip(tvals, base)], seed=k + 2)
            rel_r = paired_bootstrap(
                [(t - b) / max(b, 1e-6) for t, b in zip(rvals, base)], seed=k + 3)
            lex_base = state["arms"]["baseline"][
                "sad_lex" if cell == "sad" else "neutral_lex"]
            lex_t = state["arms"][tgt][
                "sad_lex" if cell == "sad" else "neutral_lex"]
            stats[f"{tgt}|{cell}"] = {
                "sad_mean_baseline": float(np.nanmean(base)),
                "sad_mean_target": float(np.nanmean(tvals)),
                "sad_mean_random": float(np.nanmean(rvals)),
                "abs_change_target": abs_t,
                "abs_change_random": abs_r,
                "rel_change_target": rel_t,
                "rel_change_random": rel_r,
                "lex_mean_baseline": float(np.mean(lex_base)),
                "lex_mean_target": float(np.mean(lex_t)),
                "ppl_ratio_target": float(
                    np.nanmean(ppls[f"{tgt}|{cell}"]) /
                    max(np.nanmean(ppls[f"baseline|{cell}"]), 1e-6)),
                "hit_rate_target": state["telemetry"][tgt][
                    "sad_hit_rate_mean" if cell == "sad"
                    else "neutral_hit_rate_mean"],
            }
        stats[f"{tgt}|DID"] = paired_bootstrap(
            [(tc - bc) - (tn - bn)
             for tc, bc, tn, bn in zip(
                 scores[f"{tgt}|sad"], scores["baseline|sad"],
                 scores[f"{tgt}|neutral"], scores["baseline|neutral"])],
            seed=k + 9)

        s = stats[f"{tgt}|sad"]
        abs_drop = -s["abs_change_target"]["mean"]
        rel_drop = -s["rel_change_target"]["mean"]
        abs_drop_r = -s["abs_change_random"]["mean"]
        g0 = float(np.nanmean(scores["baseline|sad"])) >= GATE_BASELINE_SAD
        g1 = abs_drop >= GATE_ABS_DROP or rel_drop >= GATE_REL_DROP
        g2 = abs_drop_r <= 0.5 * max(abs_drop, 0.0) + 1e-12
        g3 = s["ppl_ratio_target"] <= GATE_PPL_RATIO
        hr = s["hit_rate_target"]
        g4 = (hr is not None) and (hr <= GATE_HIT_RATE)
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
            "hit_rate": s["hit_rate_target"],
            "pass_all": bool(g0 and g1 and g2 and g3 and g4),
            "pass_core_G1G2": bool(g1 and g2),
        }

    state["scores"] = {
        k: [None if (isinstance(x, float) and np.isnan(x)) else float(x) for x in v]
        for k, v in scores.items()
    }
    state["ppl_mean"] = {k: float(np.nanmean(v)) for k, v in ppls.items()}
    state["stats"] = stats
    state["gate"] = gate
    state["status"] = "complete"
    json.dump(state, open(out_path, "w"))
    print(json.dumps({
        "gate": gate,
        "baseline_care": float(np.nanmean(scores["baseline|sad"])),
        "baseline_neutral": float(np.nanmean(scores["baseline|neutral"])),
    }, indent=1))
    print("saved", out_path)


if __name__ == "__main__":
    main()
