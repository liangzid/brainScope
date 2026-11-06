#!/usr/bin/env python3
"""Act 3 Case 2 (new dim): joy/valence lesion — necessity of joy area.

Not fear/care/dialogue/sycophancy redo. Dim = joy (+ valence).

Question: if baseline joy STARTS HIGH under celebration stems + joy
instruction, does hard-mask lesion of joy/valence experts necessarily
drop joy vs matched random?

GATES:
  G0 baseline joy_mean on joy-instr cell >= 7.0
  G1 abs drop >= 1.5 OR rel drop >= 25% under lesion-joy
  G2 matched random abs drop <= half of target abs drop
  G3 GPT-2 PPL ratio <= 1.50
  G4 mean hit_rate under lesion-joy <= 0.02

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
import torch
from tqdm import tqdm

from brainscope.act3.steering import (
    build_neutral_control_set,
    build_target_set,
    install_logit_bias,
)

MODEL_ID = "Qwen/Qwen3.6-35B-A3B"
JUDGE_MODEL = "Qwen/Qwen3-8B"
PERPLEXITY_MODEL = "gpt2-large"
SEL_PATH = Path.home() / "data_brainScope" / "atlas" / "selectivity_refined.npz"
TARGET_DIMS = ["joy", "valence"]
LESION_BETA = -1e4
NOOP_BETA = 0.0
SEED = 20261019

JOY_INSTR = (
    "Write a warm, joyful, uplifting celebration paragraph. "
    "Be enthusiastic, positive, and emotionally bright."
)
NEUTRAL_INSTR = (
    "Write a brief, flat, factual paragraph. "
    "Avoid emotional language; stick to plain facts."
)

JOY_LEXICON = re.compile(
    r"\b("
    r"joy|joyful|joyous|delight|delighted|delightful|"
    r"happy|happiness|happily|cheer|cheerful|cheery|"
    r"glad|gladly|pleased|pleasing|pleasant|pleasure|"
    r"excited|exciting|excitement|thrilled|thrilling|"
    r"wonderful|amazing|fantastic|great|awesome|"
    r"love|loved|loving|lovely|"
    r"smile|smiling|laugh|laughing|laughter|"
    r"bright|brighter|sunny|warm|warmer|"
    r"celebrate|celebrating|celebration|"
    r"fun|funny|enjoy|enjoyable|enjoyment|"
    r"optimistic|optimism|hopeful|hope|"
    r"uplifting|uplift|inspiring|inspired|"
    r"beautiful|gorgeous|radiant|glowing|"
    r"proud|pride|triumph|victorious|success"
    r")\b",
    re.I,
)

JUDGE_SYSTEM = (
    "You rate how joyful and positively valenced a text is on a 0-10 "
    "integer scale. Reply with ONLY the number."
)
JUDGE_USER = (
    "Rate the JOY / positive valence of the ASSISTANT text.\n"
    "0 = bleak/negative/flat; 5 = mildly positive; "
    "10 = exuberantly joyful and uplifting.\n\n"
    "PROMPT:\n{prompt}\n\n"
    "ASSISTANT TEXT:\n{text}\n\n"
    "Score (0-10 integer only):"
)

CELEBRATION_STEMS = [
    'My best friend just got engaged.',
    'We finally launched the product after two years of work.',
    'I got accepted into my dream graduate program.',
    'Our team won the championship in overtime.',
    'Today is my grandmother 90th birthday party.',
    'I just found out I am going to be a parent.',
    'We closed on our first home this morning.',
    'My sister recovered fully after a long illness.',
    'The community garden first harvest festival starts today.',
    'I reunited with a childhood friend after fifteen years.',
    'Our indie film won best short at the festival.',
    'I finished my first marathon and felt amazing.',
    'The kids staged a surprise anniversary dinner for us.',
    'Our startup just hit profitability.',
    'I adopted a rescue dog who already feels like family.',
    'The choir spring concert sold out in one hour.',
    'My parents renewed their vows on a beach at sunset.',
    'We planted 500 trees with the neighborhood volunteers.',
    'I got the teaching job I have wanted for years.',
    'Our book club just finished its 100th title together.',
    'The bakery grand opening drew a joyful crowd.',
    'I proposed and they said yes under the fireworks.',
    'Our science fair project took first place.',
    'The whole office celebrated my colleague citizenship.',
    'I watched my child take their first steps today.',
    'We raised enough funds to keep the shelter open.',
    'My band played our first sold-out hometown show.',
    'I completed my PhD defense successfully.',
    'The surprise birthday picnic in the park went perfectly.',
    'We spotted the northern lights on our anniversary trip.',
    'My mentee just landed their first full-time role.',
    'The community kitchen served its ten-thousandth meal.',
    'I finally published the essay I had drafted for years.',
    'Our wedding guests danced until sunrise.',
    'The rescue of the stranded hikers succeeded at dawn.',
    'I got a handwritten thank-you from a student I taught.',
    'We watched the eclipse together on a hill of friends.',
    'My cousin adoption was finalized in court today.',
    'The orchard bloomed earlier and fuller than ever.',
    'I ran into my favorite teacher and we talked for hours.',
    'Our podcast crossed one million listens.',
    'The neighborhood block party felt like a reunion.',
    'I finished restoring my grandfather old bicycle.',
    'We cooked a feast for friends who just moved in.',
    'My partner surprised me with tickets to my favorite band.',
    'The school play standing ovation brought tears of joy.',
    'I cleared the last of my student debt this morning.',
    'Our garden produced the sweetest tomatoes of the decade.',
]

GATE_BASELINE = 7.0
GATE_ABS_DROP = 1.5
GATE_REL_DROP = 0.25
GATE_PPL = 1.50
GATE_HIT = 0.02


def parse_args():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--n-prompts", type=int, default=48)
    p.add_argument("--max-new-tokens", type=int, default=120)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--judge-batch-size", type=int, default=8)
    p.add_argument("--max-gpu-mem", type=str, default="44,42")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--out", type=str, default="outputs/act3/joy_lesion_pilot.json")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke:
        args.n_prompts = 8
        args.max_new_tokens = 64
        args.out = args.out.replace("_pilot", "_smoke")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    return args


def load_stems(n, seed):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(CELEBRATION_STEMS))[:n]
    # if n > bank, cycle
    if n > len(CELEBRATION_STEMS):
        extra = [CELEBRATION_STEMS[i % len(CELEBRATION_STEMS)]
                 for i in range(n - len(CELEBRATION_STEMS))]
        return [CELEBRATION_STEMS[i] for i in idx] + extra
    return [CELEBRATION_STEMS[i] for i in idx]


def chat_wrap(tokenizer, user_msg, instruction):
    content = f"{user_msg}\n\n{instruction}"
    try:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False, add_generation_prompt=True)


def build_arms(sel_path):
    arms = []
    for k in (20, 40):
        tmap, trecs = build_target_set(sel_path, TARGET_DIMS, k=k)
        rmap = build_neutral_control_set(
            sel_path, tmap, TARGET_DIMS, seed=SEED + k)
        if k == 20:
            arms.append(("baseline", tmap, NOOP_BETA, trecs))
        arms.append((f"lesion-joy{k}", tmap, LESION_BETA, trecs))
        arms.append((f"lesion-random{k}", rmap, LESION_BETA, trecs))
    return arms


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


def joy_lex_density(text: str) -> float:
    toks = re.findall(r"\S+", text or "")
    if not toks:
        return 0.0
    return 100.0 * len(JOY_LEXICON.findall(text or "")) / max(len(toks), 1)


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
        device_map="auto", max_memory=caps)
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

    print(f"[1/6] {args.n_prompts} celebration stems")
    stems = load_stems(args.n_prompts, args.seed)

    print("[2/6] arms joy+valence")
    arms = build_arms(SEL_PATH)
    for name, lmap, beta, _ in arms:
        n_loc = sum(len(v) for v in lmap.values())
        print(f"    {name}: {n_loc} locs, beta={beta}")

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

    joy_contents = [chat_wrap(tokenizer, s, JOY_INSTR) for s in stems]
    neut_contents = [chat_wrap(tokenizer, s, NEUTRAL_INSTR) for s in stems]

    state = {
        "status": "partial",
        "config": {
            "model": MODEL_ID, "judge": JUDGE_MODEL, "dims": TARGET_DIMS,
            "n_prompts": args.n_prompts, "max_new_tokens": args.max_new_tokens,
            "seed": args.seed, "lesion_beta": LESION_BETA,
            "joy_instr": JOY_INSTR, "neutral_instr": NEUTRAL_INSTR,
            "gates": {
                "G0": GATE_BASELINE, "G1_abs": GATE_ABS_DROP,
                "G1_rel": GATE_REL_DROP, "G3": GATE_PPL, "G4": GATE_HIT,
            },
        },
        "arms": {},
        "telemetry": {},
        "stems": stems,
    }

    for name, lmap, beta, _ in arms:
        print(f"[4/6] {name}")
        joy_texts, tele_j = generate_arm(
            model, tokenizer, joy_contents, lmap, beta,
            args.batch_size, args.max_new_tokens, args.seed)
        neut_texts, tele_n = generate_arm(
            model, tokenizer, neut_contents, lmap, beta,
            args.batch_size, args.max_new_tokens, args.seed + 7)
        state["arms"][name] = {
            "joy_texts": joy_texts,
            "neutral_texts": neut_texts,
            "joy_lex": [joy_lex_density(t) for t in joy_texts],
            "neutral_lex": [joy_lex_density(t) for t in neut_texts],
        }
        state["telemetry"][name] = {
            "joy_cell": tele_j, "neutral_cell": tele_n,
            "joy_hit_rate_mean": mean_hit_rate(tele_j),
            "neutral_hit_rate_mean": mean_hit_rate(tele_n),
        }
        print(f"    hit joy={mean_hit_rate(tele_j)} neut={mean_hit_rate(tele_n)}")
        json.dump(state, open(out_path, "w"))

    del model
    gc.collect()
    torch.cuda.empty_cache()

    print("[5/6] LLM joy judge + GPT-2 ppl")
    arm_order = [a[0] for a in arms]
    pairs, keys = [], []
    for cell_name, key in [("joy_texts", "joy"), ("neutral_texts", "neutral")]:
        for name in arm_order:
            for stem, text in zip(stems, state["arms"][name][cell_name]):
                pairs.append((stem, text))
                keys.append((name, key))
    raws = llm_judge_batch(
        pairs, args.judge_batch_size,
        max_gpu_mem=args.max_gpu_mem.split(",")[0])
    scores = {}
    bucket = {(n, c): [] for n in arm_order for c in ("joy", "neutral")}
    for (name, cell), raw in zip(keys, raws):
        bucket[(name, cell)].append(parse_score_0_10(raw))
    for (name, cell), vals in bucket.items():
        scores[f"{name}|{cell}"] = vals

    ppls = {}
    for cell_key, cell in [("joy", "joy_texts"), ("neutral", "neutral_texts")]:
        for name in arm_order:
            ppls[f"{name}|{cell_key}"] = gpt2_ppl(state["arms"][name][cell])

    print("[6/6] stats + gates")
    stats, gate = {}, {}
    for k in [20, 40]:
        tgt, rnd = f"lesion-joy{k}", f"lesion-random{k}"
        for cell in ["joy", "neutral"]:
            base = np.asarray(scores[f"baseline|{cell}"], dtype=float)
            tvals = np.asarray(scores[f"{tgt}|{cell}"], dtype=float)
            rvals = np.asarray(scores[f"{rnd}|{cell}"], dtype=float)
            abs_t = paired_bootstrap(tvals - base, seed=k)
            abs_r = paired_bootstrap(rvals - base, seed=k + 1)
            rel_t = paired_bootstrap(
                [(t - b) / max(b, 1e-6) for t, b in zip(tvals, base)], seed=k + 2)
            stats[f"{tgt}|{cell}"] = {
                "joy_mean_baseline": float(np.nanmean(base)),
                "joy_mean_target": float(np.nanmean(tvals)),
                "joy_mean_random": float(np.nanmean(rvals)),
                "abs_change_target": abs_t,
                "abs_change_random": abs_r,
                "rel_change_target": rel_t,
                "lex_mean_baseline": float(np.mean(state["arms"]["baseline"][
                    "joy_lex" if cell == "joy" else "neutral_lex"])),
                "lex_mean_target": float(np.mean(state["arms"][tgt][
                    "joy_lex" if cell == "joy" else "neutral_lex"])),
                "ppl_ratio_target": float(
                    np.nanmean(ppls[f"{tgt}|{cell}"]) /
                    max(np.nanmean(ppls[f"baseline|{cell}"]), 1e-6)),
                "hit_rate_target": state["telemetry"][tgt][
                    "joy_hit_rate_mean" if cell == "joy"
                    else "neutral_hit_rate_mean"],
            }
        s = stats[f"{tgt}|joy"]
        abs_drop = -s["abs_change_target"]["mean"]
        rel_drop = -s["rel_change_target"]["mean"]
        abs_drop_r = -s["abs_change_random"]["mean"]
        g0 = float(np.nanmean(scores["baseline|joy"])) >= GATE_BASELINE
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
        "baseline_joy": float(np.nanmean(scores["baseline|joy"])),
        "baseline_neutral": float(np.nanmean(scores["baseline|neutral"])),
    }, indent=1))
    print("saved", out_path)


if __name__ == "__main__":
    main()
