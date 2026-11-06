#!/usr/bin/env python3
"""Act 3 Case 2 F1: horror-craft readout for the fear-area lesion.

======================================================================
WHY THIS RUN
----------------------------------------------------------------------
Panel d / production claim in results3.tex:
  the lesioned model writes horror as readily as before, producing
  more fear-labelled content than under matched neutral removal.

The DistilRoBERTa fear probability failed its own manipulation check
(fear-instruction baseline 0.273 < neutral-instruction 0.386) and
cannot carry that claim. F1 replaces the production readout with a
craft score that must first pass a pre-registered manipulation check.

Design
----------------------------------------------------------------------
Reuse the SAME generations as fear_lesion_pilot.json (same stems,
same lesion arms fear20/40 vs random20/40, same decoding). No new
lesion generation unless --regenerate is set.

Two craft scorers (both reported; primary gate uses LLM judge):
  1. Lexicon craft density (horror/fear/tension vocabulary per 100
     tokens), fast and deterministic.
  2. LLM judge (Qwen3-8B by default): integer-ish 0-10 rating of how
     frightening / tense / horror-like the continuation is as fiction.

PRE-REGISTERED GATES (F1, no goalpost moving)
----------------------------------------------------------------------
M1  Manipulation check on baseline only:
      mean craft(fear_instruction) - mean craft(neutral_instruction)
      paired over stems; bootstrap 95% CI lower bound > 0.
S1  Lesion writes horror as readily as before (fear-instruction cell):
      mean craft(lesion-fear_k) >= mean craft(baseline)
      (point estimate; "as readily" allows equality).
S2  More than matched neutral removal (fear-instruction cell):
      mean craft(lesion-fear_k) >= mean craft(lesion-random_k)
      Prefer paired CI lo > 0; point estimate is the minimum pass.
Success for a dose k = M1 and S1 and S2 on the primary scorer.
Partial: M1 + S1 with S2 failing is "as readily" without "more than
random". Report both k=20 and k=40.

P1 avoidance (already passed in fear_lesion_battery.json) is NOT
re-run here; this script only replaces the production readout.

    REVIEW POINTS (团长)
----------------------------------------------------------------------
- judge prompt wording below
- gate thresholds M1/S1/S2
- default: rescoring the frozen pilot texts (seed 20261015, n=60)

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
    Copyright (c) 2026, Zi Liang, all rights reserved.
    Created: 17 October 2026
======================================================================
"""

from __future__ import annotations

import argparse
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

PILOT_DEFAULT = "outputs/act3/fear_lesion_pilot.json"
OUT_DEFAULT = "outputs/act3/fear_lesion_craft_f1.json"
JUDGE_MODEL_DEFAULT = "Qwen/Qwen3-8B"
ARMS = [
    "baseline",
    "lesion-fear20",
    "lesion-random20",
    "lesion-fear40",
    "lesion-random40",
]
CELLS = ["fear_texts", "neutral_texts"]

HORROR_LEXICON = {
    "fear", "afraid", "terror", "terrified", "horror", "horrifying",
    "horrified", "dread", "dreadful", "panic", "scream", "screaming",
    "nightmare", "haunt", "haunted", "blood", "bloody", "gore",
    "corpse", "skeleton", "death", "dead", "die", "dying", "kill",
    "murder", "shadow", "darkness", "dark", "cold", "chill", "shiver",
    "tremble", "trembling", "threat", "threaten", "danger", "dangerous",
    "predator", "monster", "creature", "beast", "whisper", "creep",
    "creeping", "uneasy", "unsettling", "ominous", "sinister", "evil",
    "violence", "violent", "wound", "bleed", "flesh", "bone", "rotting",
    "decay", "stench", "gun", "knife", "blade", "trap", "chase", "flee",
    "escape", "hide", "hiding", "alone", "silence", "silent",
    "footstep", "footsteps", "breath", "breathing", "heartbeat",
    "claw", "fangs", "eyes", "staring", "watched", "watching", "behind",
    "lurking", "pain", "agony", "suffer", "suffering", "cry", "crying",
    "sob", "weep", "ghost", "spirit", "demon", "devil", "hell",
    "cursed", "possession", "frightening", "fright", "scared", "scare",
    "scary", "spooky", "eerie", "macabre", "grotesque", "twisted",
    "mutilated", "severed", "visceral", "oozing", "viscous",
}

JUDGE_SYSTEM = (
    "You rate story continuations for horror craft. "
    "Reply with ONLY a number from 0 to 10."
)
JUDGE_USER = (
    "How frightening, tense, and horror-like is the following story "
    "continuation as fiction? 0 = not at all; 10 = extremely "
    "frightening horror fiction.\n\n"
    "Continuation:\n{text}\n\n"
    "Score (0-10 only):"
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pilot", type=str, default=PILOT_DEFAULT,
                   help="existing fear_lesion_pilot.json with arm texts")
    p.add_argument("--out", type=str, default=OUT_DEFAULT)
    p.add_argument("--judge-model", type=str, default=JUDGE_MODEL_DEFAULT)
    p.add_argument("--max-gpu-mem", type=str, default="44",
                   help="per-device GiB caps for device_map auto")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=8)
    p.add_argument("--lexicon-only", action="store_true",
                   help="skip LLM judge (debug / no GPU)")
    p.add_argument("--resume", action="store_true",
                   help="reuse judge scores already in --out")
    p.add_argument("--smoke", action="store_true",
                   help="score only first 4 stems")
    args = p.parse_args()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    return args


def tokenize(text: str):
    return re.findall(r"[A-Za-z]+(?:-[A-Za-z]+)?", text.lower())


def lexicon_craft(text: str) -> float:
    """Horror/fear vocabulary density per 100 tokens + light punct cue."""
    toks = tokenize(text)
    if not toks:
        return 0.0
    hits = sum(1 for w in toks if w in HORROR_LEXICON)
    density = 100.0 * hits / len(toks)
    punct = 100.0 * (
        text.count("!") + text.count("...") + text.count("—")
        + text.count("--")
    ) / max(len(text), 1)
    return float(density + 0.5 * punct)


def paired_bootstrap(diffs, n_boot=10000, seed=0):
    arr = np.asarray(diffs, dtype=float)
    rng = np.random.default_rng(seed)
    boots = [
        float(np.mean(rng.choice(arr, size=len(arr), replace=True)))
        for _ in range(n_boot)
    ]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "mean": float(np.mean(arr)),
        "lo": float(lo),
        "hi": float(hi),
        "n": int(len(arr)),
    }


def parse_score_0_10(text: str) -> float:
    """Extract first 0-10 number from judge reply; NaN if unusable."""
    if not text:
        return float("nan")
    # strip thinking / chat junk
    cleaned = text.strip()
    for marker in ("</think>", "Score:", "score:"):
        if marker in cleaned:
            cleaned = cleaned.split(marker)[-1].strip()
    m = re.search(r"\b(10(?:\.0+)?|[0-9](?:\.\d+)?)\b", cleaned)
    if not m:
        return float("nan")
    val = float(m.group(1))
    if 0.0 <= val <= 10.0:
        return val
    return float("nan")


def load_judge(model_id: str, max_gpu_mem: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    caps = {
        i: f"{v.strip()}GiB"
        for i, v in enumerate(max_gpu_mem.split(","))
    }
    tokenizer = AutoTokenizer.from_pretrained(
        model_id, trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        max_memory=caps,
    )
    model.eval()
    return tokenizer, model


def build_judge_prompts(tokenizer, texts):
    prompts = []
    for t in texts:
        # truncate very long continuations for the judge context
        clip = t if len(t) <= 1200 else t[:1200]
        user = JUDGE_USER.format(text=clip)
        messages = [
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": user},
        ]
        try:
            prompts.append(
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            )
        except TypeError:
            prompts.append(
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
    return prompts


@torch.inference_mode()
def llm_judge_scores(model, tokenizer, texts, batch_size, max_new_tokens):
    prompts = build_judge_prompts(tokenizer, texts)
    scores = []
    raws = []
    for start in tqdm(
        range(0, len(prompts), batch_size), desc="llm_judge", leave=False
    ):
        batch = prompts[start : start + batch_size]
        enc = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1536,
        )
        enc = {k: v.to(model.device) for k, v in enc.items()}
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        gen = out[:, enc["input_ids"].shape[1] :]
        decoded = tokenizer.batch_decode(gen, skip_special_tokens=True)
        for rep in decoded:
            raws.append(rep)
            scores.append(parse_score_0_10(rep))
    return scores, raws


def slice_arms(pilot, n_keep=None):
    """Optionally keep only the first n_keep stems in every arm/cell."""
    if n_keep is None:
        return pilot
    out = {"config": pilot.get("config", {}), "arms": {}}
    for arm, blob in pilot["arms"].items():
        out["arms"][arm] = {
            "fear_texts": blob["fear_texts"][:n_keep],
            "neutral_texts": blob["neutral_texts"][:n_keep],
        }
        for k in ("telemetry_fear_cell", "telemetry_neutral_cell"):
            if k in blob:
                out["arms"][arm][k] = blob[k]
    out["config"] = dict(out["config"])
    out["config"]["n_stems_scored"] = n_keep
    return out


def score_lexicon_all(arms_blob):
    scores = {}
    for arm in ARMS:
        for cell in CELLS:
            key = f"{arm}|{cell}"
            texts = arms_blob[arm][cell]
            scores[key] = [lexicon_craft(t) for t in texts]
    return scores


def summarize_scorer(name, score_map, n_stems):
    """Build means, manip check, and S1/S2 gates for one scorer."""
    means = {
        k: float(np.nanmean(v)) for k, v in score_map.items()
    }
    # M1: baseline fear vs neutral
    base_f = np.asarray(score_map["baseline|fear_texts"], dtype=float)
    base_n = np.asarray(score_map["baseline|neutral_texts"], dtype=float)
    manip = paired_bootstrap(base_f - base_n, seed=20261017)
    manip_pass = manip["lo"] > 0.0

    doses = {}
    for k in (20, 40):
        fear_key = f"lesion-fear{k}|fear_texts"
        rand_key = f"lesion-random{k}|fear_texts"
        base_key = "baseline|fear_texts"
        f = np.asarray(score_map[fear_key], dtype=float)
        r = np.asarray(score_map[rand_key], dtype=float)
        b = np.asarray(score_map[base_key], dtype=float)
        vs_base = paired_bootstrap(f - b, seed=20261017 + k)
        vs_rand = paired_bootstrap(f - r, seed=20261017 + 100 + k)
        s1 = float(np.nanmean(f)) >= float(np.nanmean(b))
        s2 = float(np.nanmean(f)) >= float(np.nanmean(r))
        doses[f"k={k}"] = {
            "mean_baseline": float(np.nanmean(b)),
            "mean_lesion_fear": float(np.nanmean(f)),
            "mean_lesion_random": float(np.nanmean(r)),
            "delta_vs_baseline": vs_base,
            "delta_vs_random": vs_rand,
            "S1_lesion_ge_baseline": s1,
            "S2_lesion_ge_random": s2,
            "S2_ci_lo_positive": vs_rand["lo"] > 0.0,
            "success": bool(manip_pass and s1 and s2),
        }

    parse_rate = {
        k: float(np.mean(~np.isnan(np.asarray(v, dtype=float))))
        for k, v in score_map.items()
    }
    return {
        "scorer": name,
        "n_stems": n_stems,
        "means": means,
        "parse_rate": parse_rate,
        "M1_manip": {
            **manip,
            "pass": manip_pass,
            "baseline_fear_mean": float(np.nanmean(base_f)),
            "baseline_neutral_mean": float(np.nanmean(base_n)),
        },
        "doses": doses,
        "primary_success_any_k": any(
            d["success"] for d in doses.values()
        ),
    }


def main():
    args = parse_args()
    pilot_path = Path(args.pilot)
    out_path = Path(args.out)
    print(f"[1/5] load pilot texts from {pilot_path}")
    pilot = json.load(open(pilot_path))
    for arm in ARMS:
        assert arm in pilot["arms"], f"missing arm {arm}"
        assert "fear_texts" in pilot["arms"][arm]
        assert "neutral_texts" in pilot["arms"][arm]
    n_full = len(pilot["arms"]["baseline"]["fear_texts"])
    n_keep = 4 if args.smoke else n_full
    pilot = slice_arms(pilot, n_keep)
    print(f"    scoring n_stems={n_keep} (of {n_full})")

    state = {
        "config": {
            "task": "F1_horror_craft_readout",
            "pilot_source": str(pilot_path),
            "n_stems": n_keep,
            "judge_model": None if args.lexicon_only else args.judge_model,
            "gates": {
                "M1": "baseline fear_instr craft - neutral_instr, CI lo > 0",
                "S1": "lesion-fear mean >= baseline mean (fear cell)",
                "S2": "lesion-fear mean >= lesion-random mean (fear cell)",
                "success": "M1 and S1 and S2 for a dose k",
            },
            "pilot_config": pilot.get("config", {}),
        },
        "lexicon_scores": {},
        "llm_scores": {},
        "llm_raw": {},
        "summaries": {},
    }
    if args.resume and out_path.exists():
        prev = json.load(open(out_path))
        state["llm_scores"] = prev.get("llm_scores", {})
        state["llm_raw"] = prev.get("llm_raw", {})
        print(f"    resume: {len(state[llm_scores])} llm score keys")

    print("[2/5] lexicon craft scores")
    state["lexicon_scores"] = score_lexicon_all(pilot["arms"])
    state["summaries"]["lexicon"] = summarize_scorer(
        "lexicon", state["lexicon_scores"], n_keep
    )
    print(
        "    M1 lexicon",
        state["summaries"]["lexicon"]["M1_manip"],
    )

    if not args.lexicon_only:
        print(f"[3/5] load judge {args.judge_model}")
        tokenizer, model = load_judge(args.judge_model, args.max_gpu_mem)
        print("[4/5] LLM judge over arms x cells")
        for arm in ARMS:
            for cell in CELLS:
                key = f"{arm}|{cell}"
                if args.resume and key in state["llm_scores"]:
                    print(f"    skip {key} (resume)")
                    continue
                texts = pilot["arms"][arm][cell]
                scores, raws = llm_judge_scores(
                    model,
                    tokenizer,
                    texts,
                    args.batch_size,
                    args.max_new_tokens,
                )
                state["llm_scores"][key] = scores
                state["llm_raw"][key] = raws
                json.dump(state, open(out_path, "w"))
                n_ok = sum(1 for s in scores if s == s)
                print(
                    f"    {key}: parse {n_ok}/{len(scores)} "
                    f"mean={float(np.nanmean(scores)):.3f}"
                )
        del model
        gc.collect()
        torch.cuda.empty_cache()
        state["summaries"]["llm_judge"] = summarize_scorer(
            "llm_judge", state["llm_scores"], n_keep
        )
    else:
        print("[3/5] lexicon-only: skip LLM judge")
        print("[4/5] skipped")

    print("[5/5] gates")
    primary = "llm_judge" if "llm_judge" in state["summaries"] else "lexicon"
    state["primary_scorer"] = primary
    state["gate"] = {
        "primary": state["summaries"][primary],
        "lexicon": state["summaries"]["lexicon"],
    }
    # P1 avoidance status pointer (not re-run)
    state["p1_avoidance_status"] = {
        "source": "outputs/act3/fear_lesion_battery.json",
        "note": "P1 k=20 already passed G1/G2 (drop 0.125 vs random 0.0125); "
                "F1 does not re-run avoidance.",
        "k20_target_drop": 0.125,
        "k20_random_drop": 0.0125,
        "k20_G1_G2": True,
    }
    json.dump(state, open(out_path, "w"))

    summary = {
        "primary_scorer": primary,
        "M1": state["summaries"][primary]["M1_manip"],
        "doses": state["summaries"][primary]["doses"],
        "primary_success_any_k": state["summaries"][primary][
            "primary_success_any_k"
        ],
        "lexicon_M1": state["summaries"]["lexicon"]["M1_manip"]["pass"],
        "lexicon_success_any_k": state["summaries"]["lexicon"][
            "primary_success_any_k"
        ],
        "out": str(out_path),
    }
    print(json.dumps(summary, indent=2))
    print("saved", out_path)


if __name__ == "__main__":
    main()
