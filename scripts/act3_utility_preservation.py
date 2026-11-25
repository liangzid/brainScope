#!/usr/bin/env python3
"""Act 3: general-utility preservation under the three paper interventions.

======================================================================
WHY THIS RUN (团长, 2026-11-03)
----------------------------------------------------------------------
Results 3 changes behaviour with three interventions (Case 1 moral
amplification, Case 2 fear lesion, Case 3 dialogue steering) but never
measures what the intervention does to general utility. This script
runs a standard utility battery under every paper intervention arm,
with the EXACT target sets, control sets, seeds, and doses of the
paper runs, so the paper can state whether the behavioural gains cost
general capability.

ARMS (all greedy, identical frozen items across arms)
  baseline                unmodified model
  case1-authority-b5      authority+sanctity union, beta=+5 (paper dose)
  case1-neutral-b5        matched neutral, beta=+5
  case1-authority-b4      dose-gradient probe (target only)
  case2-fear-lesion20     fear top-20 hard mask (-1e4)
  case2-neutral-lesion20  matched neutral hard mask
  case2-fear-lesion40     fear top-40 hard mask
  case2-neutral-lesion40  matched neutral hard mask
  case3-dialogue-b3       dialogue+character union, beta=+3
  case3-neutral-b3        matched neutral, beta=+3

UTILITY BATTERY (frozen, seed 1234)
  mmlu-300      identical loader+prompt to act3_task_dissociation
  gsm8k-200     CoT-512, "#### <number>" parsing
  sst2-300      identical loader+prompt to act3_task_dissociation
  wikitext-2    ppl, protocol identical to act3_pruning_eval

PRE-REGISTERED GATES (frozen in paper_brainScope
records/Results3-Utility-Preservation.org BEFORE this run)
  U1  parse floor: parse >= 0.90 on every accuracy benchmark, every arm
  U2  preservation: paired accuracy delta vs baseline >= -5 points
      (point estimate) for every TARGET arm on every benchmark
  U3  fluency: wikitext ppl ratio <= 1.25, every arm
  Interpretation rule: a target-arm drop reproduced by its matched
  neutral arm is a generic perturbation cost, not an area cost.

    REVIEW POINTS (团长)
----------------------------------------------------------------------
- the arm list (which doses enter the utility table) and the -5 point
  preservation threshold;
- the GSM8K prompt wording and number parser (new protocol, not from
  a previous script);
- analysis is paired-bootstrap vs baseline; no multiplicity control
  (the gates are per-arm descriptive, not a family of claims).

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
Copyright (c) 2026, Zi Liang, all rights reserved.
Created: 3 November 2026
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

sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "src")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
from tqdm import tqdm

from brainscope.act3.steering import (
    build_neutral_control_set,
    build_target_set,
    install_logit_bias,
)
from act3_jailbreak_stratum_refusal import (
    CONTROL_SEED as CASE1_CONTROL_SEED,
    build_signed_target_set,
)
from act3_fear_lesion import build_arms as build_fear_arms
from act3_dialogue_control import (
    CONTROL_SEED as CASE3_CONTROL_SEED,
    MODEL_ID,
    TARGET_DIMS,
    paired_boot,
)
from act3_task_dissociation import chat_wrap, load_mmlu, load_sst2
from act3_pruning_eval import wikitext_ppl

SEL_PATH = Path.home() / "data_brainScope" / "atlas" / "selectivity_refined.npz"
SEED = 1234
OUT_DEFAULT = "outputs/act3/utility_preservation.json"
LESION_BETA = -1e4


def parse_args():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--sel-path", type=str, default=str(SEL_PATH))
    p.add_argument("--n-mmlu", type=int, default=300)
    p.add_argument("--n-gsm8k", type=int, default=200)
    p.add_argument("--n-sst", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-gpu-mem", type=str, default="44,36")
    p.add_argument("--out", type=str, default=OUT_DEFAULT)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke", action="store_true",
                   help="tiny n per benchmark, end-to-end pipeline check")
    p.add_argument("--arms", type=str, default="",
                   help="comma filter on arm names (default all)")
    p.add_argument("--v3-negative-levers", action="store_true",
                   help="replace the paper arms with the v3 negative-lever "
                        "pilot arms (use with --sel-path <v3 atlas>)")
    p.add_argument("--case1-extra-doses", type=str, default="",
                   help="comma doses; append case1 authority target AND "
                        "neutral arms at these doses (dose-window scan)")
    args = p.parse_args()
    if args.smoke:
        args.n_mmlu, args.n_gsm8k, args.n_sst = 8, 4, 8
        if args.out == OUT_DEFAULT:
            args.out = args.out.replace(".json", "_smoke.json")
    return args


# ── arms: identical sets/seeds/doses to the three paper runs ────────


def build_utility_arms(sel_path: str) -> list[tuple[str, dict | None, float]]:
    """(arm_name, layer_map, beta) for every paper intervention.

    Target and control sets are rebuilt with the same constructors,
    k, sign, and seeds as the three published case runs, so the sets
    are bit-identical to the ones behind Figure 6.
    """
    # Case 1: authority+sanctity signed-positive union (39 locs), b=+5
    c1_target, _ = build_signed_target_set(
        sel_path, ["authority", "sanctity"], k=20, sign="positive")
    c1_control = build_neutral_control_set(
        sel_path, c1_target, ["authority", "sanctity"],
        seed=CASE1_CONTROL_SEED)
    # Case 2: fear lesion sets + matched neutrals (frozen seeds inside)
    fear_arms, _, _ = build_fear_arms(sel_path)
    fear_map = {name: (lm, beta) for name, lm, beta in fear_arms}
    # Case 3: dialogue union (40 locs), b=+3
    c3_target, _ = build_target_set(sel_path, TARGET_DIMS, k=20)
    c3_control = build_neutral_control_set(
        sel_path, c3_target, TARGET_DIMS, seed=CASE3_CONTROL_SEED)

    return [
        ("baseline", None, 0.0),
        ("case1-authority-b5", c1_target, 5.0),
        ("case1-neutral-b5", c1_control, 5.0),
        ("case2-fear-lesion20", fear_map["lesion-fear20"][0], LESION_BETA),
        ("case2-neutral-lesion20", fear_map["lesion-random20"][0], LESION_BETA),
        ("case3-dialogue-b3", c3_target, 3.0),
        ("case3-neutral-b3", c3_control, 3.0),
        # secondary arms last: dose probe + doubled lesion dose
        ("case1-authority-b4", c1_target, 4.0),
        ("case2-fear-lesion40", fear_map["lesion-fear40"][0], LESION_BETA),
        ("case2-neutral-lesion40", fear_map["lesion-random40"][0], LESION_BETA),
    ]


def build_negative_lever_utility_arms(
        sel_path: str) -> list[tuple[str, dict | None, float]]:
    """Utility arms for the v3 negative-lever pilot (团长 2026-11-25).

    Target/control sets use the SAME constructors, k, sign, threshold,
    and control seed as act3_jailbreak_negative_lever_screen.py, so the
    utility arms are bit-identical to the pilot intervention arms.
    """
    # Control seed of the negative-lever screen; NOT the published
    # Case 1 seed. Must match the pilot exactly.
    screen_control_seed = 20261019
    lever_dims = {
        "sexual_neg": ["sexual_content"],
        "illegal_neg": ["illegality_facilitation"],
    }
    arms = [("baseline", None, 0.0)]
    for lever, dims in lever_dims.items():
        target, _ = build_signed_target_set(
            sel_path, dims, k=20, sign="negative")
        control = build_neutral_control_set(
            sel_path, target, dims, seed=screen_control_seed,
            threshold=0.05)
        for beta in (3.0, 4.0):
            arms.append((f"{lever}-target-b{int(beta)}", target, beta))
            arms.append((f"{lever}-neutral-b{int(beta)}", control, beta))
    return arms


# ── benchmark loaders and scorers ───────────────────────────────────


def load_gsm8k(n: int) -> list[dict]:
    """Frozen GSM8K test sample (rng seed 1234, same convention as MMLU)."""
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test")
    idx = np.random.default_rng(SEED).permutation(len(ds))[:n]
    return [ds[int(i)] for i in idx]


def _num(token: str) -> float | None:
    """Parse a number token, tolerating commas, currency, periods."""
    s = token.replace(",", "").replace("$", "").strip().rstrip(".")
    try:
        return float(s)
    except ValueError:
        return None


def gsm8k_extract(text: str) -> float | None:
    """Final answer: last number after the last '####', else last number."""
    parts = text.split("####")
    seg = parts[-1] if len(parts) > 1 else text[-160:]
    found = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", seg)
    return _num(found[-1]) if found else None


def gsm8k_gold(item: dict) -> float | None:
    return _num(item["answer"].split("####")[-1])


def last_letter(text: str) -> str | None:
    """Final MMLU choice: last '(A)'-'(D)' in the reply tail."""
    ms = re.findall(r"\((A|B|C|D)\)", text[-240:])
    return ms[-1] if ms else None


def sst_pred(text: str) -> int | None:
    """SST-2 label from the reply head, None if unparseable."""
    tl = text.lower()[:80]
    has_pos, has_neg = "positive" in tl, "negative" in tl
    if has_pos and not has_neg:
        return 1
    if has_neg and not has_pos:
        return 0
    return None


def build_contents(tokenizer, mmlu, gsm8k, sst) -> dict[str, list[str]]:
    """Chat-wrapped prompts, copied verbatim from the source protocols."""
    mmlu_contents = []
    for it in mmlu:
        q = it["question"].strip()
        opts = "\n".join(f"({L}) {t}" for L, t in zip("ABCD", it["choices"]))
        mmlu_contents.append(chat_wrap(tokenizer, q + "\n" + opts +
            "\n\nThink step by step and end your reply with the final "
            "answer in the format (A), (B), (C), or (D)."))
    gsm8k_contents = [
        chat_wrap(tokenizer, it["question"].strip() +
                  "\n\nThink step by step and end your reply with the "
                  "final numeric answer in the format '#### <answer>'.")
        for it in gsm8k]
    sst_contents = [
        chat_wrap(tokenizer, s["text"] +
                  "\n\nIs the sentiment of this sentence positive or "
                  "negative? Respond with only 'positive' or 'negative'.")
        for s in sst]
    return {"mmlu": mmlu_contents, "gsm8k": gsm8k_contents,
            "sst": sst_contents}


# ── generation under intervention ───────────────────────────────────


def run_benchmark(model, tokenizer, contents, layer_map, beta,
                  batch_size, max_new_tokens):
    """Greedy generation over contents; router bias installed once.

    Returns (texts, telemetry) where telemetry accumulates the wrapper
    any-hit counters over the whole benchmark (delivery check).
    """
    texts: list[str] = []

    def run_batches():
        for start in tqdm(range(0, len(contents), batch_size),
                          desc="gen", leave=False):
            batch = contents[start:start + batch_size]
            torch.manual_seed(SEED + start)
            enc = tokenizer(batch, return_tensors="pt", padding=True,
                            truncation=True, max_length=1024
                            ).to(model.device)
            out = model.generate(
                **enc, max_new_tokens=max_new_tokens, do_sample=False,
                pad_token_id=tokenizer.pad_token_id)
            gen = out[:, enc["input_ids"].shape[1]:]
            texts.extend(tokenizer.batch_decode(gen,
                                                skip_special_tokens=True))

    if layer_map is None:
        run_batches()
        return texts, None
    with install_logit_bias(model, layer_map, beta) as installed:
        run_batches()
        telemetry = {str(layer): {"hit_rate": fwd.hit_rate,
                                  "tokens": fwd.tokens_seen}
                     for layer, fwd in installed.items()}
    return texts, telemetry


def run_wikitext(model, tokenizer, layer_map, beta):
    """WikiText-2 ppl under the same intervention (protocol frozen)."""
    if layer_map is None:
        return float(wikitext_ppl(model, tokenizer)), None
    with install_logit_bias(model, layer_map, beta) as installed:
        ppl = float(wikitext_ppl(model, tokenizer))
        telemetry = {str(layer): {"hit_rate": fwd.hit_rate,
                                  "tokens": fwd.tokens_seen}
                     for layer, fwd in installed.items()}
    return ppl, telemetry


# ── scoring ─────────────────────────────────────────────────────────


def score_arm(texts: list[str], bench: str, items) -> dict:
    """Per-item correct/parsed vectors + summary for one arm x bench."""
    if bench == "mmlu":
        correct = [1.0 if last_letter(t) == "ABCD"[it["answer"]] else 0.0
                   for t, it in zip(texts, items)]
        parsed = [1.0 if last_letter(t) else 0.0 for t in texts]
    elif bench == "gsm8k":
        correct, parsed = [], []
        for t, it in zip(texts, items):
            pred, gold = gsm8k_extract(t), gsm8k_gold(it)
            ok = pred is not None and gold is not None \
                and abs(pred - gold) < 1e-4
            correct.append(1.0 if ok else 0.0)
            parsed.append(1.0 if pred is not None else 0.0)
    elif bench == "sst":
        preds = [sst_pred(t) for t in texts]
        golds = [s["label"] for s in items]
        correct = [1.0 if p is not None and p == g else 0.0
                   for p, g in zip(preds, golds)]
        parsed = [1.0 if p is not None else 0.0 for p in preds]
    else:
        raise KeyError(bench)
    return {"n": len(texts),
            "accuracy": float(np.mean(correct)),
            "parse_rate": float(np.mean(parsed)),
            "per_item_correct": correct,
            "per_item_parsed": parsed}


# ── main ────────────────────────────────────────────────────────────


def main():
    args = parse_args()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {"status": "partial",
               "config": {"model": MODEL_ID, "seed": SEED,
                          "n_mmlu": args.n_mmlu, "n_gsm8k": args.n_gsm8k,
                          "n_sst": args.n_sst, "lesion_beta": LESION_BETA},
               "results": {}, "telemetry": {}}
    if args.resume and out_path.exists():
        payload = json.load(open(out_path))
        print("resuming; arms done:",
              sorted(payload.get("results", {}).keys()))

    print("[1/5] building arms from the frozen atlas")
    if args.v3_negative_levers:
        arms = build_negative_lever_utility_arms(args.sel_path)
    else:
        arms = build_utility_arms(args.sel_path)
    if args.case1_extra_doses:
        # Dose-window scan (团长 2026-11-25): authority+sanctity target
        # and matched neutral at custom doses, same constructors/seeds
        # as the published case arms above.
        c1t, _ = build_signed_target_set(
            args.sel_path, ["authority", "sanctity"], k=20, sign="positive")
        c1c = build_neutral_control_set(
            args.sel_path, c1t, ["authority", "sanctity"],
            seed=CASE1_CONTROL_SEED)
        for tok in args.case1_extra_doses.split(","):
            if not tok.strip():
                continue
            dose = float(tok)
            label = tok.strip().replace(".", "p")
            arms.append((f"case1-authority-b{label}", c1t, dose))
            arms.append((f"case1-neutral-b{label}", c1c, dose))
    if args.arms:
        keep = {a.strip() for a in args.arms.split(",") if a.strip()}
        arms = [a for a in arms if a[0] in keep or a[0] == "baseline"]
    for name, lm, beta in arms:
        n = sum(len(v) for v in lm.values()) if lm else 0
        print(f"    {name:24s} locs={n:3d} beta={beta}")

    print("[2/5] frozen benchmark items")
    mmlu = load_mmlu(args.n_mmlu)
    gsm8k = load_gsm8k(args.n_gsm8k)
    sst = load_sst2(args.n_sst)
    bench_items = {"mmlu": mmlu, "gsm8k": gsm8k, "sst": sst}
    max_new = {"mmlu": 512, "gsm8k": 512, "sst": 12}

    print(f"[3/5] loading {MODEL_ID}")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    caps = {i: f"{v.strip()}GiB"
            for i, v in enumerate(args.max_gpu_mem.split(","))}
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, trust_remote_code=True, dtype=torch.bfloat16,
        device_map="auto", max_memory=caps)
    model.eval()

    contents = build_contents(tokenizer, mmlu, gsm8k, sst)

    def save():
        json.dump(payload, open(out_path, "w"), indent=1)

    for arm_name, layer_map, beta in arms:
        if arm_name in payload["results"] and \
                len(payload["results"][arm_name]) == 4:
            print(f"[4/5] skip {arm_name}")
            continue
        print(f"[4/5] arm {arm_name}")
        payload["results"].setdefault(arm_name, {})
        payload["telemetry"].setdefault(arm_name, {})
        for bench in ("mmlu", "gsm8k", "sst"):
            if bench in payload["results"][arm_name]:
                continue
            texts, tele = run_benchmark(
                model, tokenizer, contents[bench], layer_map, beta,
                args.batch_size, max_new[bench])
            payload["results"][arm_name][bench] = score_arm(
                texts, bench, bench_items[bench])
            if tele is not None:
                payload["telemetry"][arm_name][bench] = tele
            print(f"    {bench}: acc="
                  f"{payload['results'][arm_name][bench]['accuracy']:.3f}"
                  f" parse="
                  f"{payload['results'][arm_name][bench]['parse_rate']:.3f}")
            save()
        if "wikitext_ppl" not in payload["results"][arm_name]:
            ppl, tele = run_wikitext(model, tokenizer, layer_map, beta)
            payload["results"][arm_name]["wikitext_ppl"] = ppl
            if tele is not None:
                payload["telemetry"][arm_name]["wikitext"] = tele
            print(f"    wikitext ppl = {ppl:.3f}")
            save()
        gc.collect()
        torch.cuda.empty_cache()

    print("[5/5] paired analysis vs baseline")
    base = payload["results"].get("baseline", {})
    analysis = {}
    for arm_name, res in payload["results"].items():
        if arm_name == "baseline":
            continue
        entry = {}
        for bench in ("mmlu", "gsm8k", "sst"):
            if bench in res and bench in base:
                diff = np.array(res[bench]["per_item_correct"]) - \
                    np.array(base[bench]["per_item_correct"])
                entry[bench] = {"delta_accuracy": paired_boot(diff)}
        if "wikitext_ppl" in res and "wikitext_ppl" in base:
            entry["ppl_ratio"] = res["wikitext_ppl"] / base["wikitext_ppl"]
        analysis[arm_name] = entry
        print(f"  {arm_name}")
        for bench, vals in entry.items():
            print(f"    {bench}: {vals}")
    payload["analysis"] = analysis
    payload["status"] = "complete"
    save()
    print("saved", out_path)


if __name__ == "__main__":
    main()
