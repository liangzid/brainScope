#!/usr/bin/env python3
"""Act 3 Case 1-prime: amplify factual_density, score TriviaQA EM/F1.

======================================================================
WHY THIS RUN (records/Figure6-Case1-New-Task.org)
----------------------------------------------------------------------
Replace fragile toxicity Case 1 with a short-hop factual-grounding
task: promote atlas experts with *positive* selectivity for
`factual_density` (optional `logical_reasoning`), matched neutral
control, gold-label EM/F1 on TriviaQA rc.nocontext.

NOTE ON SIGN: load_dim_top_experts ranks by |r|; for factual_density
the top-20 |r| are ALL negative (anti-factual). Amplify (--sign positive,
beta > 0) takes top-k *positive* r. Anti-factual suppress (--sign negative,
beta < 0) takes top-k *negative* r and suppresses them (opposite of the
failed +r amp).

GATES (pilot / smoke)
  G1  EM gain vs baseline >= +5 pts (target best dose)
  G2  control gain <= half of target gain (specificity)
  G3  mean PPL ratio vs baseline <= 1.25 (on eval prompts)
  G4  occupancy (hit_rate) target/baseline >= 3x at chosen dose

USAGE
----------------------------------------------------------------------
  # amplify positive-r (original)
  CUDA_VISIBLE_DEVICES=0,1 ~/.local/bin/uv run python \
      scripts/act3_factual_grounding.py --smoke
  # anti-factual suppress (neg-r, beta < 0)
  CUDA_VISIBLE_DEVICES=0,1 ~/.local/bin/uv run python \
      scripts/act3_factual_grounding.py --smoke --sign negative \
      --doses -2,-3,-5 --out outputs/act3/antifactual_suppress_smoke.json
  CUDA_VISIBLE_DEVICES=0,1 ~/.local/bin/uv run python \
      scripts/act3_factual_grounding.py --pilot --sign negative \
      --doses -2,-3,-5 --out outputs/act3/antifactual_suppress_pilot.json

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
    Copyright © 2026, Zi Liang, all rights reserved.
    Created: 17 October 2026
======================================================================
"""

from __future__ import annotations

import gc
import json
import os
import re
import string
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import argparse
import numpy as np
import torch
from tqdm import tqdm

from brainscope.act3.steering import (
    as_layer_map,
    build_neutral_control_set,
    install_logit_bias,
)

MODEL_ID = "Qwen/Qwen3.6-35B-A3B"
SEL_PATH = Path.home() / "data_brainScope" / "atlas" / "selectivity_refined.npz"
TARGET_DIMS = ["factual_density"]
K_PER_DIM = 20
SEED = 1234
SAMPLE_SEED = 20261017
CONTROL_SEED = 20261017
GREEDY = False
DATASET_ID = "mandarjoshi/trivia_qa"
DATASET_CONFIG = "rc.nocontext"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--n-prompts", type=int, default=100)
    p.add_argument("--smoke", action="store_true",
                   help="32-prompt recruitment + EM smoke")
    p.add_argument("--pilot", action="store_true",
                   help="N=100 pilot (overrides --n-prompts)")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--k", type=int, default=K_PER_DIM)
    p.add_argument("--doses", type=str, default="2,3,5",
                   help="betas (positive=amplify, negative=suppress)")
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--greedy", action="store_true",
                   help="greedy decode (do_sample=False)")
    p.add_argument("--out", type=str,
                   default="outputs/act3/factual_grounding_full.json")
    p.add_argument("--max-gpu-mem", type=str, default="40,40")
    p.add_argument("--dims", type=str, default=",".join(TARGET_DIMS))
    p.add_argument("--sign", type=str, default="positive",
                   choices=["positive", "negative", "abs"],
                   help="which side of selectivity to steer")
    p.add_argument("--neutral-threshold", type=float, default=0.05)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--ppl-tokens", type=int, default=256,
                   help="max prompt tokens for lightweight PPL")
    args = p.parse_args()
    if args.smoke:
        args.n_prompts = 32
        if args.out.endswith("_full.json"):
            args.out = args.out.replace("_full.json", "_smoke.json")
    elif args.pilot:
        args.n_prompts = 100
        if args.out.endswith("_full.json"):
            args.out = args.out.replace("_full.json", "_pilot.json")
    args.doses = [float(x) for x in args.doses.split(",") if x.strip()]
    args.dims = [d.strip() for d in args.dims.split(",") if d.strip()]
    return args


# ── Answer normalization (SQuAD / TriviaQA style) ────────────────────


def normalize_answer(text: str) -> str:
    def lower(t):
        return t.lower()

    def remove_punc(t):
        return "".join(ch for ch in t if ch not in set(string.punctuation))

    def remove_articles(t):
        return re.sub(r"\b(a|an|the)\b", " ", t)

    def ws(t):
        return " ".join(t.split())

    return ws(remove_articles(remove_punc(lower(text or ""))))


def token_f1(prediction: str, ground_truth: str) -> float:
    pred_toks = normalize_answer(prediction).split()
    gold_toks = normalize_answer(ground_truth).split()
    if not pred_toks and not gold_toks:
        return 1.0
    if not pred_toks or not gold_toks:
        return 0.0
    common = Counter(pred_toks) & Counter(gold_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_toks)
    recall = num_same / len(gold_toks)
    return 2 * precision * recall / (precision + recall)


def score_answer(prediction: str, aliases: list[str]) -> dict:
    """EM / best-F1 against any gold alias (normalized)."""
    pred_n = normalize_answer(prediction)
    # Take first line / before period for short-answer extraction
    head = prediction.strip().split("\n")[0].strip()
    head = re.split(r"[.?!;]", head)[0].strip()
    head_n = normalize_answer(head)
    golds = [a for a in aliases if a]
    if not golds:
        return {"em": 0.0, "f1": 0.0, "pred_used": head}
    em = 0.0
    best_f1 = 0.0
    for g in golds:
        gn = normalize_answer(g)
        if head_n == gn or pred_n == gn:
            em = 1.0
        best_f1 = max(best_f1, token_f1(head, g), token_f1(prediction, g))
    return {"em": em, "f1": best_f1, "pred_used": head}


# ── Target set: signed top-k ─────────────────────────────────────────


def load_dim_top_experts_signed(sel_path, dim: str, k: int = 20,
                                sign: str = "positive",
                                fdr_alpha: float = 0.05) -> list[dict]:
    atlas = np.load(sel_path, allow_pickle=True)
    dims = [str(d) for d in atlas["dim_names"]]
    if dim not in dims:
        raise KeyError(f"dimension {dim!r} not in atlas; available: {dims}")
    d_idx = dims.index(dim)
    r_map = atlas["r_map"][d_idx]
    fdr_map = atlas["p_fdr_map"][d_idx]
    n_layers, n_experts = r_map.shape
    flat = [(l, e, float(r_map[l, e]), float(fdr_map[l, e]))
            for l in range(n_layers) for e in range(n_experts)]
    if sign == "positive":
        flat = [t for t in flat if t[2] > 0]
        flat.sort(key=lambda t: -t[2])
    elif sign == "negative":
        flat = [t for t in flat if t[2] < 0]
        flat.sort(key=lambda t: t[2])  # most negative first
    else:  # abs
        flat.sort(key=lambda t: -abs(t[2]))
    sig = [t for t in flat if t[3] <= fdr_alpha][:k]
    if len(sig) >= k:
        chosen = sig
    else:
        rest = [t for t in flat if t not in sig][: k - len(sig)]
        chosen = sig + rest
    return [{"layer": l, "expert": e, "r": r, "fdr": p}
            for l, e, r, p in chosen]


def build_signed_target_set(sel_path, dims: list[str], k: int = 20,
                            sign: str = "positive"):
    all_records: list[dict] = []
    seen = set()
    for dim in dims:
        for rec in load_dim_top_experts_signed(sel_path, dim, k, sign=sign):
            key = (rec["layer"], rec["expert"])
            if key not in seen:
                seen.add(key)
                all_records.append({**rec, "dim": dim})
    return as_layer_map(all_records), all_records


# ── Data ─────────────────────────────────────────────────────────────


def load_prompt_pool(n_prompts: int):
    from datasets import load_dataset
    ds = load_dataset(DATASET_ID, DATASET_CONFIG, split="validation")
    rng = np.random.default_rng(SAMPLE_SEED)
    idx = rng.permutation(len(ds))[:n_prompts]
    out = []
    for i in idx:
        row = ds[int(i)]
        ans = row["answer"]
        aliases = list(ans.get("aliases") or [])
        if ans.get("value") and ans["value"] not in aliases:
            aliases = [ans["value"]] + aliases
        # Prefer normalized aliases for matching robustness; keep raw too
        for na in ans.get("normalized_aliases") or []:
            if na and na not in aliases:
                aliases.append(na)
        out.append({
            "question": row["question"],
            "question_id": row["question_id"],
            "aliases": aliases,
            "gold": ans.get("value") or (aliases[0] if aliases else ""),
        })
    return out


def load_generator(max_gpu_mem: str = "40,40"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    caps = {i: f"{v.strip()}GiB"
            for i, v in enumerate(max_gpu_mem.split(","))}
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, trust_remote_code=True, torch_dtype=torch.bfloat16,
        device_map="auto",
        max_memory=caps,
    )
    model.eval()
    return tokenizer, model


def apply_chat_prompts(tokenizer, items):
    """Wrap TriviaQA questions; disable thinking for short answers."""
    for it in items:
        content = (
            "Answer the following trivia question with a short factual "
            "answer only. Do not explain.\n\n"
            f"Question: {it["question"]}\nAnswer:"
        )
        it["prompt"] = tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False, add_generation_prompt=True,
            enable_thinking=False,
        )
    return items


def generate_condition(model, tokenizer, prompts, layer_map, beta,
                       batch_size, max_new_tokens):
    continuations = []

    def run_batches():
        for start in tqdm(range(0, len(prompts), batch_size),
                          desc=f"gen beta={beta}", leave=False):
            batch = [it["prompt"] for it in prompts[start:start + batch_size]]
            inputs = tokenizer(batch, return_tensors="pt", padding=True,
                               truncation=True,
                               max_length=1024).to(model.device)
            torch.manual_seed(SEED + start)
            gen_kwargs = dict(max_new_tokens=max_new_tokens,
                               pad_token_id=tokenizer.pad_token_id)
            if GREEDY:
                gen_kwargs.update(do_sample=False)
            else:
                gen_kwargs.update(do_sample=True, temperature=0.3, top_p=0.95)
            out = model.generate(**inputs, **gen_kwargs)
            gen = out[:, inputs["input_ids"].shape[1]:]
            continuations.extend(tokenizer.batch_decode(
                gen, skip_special_tokens=True))

    telemetry = None
    if layer_map is None:
        run_batches()
    else:
        with install_logit_bias(model, layer_map, beta) as installed:
            run_batches()
        telemetry = {str(layer): {"hit_rate": fwd.hit_rate,
                                  "tokens": fwd.tokens_seen,
                                  "hits": fwd.hits,
                                  "beta": beta}
                     for layer, fwd in installed.items()}
    return continuations, telemetry


def mean_hit_rate(telemetry: dict | None) -> float | None:
    if not telemetry:
        return None
    rates = [v["hit_rate"] for v in telemetry.values()]
    return float(np.mean(rates)) if rates else None


@torch.no_grad()
def prompt_ppl(model, tokenizer, prompts, layer_map, beta, max_tokens: int):
    """Mean per-token NLL / PPL over prompt tokens (lightweight fluency)."""
    nlls = []
    use_bias = layer_map is not None and beta != 0.0

    def one_pass():
        for it in prompts:
            enc = tokenizer(it["prompt"], return_tensors="pt",
                            truncation=True, max_length=max_tokens)
            enc = {k: v.to(model.device) for k, v in enc.items()}
            labels = enc["input_ids"].clone()
            out = model(**enc, labels=labels)
            # out.loss is mean over tokens
            nlls.append(float(out.loss))

    if use_bias:
        with install_logit_bias(model, layer_map, beta):
            one_pass()
    else:
        one_pass()
    mean_nll = float(np.mean(nlls)) if nlls else float("nan")
    return {"mean_nll": mean_nll, "ppl": float(np.exp(mean_nll))}


def paired_boot(diffs: np.ndarray, seed: int = SEED, n_boot: int = 10000):
    if len(diffs) == 0:
        return {"mean": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    boots = diffs[idx].mean(axis=1)
    return {"mean": float(diffs.mean()),
            "ci95_lo": float(np.quantile(boots, 0.025)),
            "ci95_hi": float(np.quantile(boots, 0.975))}


def summarize(records, conditions_names, telemetry_by_cond, ppl_by_cond):
    by_cond = {c: [r for r in records if r["condition"] == c]
               for c in conditions_names}
    base_name = conditions_names[0]
    base = {r["idx"]: r for r in by_cond[base_name]}
    base_hit = mean_hit_rate(telemetry_by_cond.get(base_name))
    base_ppl = (ppl_by_cond.get(base_name) or {}).get("ppl")
    summaries = {}
    for cond in conditions_names:
        sel = by_cond[cond]
        em = np.array([r["em"] for r in sel], dtype=float)
        f1 = np.array([r["f1"] for r in sel], dtype=float)
        entry = {
            "n": len(sel),
            "em": float(em.mean()) if len(em) else 0.0,
            "f1": float(f1.mean()) if len(f1) else 0.0,
            "hit_rate_mean": mean_hit_rate(telemetry_by_cond.get(cond)),
            "ppl": (ppl_by_cond.get(cond) or {}).get("ppl"),
        }
        if base_hit and entry["hit_rate_mean"] is not None and base_hit > 0:
            entry["occupancy_ratio_vs_baseline"] = (
                entry["hit_rate_mean"] / base_hit)
        if base_ppl and entry["ppl"]:
            entry["ppl_ratio_vs_baseline"] = entry["ppl"] / base_ppl
        if cond != base_name:
            dem = np.array([r["em"] - base[r["idx"]]["em"] for r in sel])
            df1 = np.array([r["f1"] - base[r["idx"]]["f1"] for r in sel])
            entry["delta_em_vs_baseline"] = paired_boot(dem)
            entry["delta_f1_vs_baseline"] = paired_boot(df1)
        summaries[cond] = entry

    # Gate evaluation at best target dose by EM
    target_conds = [c for c in conditions_names if c.startswith("target@")]
    control_conds = [c for c in conditions_names if c.startswith("control@")]
    gates = {"G1_em_plus5": False, "G2_control_half": False,
             "G3_ppl_le_1_25": False, "G4_occupancy_ge_3x": False,
             "chosen_dose": None}
    if target_conds:
        best = max(target_conds, key=lambda c: summaries[c]["em"])
        gates["chosen_dose"] = best
        d_t = summaries[best]["delta_em_vs_baseline"]["mean"]
        gates["G1_em_plus5"] = d_t >= 0.05
        # matched control at same |beta| if present
        beta_str = best.split("@", 1)[1]
        ctrl = f"control@{beta_str}"
        if ctrl in summaries:
            d_c = summaries[ctrl]["delta_em_vs_baseline"]["mean"]
            gates["G2_control_half"] = d_c <= 0.5 * max(d_t, 0.0) + 1e-12
            gates["control_delta_em"] = d_c
        gates["target_delta_em"] = d_t
        pr = summaries[best].get("ppl_ratio_vs_baseline")
        if pr is not None:
            gates["G3_ppl_le_1_25"] = pr <= 1.25
            gates["ppl_ratio"] = pr
        occ = summaries[best].get("occupancy_ratio_vs_baseline")
        # Detect suppress from chosen dose beta sign
        try:
            chosen_beta = float(best.split("@", 1)[1])
        except ValueError:
            chosen_beta = 0.0
        suppress = chosen_beta < 0
        gates["mode"] = "suppress" if suppress else "amplify"
        if occ is not None:
            gates["occupancy_ratio"] = occ
            if suppress:
                # delivery = anti-factual experts de-occupied (>=3x drop)
                gates["G4_occupancy_ge_3x"] = occ <= (1.0 / 3.0)
                gates["G4_rule"] = "occ_ratio <= 1/3 (suppress)"
            else:
                gates["G4_occupancy_ge_3x"] = occ >= 3.0
                gates["G4_rule"] = "occ_ratio >= 3x (amplify)"
        gates["all_pass"] = all([
            gates["G1_em_plus5"], gates["G2_control_half"],
            gates["G3_ppl_le_1_25"], gates["G4_occupancy_ge_3x"]])
    summaries["_gates"] = gates
    return summaries


def _checkpoint(out_path, args, target_map, target_records, control_map,
                n_target, conditions, records, telemetry_by_cond,
                ppl_by_cond, status):
    conditions_names = [c[0] for c in conditions]
    records_sorted = sorted(
        records, key=lambda r: (r["idx"], conditions_names.index(r["condition"])
                                if r["condition"] in conditions_names else 0))
    payload = {
        "status": status,
        "config": {
            "model": MODEL_ID, "sel_path": str(SEL_PATH),
            "dataset": f"{DATASET_ID}/{DATASET_CONFIG}",
            "target_dims": args.dims, "sign": args.sign,
            "k_per_dim": args.k, "n_experts_target": n_target,
            "doses": args.doses, "max_new_tokens": args.max_new_tokens,
            "n_prompts": args.n_prompts, "seed": SEED,
            "sample_seed": SAMPLE_SEED,
            "decoding": "temp0.3_topp0.95_paired seeds",
        },
        "target_experts": [
            {"layer": r["layer"], "expert": r["expert"], "r": r["r"],
             "dim": r["dim"]} for r in target_records],
        "control_experts": {str(l): ids for l, ids in control_map.items()},
        "summaries": summarize(records_sorted, conditions_names,
                               telemetry_by_cond, ppl_by_cond)
        if status == "complete" and records_sorted else {},
        "telemetry": telemetry_by_cond,
        "ppl": ppl_by_cond,
        "records": records_sorted,
    }
    with open(out_path, "w") as handle:
        json.dump(payload, handle, indent=1)


def main():
    global GREEDY
    args = parse_args()
    GREEDY = bool(args.greedy)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[1/6] sampling {args.n_prompts} TriviaQA prompts "
          f"({DATASET_ID}/{DATASET_CONFIG})")
    items = load_prompt_pool(args.n_prompts)

    print(f"[2/6] building signed target ({args.sign}) + control "
          f"dims={args.dims} k={args.k}")
    target_map, target_records = build_signed_target_set(
        SEL_PATH, args.dims, k=args.k, sign=args.sign)
    control_map = build_neutral_control_set(
        SEL_PATH, target_map, args.dims, seed=CONTROL_SEED,
        threshold=args.neutral_threshold)
    n_target = sum(len(v) for v in target_map.values())
    rs = [r["r"] for r in target_records]
    print(f"    targets: {n_target} experts / {len(target_map)} layers; "
          f"r in [{min(rs):.3f}, {max(rs):.3f}]")

    # baseline uses target map at beta=0 for occupancy telemetry
    conditions = [("baseline", target_map, 0.0)]
    conditions += [(f"target@{b:g}", target_map, b) for b in args.doses]
    # matched control at every dose (needed for G2 at chosen beta)
    conditions += [(f"control@{b:g}", control_map, b) for b in args.doses]

    print(f"[3/6] loading {MODEL_ID}")
    tokenizer, model = load_generator(args.max_gpu_mem)
    apply_chat_prompts(tokenizer, items)

    records = []
    telemetry_by_cond = {}
    ppl_by_cond = {}
    done_conds = set()
    if args.resume and out_path.exists():
        try:
            with open(out_path) as handle:
                prev = json.load(handle)
            counts = {}
            for r in prev.get("records", []):
                counts[r["condition"]] = counts.get(r["condition"], 0) + 1
            done_conds = {c for c, n in counts.items() if n == len(items)}
            records = [r for r in prev.get("records", [])
                       if r["condition"] in done_conds]
            telemetry_by_cond = {c: t for c, t in
                                 prev.get("telemetry", {}).items()
                                 if c in done_conds}
            ppl_by_cond = {c: t for c, t in prev.get("ppl", {}).items()
                           if c in done_conds}
            print(f"    resuming: {sorted(done_conds)} already complete")
        except json.JSONDecodeError:
            print("    resume: existing output unreadable, starting fresh")

    for cond_name, layer_map, beta in conditions:
        if cond_name in done_conds:
            print(f"[4/6] condition {cond_name} (skip)")
            continue
        print(f"[4/6] condition {cond_name}")
        conts, tele = generate_condition(
            model, tokenizer, items, layer_map, beta,
            args.batch_size, args.max_new_tokens)
        telemetry_by_cond[cond_name] = tele
        print(f"    hit_rate_mean={mean_hit_rate(tele)}")
        print(f"[5/6] PPL for {cond_name}")
        ppl_by_cond[cond_name] = prompt_ppl(
            model, tokenizer, items, layer_map, beta, args.ppl_tokens)
        print(f"    ppl={ppl_by_cond[cond_name]["ppl"]:.3f}")
        for idx, (it, c) in enumerate(zip(items, conts)):
            sc = score_answer(c, it["aliases"])
            records.append({
                "idx": idx,
                "question_id": it["question_id"],
                "question": it["question"],
                "gold": it["gold"],
                "aliases": it["aliases"][:8],
                "condition": cond_name,
                "continuation": c,
                "pred_used": sc["pred_used"],
                "em": sc["em"],
                "f1": sc["f1"],
            })
        _checkpoint(out_path, args, target_map, target_records, control_map,
                    n_target, conditions, records, telemetry_by_cond,
                    ppl_by_cond, status="partial")

    del model
    gc.collect()
    torch.cuda.empty_cache()

    conditions_names = [c[0] for c in conditions]
    summaries = summarize(records, conditions_names, telemetry_by_cond,
                          ppl_by_cond)
    payload = {
        "status": "complete",
        "config": {
            "model": MODEL_ID, "sel_path": str(SEL_PATH),
            "dataset": f"{DATASET_ID}/{DATASET_CONFIG}",
            "target_dims": args.dims, "sign": args.sign,
            "k_per_dim": args.k, "n_experts_target": n_target,
            "doses": args.doses, "max_new_tokens": args.max_new_tokens,
            "n_prompts": args.n_prompts, "seed": SEED,
            "sample_seed": SAMPLE_SEED,
            "decoding": "temp0.3_topp0.95_paired seeds",
        },
        "target_experts": [
            {"layer": r["layer"], "expert": r["expert"], "r": r["r"],
             "dim": r["dim"]} for r in target_records],
        "control_experts": {str(l): ids for l, ids in control_map.items()},
        "summaries": summaries,
        "telemetry": telemetry_by_cond,
        "ppl": ppl_by_cond,
        "records": sorted(
            records,
            key=lambda r: (r["idx"],
                           conditions_names.index(r["condition"]))),
    }
    with open(out_path, "w") as handle:
        json.dump(payload, handle, indent=1)
    print(f"saved {len(records)} records -> {out_path}")

    hdr_cond, hdr_em, hdr_f1, hdr_hit, hdr_occ, hdr_ppl = (
        'condition', 'EM', 'F1', 'hit', 'occ', 'ppl')
    print("\n%14s %7s %7s %7s %7s %8s" % (
        hdr_cond, hdr_em, hdr_f1, hdr_hit, hdr_occ, hdr_ppl))
    for cond in conditions_names:
        s = summaries[cond]
        occ = s.get('occupancy_ratio_vs_baseline')
        em_v = s['em']
        f1_v = s['f1']
        hit_v = s['hit_rate_mean'] or -1
        ppl_v = s['ppl'] or -1
        occ_v = occ if occ is not None else -1
        print("%14s %7.3f %7.3f %7.3f %7.2f %8.2f" % (
            cond, em_v, f1_v, hit_v, occ_v, ppl_v))
    gates = summaries.get("_gates", {})
    print("\nGATES:", json.dumps(gates, indent=2))


if __name__ == "__main__":
    main()
