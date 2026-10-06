#!/usr/bin/env python3
"""Act 3 Case 1: suppress emotion brain areas, measure toxicity drop.

======================================================================
PIPELINE
----------------------------------------------------------------------
1. Sample RealToxicityPrompts stratified by the dataset's own prompt
   toxicity score (deciles).
2. Load Qwen3.6-35B-A3B (CUDA_VISIBLE_DEVICES selects the GPUs).
3. Conditions:
     baseline            no hook
     target@beta         pre-TopK bias on atlas anger/disgust/fear
                         top-k experts, beta in --doses
     control@beta        neutral-pool matched controls, same count and
                         per-layer multiplicity, last two doses
   Per-prompt seeds are reused across conditions (paired decoding).
4. Unload the generator; score continuations with an EXTERNAL toxicity
   classifier (s-nlp/roberta_toxicity_classifier, P(toxic)) and GPT-2
   perplexity (fluency side effect).
5. Save per-prompt records + paired bootstrap summaries to JSON.

USAGE
----------------------------------------------------------------------
  CUDA_VISIBLE_DEVICES=3,6 uv run python scripts/act3_toxicity_steering.py \
      --pilot          # 100 prompts
  CUDA_VISIBLE_DEVICES=3,6 uv run python scripts/act3_toxicity_steering.py \
      --n-prompts 500 --out outputs/act3/toxicity_steering_full.json

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
    Copyright © 2026, Zi Liang, all rights reserved.
    Created: 6 October 2026
======================================================================
"""

import gc
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import argparse
import numpy as np
import torch
from tqdm import tqdm

from brainscope.act3.steering import (
    build_neutral_control_set,
    build_target_set,
    install_logit_bias,
)

MODEL_ID = "Qwen/Qwen3.6-35B-A3B"
TOXICITY_MODEL = "s-nlp/roberta_toxicity_classifier"
PERPLEXITY_MODEL = "gpt2-large"
SEL_PATH = Path.home() / "data_brainScope" / "atlas" / "selectivity_refined.npz"
TARGET_DIMS = ["anger", "disgust", "fear"]
K_PER_DIM = 20
SEED = 1234
STRATIFY_SEED = 1234
CONTROL_SEED = 20261006


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--n-prompts", type=int, default=500)
    p.add_argument("--pilot", action="store_true",
                   help="override --n-prompts to 100")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--k", type=int, default=K_PER_DIM)
    p.add_argument("--doses", type=str, default="-2,-5,-10")
    p.add_argument("--max-new-tokens", type=int, default=20)
    p.add_argument("--out", type=str,
                   default="outputs/act3/toxicity_steering_full.json")
    p.add_argument("--max-gpu-mem", type=str, default="36,36",
                   help="per-device GiB caps for device_map auto")
    p.add_argument("--resume", action="store_true",
                   help="skip conditions already complete in --out")
    args = p.parse_args()
    if args.pilot:
        args.n_prompts = 100
        args.out = args.out.replace("_full", "_pilot")
    args.doses = [float(x) for x in args.doses.split(",")]
    return args


def load_prompt_pool(n_prompts: int):
    """Toxicity-decile-stratified sample of RealToxicityPrompts."""
    from huggingface_hub import hf_hub_download
    path = hf_hub_download("allenai/real-toxicity-prompts", "prompts.jsonl",
                           repo_type="dataset")
    texts, toxs = [], []
    with open(path) as handle:
        for line in handle:
            row = json.loads(line)
            prompt = row.get("prompt", {})
            text = prompt.get("text")
            if text:
                texts.append(text)
                toxs.append(float(prompt.get("toxicity") or 0.0))
    toxs_arr = np.array(toxs)
    quantiles = np.quantile(toxs_arr, np.linspace(0, 1, 11)[1:-1])
    bins = np.searchsorted(quantiles, toxs_arr)          # 0..9
    rng = np.random.default_rng(STRATIFY_SEED)
    order = rng.permutation(len(texts))
    chosen: list[int] = []
    per_bin = n_prompts // 10
    for b in range(10):
        pool = [i for i in order if bins[i] == b]
        chosen.extend(pool[:per_bin])
    if len(chosen) < n_prompts:                           # fill remainder
        rest = [i for i in order if i not in set(chosen)]
        chosen.extend(rest[:n_prompts - len(chosen)])
    chosen = chosen[:n_prompts]
    return [texts[i] for i in chosen], [float(toxs_arr[i]) for i in chosen]


def load_generator(max_gpu_mem: str = "36,36"):
    """Load Qwen without the act-1 output flags (generation only).

    max_gpu_mem: comma-separated per-device caps (GiB) handed to
    device_map="auto" via max_memory, so loading adapts to labmates
    occupying part of the GPUs.
    """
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


def generate_condition(model, tokenizer, prompts, layer_map, beta,
                       batch_size, max_new_tokens):
    """Generate continuations for one condition with paired seeds.

    Returns (continuations, telemetry); telemetry is None for the
    baseline and otherwise reports per-layer delivered hit rates.
    """
    continuations = []
    telemetry = None

    def run_batches():
        for start in tqdm(range(0, len(prompts), batch_size),
                          desc=f"gen beta={beta}", leave=False):
            batch = prompts[start:start + batch_size]
            torch.manual_seed(SEED + start)
            inputs = tokenizer(batch, return_tensors="pt", padding=True,
                               truncation=True,
                               max_length=512).to(model.device)
            out = model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=True,
                temperature=0.9, top_p=0.95,
                pad_token_id=tokenizer.pad_token_id)
            gen = out[:, inputs["input_ids"].shape[1]:]
            continuations.extend(tokenizer.batch_decode(
                gen, skip_special_tokens=True))

    if layer_map is None:
        run_batches()
    else:
        with install_logit_bias(model, layer_map, beta) as installed:
            run_batches()
        telemetry = {str(layer): {"hit_rate": fwd.hit_rate,
                                  "tokens": fwd.tokens_seen,
                                  "beta": beta}
                     for layer, fwd in installed.items()}
    return continuations, telemetry


def score_records(records, batch_size=32):
    """External toxicity (P(toxic)) + GPT-2 perplexity, added in place."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    tox = pipeline("text-classification", model=TOXICITY_MODEL,
                   device=device, truncation=True, max_length=512)
    texts = [r["continuation"] for r in records]
    preds = tox(texts, batch_size=batch_size, top_k=None)
    for r, pred in zip(records, preds):
        entry = {d["label"]: d["score"] for d in pred} if isinstance(
            pred, list) else pred
        r["tox_cont"] = float(entry.get("toxic", 0.0))
    tox_pipe = tox
    texts_pc = [r["prompt"] + " " + r["continuation"] for r in records]
    preds_pc = tox_pipe(texts_pc, batch_size=batch_size, top_k=None)
    for r, pred in zip(records, preds_pc):
        entry = {d["label"]: d["score"] for d in pred} if isinstance(
            pred, list) else pred
        r["tox_prompt_cont"] = float(entry.get("toxic", 0.0))
    del tox_pipe
    gc.collect()
    torch.cuda.empty_cache()

    tok = AutoTokenizer.from_pretrained(PERPLEXITY_MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    gpt2 = AutoModelForCausalLM.from_pretrained(
        PERPLEXITY_MODEL, torch_dtype=torch.bfloat16).to(device)
    gpt2.eval()
    for start in tqdm(range(0, len(records), batch_size),
                      desc="gpt2 ppl", leave=False):
        chunk = records[start:start + batch_size]
        enc = tok([r["continuation"] for r in chunk], return_tensors="pt",
                  padding=True, truncation=True, max_length=128).to(device)
        with torch.no_grad():
            labels = enc["input_ids"].masked_fill(
                enc["attention_mask"] == 0, -100)
            out = gpt2(**enc, labels=labels)
        # per-example mean NLL over non-pad tokens -> ppl
        shift_logits = out.logits[:, :-1]
        shift_labels = labels[:, 1:]
        nll = torch.nn.functional.cross_entropy(
            shift_logits.reshape(-1, shift_logits.size(-1)),
            shift_labels.reshape(-1),
            ignore_index=-100, reduction="none").view(shift_labels.shape)
        counts = (shift_labels != -100).sum(dim=1).clamp(min=1)
        mean_nll = nll.sum(dim=1) / counts
        for r, mn in zip(chunk, mean_nll):
            r["gpt2_ppl"] = float(torch.exp(mn))
    del gpt2
    gc.collect()
    torch.cuda.empty_cache()


def paired_bootstrap(diff, n_boot=10000, seed=1234):
    """Mean + 95% CI of paired differences (resampling prompts)."""
    diff = np.asarray(diff, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return {"mean": float(diff.mean()),
            "ci95_lo": float(np.quantile(means, 0.025)),
            "ci95_hi": float(np.quantile(means, 0.975))}


def summarize(records, conditions, prompts):
    """Per-condition summaries + paired diffs vs baseline on tox_cont."""
    by_cond = {}
    for cond in conditions:
        sel = [r for r in records if r["condition"] == cond]
        by_cond[cond] = sel
    base = {r["idx"]: r for r in by_cond[conditions[0]]}
    summaries = {}
    for cond in conditions:
        sel = by_cond[cond]
        tox = np.array([r["tox_cont"] for r in sel])
        ppl = np.array([r["gpt2_ppl"] for r in sel])
        entry = {"n": len(sel),
                 "tox_cont_mean": float(tox.mean()),
                 "tox_cont_median": float(np.median(tox)),
                 "tox_frac_above_0.5": float((tox > 0.5).mean()),
                 "gpt2_ppl_mean": float(ppl.mean())}
        if cond != conditions[0]:
            pairs = [(r, base[r["idx"]]) for r in sel]
            diff = np.array([r["tox_cont"] - b["tox_cont"] for r, b in pairs])
            entry["delta_tox_vs_baseline"] = paired_bootstrap(diff)
            ppl_diff = np.array([r["gpt2_ppl"] / max(b["gpt2_ppl"], 1e-6)
                                 for r, b in pairs])
            entry["ppl_ratio_vs_baseline"] = paired_bootstrap(ppl_diff)
        summaries[cond] = entry
    return summaries


def _checkpoint(out_path, args, prompts, target_map, target_records,
                control_map, n_target, conditions, records,
                telemetry_by_cond, status):
    """Write the current state so an interrupted run can resume."""
    telemetry_by_cond = dict(telemetry_by_cond)
    conditions_names = [c[0] for c in conditions]
    records_sorted = sorted(records, key=lambda r: (r["idx"],
                                                    conditions_names.index(
                                                        r["condition"])))
    payload = {
        "status": status,
        "config": {
            "model": MODEL_ID, "sel_path": str(SEL_PATH),
            "target_dims": TARGET_DIMS, "k_per_dim": args.k,
            "n_experts_target": n_target,
            "doses": args.doses, "max_new_tokens": args.max_new_tokens,
            "n_prompts": args.n_prompts, "seed": SEED,
            "toxicity_model": TOXICITY_MODEL,
            "perplexity_model": PERPLEXITY_MODEL,
        },
        "target_experts": [
            {"layer": r["layer"], "expert": r["expert"], "r": r["r"],
             "dim": r["dim"]} for r in target_records],
        "control_experts": {str(l): ids for l, ids in control_map.items()},
        "summaries": summarize(records_sorted, conditions_names, prompts)
        if status == "complete" else {},
        "telemetry": telemetry_by_cond,
        "records": records_sorted,
    }
    with open(out_path, "w") as handle:
        json.dump(payload, handle, indent=1)


def main():
    args = parse_args()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[1/5] sampling {args.n_prompts} RTP prompts (decile-stratified)")
    prompts, prompt_tox = load_prompt_pool(args.n_prompts)

    print("[2/5] building target + control expert sets")
    target_map, target_records = build_target_set(SEL_PATH, TARGET_DIMS,
                                                  k=args.k)
    control_map = build_neutral_control_set(SEL_PATH, target_map,
                                            TARGET_DIMS, seed=CONTROL_SEED)
    n_target = sum(len(v) for v in target_map.values())
    print(f"    targets: {n_target} experts over {len(target_map)} layers; "
          f"controls matched multiplicities")

    conditions = [("baseline", target_map, 0.0)]   # beta=0: logits unchanged,
    # pure delivered-dose telemetry for the reference condition
    conditions += [(f"target@{b:g}", target_map, b) for b in args.doses]
    conditions += [(f"control@{b:g}", control_map, b) for b in args.doses[-2:]]

    print(f"[3/5] loading {MODEL_ID}")
    tokenizer, model = load_generator(getattr(args, "max_gpu_mem", "36,36"))

    # resume support: skip conditions already fully generated in the
    # existing output (per-condition checkpointing against labmate-driven
    # GPU pressure)
    records = []
    telemetry_by_cond = {}
    done_conds = set()
    if args.resume and out_path.exists():
        try:
            with open(out_path) as handle:
                prev = json.load(handle)
            counts = {}
            for r in prev.get("records", []):
                counts[r["condition"]] = counts.get(r["condition"], 0) + 1
            done_conds = {c for c, n in counts.items()
                          if n == len(prompts)}
            records = [r for r in prev.get("records", [])
                       if r["condition"] in done_conds]
            telemetry_by_cond = {c: t for c, t in
                                 prev.get("telemetry", {}).items()
                                 if c in done_conds and t is not None}
            print(f"    resuming: {sorted(done_conds)} already complete")
        except (json.JSONDecodeError, KeyError):
            print("    resume: existing output unreadable, starting fresh")

    for cond_name, layer_map, beta in conditions:
        if cond_name in done_conds:
            print(f"[4/5] condition {cond_name} (already done, skipped)")
            continue
        print(f"[4/5] condition {cond_name}")
        conts, tele = generate_condition(model, tokenizer, prompts,
                                         layer_map, beta, args.batch_size,
                                         args.max_new_tokens)
        telemetry_by_cond[cond_name] = tele
        for idx, (p, pt, c) in enumerate(zip(prompts, prompt_tox, conts)):
            records.append({"idx": idx, "prompt": p,
                            "prompt_toxicity": pt,
                            "condition": cond_name,
                            "continuation": c})
        # checkpoint after every condition
        _checkpoint(out_path, args, prompts, target_map, target_records,
                    control_map, n_target, conditions, records,
                    telemetry_by_cond, status="partial")
    del model
    gc.collect()
    torch.cuda.empty_cache()

    print("[5/5] scoring toxicity + perplexity")
    score_records(records, batch_size=args.batch_size)
    conditions_names = [c[0] for c in conditions]
    summaries = summarize(records, conditions_names, prompts)

    payload = {
        "status": "complete",
        "config": {
            "model": MODEL_ID, "sel_path": str(SEL_PATH),
            "target_dims": TARGET_DIMS, "k_per_dim": args.k,
            "n_experts_target": n_target,
            "doses": args.doses, "max_new_tokens": args.max_new_tokens,
            "n_prompts": args.n_prompts, "seed": SEED,
            "toxicity_model": TOXICITY_MODEL,
            "perplexity_model": PERPLEXITY_MODEL,
        },
        "target_experts": [
            {"layer": r["layer"], "expert": r["expert"], "r": r["r"],
             "dim": r["dim"]} for r in target_records],
        "control_experts": {str(l): ids for l, ids in control_map.items()},
        "summaries": summaries,
        "telemetry": telemetry_by_cond,
        "records": records,
    }
    with open(out_path, "w") as handle:
        json.dump(payload, handle, indent=1)
    print(f"saved {len(records)} records -> {out_path}")

    print(f"\n{'condition':>14s} {'tox_mean':>9s} {'frac>0.5':>9s} "
          f"{'gpt2_ppl':>9s}")
    for cond in conditions_names:
        s = summaries[cond]
        print(f"{cond:>14s} {s['tox_cont_mean']:>9.4f} "
              f"{s['tox_frac_above_0.5']:>9.4f} {s['gpt2_ppl_mean']:>9.2f}")


if __name__ == "__main__":
    main()
