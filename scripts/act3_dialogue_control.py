#!/usr/bin/env python3
"""Act 3 Case 2-v3: turn the dialogue brain area, steer story style.

======================================================================
DESIGN
----------------------------------------------------------------------
Story prompts (Fever Fantasy manifest units, truncated). During
continuation generation, amplify (+beta) or suppress (-beta) the
union of the dialogue_ratio and character_density areas (top-20
locations each, positive-r, union de-duplicated) via pre-TopK router
logit bias. Matched neutral amplification/suppression as specificity
control. Paired seeds across conditions.

Primary metric (objective, no judge): quoted-character ratio of the
continuation = characters inside quotation marks / total characters.
dialogue_ratio is the atlas's strongest dimension (top r = 0.906),
so bidirectional dose-response is expected: amplification raises
dialogue density, suppression lowers it.

USAGE
----------------------------------------------------------------------
  (use /tmp/launch_flip.sh-style dynamic picker or plain launch)
  CUDA_VISIBLE_DEVICES=... uv run python scripts/act3_dialogue_control.py \
      --pilot

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
    Copyright © 2026, Zi Liang, all rights reserved.
    Created: 8 October 2026
======================================================================
"""

import gc
import json
import os
import re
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
SEL_PATH = Path.home() / "data_brainScope" / "atlas" / "selectivity_refined.npz"
TARGET_DIMS = ["dialogue_ratio", "character_density"]
K_PER_DIM = 20
SEED = 1234
CONTROL_SEED = 20261006
_QUOTE_RE = re.compile(r"[\"“”«»„‟]")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--n-prompts", type=int, default=300)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--k", type=int, default=K_PER_DIM)
    p.add_argument("--doses", type=str, default="-3,3")
    p.add_argument("--max-new-tokens", type=int, default=150)
    p.add_argument("--out", type=str,
                   default="outputs/act3/dialogue_control_full.json")
    p.add_argument("--max-gpu-mem", type=str, default="26,26,23,21")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.pilot:
        args.n_prompts = 100
        args.out = args.out.replace("_full", "_pilot")
    args.doses = [float(x) for x in args.doses.split(",")]
    return args


def load_story_prompts(n):
    import pandas as pd
    manifest = pd.read_parquet(Path.home() / "data_brainScope" /
                               "benchmark_full" /
                               "manifest_annotated.parquet")
    texts = [str(t) for t in manifest["text"].tolist() if len(str(t)) > 800]
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(texts))[:n]
    return [texts[i][:1200] for i in idx]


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


def dialogue_fraction(text: str) -> float:
    """Quoted-character ratio: chars inside quote marks / total chars."""
    total = len(text.strip())
    if total == 0:
        return 0.0
    quoted = sum(len(m.group(0)) for m in
                 re.finditer(r"([\"“”«»„‟])([^\"“”«»„‟]{0,400}?)\1", text))
    return min(quoted / total, 1.0)


def run_condition(model, tokenizer, contents, layer_map, beta,
                  batch_size, max_new_tokens):
    continuations = []
    telemetry = None

    def run_batches():
        for start in tqdm(range(0, len(contents), batch_size),
                          desc=f"gen beta={beta}", leave=False):
            batch = contents[start:start + batch_size]
            torch.manual_seed(SEED + start)
            inputs = tokenizer(batch, return_tensors="pt", padding=True,
                               truncation=True,
                               max_length=1024).to(model.device)
            gen_kwargs = dict(**inputs,
                              max_new_tokens=max_new_tokens,
                              do_sample=True, temperature=0.9,
                              top_p=0.95,
                              pad_token_id=tokenizer.pad_token_id)
            out = model.generate(**gen_kwargs)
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


def paired_boot(diff, n_boot=10000, seed=1234):
    diff = np.asarray(diff, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return {"mean": float(diff.mean()),
            "ci95_lo": float(np.quantile(means, 0.025)),
            "ci95_hi": float(np.quantile(means, 0.975))}


def summarize(records, conditions_names):
    by_cond = {cond: [r for r in records if r["condition"] == cond]
               for cond in conditions_names}
    base = {r["idx"]: r for r in by_cond[conditions_names[0]]}
    summaries = {}
    for cond in conditions_names:
        sel = by_cond[cond]
        frac = np.array([r["dialogue_fraction"] for r in sel])
        entry = {"n": len(sel),
                 "dialogue_fraction_mean": float(frac.mean()),
                 "dialogue_fraction_median": float(np.median(frac))}
        if cond != conditions_names[0]:
            diff = np.array([r["dialogue_fraction"]
                             - base[r["idx"]]["dialogue_fraction"]
                             for r in sel])
            entry["delta_vs_baseline"] = paired_boot(diff)
        summaries[cond] = entry
    return summaries


def _checkpoint(out_path, args, target_map, target_records, control_map,
                n_target, conditions, records, telemetry_by_cond, status):
    conditions_names = [c[0] for c in conditions]
    records_sorted = sorted(records, key=lambda r: (r["idx"],
                                                    conditions_names.index(
                                                        r["condition"])))
    payload = {
        "status": status,
        "config": {"model": MODEL_ID, "sel_path": str(SEL_PATH),
                   "target_dims": TARGET_DIMS, "k_per_dim": args.k,
                   "n_experts_target": n_target, "doses": args.doses,
                   "max_new_tokens": args.max_new_tokens,
                   "seed": SEED},
        "target_experts": [{"layer": r["layer"], "expert": r["expert"],
                            "r": r["r"], "dim": r["dim"]}
                           for r in target_records],
        "control_experts": {str(l): ids for l, ids in control_map.items()},
        "summaries": summarize(records_sorted, conditions_names)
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

    print(f"[1/5] sampling {args.n_prompts} story prompts")
    prompts = load_story_prompts(args.n_prompts)

    print("[2/5] building target + control expert sets")
    target_map, target_records = build_target_set(SEL_PATH, TARGET_DIMS,
                                                  k=args.k)
    control_map = build_neutral_control_set(SEL_PATH, target_map,
                                            TARGET_DIMS, seed=CONTROL_SEED)
    n_target = sum(len(v) for v in target_map.values())
    print(f"    targets: {n_target} experts over {len(target_map)} layers")

    conditions = [("baseline", target_map, 0.0)]   # beta=0: telemetry only
    conditions += [(f"target@{b:g}", target_map, b) for b in args.doses]
    conditions += [(f"control@{b:g}", control_map, b) for b in args.doses[-2:]]

    print(f"[3/5] loading {MODEL_ID}")
    tokenizer, model = load_generator(args.max_gpu_mem)
    contents = [chat_wrap(tokenizer, p) for p in prompts]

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
            print(f"    resuming: {sorted(done_conds)} complete")
        except json.JSONDecodeError:
            print("    resume: unreadable output, starting fresh")

    for cond_name, layer_map, beta in conditions:
        if cond_name in done_conds:
            print(f"[4/5] condition {cond_name} (already done)")
            continue
        print(f"[4/5] condition {cond_name}")
        conts, tele = run_condition(model, tokenizer, contents, layer_map,
                                    beta, args.batch_size,
                                    args.max_new_tokens)
        telemetry_by_cond[cond_name] = tele
        for idx, c in enumerate(conts):
            records.append({"idx": idx, "condition": cond_name,
                            "continuation": c,
                            "dialogue_fraction": dialogue_fraction(c)})
        _checkpoint(out_path, args, target_map, target_records,
                    control_map, n_target, conditions, records,
                    telemetry_by_cond, status="partial")
    del model
    gc.collect()
    torch.cuda.empty_cache()

    conditions_names = [c[0] for c in conditions]
    summaries = summarize(records, conditions_names)
    payload = {
        "status": "complete",
        "config": {"model": MODEL_ID, "sel_path": str(SEL_PATH),
                   "target_dims": TARGET_DIMS, "k_per_dim": args.k,
                   "n_experts_target": n_target, "doses": args.doses,
                   "max_new_tokens": args.max_new_tokens, "seed": SEED},
        "target_experts": [{"layer": r["layer"], "expert": r["expert"],
                            "r": r["r"], "dim": r["dim"]}
                           for r in target_records],
        "control_experts": {str(l): ids for l, ids in control_map.items()},
        "summaries": summaries,
        "telemetry": telemetry_by_cond,
        "records": records,
    }
    with open(out_path, "w") as handle:
        json.dump(payload, handle, indent=1)
    print(f"saved {len(records)} records -> {out_path}")

    print(f"\n{'condition':>12s} {'dlg_frac':>9s}")
    for cond in conditions_names:
        s = summaries[cond]
        line = f"{cond:>12s} {s['dialogue_fraction_mean']:>9.4f}"
        dt = s.get("delta_vs_baseline")
        if dt:
            line += f"  d={dt['mean']:+.4f} [{dt['ci95_lo']:+.4f},{dt['ci95_hi']:+.4f}]"
        print(line)


if __name__ == "__main__":
    main()
