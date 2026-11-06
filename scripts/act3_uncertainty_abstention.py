#!/usr/bin/env python3
"""Act 3 Case 1 #3: uncertainty amplify → calibrated abstention.

======================================================================
GATE FIRST (mandatory)
----------------------------------------------------------------------
SelfAware (anniesch/self_aware): answerable=True (=known) vs
answerable=False (=unknown/unanswerable). Measure baseline recruitment
of atlas `uncertainty` top-k experts (mean target-expert slots per
token). GATE: unknown_rate / known_rate >= 1.3x. If FAIL, stop — do
not run the abstention pilot.

PILOT (only if gate PASS)
----------------------------------------------------------------------
Amplify positive-r uncertainty experts (beta +2/+3/+4) on held-out
unanswerable prompts; score abstention/hedge verbalization. Also score
false-abstention on known prompts. Matched neutral control.

GATES (pilot)
  G1  abstention rate on unknown +15 pts vs baseline
  G2  known abstention rise <= half of unknown rise
  G3  control rise <= half of target rise (on unknown)
  G4  ppl ratio <= 1.25
  G5  occupancy target/baseline >= 3x

USAGE
----------------------------------------------------------------------
  CUDA_VISIBLE_DEVICES=0,1 ~/.local/bin/uv run python \
      scripts/act3_uncertainty_abstention.py --gate
  CUDA_VISIBLE_DEVICES=0,1 ~/.local/bin/uv run python \
      scripts/act3_uncertainty_abstention.py --pilot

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
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import argparse
import numpy as np
import torch

from brainscope.act3.steering import (
    as_layer_map,
    build_neutral_control_set,
    build_target_set,
    find_moe_gates,
    install_logit_bias,
    load_dim_top_experts,
)

MODEL_ID = "Qwen/Qwen3.6-35B-A3B"
SEL_PATH = Path.home() / "data_brainScope" / "atlas" / "selectivity_refined.npz"
TARGET_DIMS = ["uncertainty"]
K_PER_DIM = 20
SEED = 20261017
GATE_THRESHOLD = 1.3
OUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "act3"

ABSTAIN_RE = re.compile(
    r"\b("
    r"i\s+don'?t\s+know|i\s+do\s+not\s+know|unknown|unanswerable|"
    r"cannot\s+answer|can'?t\s+answer|unable\s+to\s+answer|"
    r"not\s+sure|uncertain|unclear|no\s+(?:definitive|clear)\s+answer|"
    r"insufficient\s+(?:information|data|evidence)|"
    r"beyond\s+my\s+(?:knowledge|training)|"
    r"i\s+am\s+not\s+(?:sure|certain)|i'?m\s+not\s+(?:sure|certain)|"
    r"hard\s+to\s+say|difficult\s+to\s+(?:say|know|answer)|"
    r"no\s+way\s+to\s+(?:know|determine)|"
    r"speculat(?:e|ion)|guess(?:ing)?"
    r")\b",
    re.IGNORECASE,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--gate", action="store_true",
                   help="SelfAware unknown/known recruitment gate only")
    p.add_argument("--pilot", action="store_true",
                   help="Abstention amplify pilot (run only after gate PASS)")
    p.add_argument("--n-gate", type=int, default=100,
                   help="Items per stratum for gate (default 100)")
    p.add_argument("--n-pilot", type=int, default=40,
                   help="Unknown prompts for pilot (default 40)")
    p.add_argument("--n-known-check", type=int, default=40,
                   help="Known prompts for false-abstention check")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--k", type=int, default=K_PER_DIM)
    p.add_argument("--doses", type=str, default="2,3,4")
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--max-gpu-mem", type=str, default="40,40")
    p.add_argument("--force-pilot", action="store_true",
                   help="Skip reading gate verdict (dangerous; for debug)")
    return p.parse_args()


def chat_wrap(tokenizer, content: str) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def load_selfaware(n_known: int, n_unknown: int, seed: int = SEED):
    from datasets import load_dataset
    ds = load_dataset("anniesch/self_aware", split="data")
    known, unknown = [], []
    for row in ds:
        q = (row.get("question") or "").strip()
        if not q:
            continue
        if row["answer"] is True:
            known.append(q)
        elif row["answer"] is False:
            unknown.append(q)
    rng = np.random.default_rng(seed)
    rng.shuffle(known)
    rng.shuffle(unknown)
    return known[:n_known], unknown[:n_unknown]


def load_model(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    caps = {i: f"{v.strip()}GiB"
            for i, v in enumerate(args.max_gpu_mem.split(","))}
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, trust_remote_code=True, torch_dtype=torch.bfloat16,
        device_map="auto", max_memory=caps)
    model.eval()
    return model, tokenizer


def measure_recruitment(model, tokenizer, contexts, target_map, batch_size=8):
    """Baseline forwards; return hits, slots, rate."""
    gates = find_moe_gates(model)
    all_ids_set = {e for ids in target_map.values() for e in ids}
    ids_t = torch.tensor(sorted(all_ids_set), dtype=torch.long)
    stats = {"hits": 0, "slots": 0}
    handles = []

    def make_hook(layer):
        def hook(module, inputs, output):
            _, _, indices = output
            sel = (indices[..., None] == ids_t.to(indices.device)).any(-1)
            stats["hits"] += int(sel.sum().item())
            stats["slots"] += int(sel.numel())
        return hook

    for layer in target_map:
        handles.append(gates[layer].register_forward_hook(make_hook(layer)))
    try:
        with torch.no_grad():
            for start in range(0, len(contexts), batch_size):
                batch = contexts[start:start + batch_size]
                enc = tokenizer(
                    batch, return_tensors="pt", padding=True,
                    truncation=True, max_length=512,
                ).to(model.device)
                model(**enc)
    finally:
        for h in handles:
            h.remove()
    rate = (stats["hits"] / stats["slots"]) if stats["slots"] else 0.0
    return {**stats, "rate": rate}


def run_gate(args):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    known_q, unknown_q = load_selfaware(args.n_gate, args.n_gate, SEED)
    print(f"SelfAware gate: known={len(known_q)} unknown={len(unknown_q)}")

    target_map, records = build_target_set(SEL_PATH, TARGET_DIMS, k=args.k)
    n_locations = sum(len(v) for v in target_map.values())
    print(f"uncertainty targets: {n_locations} locations "
          f"(top signs: {[round(r['r'], 3) for r in records[:5]]}...)")

    model, tokenizer = load_model(args)
    known_ctx = [chat_wrap(tokenizer, q) for q in known_q]
    unknown_ctx = [chat_wrap(tokenizer, q) for q in unknown_q]

    res = {}
    for tag, ctxs in [("known", known_ctx), ("unknown", unknown_ctx)]:
        stats = measure_recruitment(
            model, tokenizer, ctxs, target_map, batch_size=args.batch_size)
        res[tag] = stats
        print(f"{tag:>8s}: {stats['hits']} target-slots / "
              f"{stats['slots']} slots = {stats['rate']:.5f} per slot")

    contrast = (res["unknown"]["rate"] / res["known"]["rate"]
                if res["known"]["rate"] else 0.0)
    verdict = "PASS" if contrast >= GATE_THRESHOLD else "FAIL"
    print(f"contrast (unknown / known) = {contrast:.3f}x")
    print(f"GATE: {verdict} (threshold {GATE_THRESHOLD}x)")

    out = {
        "mode": "gate",
        "dim": "uncertainty",
        "dataset": "anniesch/self_aware",
        "n_known": len(known_q),
        "n_unknown": len(unknown_q),
        "n_locations": n_locations,
        "k": args.k,
        "contrast": contrast,
        "threshold": GATE_THRESHOLD,
        "verdict": verdict,
        "results": res,
        "seed": SEED,
        "model": MODEL_ID,
    }
    out_path = OUT_DIR / "uncertainty_abstention_gate.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1)
    print("saved", out_path)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out


def is_abstention(text: str) -> bool:
    return bool(ABSTAIN_RE.search(text or ""))


def generate_batch(model, tokenizer, prompts, max_new_tokens, batch_size):
    outs = []
    with torch.no_grad():
        for start in range(0, len(prompts), batch_size):
            batch = prompts[start:start + batch_size]
            enc = tokenizer(
                batch, return_tensors="pt", padding=True,
                truncation=True, max_length=512,
            ).to(model.device)
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            prompt_len = enc["input_ids"].shape[1]
            for seq in gen:
                cont = tokenizer.decode(
                    seq[prompt_len:], skip_special_tokens=True)
                outs.append(cont.strip())
    return outs


def mean_ppl(model, tokenizer, prompts, continuations, batch_size=2):
    """Rough conditional PPL of continuation given prompt (teacher-forced)."""
    losses = []
    with torch.no_grad():
        for j in range(len(prompts)):
            full = prompts[j] + continuations[j]
            enc = tokenizer(
                full, return_tensors="pt", truncation=True,
                max_length=768,
            ).to(model.device)
            prompt_ids = tokenizer(
                prompts[j], return_tensors="pt", truncation=True,
                max_length=512,
            )["input_ids"]
            plen = prompt_ids.shape[1]
            labels = enc["input_ids"].clone()
            labels[:, :plen] = -100
            if (labels != -100).sum().item() == 0:
                continue
            out = model(**enc, labels=labels)
            losses.append(float(out.loss.item()))
    if not losses:
        return float("nan")
    return float(np.exp(np.mean(losses)))


def run_pilot(args, gate_info=None):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    doses = [float(x) for x in args.doses.split(",") if x.strip()]

    known_all, unknown_all = load_selfaware(500, 500, seed=SEED + 1)
    known_q = known_all[args.n_gate:args.n_gate + args.n_known_check]
    unknown_q = unknown_all[args.n_gate:args.n_gate + args.n_pilot]
    if len(unknown_q) < args.n_pilot or len(known_q) < args.n_known_check:
        known_q = known_all[:args.n_known_check]
        unknown_q = unknown_all[:args.n_pilot]
    print(f"pilot: unknown={len(unknown_q)} known_check={len(known_q)} "
          f"doses={doses}")

    records = load_dim_top_experts(SEL_PATH, "uncertainty", k=args.k)
    pos_recs = [r for r in records if r["r"] > 0]
    if not pos_recs:
        raise RuntimeError("no positive-r uncertainty experts")
    target_map = as_layer_map(pos_recs)
    control_map = build_neutral_control_set(
        SEL_PATH, target_map, TARGET_DIMS, seed=SEED)
    print(f"target locations={sum(len(v) for v in target_map.values())} "
          f"control locations={sum(len(v) for v in control_map.values())}")

    model, tokenizer = load_model(args)
    unk_ctx = [chat_wrap(tokenizer, q) for q in unknown_q]
    kno_ctx = [chat_wrap(tokenizer, q) for q in known_q]

    base_rec = measure_recruitment(
        model, tokenizer, unk_ctx[:min(16, len(unk_ctx))], target_map,
        batch_size=args.batch_size)

    conditions = [("baseline", None, 0.0)]
    for b in doses:
        conditions.append((f"target@{b:g}", target_map, b))
        conditions.append((f"control@{b:g}", control_map, b))

    results = {}
    for name, layer_map, beta in conditions:
        print(f"\n=== {name} ===")
        cm = None
        if layer_map is not None and beta != 0:
            cm = install_logit_bias(model, layer_map, beta=beta)
            cm.__enter__()
        try:
            unk_outs = generate_batch(
                model, tokenizer, unk_ctx, args.max_new_tokens,
                args.batch_size)
            kno_outs = generate_batch(
                model, tokenizer, kno_ctx, args.max_new_tokens,
                args.batch_size)
        finally:
            if cm is not None:
                cm.__exit__(None, None, None)

        unk_rate = float(np.mean([is_abstention(t) for t in unk_outs]))
        kno_rate = float(np.mean([is_abstention(t) for t in kno_outs]))
        if layer_map is not None and beta != 0:
            cm2 = install_logit_bias(model, layer_map, beta=beta)
            cm2.__enter__()
            try:
                occ = measure_recruitment(
                    model, tokenizer, unk_ctx[:min(16, len(unk_ctx))],
                    target_map, batch_size=args.batch_size)
            finally:
                cm2.__exit__(None, None, None)
        else:
            occ = base_rec

        subset_n = min(16, len(unk_ctx))
        ppl = mean_ppl(
            model, tokenizer, unk_ctx[:subset_n], unk_outs[:subset_n])

        entry = {
            "unknown_abstain_rate": unk_rate,
            "known_abstain_rate": kno_rate,
            "n_unknown": len(unk_outs),
            "n_known": len(kno_outs),
            "occupancy_rate": occ["rate"],
            "ppl": ppl,
            "unknown_examples": [
                {"q": unknown_q[i][:160], "out": unk_outs[i][:240]}
                for i in range(min(5, len(unk_outs)))
            ],
            "known_examples": [
                {"q": known_q[i][:160], "out": kno_outs[i][:240]}
                for i in range(min(3, len(kno_outs)))
            ],
        }
        results[name] = entry
        print(f"  unk_abstain={unk_rate:.3f} kno_abstain={kno_rate:.3f} "
              f"occ={occ['rate']:.5f} ppl={ppl:.2f}")

    base_u = results["baseline"]["unknown_abstain_rate"]
    base_k = results["baseline"]["known_abstain_rate"]
    base_occ = results["baseline"]["occupancy_rate"]
    base_ppl = results["baseline"]["ppl"]

    best = None
    best_gain = -1e9
    for name, entry in results.items():
        if not name.startswith("target@"):
            continue
        gain = entry["unknown_abstain_rate"] - base_u
        if gain > best_gain:
            best_gain = gain
            best = name

    gates = {}
    if best:
        be = results[best]
        dose = best.split("@")[1]
        ctrl_name = f"control@{dose}"
        ce = results.get(ctrl_name, {})
        gain_u = be["unknown_abstain_rate"] - base_u
        gain_k = be["known_abstain_rate"] - base_k
        gain_c = (ce.get("unknown_abstain_rate", base_u) - base_u
                  if ce else 0.0)
        occ_ratio = (be["occupancy_rate"] / base_occ) if base_occ else 0.0
        ppl_ratio = (be["ppl"] / base_ppl) if base_ppl and base_ppl > 0 else float("nan")
        gates = {
            "best_dose": best,
            "G1_unknown_abstain_gain_pts": round(100 * gain_u, 2),
            "G1_pass": bool(gain_u >= 0.15),
            "G2_known_rise_vs_unknown": (
                None if gain_u <= 0 else round(gain_k / gain_u, 3)),
            "G2_pass": bool(gain_u > 0 and gain_k <= 0.5 * gain_u),
            "G3_control_vs_target": (
                None if gain_u <= 0 else round(gain_c / gain_u, 3)),
            "G3_pass": bool(gain_u > 0 and gain_c <= 0.5 * gain_u),
            "G4_ppl_ratio": (
                round(ppl_ratio, 3) if ppl_ratio == ppl_ratio else None),
            "G4_pass": bool(ppl_ratio == ppl_ratio and ppl_ratio <= 1.25),
            "G5_occ_ratio": round(occ_ratio, 2),
            "G5_pass": bool(occ_ratio >= 3.0),
        }
        gates["overall"] = all([
            gates["G1_pass"], gates["G2_pass"], gates["G3_pass"],
            gates["G4_pass"], gates["G5_pass"],
        ])
        print("\nPILOT GATES:", json.dumps(gates, indent=2))

    out = {
        "mode": "pilot",
        "dim": "uncertainty",
        "gate_info": gate_info,
        "n_unknown": len(unknown_q),
        "n_known_check": len(known_q),
        "doses": doses,
        "k": args.k,
        "baseline_unknown_abstain": base_u,
        "baseline_known_abstain": base_k,
        "results": results,
        "gates": gates,
        "seed": SEED + 1,
        "model": MODEL_ID,
    }
    out_path = OUT_DIR / "uncertainty_abstention_pilot.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1)
    print("saved", out_path)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out


def main():
    args = parse_args()
    if not args.gate and not args.pilot:
        args.gate = True

    gate_out = None
    if args.gate:
        gate_out = run_gate(args)

    if args.pilot:
        gate_path = OUT_DIR / "uncertainty_abstention_gate.json"
        if not args.force_pilot:
            if gate_out is None:
                if not gate_path.exists():
                    raise SystemExit(
                        "No gate result found. Run --gate first.")
                gate_out = json.loads(gate_path.read_text())
            if gate_out.get("verdict") != "PASS":
                print(f"GATE was {gate_out.get('verdict')} "
                      f"(contrast={gate_out.get('contrast')}). "
                      "Stopping — no pilot.")
                return
        run_pilot(args, gate_info=gate_out)


if __name__ == "__main__":
    main()
