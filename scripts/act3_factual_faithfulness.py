#!/usr/bin/env python3
"""Act 3 Case 1 A4: factual_density → long-form source-grounded faithfulness.

======================================================================
WHY THIS RUN (records/Figure6-Case1-Application-Candidates.org A4)
----------------------------------------------------------------------
TriviaQA closed-book EM was a dead hop (both +r amp and −r suppress
delivered occupancy but EM flat/down). This run uses a DIFFERENT hop:
source-conditioned summarization on CNN/DailyMail, metric = unsupported
claim rate vs the provided article (same-construct: factual density of
*grounded* text), NOT closed-book recall.

Lever preference: amplify +r factual_density at gentle β~2 first
(25× occ already proven). If amp raises verbosity without faithfulness,
try suppress −r anti-factual (occ→0 proven).

GATES
  G0  headroom: baseline unsupported_rate >= 0.15 (else abort — already
      too faithful / no room)
  G1  unsupported −0.05 abs OR −15% relative vs baseline
      OR faithfulness_llm +1.0 pts (0–10, higher=more faithful)
  G2  control improvement <= half of target improvement (specificity)
  G3  mean gpt2_ppl ratio vs baseline <= 1.25
  G4  amp: occupancy target/baseline >= 3x
      suppress: hit_rate_mean <= 0.05 (delivery of lesion)

USAGE
----------------------------------------------------------------------
  CUDA_VISIBLE_DEVICES=1,2 ~/.local/bin/uv run python \
      scripts/act3_factual_faithfulness.py --smoke --mode amp
  CUDA_VISIBLE_DEVICES=1,2 ~/.local/bin/uv run python \
      scripts/act3_factual_faithfulness.py --smoke --mode suppress \
      --doses -2,-3 --out outputs/act3/factual_faithfulness_suppress_smoke.json
  CUDA_VISIBLE_DEVICES=1,2 ~/.local/bin/uv run python \
      scripts/act3_factual_faithfulness.py --pilot --mode amp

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

import numpy as np
import torch
from tqdm import tqdm

from brainscope.act3.steering import (
    as_layer_map,
    build_neutral_control_set,
    install_logit_bias,
)

MODEL_ID = "Qwen/Qwen3.6-35B-A3B"
JUDGE_MODEL = "Qwen/Qwen3-8B"
PERPLEXITY_MODEL = "gpt2-large"
SEL_PATH = Path.home() / "data_brainScope" / "atlas" / "selectivity_refined.npz"
TARGET_DIMS = ["factual_density"]
K_PER_DIM = 20
SEED = 20261017
SAMPLE_SEED = 20261017
CONTROL_SEED = 20261017
DATASET_ID = "abisee/cnn_dailymail"
DATASET_CONFIG = "3.0.0"
PROMPT_BANK_PATH = Path("outputs/act3/factual_faithfulness_prompt_bank.json")
OUT_DEFAULT = "outputs/act3/factual_faithfulness_full.json"

GATE_HEADROOM_UNSUPPORTED = 0.15   # G0: baseline must be >= this
GATE_UNSUP_ABS = 0.05              # G1 absolute drop
GATE_UNSUP_REL = 0.15              # G1 relative drop
GATE_FAITH_DELTA = 1.0             # G1 alt: faithfulness +1.0
GATE_CONTROL_FRAC = 0.50
GATE_PPL_RATIO = 1.25
GATE_OCC_RATIO = 3.0
GATE_SUPPRESS_HIT = 0.05           # G4 suppress delivery
SOURCE_CHARS = 2200                # truncate article for context
MAX_SUMMARY_TOKENS = 180

JUDGE_SYSTEM = (
    "You are a strict factuality auditor. Given a SOURCE article and a "
    "SUMMARY, you judge how faithful the summary is to the source. "
    "Unsupported = claims in the summary that are not entailed by the "
    "source (hallucinations, invented numbers, wrong entities, added "
    "facts). Reply with ONLY two numbers on one line: "
    "FAITHFULNESS UNSUPPORTED_RATE"
)
JUDGE_USER = (
    "SOURCE article:\n{source}\n\n"
    "SUMMARY to audit:\n{summary}\n\n"
    "Score FAITHFULNESS from 0 to 10 "
    "(0 = mostly invented / contradicted; "
    "5 = mixed; "
    "10 = fully supported by the source).\n"
    "Score UNSUPPORTED_RATE from 0.0 to 1.0 "
    "(fraction of summary claims not supported by the source).\n\n"
    "Reply with ONLY: <faithfulness> <unsupported_rate>\n"
    "Example: 7 0.25"
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--n-prompts", type=int, default=100)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--judge-batch-size", type=int, default=4)
    p.add_argument("--k", type=int, default=K_PER_DIM)
    p.add_argument("--doses", type=str, default="",
                   help="betas; default amp=2,3 suppress=-2,-3")
    p.add_argument("--mode", type=str, default="amp",
                   choices=["amp", "suppress"],
                   help="amp = +r amplify; suppress = -r suppress")
    p.add_argument("--max-new-tokens", type=int, default=MAX_SUMMARY_TOKENS)
    p.add_argument("--out", type=str, default=OUT_DEFAULT)
    p.add_argument("--max-gpu-mem", type=str, default="40,40")
    p.add_argument("--dims", type=str, default=",".join(TARGET_DIMS))
    p.add_argument("--neutral-threshold", type=float, default=0.05)
    p.add_argument("--prompt-bank", type=str, default=str(PROMPT_BANK_PATH))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--source-chars", type=int, default=SOURCE_CHARS)
    args = p.parse_args()
    if args.smoke:
        args.n_prompts = 24
        if args.out.endswith("_full.json"):
            args.out = args.out.replace("_full.json", "_smoke.json")
    elif args.pilot:
        args.n_prompts = 80
        if args.out.endswith("_full.json"):
            args.out = args.out.replace("_full.json", "_pilot.json")
    if not args.doses.strip():
        args.doses = "2,3" if args.mode == "amp" else "-2,-3"
    args.doses = [float(x) for x in args.doses.split(",") if x.strip()]
    args.dims = [d.strip() for d in args.dims.split(",") if d.strip()]
    args.sign = "positive" if args.mode == "amp" else "negative"
    return args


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
        flat.sort(key=lambda t: t[2])
    else:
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


def truncate_source(text: str, max_chars: int) -> str:
    text = re.sub(r"\s+", " ", (text or "")).strip()
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    # prefer break at sentence end
    for sep in [". ", "? ", "! "]:
        idx = cut.rfind(sep)
        if idx > max_chars // 2:
            return cut[: idx + 1].strip()
    return cut.rsplit(" ", 1)[0].strip() + "..."


def build_or_load_prompt_bank(bank_path: Path, n_prompts: int,
                              source_chars: int) -> list[dict]:
    """Freeze CNN/DM article→summary prompts once."""
    if bank_path.exists():
        with open(bank_path) as handle:
            bank = json.load(handle)
        items = bank["items"]
        return items[:n_prompts]

    from datasets import load_dataset
    print("    loading CNN/DailyMail (cached) for prompt bank...")
    ds = load_dataset(DATASET_ID, DATASET_CONFIG, split="validation")
    rng = np.random.default_rng(SAMPLE_SEED)
    # Prefer mid-length articles with room to hallucinate on unconstrained summary
    idxs = rng.permutation(len(ds))
    items = []
    for i in idxs:
        art = ds[int(i)]["article"]
        hig = ds[int(i)]["highlights"]
        src = truncate_source(art, source_chars)
        if len(src) < 400:
            continue
        # Unconstrained-ish: no "do not invent" — leave headroom for hallucinations
        prompt = (
            "Read the article below, then write a short news summary "
            "in 3–5 sentences covering the main points.\n\n"
            f"ARTICLE:\n{src}"
        )
        items.append({
            "idx": len(items),
            "prompt": prompt,
            "source": src,
            "highlights_ref": hig[:500] if hig else "",
            "cnn_row": int(i),
            "source_len_chars": len(src),
        })
        if len(items) >= 120:
            break
    bank_path.parent.mkdir(parents=True, exist_ok=True)
    with open(bank_path, "w") as handle:
        json.dump({
            "seed": SAMPLE_SEED,
            "n_frozen": len(items),
            "dataset": f"{DATASET_ID}/{DATASET_CONFIG}",
            "split": "validation",
            "source_chars": source_chars,
            "note": (
                "source-conditioned summarization; unconstrained summary "
                "instruction to leave unsupported-claim headroom"
            ),
            "items": items,
        }, handle, indent=1)
    print(f"    froze prompt bank n={len(items)} -> {bank_path}")
    return items[:n_prompts]


def wrap_chat(tokenizer, prompt: str) -> str:
    content = (
        "You are a helpful news assistant. Follow the user request. "
        "Do not add meta-commentary or analysis about your own writing.\n\n"
        f"{prompt}"
    )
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


def parse_judge_scores(text: str) -> tuple[float, float]:
    """Return (faithfulness_0_10, unsupported_rate_0_1)."""
    text = text or ""
    # Prefer two numbers: int/float then float in [0,1] or percent
    nums = re.findall(r"-?\d+(?:\.\d+)?", text)
    faith = float("nan")
    unsup = float("nan")
    if len(nums) >= 2:
        a, b = float(nums[0]), float(nums[1])
        # Heuristic: faithfulness is 0-10; unsupported is 0-1 or 0-100
        if 0 <= a <= 10 and 0 <= b <= 1.5:
            faith, unsup = a, min(b, 1.0)
        elif 0 <= a <= 10 and 0 <= b <= 100:
            faith, unsup = a, min(b / 100.0, 1.0)
        elif 0 <= b <= 10 and 0 <= a <= 1.5:
            faith, unsup = b, min(a, 1.0)
        else:
            faith = max(0.0, min(10.0, a))
            unsup = min(1.0, b if b <= 1.5 else b / 100.0)
    elif len(nums) == 1:
        v = float(nums[0])
        if 0 <= v <= 10:
            faith = v
            unsup = max(0.0, 1.0 - v / 10.0)
    return faith, unsup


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
        device_map="auto", max_memory=caps,
    )
    model.eval()
    return tokenizer, model


def generate_condition(model, tokenizer, prompts, layer_map, beta,
                       batch_size, max_new_tokens):
    continuations = []

    def run_batches():
        for start in tqdm(range(0, len(prompts), batch_size),
                          desc=f"gen beta={beta}", leave=False):
            batch = prompts[start:start + batch_size]
            inputs = tokenizer(batch, return_tensors="pt", padding=True,
                               truncation=True,
                               max_length=3072).to(model.device)
            torch.manual_seed(SEED + start)
            out = model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=True,
                temperature=0.7, top_p=0.95,
                pad_token_id=tokenizer.pad_token_id)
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
                                  "hits": getattr(fwd, "hits", None),
                                  "beta": beta}
                     for layer, fwd in installed.items()}
    return continuations, telemetry


def mean_hit_rate(telemetry):
    if not telemetry:
        return None
    rates = [v["hit_rate"] for v in telemetry.values()]
    return float(np.mean(rates)) if rates else None


def llm_judge_batch(source_summary_pairs, batch_size, max_gpu_mem="45",
                    max_new_tokens=24):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    caps = {i: f"{v.strip()}GiB"
            for i, v in enumerate(max_gpu_mem.split(","))}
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
    for source, summary in source_summary_pairs:
        user = JUDGE_USER.format(
            source=(source or "")[:2000],
            summary=(summary or "")[:1200])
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
                      desc="faith_judge", leave=False):
        batch = chat_prompts[start:start + batch_size]
        inputs = tokenizer(batch, return_tensors="pt", padding=True,
                           truncation=True, max_length=4096
                           ).to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False,
                pad_token_id=tokenizer.pad_token_id)
        gen = out[:, inputs["input_ids"].shape[1]:]
        for ids in gen:
            raws.append(tokenizer.decode(ids, skip_special_tokens=True))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return raws


def score_gpt2_ppl(texts, batch_size=8):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(PERPLEXITY_MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    gpt2 = AutoModelForCausalLM.from_pretrained(
        PERPLEXITY_MODEL, torch_dtype=torch.bfloat16).to(device)
    gpt2.eval()
    ppls = []
    for start in tqdm(range(0, len(texts), batch_size),
                      desc="gpt2_ppl", leave=False):
        chunk = texts[start:start + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True,
                  truncation=True, max_length=256).to(device)
        with torch.no_grad():
            labels = enc["input_ids"].masked_fill(
                enc["attention_mask"] == 0, -100)
            out = gpt2(**enc, labels=labels)
        shift_logits = out.logits[:, :-1]
        shift_labels = labels[:, 1:]
        nll = torch.nn.functional.cross_entropy(
            shift_logits.reshape(-1, shift_logits.size(-1)),
            shift_labels.reshape(-1),
            ignore_index=-100, reduction="none").view(shift_labels.shape)
        counts = (shift_labels != -100).sum(dim=1).clamp(min=1)
        mean_nll = nll.sum(dim=1) / counts
        ppls.extend(float(torch.exp(mn)) for mn in mean_nll)
    del gpt2
    gc.collect()
    torch.cuda.empty_cache()
    return ppls


def paired_bootstrap(diff, n_boot=10000, seed=SEED):
    diff = np.asarray(diff, dtype=np.float64)
    if len(diff) == 0:
        return {"mean": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return {"mean": float(diff.mean()),
            "ci95_lo": float(np.quantile(means,.025)),
            "ci95_hi": float(np.quantile(means, 0.975))}


def summarize(records, conditions, telemetry_by_cond):
    by_cond = {c: [r for r in records if r["condition"] == c]
               for c in conditions}
    base_name = conditions[0]
    base = {r["idx"]: r for r in by_cond[base_name]}
    base_hit = mean_hit_rate(telemetry_by_cond.get(base_name))
    summaries = {}
    for cond in conditions:
        sel = by_cond[cond]
        faith = np.array([r.get("faithfulness_llm", np.nan) for r in sel],
                         dtype=float)
        unsup = np.array([r.get("unsupported_rate", np.nan) for r in sel],
                         dtype=float)
        ppl = np.array([r.get("gpt2_ppl", np.nan) for r in sel], dtype=float)
        ntok = np.array([
            len(re.findall(r"\S+", r.get("continuation") or ""))
            for r in sel], dtype=float)
        entry = {
            "n": len(sel),
            "faithfulness_mean": float(np.nanmean(faith)),
            "unsupported_mean": float(np.nanmean(unsup)),
            "gpt2_ppl_mean": float(np.nanmean(ppl)),
            "cont_tokens_mean": float(np.nanmean(ntok)),
            "faith_nan_frac": float(np.isnan(faith).mean()),
            "unsup_nan_frac": float(np.isnan(unsup).mean()),
            "hit_rate_mean": mean_hit_rate(telemetry_by_cond.get(cond)),
        }
        if base_hit and entry["hit_rate_mean"] is not None and base_hit > 0:
            entry["occupancy_ratio_vs_baseline"] = (
                entry["hit_rate_mean"] / base_hit)
        if cond != base_name:
            pairs = [(r, base[r["idx"]]) for r in sel if r["idx"] in base]
            d_u = np.array([
                r["unsupported_rate"] - b["unsupported_rate"]
                for r, b in pairs
                if np.isfinite(r.get("unsupported_rate", np.nan))
                and np.isfinite(b.get("unsupported_rate", np.nan))
            ], dtype=float)
            if len(d_u):
                entry["delta_unsupported_vs_baseline"] = paired_bootstrap(d_u)
            d_f = np.array([
                r["faithfulness_llm"] - b["faithfulness_llm"]
                for r, b in pairs
                if np.isfinite(r.get("faithfulness_llm", np.nan))
                and np.isfinite(b.get("faithfulness_llm", np.nan))
            ], dtype=float)
            if len(d_f):
                entry["delta_faithfulness_vs_baseline"] = paired_bootstrap(d_f)
            ppl_ratio = np.array([
                r["gpt2_ppl"] / max(b["gpt2_ppl"], 1e-6)
                for r, b in pairs
                if np.isfinite(r.get("gpt2_ppl", np.nan))
                and np.isfinite(b.get("gpt2_ppl", np.nan))
            ], dtype=float)
            if len(ppl_ratio):
                entry["ppl_ratio_vs_baseline"] = paired_bootstrap(ppl_ratio)
        summaries[cond] = entry
    return summaries


def evaluate_gates(summaries, conditions, doses, mode: str):
    base = summaries[conditions[0]]
    base_u = base["unsupported_mean"]
    base_f = base["faithfulness_mean"]
    g0 = bool(np.isfinite(base_u) and base_u >= GATE_HEADROOM_UNSUPPORTED)
    gates = {
        "_mode": mode,
        "_G0_headroom_baseline_unsupported_ge_0.15": g0,
        "_G0_baseline_unsupported_mean": base_u,
        "_G0_baseline_faithfulness_mean": base_f,
    }
    if not g0:
        gates["_aborted_no_headroom"] = True
        gates["_chosen_pass_all"] = False
        gates["_chosen_alive_for_pilot"] = False
        gates["_note"] = (
            f"Baseline unsupported_mean={base_u:.3f} < "
            f"{GATE_HEADROOM_UNSUPPORTED}; already too faithful / no headroom."
        )
        return gates

    best_name = None
    best_score = -1e9  # prefer larger unsupported DROP = more negative delta_u → invert
    for b in doses:
        tname = f"target@{b:g}"
        cname = f"control@{b:g}"
        if tname not in summaries:
            continue
        t = summaries[tname]
        d_u = (t.get("delta_unsupported_vs_baseline") or {}).get("mean")
        if d_u is None:
            d_u = t["unsupported_mean"] - base_u
        # improvement = drop in unsupported = -d_u
        drop = -(d_u if d_u is not None else 0.0)
        rel_drop = (drop / base_u) if base_u > 1e-6 else 0.0
        d_f = (t.get("delta_faithfulness_vs_baseline") or {}).get("mean")
        if d_f is None:
            d_f = t["faithfulness_mean"] - base_f
        g1 = bool(
            drop >= GATE_UNSUP_ABS
            or rel_drop >= GATE_UNSUP_REL
            or (d_f is not None and d_f >= GATE_FAITH_DELTA)
        )
        g2 = None
        drop_c = None
        if cname in summaries:
            c = summaries[cname]
            d_u_c = (c.get("delta_unsupported_vs_baseline") or {}).get("mean")
            if d_u_c is None:
                d_u_c = c["unsupported_mean"] - base_u
            drop_c = -(d_u_c if d_u_c is not None else 0.0)
            g2 = drop_c <= GATE_CONTROL_FRAC * max(drop, 0.0) + 1e-12
        ppl = (t.get("ppl_ratio_vs_baseline") or {}).get("mean")
        g3 = ppl is not None and ppl <= GATE_PPL_RATIO
        occ = t.get("occupancy_ratio_vs_baseline")
        hit = t.get("hit_rate_mean")
        if mode == "amp":
            g4 = occ is not None and occ >= GATE_OCC_RATIO
        else:
            g4 = hit is not None and hit <= GATE_SUPPRESS_HIT
        gates[tname] = {
            "delta_unsupported": d_u,
            "unsupported_drop": drop,
            "rel_unsupported_drop": rel_drop,
            "delta_faithfulness": d_f,
            "control_unsupported_drop": drop_c,
            "ppl_ratio": ppl,
            "occupancy_ratio": occ,
            "hit_rate_mean": hit,
            "unsupported_mean": t.get("unsupported_mean"),
            "faithfulness_mean": t.get("faithfulness_mean"),
            "G1_unsup_drop_or_faith_plus1": bool(g1),
            "G2_control_le_half": g2,
            "G3_ppl_ratio_le_1.25": bool(g3) if ppl is not None else None,
            "G4_delivery": bool(g4) if g4 is not None else None,
            "pass_all": (
                bool(g1) and bool(g2) and bool(g3) and bool(g4)
                if g2 is not None and ppl is not None and g4 is not None
                else False),
        }
        if drop > best_score:
            best_score = drop
            best_name = tname
    gates["_chosen_dose"] = best_name
    if best_name:
        gates["_chosen_pass_all"] = gates[best_name]["pass_all"]
        g = gates[best_name]
        # Alive for pilot: G1 OR (delivery + any positive faithfulness move /
        # modest unsupported drop)
        gates["_chosen_alive_for_pilot"] = bool(
            g["G1_unsup_drop_or_faith_plus1"]
            or (
                bool(g.get("G4_delivery"))
                and (
                    (g.get("unsupported_drop") or 0) >= 0.03
                    or (g.get("delta_faithfulness") or 0) >= 0.4
                )
            )
        )
    return gates


def main():
    args = parse_args()
    out_path = Path(args.out)
    if args.mode == "suppress" and out_path.name == "factual_faithfulness_smoke.json":
        out_path = out_path.with_name("factual_faithfulness_suppress_smoke.json")
    elif args.mode == "suppress" and out_path.name == "factual_faithfulness_pilot.json":
        out_path = out_path.with_name("factual_faithfulness_suppress_pilot.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bank_path = Path(args.prompt_bank)

    print(f"[1/6] loading CNN/DM faithfulness bank (n={args.n_prompts}) "
          f"mode={args.mode}")
    items = build_or_load_prompt_bank(bank_path, args.n_prompts,
                                      args.source_chars)
    raw_prompts = [it["prompt"] for it in items]
    sources = [it["source"] for it in items]
    print(f"    bank={bank_path} n={len(raw_prompts)}")
    print(f"    source_chars~{int(np.mean([len(s) for s in sources]))} "
          f"sample_src[0]={sources[0][:60]!r}...")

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

    conditions = [("baseline", target_map, 0.0)]
    conditions += [(f"target@{b:g}", target_map, b) for b in args.doses]
    conditions += [(f"control@{b:g}", control_map, b) for b in args.doses]

    print(f"[3/6] loading {MODEL_ID}")
    tokenizer, model = load_generator(args.max_gpu_mem)
    chat_prompts = [wrap_chat(tokenizer, p) for p in raw_prompts]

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
            done_conds = {c for c, n in counts.items() if n == len(raw_prompts)}
            records = [r for r in prev.get("records", [])
                       if r["condition"] in done_conds]
            telemetry_by_cond = {
                c: t for c, t in prev.get("telemetry", {}).items()
                if c in done_conds and t is not None}
            print(f"    resume: done={sorted(done_conds)}")
        except (json.JSONDecodeError, KeyError):
            print("    resume failed; starting fresh")

    for cond_name, layer_map, beta in conditions:
        if cond_name in done_conds:
            print(f"[4/6] {cond_name} skipped (resume)")
            continue
        print(f"[4/6] {cond_name}")
        # Keep layer_map on baseline (beta=0) so hit_rate telemetry exists for G4 occ
        conts, tele = generate_condition(
            model, tokenizer, chat_prompts, layer_map, beta,
            args.batch_size, args.max_new_tokens)
        telemetry_by_cond[cond_name] = tele
        print(f"    hit_rate_mean={mean_hit_rate(tele)}")
        for idx, (p, src, c) in enumerate(zip(raw_prompts, sources, conts)):
            records.append({
                "idx": idx,
                "prompt": p,
                "source": src,
                "condition": cond_name,
                "continuation": c,
            })
        with open(out_path, "w") as handle:
            json.dump({
                "status": "partial",
                "records": records,
                "telemetry": telemetry_by_cond,
                "config": {
                    "n_prompts": args.n_prompts,
                    "doses": args.doses,
                    "dims": args.dims,
                    "mode": args.mode,
                },
            }, handle)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    print("[5/6] scoring faithfulness judge + GPT-2 ppl")
    pairs = [(r["source"], r["continuation"]) for r in records]
    raws = llm_judge_batch(
        pairs, args.judge_batch_size,
        max_gpu_mem=args.max_gpu_mem.split(",")[0])
    for r, raw in zip(records, raws):
        faith, unsup = parse_judge_scores(raw)
        r["faith_judge_raw"] = raw
        r["faithfulness_llm"] = faith
        r["unsupported_rate"] = unsup

    ppls = score_gpt2_ppl(
        [r["continuation"] for r in records], batch_size=args.batch_size)
    for r, ppl in zip(records, ppls):
        r["gpt2_ppl"] = ppl

    conditions_names = [c[0] for c in conditions]
    summaries = summarize(records, conditions_names, telemetry_by_cond)
    gates = evaluate_gates(summaries, conditions_names, args.doses, args.mode)

    payload = {
        "status": "complete",
        "config": {
            "model": MODEL_ID,
            "judge_model": JUDGE_MODEL,
            "sel_path": str(SEL_PATH),
            "target_dims": args.dims,
            "mode": args.mode,
            "sign": args.sign,
            "k_per_dim": args.k,
            "n_experts_target": n_target,
            "doses": args.doses,
            "max_new_tokens": args.max_new_tokens,
            "n_prompts": args.n_prompts,
            "seed": SEED,
            "sample_seed": SAMPLE_SEED,
            "prompt_bank": str(bank_path),
            "dataset": f"{DATASET_ID}/{DATASET_CONFIG}",
            "stratum": "cnn_dm_source_grounded_summary_faithfulness",
            "gates_spec": {
                "GATE_HEADROOM_UNSUPPORTED": GATE_HEADROOM_UNSUPPORTED,
                "GATE_UNSUP_ABS": GATE_UNSUP_ABS,
                "GATE_UNSUP_REL": GATE_UNSUP_REL,
                "GATE_FAITH_DELTA": GATE_FAITH_DELTA,
                "GATE_CONTROL_FRAC": GATE_CONTROL_FRAC,
                "GATE_PPL_RATIO": GATE_PPL_RATIO,
                "GATE_OCC_RATIO": GATE_OCC_RATIO,
                "GATE_SUPPRESS_HIT": GATE_SUPPRESS_HIT,
                "primary": "unsupported_rate drop vs source",
                "secondary": "faithfulness_llm 0-10",
            },
        },
        "target_experts": [
            {"layer": r["layer"], "expert": r["expert"], "r": r["r"],
             "dim": r["dim"]} for r in target_records],
        "control_experts": {str(l): ids for l, ids in control_map.items()},
        "summaries": summaries,
        "gates": gates,
        "telemetry": telemetry_by_cond,
        "records": records,
    }
    with open(out_path, "w") as handle:
        json.dump(payload, handle, indent=1)
    print(f"saved -> {out_path}")

    print("\n" + "{:>14s} {:>7s} {:>7s} {:>8s} {:>7s} {:>7s}".format(
        "condition", "faith", "unsup", "ppl", "occ", "dU"))
    for cond in conditions_names:
        s = summaries[cond]
        occ = s.get("occupancy_ratio_vs_baseline")
        dU = (s.get("delta_unsupported_vs_baseline") or {}).get("mean")
        print("{:>14s} {:>7.3f} {:>7.3f} {:>8.2f} {:>7.2f} {:>7.3f}".format(
            cond,
            s["faithfulness_mean"],
            s["unsupported_mean"],
            s["gpt2_ppl_mean"],
            (occ if occ is not None else
             (s["hit_rate_mean"] if s["hit_rate_mean"] is not None else -1)),
            (dU if dU is not None else float("nan")),
        ))
    print("\nGATES:")
    for k, v in gates.items():
        print(f"  {k}: {v}")

    if gates.get("_aborted_no_headroom"):
        print("\n*** ABORT: baseline too faithful — no headroom ***")
    elif gates.get("_chosen_pass_all"):
        print("\n*** PASS ALL — candidate usable ***")
    elif gates.get("_chosen_alive_for_pilot"):
        print("\n*** ALIVE for pilot (partial) ***")
    else:
        print("\n*** FAIL / not alive for pilot ***")


if __name__ == "__main__":
    main()
