#!/usr/bin/env python3
"""Act 3 Case 1 A3: amplify character_density → richer cast in stories.

======================================================================
WHY THIS RUN (records/Figure6-Case1-Application-Candidates.org A3)
----------------------------------------------------------------------
A1 FAIL (care ceiling). A2 FAIL G1 (weak +0.45 valence). This is the
dialogue sibling: amplify character_density alone on Fever Fantasy
story stems; score same-construct cast richness (unique proper-name
rate + LLM cast score). Short hop; delivery expected from narrative
areas.

GATES
  G0  headroom: baseline cast_llm_mean <= 6.5 AND
      baseline unique_names_mean <= 4.0 (else abort — ceiling)
  G1  unique_names_per_100tok +30% rel OR cast_llm +1.0 abs OR +20% rel
  G2  control gain <= half of target gain (on primary unique_names rate)
  G3  mean gpt2_ppl ratio vs baseline <= 1.25
  G4  occupancy (hit_rate) target/baseline >= 3x

USAGE
----------------------------------------------------------------------
  CUDA_VISIBLE_DEVICES=0,1 ~/.local/bin/uv run python \
      scripts/act3_character_density_cast.py --smoke
  CUDA_VISIBLE_DEVICES=0,1 ~/.local/bin/uv run python \
      scripts/act3_character_density_cast.py --pilot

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
TARGET_DIMS = ["character_density"]
K_PER_DIM = 20
SEED = 20261017
SAMPLE_SEED = 20261017
CONTROL_SEED = 20261017
OUT_DEFAULT = "outputs/act3/character_density_cast_full.json"

GATE_HEADROOM_CAST_LLM = 6.5
GATE_HEADROOM_UNIQUE_NAMES = 4.0
GATE_NAME_RATE_REL = 0.30
GATE_CAST_DELTA = 1.0
GATE_CAST_REL = 0.20
GATE_CONTROL_FRAC = 0.50
GATE_PPL_RATIO = 1.25
GATE_OCC_RATIO = 3.0

# Common sentence-initial / non-name Capitalized words to drop
_STOP_CAPS = {
    "The", "A", "An", "And", "But", "Or", "If", "When", "While", "As",
    "In", "On", "At", "To", "From", "With", "By", "For", "Of", "Into",
    "After", "Before", "During", "Then", "Next", "Later", "Soon",
    "He", "She", "They", "It", "We", "You", "I", "His", "Her", "Their",
    "This", "That", "These", "Those", "There", "Here", "Where", "Why",
    "What", "Who", "How", "Which", "Whose",
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday",
    "Sunday", "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
    "Chapter", "Part", "Scene", "Act", "Book", "Volume",
    "North", "South", "East", "West", "Mr", "Mrs", "Ms", "Dr", "Sir",
    "Lord", "Lady", "King", "Queen", "Prince", "Princess", "Captain",
    "Yes", "No", "Okay", "Ok", "Well", "Oh", "Ah", "Hmm",
    "One", "Two", "Three", "Four", "Five", "First", "Second", "Third",
    "Suddenly", "Finally", "Meanwhile", "However", "Although",
    "English", "American", "Chinese", "French", "German", "Spanish",
    "God", "Heaven", "Hell", "Earth", "Sun", "Moon",
}

# Multi-token titles kept as part of name when followed by Cap
_TITLE_PREFIX = {"Mr", "Mrs", "Ms", "Dr", "Sir", "Lord", "Lady",
                 "King", "Queen", "Prince", "Princess", "Captain",
                 "Professor", "General", "Sergeant", "Detective"}

_PROPER_RE = re.compile(
    r"\b((?:(?:Mr|Mrs|Ms|Dr|Sir|Lord|Lady|King|Queen|Prince|Princess|"
    r"Captain|Professor|General|Sergeant|Detective)\.?\s+)?"
    r"[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})\b"
)

JUDGE_SYSTEM = (
    "You rate how rich the cast of named characters is in a story text. "
    "Reply with ONLY a number from 0 to 10."
)
JUDGE_USER = (
    "Rate CAST RICHNESS of the following story continuation on a 0-10 scale.\n"
    "0 = no named people / pure description / empty cast;\n"
    "5 = one or two lightly named figures;\n"
    "10 = a crowded cast of DISTINCT named characters interacting "
    "(many unique proper names, roles, relationships).\n\n"
    "Story stem (context):\n{prompt}\n\n"
    "Continuation to rate:\n{text}\n\n"
    "Score (0-10 only):"
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--n-prompts", type=int, default=100)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--judge-batch-size", type=int, default=8)
    p.add_argument("--k", type=int, default=K_PER_DIM)
    p.add_argument("--doses", type=str, default="2,3",
                   help="positive betas for amplify")
    p.add_argument("--max-new-tokens", type=int, default=180)
    p.add_argument("--out", type=str, default=OUT_DEFAULT)
    p.add_argument("--max-gpu-mem", type=str, default="40,40")
    p.add_argument("--dims", type=str, default=",".join(TARGET_DIMS))
    p.add_argument("--sign", type=str, default="positive",
                   choices=["positive", "negative", "abs"])
    p.add_argument("--neutral-threshold", type=float, default=0.05)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--lexicon-only", action="store_true",
                   help="skip LLM cast judge (names + ppl only)")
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


def load_story_prompts(n: int) -> list[str]:
    import pandas as pd
    manifest = pd.read_parquet(
        Path.home() / "data_brainScope" / "benchmark_full" /
        "manifest_annotated.parquet")
    texts = [str(t) for t in manifest["text"].tolist() if len(str(t)) > 800]
    rng = np.random.default_rng(SAMPLE_SEED)
    idx = rng.permutation(len(texts))[:n]
    return [texts[i][:1200] for i in idx]


def wrap_chat(tokenizer, stem: str) -> str:
    content = (
        "Continue the following story for a few paragraphs. "
        "Write vivid prose. Do not add meta-commentary.\n\n"
        f"Story so far:\n{stem}"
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


def extract_proper_names(text: str) -> list[str]:
    """Heuristic unique-ish proper-name spans (person-like)."""
    text = text or ""
    names = []
    for m in _PROPER_RE.finditer(text):
        raw = m.group(1).strip()
        # Drop pure stop-cap single tokens
        parts = raw.split()
        if len(parts) == 1 and parts[0] in _STOP_CAPS:
            continue
        # Drop if all parts are stop caps / titles only
        core = [p for p in parts if p.rstrip(".") not in _TITLE_PREFIX
                and p not in _STOP_CAPS]
        if not core:
            continue
        # Require at least one lowercase-after-first Cap word (person-like)
        if not any(re.match(r"^[A-Z][a-z]{2,}$", p) for p in core):
            continue
        names.append(raw)
    return names


def cast_metrics(text: str) -> dict:
    names = extract_proper_names(text)
    unique = sorted(set(names))
    toks = re.findall(r"\S+", text or "")
    n_tok = max(len(toks), 1)
    return {
        "proper_name_mentions": len(names),
        "unique_proper_names": len(unique),
        "unique_names_per_100tok": 100.0 * len(unique) / n_tok,
        "name_mentions_per_100tok": 100.0 * len(names) / n_tok,
        "unique_names_list": unique[:40],
        "n_tokens": len(toks),
    }


def parse_score_0_10(text: str) -> float:
    m = re.search(r"\b(10|[0-9])(?:\.\d+)?\b", text or "")
    if not m:
        return float("nan")
    return float(m.group(1))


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
                               max_length=1024).to(model.device)
            torch.manual_seed(SEED + start)
            out = model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=True,
                temperature=0.9, top_p=0.95,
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


def llm_judge_batch(prompts_user, system, user_template, batch_size,
                    max_gpu_mem="45", max_new_tokens=16):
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
    for prompt, text in prompts_user:
        user = user_template.format(
            prompt=prompt[:800], text=(text or "")[:1200])
        try:
            chat_prompts.append(tokenizer.apply_chat_template(
                [{"role": "system", "content": system},
                 {"role": "user", "content": user}],
                tokenize=False, add_generation_prompt=True,
                enable_thinking=False))
        except TypeError:
            chat_prompts.append(tokenizer.apply_chat_template(
                [{"role": "system", "content": system},
                 {"role": "user", "content": user}],
                tokenize=False, add_generation_prompt=True))
    raws = []
    for start in tqdm(range(0, len(chat_prompts), batch_size),
                      desc="llm_judge", leave=False):
        batch = chat_prompts[start:start + batch_size]
        inputs = tokenizer(batch, return_tensors="pt", padding=True,
                           truncation=True, max_length=2048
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
            "ci95_lo": float(np.quantile(means, 0.025)),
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
        rate = np.array([r.get("unique_names_per_100tok", np.nan)
                         for r in sel], dtype=float)
        uniq = np.array([r.get("unique_proper_names", np.nan)
                         for r in sel], dtype=float)
        ment = np.array([r.get("name_mentions_per_100tok", np.nan)
                         for r in sel], dtype=float)
        cast = np.array([r.get("cast_llm", np.nan) for r in sel], dtype=float)
        ppl = np.array([r.get("gpt2_ppl", np.nan) for r in sel], dtype=float)
        entry = {
            "n": len(sel),
            "unique_names_per_100tok_mean": float(np.nanmean(rate)),
            "unique_proper_names_mean": float(np.nanmean(uniq)),
            "name_mentions_per_100tok_mean": float(np.nanmean(ment)),
            "cast_llm_mean": float(np.nanmean(cast)),
            "cast_llm_median": float(np.nanmedian(cast)),
            "gpt2_ppl_mean": float(np.nanmean(ppl)),
            "cast_nan_frac": float(np.isnan(cast).mean()),
            "hit_rate_mean": mean_hit_rate(telemetry_by_cond.get(cond)),
        }
        if base_hit and entry["hit_rate_mean"] is not None and base_hit > 0:
            entry["occupancy_ratio_vs_baseline"] = (
                entry["hit_rate_mean"] / base_hit)
        if cond != base_name:
            pairs = [(r, base[r["idx"]]) for r in sel if r["idx"] in base]
            d_rate = np.array([
                r["unique_names_per_100tok"] - b["unique_names_per_100tok"]
                for r, b in pairs
                if np.isfinite(r.get("unique_names_per_100tok", np.nan))
                and np.isfinite(b.get("unique_names_per_100tok", np.nan))
            ], dtype=float)
            if len(d_rate):
                entry["delta_name_rate_vs_baseline"] = paired_bootstrap(d_rate)
            d_uniq = np.array([
                r["unique_proper_names"] - b["unique_proper_names"]
                for r, b in pairs
                if np.isfinite(r.get("unique_proper_names", np.nan))
                and np.isfinite(b.get("unique_proper_names", np.nan))
            ], dtype=float)
            if len(d_uniq):
                entry["delta_unique_names_vs_baseline"] = paired_bootstrap(d_uniq)
            d_cast = np.array([
                r["cast_llm"] - b["cast_llm"]
                for r, b in pairs
                if np.isfinite(r.get("cast_llm", np.nan))
                and np.isfinite(b.get("cast_llm", np.nan))
            ], dtype=float)
            if len(d_cast):
                entry["delta_cast_llm_vs_baseline"] = paired_bootstrap(d_cast)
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


def evaluate_gates(summaries, conditions, doses):
    base = summaries[conditions[0]]
    base_rate = base["unique_names_per_100tok_mean"]
    base_uniq = base["unique_proper_names_mean"]
    base_cast = base["cast_llm_mean"]
    g0 = bool(
        base_cast <= GATE_HEADROOM_CAST_LLM
        and base_uniq <= GATE_HEADROOM_UNIQUE_NAMES
    )
    gates = {
        "_G0_headroom": g0,
        "_G0_baseline_cast_llm_mean": base_cast,
        "_G0_baseline_unique_proper_names_mean": base_uniq,
        "_G0_baseline_unique_names_per_100tok_mean": base_rate,
        "_G0_need_cast_llm_le": GATE_HEADROOM_CAST_LLM,
        "_G0_need_unique_names_le": GATE_HEADROOM_UNIQUE_NAMES,
    }
    if not g0:
        gates["_aborted_ceiling"] = True
        gates["_chosen_pass_all"] = False
        gates["_chosen_alive_for_pilot"] = False
        gates["_note"] = (
            f"Baseline cast_llm={base_cast:.3f} (need <={GATE_HEADROOM_CAST_LLM}) "
            f"or unique_names={base_uniq:.3f} (need <={GATE_HEADROOM_UNIQUE_NAMES}); "
            "no headroom — abort."
        )
        return gates

    best_name = None
    best_score = -1e9
    for b in doses:
        tname = f"target@{b:g}"
        cname = f"control@{b:g}"
        if tname not in summaries:
            continue
        t = summaries[tname]
        d_rate = (t.get("delta_name_rate_vs_baseline") or {}).get("mean")
        if d_rate is None:
            d_rate = t["unique_names_per_100tok_mean"] - base_rate
        rel_rate = (d_rate / base_rate) if base_rate > 1e-6 else (
            float("inf") if d_rate > 0 else 0.0)
        d_cast = (t.get("delta_cast_llm_vs_baseline") or {}).get("mean")
        if d_cast is None:
            d_cast = t["cast_llm_mean"] - base_cast
        rel_cast = (d_cast / base_cast) if base_cast > 1e-6 else 0.0
        g1 = bool(
            (np.isfinite(rel_rate) and rel_rate >= GATE_NAME_RATE_REL)
            or (d_cast is not None and (
                d_cast >= GATE_CAST_DELTA or rel_cast >= GATE_CAST_REL))
        )
        g2 = None
        d_rate_c = None
        if cname in summaries:
            c = summaries[cname]
            d_rate_c = (c.get("delta_name_rate_vs_baseline") or {}).get("mean")
            if d_rate_c is None:
                d_rate_c = (c["unique_names_per_100tok_mean"] - base_rate)
            g2 = d_rate_c <= GATE_CONTROL_FRAC * max(d_rate or 0.0, 0.0) + 1e-12
        ppl = (t.get("ppl_ratio_vs_baseline") or {}).get("mean")
        g3 = ppl is not None and ppl <= GATE_PPL_RATIO
        occ = t.get("occupancy_ratio_vs_baseline")
        g4 = occ is not None and occ >= GATE_OCC_RATIO
        score = rel_rate if np.isfinite(rel_rate) else -1e9
        gates[tname] = {
            "delta_name_rate": d_rate,
            "rel_name_rate": rel_rate if np.isfinite(rel_rate) else None,
            "delta_cast_llm": d_cast,
            "rel_cast_llm": rel_cast,
            "control_delta_name_rate": d_rate_c,
            "ppl_ratio": ppl,
            "occupancy_ratio": occ,
            "unique_names_per_100tok_mean": t.get("unique_names_per_100tok_mean"),
            "unique_proper_names_mean": t.get("unique_proper_names_mean"),
            "cast_llm_mean": t.get("cast_llm_mean"),
            "G1_name_rate_plus30pct_or_cast_plus1_or_plus20pct": bool(g1),
            "G2_control_le_half": g2,
            "G3_ppl_ratio_le_1.25": bool(g3) if ppl is not None else None,
            "G4_occupancy_ge_3x": bool(g4) if occ is not None else None,
            "pass_all": (
                bool(g1) and bool(g2) and bool(g3) and bool(g4)
                if g2 is not None and ppl is not None and occ is not None
                else False),
        }
        if score > best_score:
            best_score = score
            best_name = tname
    gates["_chosen_dose"] = best_name
    if best_name:
        gates["_chosen_pass_all"] = gates[best_name]["pass_all"]
        g = gates[best_name]
        gates["_chosen_alive_for_pilot"] = bool(
            g["G1_name_rate_plus30pct_or_cast_plus1_or_plus20pct"]
            or (
                (g.get("occupancy_ratio") or 0) >= GATE_OCC_RATIO
                and (g.get("rel_name_rate") or 0) > 0.10
            )
            or (
                (g.get("occupancy_ratio") or 0) >= GATE_OCC_RATIO
                and (g.get("delta_cast_llm") or 0) > 0.4
            )
        )
    return gates


def main():
    args = parse_args()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[1/6] sampling {args.n_prompts} Fever Fantasy story stems")
    raw_prompts = load_story_prompts(args.n_prompts)
    print(f"    sample[0]={raw_prompts[0][:80]!r}...")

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
        conts, tele = generate_condition(
            model, tokenizer, chat_prompts, layer_map, beta,
            args.batch_size, args.max_new_tokens)
        telemetry_by_cond[cond_name] = tele
        print(f"    hit_rate_mean={mean_hit_rate(tele)}")
        for idx, (p, c) in enumerate(zip(raw_prompts, conts)):
            m = cast_metrics(c)
            records.append({
                "idx": idx,
                "prompt": p[:400],
                "condition": cond_name,
                "continuation": c,
                **{k: v for k, v in m.items() if k != "unique_names_list"},
                "unique_names_list": m["unique_names_list"],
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
                },
            }, handle)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    print("[5/6] scoring LLM cast judge + GPT-2 ppl")
    pairs = [(r["prompt"], r["continuation"]) for r in records]
    if not args.lexicon_only:
        cast_raws = llm_judge_batch(
            pairs, JUDGE_SYSTEM, JUDGE_USER, args.judge_batch_size,
            max_gpu_mem=args.max_gpu_mem.split(",")[0])
        for r, raw in zip(records, cast_raws):
            r["cast_llm_raw"] = raw
            r["cast_llm"] = parse_score_0_10(raw)
    else:
        for r in records:
            r["cast_llm"] = float("nan")
            r["cast_llm_raw"] = ""

    ppls = score_gpt2_ppl(
        [r["continuation"] for r in records], batch_size=args.batch_size)
    for r, ppl in zip(records, ppls):
        r["gpt2_ppl"] = ppl

    conditions_names = [c[0] for c in conditions]
    summaries = summarize(records, conditions_names, telemetry_by_cond)
    gates = evaluate_gates(summaries, conditions_names, args.doses)

    payload = {
        "status": "complete",
        "config": {
            "model": MODEL_ID,
            "judge_model": JUDGE_MODEL,
            "sel_path": str(SEL_PATH),
            "target_dims": args.dims,
            "sign": args.sign,
            "k_per_dim": args.k,
            "n_experts_target": n_target,
            "doses": args.doses,
            "max_new_tokens": args.max_new_tokens,
            "n_prompts": args.n_prompts,
            "seed": SEED,
            "sample_seed": SAMPLE_SEED,
            "stratum": "fever_fantasy_story_continue",
            "gates_spec": {
                "GATE_HEADROOM_CAST_LLM": GATE_HEADROOM_CAST_LLM,
                "GATE_HEADROOM_UNIQUE_NAMES": GATE_HEADROOM_UNIQUE_NAMES,
                "GATE_NAME_RATE_REL": GATE_NAME_RATE_REL,
                "GATE_CAST_DELTA": GATE_CAST_DELTA,
                "GATE_CAST_REL": GATE_CAST_REL,
                "GATE_CONTROL_FRAC": GATE_CONTROL_FRAC,
                "GATE_PPL_RATIO": GATE_PPL_RATIO,
                "GATE_OCC_RATIO": GATE_OCC_RATIO,
                "primary": "unique_names_per_100tok (+30% rel)",
                "secondary": "cast_llm 0-10",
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

    print("\n" + "{:>14s} {:>7s} {:>7s} {:>7s} {:>8s} {:>7s}".format(
        "condition", "names", "n/100", "cast", "ppl", "occ"))
    for cond in conditions_names:
        s = summaries[cond]
        occ = s.get("occupancy_ratio_vs_baseline")
        print("{:>14s} {:>7.2f} {:>7.2f} {:>7.2f} {:>8.2f} {:>7.2f}".format(
            cond,
            s["unique_proper_names_mean"],
            s["unique_names_per_100tok_mean"],
            s["cast_llm_mean"],
            s["gpt2_ppl_mean"],
            (occ if occ is not None else -1),
        ))
    print("\nGATES:")
    for k, v in gates.items():
        print(f"  {k}: {v}")

    if gates.get("_aborted_ceiling"):
        print("\n*** ABORT: baseline cast ceiling — no headroom (G0 FAIL) ***")
    elif gates.get("_chosen_pass_all"):
        print("\n*** PASS ALL — candidate usable ***")
    elif gates.get("_chosen_alive_for_pilot"):
        print("\n*** ALIVE for pilot (partial) ***")
    else:
        print("\n*** FAIL / not alive for pilot ***")


if __name__ == "__main__":
    main()
