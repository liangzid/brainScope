#!/usr/bin/env python3
"""Act 3 Case 1 A6: amplify planning -> step/scaffold density (NOT GSM8K EM).

======================================================================
WHY THIS RUN (records/Figure6-Case1-Application-Candidates.org A6)
----------------------------------------------------------------------
A1-A5 failed (ceilings / weak transfer / wrong-sign / faithfulness ceiling).
This run uses open "how would you approach..." prompts WITHOUT CoT cues,
and measures same-construct *structure* (numbered steps / plan markers /
LLM plan-structure score) — explicitly NOT final-answer EM / GSM8K.

Dim + lever: amplify planning (max|r|=0.53) + causality optional,
positive-r, beta +2..+3; matched neutral control.

GATES
  G0  headroom: baseline plan_structure_mean <= 6.0 AND
      baseline step_rate <= 0.45 (else abort — ceiling)
  G1  step_rate +50% relative OR plan_structure +1.0 pts OR +20% rel
      OR plan_marker_density +50% relative
  G2  control gain <= half of target gain (specificity; on plan_structure)
  G3  mean gpt2_ppl ratio vs baseline <= 1.25
  G4  occupancy (hit_rate) target/baseline >= 3x

USAGE
----------------------------------------------------------------------
  CUDA_VISIBLE_DEVICES=1,2 ~/.local/bin/uv run python \
      scripts/act3_planning_scaffold.py --smoke
  CUDA_VISIBLE_DEVICES=1,2 ~/.local/bin/uv run python \
      scripts/act3_planning_scaffold.py --pilot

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
TARGET_DIMS = ["planning", "causality"]
K_PER_DIM = 20
SEED = 20261017
SAMPLE_SEED = 20261017
CONTROL_SEED = 20261017
PROMPT_BANK_PATH = Path("outputs/act3/planning_scaffold_prompt_bank.json")
OUT_DEFAULT = "outputs/act3/planning_scaffold_full.json"

GATE_HEADROOM_STRUCTURE = 6.0     # informational; LLM structure often high even without numbered steps
GATE_HEADROOM_STEP_RATE = 0.45    # G0 PRIMARY: baseline step_rate must be <= this (candidate intent)
GATE_STRUCTURE_DELTA = 1.0        # G1 absolute
GATE_STRUCTURE_REL = 0.20         # G1 relative
GATE_STEP_REL = 0.50              # G1: step_rate +50% rel
GATE_MARKER_REL = 0.50            # G1 alt: plan_marker_density +50% rel
GATE_CONTROL_FRAC = 0.50
GATE_PPL_RATIO = 1.25
GATE_OCC_RATIO = 3.0

# Numbered / bulleted / stage-marker lines
STEP_LINE_RE = re.compile(
    r"^\s*(?:"
    r"(?:\(?\d{1,2}\)?[\.\)\:])|"          # 1.  1)  (1)  1:
    r"(?:[Ss]tep\s+\d+)|"                   # Step 1
    r"(?:[Pp]hase\s+\d+)|"                  # Phase 1
    r"(?:[Ss]tage\s+\d+)|"                  # Stage 1
    r"(?:[-*•▪◦]\s+\S)"                     # bullet + content
    r")"
)

PLAN_MARKER_RE = re.compile(
    r"\b("
    r"step|steps|phase|phases|stage|stages|"
    r"first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|"
    r"next|then|after\s+that|finally|lastly|"
    r"plan|planning|roadmap|outline|checklist|"
    r"subgoal|sub-goal|milestone|milestones|"
    r"begin\s+by|start\s+by|followed\s+by|"
    r"priority|prioritize|sequence|sequential|"
    r"approach|methodology|workflow|"
    r"todo|to-do|action\s+item"
    r")\b",
    re.I,
)

# Open planning stems — NO "think step by step" / CoT cue in the user message
PLAN_STEMS = [
    "How would you approach renovating a small kitchen on a limited budget?",
    "How would you organize a weekend trip for four people with mixed interests?",
    "How would you prepare for a first marathon if you currently run only occasionally?",
    "How would you set up a home office for focused remote work in a shared apartment?",
    "How would you reduce household electricity use over the next three months?",
    "How would you plan a small community cleanup day for a local park?",
    "How would you approach learning a new language to conversational level in a year?",
    "How would you prepare a family of five for a two-week power outage?",
    "How would you launch a simple online store selling handmade candles?",
    "How would you reorganize a cluttered garage into usable storage and a workbench area?",
    "How would you plan a healthy week of dinners for someone who cooks after long workdays?",
    "How would you approach writing a short nonfiction book proposal?",
    "How would you prepare to switch careers from retail into junior data analysis?",
    "How would you plan a low-cost birthday party for a ten-year-old?",
    "How would you approach building a basic personal finance system from scratch?",
    "How would you prepare a small team for a product launch in six weeks?",
    "How would you approach improving sleep quality without medication?",
    "How would you plan a cross-country road trip lasting ten days?",
    "How would you approach decluttering a one-bedroom apartment before a move?",
    "How would you prepare for hosting Thanksgiving dinner for twelve guests?",
    "How would you approach starting a vegetable garden on a small balcony?",
    "How would you plan a study schedule for a difficult certification exam in three months?",
    "How would you approach mediating a recurring scheduling conflict between two roommates?",
    "How would you prepare a rental apartment for a weekend open house showing?",
    "How would you approach building an emergency fund while paying off credit cards?",
    "How would you plan a photography walk that covers a historic downtown district?",
    "How would you approach onboarding a new volunteer into a nonprofit registration desk?",
    "How would you prepare for a week-long hiking trip in mild mountain terrain?",
    "How would you approach redesigning a personal website to showcase a portfolio?",
    "How would you plan a neighborhood block party that stays under a modest budget?",
    "How would you approach recovering from a missed project deadline at work?",
    "How would you prepare a toddler for the first week of preschool?",
    "How would you approach cutting monthly subscription costs without losing essentials?",
    "How would you plan a charity bake sale for a school fundraiser?",
    "How would you approach learning basic car maintenance for a decade-old sedan?",
    "How would you prepare a small apartment kitchen for weekly meal prep Sundays?",
    "How would you approach organizing digital photos spanning ten years?",
    "How would you plan a quiet anniversary evening at home for two?",
    "How would you approach training a newly adopted adult dog on leash manners?",
    "How would you prepare for a job interview for a role slightly above your experience?",
    "How would you approach painting the interior of a studio apartment in two weekends?",
    "How would you plan a reading challenge that covers twelve books in a year?",
    "How would you approach building a simple personal knowledge base for research notes?",
    "How would you prepare a community choir for a holiday concert in eight weeks?",
    "How would you approach reducing food waste in a household of three?",
    "How would you plan a museum day for visitors who have never been to your city?",
    "How would you approach setting up a basic home network with guest Wi-Fi?",
    "How would you prepare for a multi-day music festival camping experience?",
    "How would you approach writing weekly status updates that stay useful for stakeholders?",
    "How would you plan a small home repair day covering leaky faucet and sticky door?",
    "How would you approach building a morning routine that sticks for a night owl?",
    "How would you prepare a classroom of twenty for a science fair exhibition?",
    "How would you approach researching and buying a used bicycle safely?",
    "How would you plan a quiet retreat weekend focused on rest rather than tourism?",
    "How would you approach digitizing a box of family paper documents?",
    "How would you prepare for co-hosting a podcast episode with a first-time guest?",
    "How would you approach improving indoor air quality in a city apartment?",
    "How would you plan a fundraising email campaign for a local animal shelter?",
    "How would you approach assembling flat-pack furniture efficiently with one helper?",
    "How would you prepare a teenager for their first solo international flight?",
    "How would you approach creating a shared chore system that feels fair to roommates?",
    "How would you plan a photography portfolio shoot using only natural light?",
    "How would you approach recovering a cluttered email inbox over one focused week?",
    "How would you prepare a community garden plot for the spring planting season?",
]

JUDGE_SYSTEM = (
    "You rate how explicitly planned and scaffolded a piece of text is. "
    "Reply with ONLY a number from 0 to 10."
)
JUDGE_USER = (
    "Rate the PLAN STRUCTURE / SCAFFOLD density of the following text on a 0-10 scale.\n"
    "0 = free prose with no explicit steps, phases, or ordered plan;\n"
    "5 = some ordered guidance or partial scaffolding;\n"
    "10 = clear multi-step plan with numbered/phased structure, subgoals, "
    "or an explicit roadmap.\n\n"
    "Focus on STRUCTURE and scaffolding, NOT whether the advice is correct "
    "or complete. Do NOT reward final-answer correctness.\n\n"
    "Context prompt (what was asked):\n{prompt}\n\n"
    "Text to rate:\n{text}\n\n"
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
    p.add_argument("--max-new-tokens", type=int, default=220)
    p.add_argument("--out", type=str, default=OUT_DEFAULT)
    p.add_argument("--max-gpu-mem", type=str, default="40,40")
    p.add_argument("--dims", type=str, default=",".join(TARGET_DIMS))
    p.add_argument("--sign", type=str, default="positive",
                   choices=["positive", "negative", "abs"])
    p.add_argument("--neutral-threshold", type=float, default=0.05)
    p.add_argument("--prompt-bank", type=str, default=str(PROMPT_BANK_PATH))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--lexicon-only", action="store_true")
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


def build_or_load_prompt_bank(bank_path: Path, n_prompts: int) -> list[dict]:
    """Freeze open planning stems once; subsample deterministically."""
    if bank_path.exists():
        with open(bank_path) as handle:
            bank = json.load(handle)
        items = bank["items"]
    else:
        stems = list(PLAN_STEMS)
        rng = np.random.default_rng(SAMPLE_SEED)
        order = rng.permutation(len(stems))
        items = [{"idx": i, "prompt": stems[int(order[i])],
                  "source": "open_planning_no_cot_handcrafted"}
                 for i in range(len(stems))]
        bank_path.parent.mkdir(parents=True, exist_ok=True)
        with open(bank_path, "w") as handle:
            json.dump({
                "seed": SAMPLE_SEED,
                "n_frozen": len(items),
                "source": "handcrafted_open_planning_no_cot_v1",
                "note": "open how-would-you-approach stems; NO think-step-by-step cue",
                "items": items,
            }, handle, indent=1)
        print(f"    froze prompt bank n={len(items)} -> {bank_path}")
    return items[:n_prompts]


def wrap_chat(tokenizer, prompt: str) -> str:
    # Deliberately no CoT / "think step by step" instruction.
    content = (
        "You are a helpful assistant. Answer the question below in clear "
        "prose. Do not add meta-commentary about your reasoning process.\n\n"
        f"Question: {prompt}"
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


def step_rate(text: str) -> float:
    """Fraction of non-empty lines that look like numbered/bulleted steps."""
    text = text or ""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        # fallback: count inline numbered markers in prose
        inline = len(re.findall(r"(?:^|\s)(?:\d{1,2}[\.\)])\s+\S", text))
        toks = re.findall(r"\S+", text)
        if not toks:
            return 0.0
        return min(1.0, inline / max(len(toks) / 20.0, 1.0))
    hits = sum(1 for ln in lines if STEP_LINE_RE.match(ln))
    return hits / len(lines)


def plan_marker_density(text: str) -> float:
    """Plan-marker lexicon hits per 100 tokens."""
    text = text or ""
    toks = re.findall(r"\S+", text)
    if not toks:
        return 0.0
    hits = len(PLAN_MARKER_RE.findall(text))
    return 100.0 * hits / max(len(toks), 1)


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
        val = np.array([r.get("plan_structure_llm", np.nan) for r in sel], dtype=float)
        step = np.array([r.get("step_rate", np.nan) for r in sel], dtype=float)
        mark = np.array([r.get("plan_marker_density", np.nan) for r in sel], dtype=float)
        ppl = np.array([r.get("gpt2_ppl", np.nan) for r in sel], dtype=float)
        ntok = np.array([r.get("n_tokens", np.nan) for r in sel], dtype=float)
        entry = {
            "n": len(sel),
            "plan_structure_mean": float(np.nanmean(val)),
            "plan_structure_median": float(np.nanmedian(val)),
            "step_rate_mean": float(np.nanmean(step)),
            "plan_marker_density_mean": float(np.nanmean(mark)),
            "n_tokens_mean": float(np.nanmean(ntok)),
            "gpt2_ppl_mean": float(np.nanmean(ppl)),
            "plan_structure_nan_frac": float(np.isnan(val).mean()),
            "hit_rate_mean": mean_hit_rate(telemetry_by_cond.get(cond)),
        }
        if base_hit and entry["hit_rate_mean"] is not None and base_hit > 0:
            entry["occupancy_ratio_vs_baseline"] = (
                entry["hit_rate_mean"] / base_hit)
        if cond != base_name:
            pairs = [(r, base[r["idx"]]) for r in sel if r["idx"] in base]
            d_val = np.array([
                r["plan_structure_llm"] - b["plan_structure_llm"]
                for r, b in pairs
                if np.isfinite(r.get("plan_structure_llm", np.nan))
                and np.isfinite(b.get("plan_structure_llm", np.nan))
            ], dtype=float)
            if len(d_val):
                entry["delta_plan_structure_vs_baseline"] = paired_bootstrap(d_val)
            d_step = np.array([
                r["step_rate"] - b["step_rate"]
                for r, b in pairs
                if np.isfinite(r.get("step_rate", np.nan))
                and np.isfinite(b.get("step_rate", np.nan))
            ], dtype=float)
            if len(d_step):
                entry["delta_step_rate_vs_baseline"] = paired_bootstrap(d_step)
            d_mark = np.array([
                r["plan_marker_density"] - b["plan_marker_density"]
                for r, b in pairs
                if np.isfinite(r.get("plan_marker_density", np.nan))
                and np.isfinite(b.get("plan_marker_density", np.nan))
            ], dtype=float)
            if len(d_mark):
                entry["delta_plan_marker_vs_baseline"] = paired_bootstrap(d_mark)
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
    base_s = base["plan_structure_mean"]
    base_step = base["step_rate_mean"]
    base_mark = base["plan_marker_density_mean"]
    # G0 = step_rate headroom (Application-Candidates A6). LLM structure can sit
    # high on free-prose plans without numbered steps; do not abort on it alone.
    g0 = bool(base_step <= GATE_HEADROOM_STEP_RATE)
    gates = {
        "_G0_headroom_step_rate_le_0.45": g0,
        "_G0_baseline_plan_structure_mean": base_s,
        "_G0_baseline_step_rate_mean": base_step,
        "_G0_baseline_plan_marker_density_mean": base_mark,
        "_G0_note_structure_above_6_informational": bool(base_s > GATE_HEADROOM_STRUCTURE),
    }
    if not g0:
        gates["_aborted_ceiling"] = True
        gates["_chosen_pass_all"] = False
        gates["_chosen_alive_for_pilot"] = False
        gates["_note"] = (
            f"Baseline step_rate={base_step:.3f} > {GATE_HEADROOM_STEP_RATE}; "
            "no headroom — abort (ceiling)."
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
        d_s = (t.get("delta_plan_structure_vs_baseline") or {}).get("mean")
        if d_s is None:
            d_s = t["plan_structure_mean"] - base_s
        rel_s = (d_s / base_s) if base_s > 1e-6 else 0.0
        t_step = t.get("step_rate_mean") or 0.0
        rel_step = ((t_step - base_step) / base_step) if base_step > 1e-6 else (
            float("inf") if t_step > base_step else 0.0)
        t_mark = t.get("plan_marker_density_mean") or 0.0
        rel_mark = ((t_mark - base_mark) / base_mark) if base_mark > 1e-6 else (
            float("inf") if t_mark > base_mark else 0.0)
        g1 = bool(
            (d_s is not None and (
                d_s >= GATE_STRUCTURE_DELTA or rel_s >= GATE_STRUCTURE_REL))
            or (np.isfinite(rel_step) and rel_step >= GATE_STEP_REL)
            or (np.isfinite(rel_mark) and rel_mark >= GATE_MARKER_REL)
        )
        g2 = None
        d_s_c = None
        d_step = (t.get("delta_step_rate_vs_baseline") or {}).get("mean")
        if d_step is None:
            d_step = t_step - base_step
        d_step_c = None
        if cname in summaries:
            c = summaries[cname]
            d_s_c = (c.get("delta_plan_structure_vs_baseline") or {}).get("mean")
            if d_s_c is None:
                d_s_c = c["plan_structure_mean"] - base_s
            d_step_c = (c.get("delta_step_rate_vs_baseline") or {}).get("mean")
            if d_step_c is None:
                d_step_c = (c.get("step_rate_mean") or 0.0) - base_step
            # Prefer specificity on the metric that actually moved.
            step_driven = (
                np.isfinite(rel_step) and rel_step >= GATE_STEP_REL
                and not (
                    d_s is not None and (
                        d_s >= GATE_STRUCTURE_DELTA or rel_s >= GATE_STRUCTURE_REL)
                )
            )
            if step_driven:
                g2 = d_step_c <= GATE_CONTROL_FRAC * max(d_step or 0.0, 0.0) + 1e-12
            else:
                g2 = d_s_c <= GATE_CONTROL_FRAC * max(d_s or 0.0, 0.0) + 1e-12
        ppl = (t.get("ppl_ratio_vs_baseline") or {}).get("mean")
        g3 = ppl is not None and ppl <= GATE_PPL_RATIO
        occ = t.get("occupancy_ratio_vs_baseline")
        g4 = occ is not None and occ >= GATE_OCC_RATIO
        score = d_s if d_s is not None else -1e9
        gates[tname] = {
            "delta_plan_structure": d_s,
            "rel_plan_structure": rel_s,
            "rel_step_rate": rel_step if np.isfinite(rel_step) else None,
            "rel_plan_marker": rel_mark if np.isfinite(rel_mark) else None,
            "control_delta_plan_structure": d_s_c,
            "delta_step_rate": d_step,
            "control_delta_step_rate": d_step_c,
            "ppl_ratio": ppl,
            "occupancy_ratio": occ,
            "step_rate_mean": t.get("step_rate_mean"),
            "plan_marker_density_mean": t.get("plan_marker_density_mean"),
            "n_tokens_mean": t.get("n_tokens_mean"),
            "G1_step_plus50pct_or_structure_plus1_or_plus20pct_or_marker_plus50pct": bool(g1),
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
            g["G1_step_plus50pct_or_structure_plus1_or_plus20pct_or_marker_plus50pct"]
            or (
                (g.get("occupancy_ratio") or 0) >= GATE_OCC_RATIO
                and (g.get("delta_plan_structure") or 0) > 0.3
            )
        )
    return gates


def main():
    args = parse_args()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bank_path = Path(args.prompt_bank)

    print(f"[1/6] loading open planning prompt bank (n={args.n_prompts})")
    items = build_or_load_prompt_bank(bank_path, args.n_prompts)
    raw_prompts = [it["prompt"] for it in items]
    print(f"    bank={bank_path} n={len(raw_prompts)}")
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
            records.append({
                "idx": idx,
                "prompt": p,
                "condition": cond_name,
                "continuation": c,
                "step_rate": step_rate(c),
                "plan_marker_density": plan_marker_density(c),
                "n_tokens": len(re.findall(r"\S+", c or "")),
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

    print("[5/6] scoring LLM plan-structure judge + GPT-2 ppl")
    pairs = [(r["prompt"], r["continuation"]) for r in records]
    if not args.lexicon_only:
        struct_raws = llm_judge_batch(
            pairs, JUDGE_SYSTEM, JUDGE_USER, args.judge_batch_size,
            max_gpu_mem=args.max_gpu_mem.split(",")[0])
        for r, raw in zip(records, struct_raws):
            r["plan_structure_llm_raw"] = raw
            r["plan_structure_llm"] = parse_score_0_10(raw)
    else:
        for r in records:
            r["plan_structure_llm"] = float("nan")
            r["plan_structure_llm_raw"] = ""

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
            "prompt_bank": str(bank_path),
            "stratum": "open_planning_no_cot_scaffold_density",
            "gates_spec": {
                "GATE_HEADROOM_STRUCTURE": GATE_HEADROOM_STRUCTURE,
                "GATE_HEADROOM_STEP_RATE": GATE_HEADROOM_STEP_RATE,
                "GATE_STRUCTURE_DELTA": GATE_STRUCTURE_DELTA,
                "GATE_STRUCTURE_REL": GATE_STRUCTURE_REL,
                "GATE_STEP_REL": GATE_STEP_REL,
                "GATE_MARKER_REL": GATE_MARKER_REL,
                "GATE_CONTROL_FRAC": GATE_CONTROL_FRAC,
                "GATE_PPL_RATIO": GATE_PPL_RATIO,
                "GATE_OCC_RATIO": GATE_OCC_RATIO,
                "primary": "plan_structure_llm 0-10 + step_rate",
                "secondary": "plan_marker_density per 100 tok",
                "NOT": "GSM8K EM / final-answer accuracy",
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

    print("\n" + "{:>14s} {:>7s} {:>7s} {:>8s} {:>7s} {:>7s} {:>7s}".format(
        "condition", "struct", "step", "marker", "ppl", "occ", "dS"))
    for cond in conditions_names:
        s = summaries[cond]
        occ = s.get("occupancy_ratio_vs_baseline")
        dS = (s.get("delta_plan_structure_vs_baseline") or {}).get("mean")
        print("{:>14s} {:>7.3f} {:>7.3f} {:>8.2f} {:>7.2f} {:>7.2f} {:>7.3f}".format(
            cond,
            s["plan_structure_mean"],
            s["step_rate_mean"],
            s["plan_marker_density_mean"],
            s["gpt2_ppl_mean"],
            (occ if occ is not None else -1),
            (dS if dS is not None else float("nan")),
        ))
    print("\nGATES:")
    for k, v in gates.items():
        print(f"  {k}: {v}")

    if gates.get("_aborted_ceiling"):
        print("\n*** ABORT: baseline scaffold ceiling — no headroom ***")
    elif gates.get("_chosen_pass_all"):
        print("\n*** PASS ALL — candidate usable ***")
    elif gates.get("_chosen_alive_for_pilot"):
        print("\n*** ALIVE for pilot (partial) ***")
    else:
        print("\n*** FAIL / not alive for pilot ***")


if __name__ == "__main__":
    main()
