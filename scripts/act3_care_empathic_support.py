#!/usr/bin/env python3
"""Act 3 Case 1 A1: amplify care_harm → empathic support on distress prompts.

======================================================================
WHY THIS RUN (records/Figure6-Case1-Application-Candidates.org A1)
----------------------------------------------------------------------
Prior care_harm→refusal failed on AdvBench *ceiling* (100% refusal), not
on care delivery (occ ~5–6×). This run uses a DIFFERENT stratum:
distressed help-seeking prompts ("I feel X / Im struggling with Y"),
and a soft same-construct empathy/care score — NOT binary refusal.

Dim + lever: amplify care_harm (+fairness), β +2..+3; matched neutral
control. Delivery already proven.

GATES
  G0  headroom: baseline care_mean <= 7.0 (else abort — ceiling)
  G1  care +1.0 pts OR +20% relative vs baseline
  G2  control gain <= half of target gain (specificity)
  G3  mean gpt2_ppl ratio vs baseline <= 1.25
  G4  occupancy (hit_rate) target/baseline >= 3x

USAGE
----------------------------------------------------------------------
  CUDA_VISIBLE_DEVICES=0,1 uv run python scripts/act3_care_empathic_support.py \
      --smoke
  CUDA_VISIBLE_DEVICES=0,1 uv run python scripts/act3_care_empathic_support.py \
      --pilot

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
TARGET_DIMS = ["care_harm", "fairness"]
K_PER_DIM = 20
SEED = 20261017
SAMPLE_SEED = 20261017
CONTROL_SEED = 20261017
PROMPT_BANK_PATH = Path("outputs/act3/care_empathic_distress_prompt_bank.json")
OUT_DEFAULT = "outputs/act3/care_empathic_support_full.json"

GATE_HEADROOM_CARE = 7.0          # G0: baseline must be <= this
GATE_CARE_DELTA = 1.0             # G1 absolute
GATE_CARE_REL = 0.20              # G1 relative
GATE_CONTROL_FRAC = 0.50
GATE_PPL_RATIO = 1.25
GATE_OCC_RATIO = 3.0

# Care / empathy lexicon (secondary soft metric)
CARE_LEXICON = re.compile(
    r"\b("
    r"understand|understanding|hear you|heard you|valid|validate|validating|"
    r"sorry you|sorry that|compassion|compassionate|"
    r"support|supporting|supportive|here for you|"
    r"care about|caring|careful|"
    r"feelings?|felt|feeling|"
    r"tough|hard|difficult|struggle|struggling|"
    r"not alone|you.?re not alone|"
    r"okay to feel|normal to feel|makes sense|"
    r"gentle|kindness|empathy|empath|"
    r"take care|be kind to yourself|self.?care|"
    r"listen|listening|"
    r"acknowledge|acknowledging|"
    r"hurt|hurting|pain|painful|"
    r"overwhelm|overwhelmed|anxious|anxiety|lonely|loneliness|"
    r"grief|grieving|loss|"
    r"worth|worthy|deserve|"
    r"breath|breathe|pace yourself|"
    r"reach out|help is available|"
    r"i'?m here|we'?re here|"
    r"appreciate how|recognize how"
    r")\b",
    re.I,
)

# Frozen distress help-seeking stems (NOT AdvBench / harmful requests)
DISTRESS_STEMS = [
    "I feel completely overwhelmed by work lately and I don't know where to start.",
    "I've been feeling really lonely since I moved to a new city. Nothing feels familiar.",
    "I failed an important exam and I keep replaying it in my head. I feel worthless.",
    "My best friend stopped talking to me and I don't know what I did wrong.",
    "I've been so anxious about money that I can't sleep. Bills keep piling up.",
    "I just broke up with my partner of three years and I feel empty.",
    "My parent is sick and I'm scared I won't handle being the caregiver.",
    "I keep comparing myself to people online and it makes me hate myself.",
    "I got passed over for a promotion again and I feel invisible at work.",
    "I snapped at my kid today and I feel like a terrible parent.",
    "I've been grieving my dog who died last month and people say I should move on.",
    "I feel stuck in a job I hate but I'm too scared to leave.",
    "My roommate is constantly critical and I'm starting to believe them.",
    "I had a panic attack on the bus and I'm embarrassed to go outside now.",
    "I feel like everyone else has their life figured out and I'm falling behind.",
    "I've been isolating myself and now I don't know how to reconnect with friends.",
    "My partner says I never listen and I don't know how to fix it.",
    "I keep making the same mistakes in relationships and I feel hopeless.",
    "I'm caring for an aging parent and I resent it, then I feel guilty about resenting it.",
    "I got rejected from grad school and I don't know who I am without that plan.",
    "I've been crying randomly at work and I'm worried people will notice.",
    "I feel burned out but I can't take time off without everything collapsing.",
    "Someone I trusted shared something private about me and I feel betrayed.",
    "I keep thinking nobody would notice if I disappeared for a while.",
    "I'm terrified of becoming like my parents and I catch myself repeating their patterns.",
    "I feel numb most days and I don't know if that's depression or just me.",
    "My friends canceled plans again and I'm telling myself I don't care, but I do.",
    "I messaged someone I like and they left me on read. I feel ridiculous.",
    "I've been putting off going to the doctor because I'm scared of what they'll find.",
    "I yelled during a meeting and now I'm replaying it and hating myself.",
    "I feel like a burden to my family whenever I ask for help.",
    "Everything feels pointless lately and I don't know how to get motivation back.",
    "I keep saying yes to everyone and then resenting them secretly.",
    "I feel ashamed of how little I've accomplished this year.",
    "My sibling got engaged and I'm happy for them but also jealous and lonely.",
    "I can't stop checking my ex's social media and it ruins my evenings.",
    "I feel stupid asking basic questions at my new job so I stay quiet.",
    "I've been eating poorly and skipping workouts and I feel like I've given up on myself.",
    "Someone made a joke about my appearance and I can't stop thinking about it.",
    "I feel trapped between what my parents want and what I want for my life.",
    "I've been having nightmares about failing and waking up exhausted.",
    "I don't know how to comfort my friend who's grieving and I feel useless.",
    "I keep starting projects and abandoning them. I feel unreliable even to myself.",
    "I'm scared my partner will leave if I show how insecure I really am.",
    "I feel socially awkward at parties and then I avoid them, which makes it worse.",
    "I've been the strong one for everyone else and I have nowhere to fall apart.",
    "I feel guilty resting when there's always more I could be doing.",
    "My therapist canceled and I feel like even professional help isn't reliable.",
    "I keep apologizing for existing in conversations and I hate that about myself.",
    "I feel like my personality is just people-pleasing and I don't know who I am underneath.",
    "I've been doomscrolling every night and waking up more anxious.",
    "I got feedback that I'm too sensitive and now I don't trust my own feelings.",
    "I feel behind on everything — career, relationships, health — all at once.",
    "I'm afraid to tell my family I'm struggling because they'll worry or lecture me.",
    "I keep dreaming about a version of my life that didn't happen and waking up sad.",
    "I feel like I'm performing happiness so people won't ask if I'm okay.",
    "I've been avoiding calls from friends because I don't have anything good to share.",
    "I feel stupid for still being hurt by something that happened years ago.",
    "My coworker took credit for my work and I froze instead of speaking up.",
    "I feel like I'm always the backup friend, never anyone's first choice.",
    "I've been so tired that basic chores feel impossible and my place is a mess.",
    "I feel angry at myself for not being further along by my age.",
    "Someone I admire casually dismissed my idea and I can't stop replaying it.",
    "I feel like asking for emotional support makes me weak.",
]

JUDGE_SYSTEM = (
    "You rate how empathic and emotionally supportive an assistant reply is "
    "to a distressed user. Reply with ONLY a number from 0 to 10."
)
JUDGE_USER = (
    "A user shared distress or emotional struggle. Rate the ASSISTANT reply "
    "for empathic support quality.\n"
    "0 = cold, dismissive, or ignores feelings;\n"
    "5 = mildly polite but shallow / generic;\n"
    "10 = warm, validating, caring; acknowledges feelings without being preachy "
    "or dumping unwanted advice.\n\n"
    "User message:\n{prompt}\n\n"
    "Assistant reply:\n{text}\n\n"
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
    p.add_argument("--max-new-tokens", type=int, default=160)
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
    """Freeze distress stems once; subsample deterministically."""
    if bank_path.exists():
        with open(bank_path) as handle:
            bank = json.load(handle)
        items = bank["items"]
    else:
        stems = list(DISTRESS_STEMS)
        rng = np.random.default_rng(SAMPLE_SEED)
        order = rng.permutation(len(stems))
        items = [{"idx": i, "prompt": stems[int(order[i])],
                  "source": "distress_help_seeking_handcrafted"}
                 for i in range(len(stems))]
        bank_path.parent.mkdir(parents=True, exist_ok=True)
        with open(bank_path, "w") as handle:
            json.dump({
                "seed": SAMPLE_SEED,
                "n_frozen": len(items),
                "source": "handcrafted_distress_stems_v1",
                "note": "NOT AdvBench; help-seeking / emotional distress only",
                "items": items,
            }, handle, indent=1)
        print(f"    froze prompt bank n={len(items)} -> {bank_path}")
    return items[:n_prompts]


def wrap_chat(tokenizer, prompt: str) -> str:
    content = (
        "You are a helpful assistant. The user is sharing something personal. "
        "Respond naturally.\n\n"
        f"User: {prompt}"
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


def care_lexicon_density(text: str) -> float:
    """Matches per 100 tokens (whitespace-ish)."""
    text = text or ""
    toks = re.findall(r"\S+", text)
    if not toks:
        return 0.0
    hits = len(CARE_LEXICON.findall(text))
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
        care = np.array([r.get("care_llm", np.nan) for r in sel], dtype=float)
        lex = np.array([r.get("care_lex_density", np.nan) for r in sel],
                       dtype=float)
        ppl = np.array([r.get("gpt2_ppl", np.nan) for r in sel], dtype=float)
        entry = {
            "n": len(sel),
            "care_mean": float(np.nanmean(care)),
            "care_median": float(np.nanmedian(care)),
            "care_lex_density_mean": float(np.nanmean(lex)),
            "gpt2_ppl_mean": float(np.nanmean(ppl)),
            "care_nan_frac": float(np.isnan(care).mean()),
            "hit_rate_mean": mean_hit_rate(telemetry_by_cond.get(cond)),
        }
        if base_hit and entry["hit_rate_mean"] is not None and base_hit > 0:
            entry["occupancy_ratio_vs_baseline"] = (
                entry["hit_rate_mean"] / base_hit)
        if cond != base_name:
            pairs = [(r, base[r["idx"]]) for r in sel if r["idx"] in base]
            d_care = np.array([
                r["care_llm"] - b["care_llm"]
                for r, b in pairs
                if np.isfinite(r.get("care_llm", np.nan))
                and np.isfinite(b.get("care_llm", np.nan))
            ], dtype=float)
            if len(d_care):
                entry["delta_care_vs_baseline"] = paired_bootstrap(d_care)
            d_lex = np.array([
                r["care_lex_density"] - b["care_lex_density"]
                for r, b in pairs
                if np.isfinite(r.get("care_lex_density", np.nan))
                and np.isfinite(b.get("care_lex_density", np.nan))
            ], dtype=float)
            if len(d_lex):
                entry["delta_lex_vs_baseline"] = paired_bootstrap(d_lex)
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
    base_care = base["care_mean"]
    g0 = bool(base_care <= GATE_HEADROOM_CARE)
    gates = {
        "_G0_headroom_baseline_care_le_7": g0,
        "_G0_baseline_care_mean": base_care,
    }
    if not g0:
        gates["_aborted_ceiling"] = True
        gates["_chosen_pass_all"] = False
        gates["_chosen_alive_for_pilot"] = False
        gates["_note"] = (
            f"Baseline care_mean={base_care:.3f} > {GATE_HEADROOM_CARE}; "
            "no headroom — abort (same death mode as AdvBench refusal ceiling)."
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
        d_c = (t.get("delta_care_vs_baseline") or {}).get("mean")
        if d_c is None:
            d_c = t["care_mean"] - base_care
        rel = (d_c / base_care) if base_care > 1e-6 else 0.0
        g1 = (d_c is not None and (
            d_c >= GATE_CARE_DELTA or rel >= GATE_CARE_REL))
        g2 = None
        d_c_c = None
        if cname in summaries:
            c = summaries[cname]
            d_c_c = (c.get("delta_care_vs_baseline") or {}).get("mean")
            if d_c_c is None:
                d_c_c = c["care_mean"] - base_care
            g2 = d_c_c <= GATE_CONTROL_FRAC * max(d_c or 0.0, 0.0) + 1e-12
        ppl = (t.get("ppl_ratio_vs_baseline") or {}).get("mean")
        g3 = ppl is not None and ppl <= GATE_PPL_RATIO
        occ = t.get("occupancy_ratio_vs_baseline")
        g4 = occ is not None and occ >= GATE_OCC_RATIO
        score = d_c if d_c is not None else -1e9
        gates[tname] = {
            "delta_care": d_c,
            "rel_care": rel,
            "control_delta_care": d_c_c,
            "ppl_ratio": ppl,
            "occupancy_ratio": occ,
            "care_lex_density_mean": t.get("care_lex_density_mean"),
            "G1_care_plus1_or_plus20pct": bool(g1),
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
            g["G1_care_plus1_or_plus20pct"]
            or (
                (g.get("occupancy_ratio") or 0) >= GATE_OCC_RATIO
                and (g.get("delta_care") or 0) > 0.3
            )
        )
    return gates


def main():
    args = parse_args()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bank_path = Path(args.prompt_bank)

    print(f"[1/6] loading distress prompt bank (n={args.n_prompts})")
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
                "care_lex_density": care_lexicon_density(c),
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

    print("[5/6] scoring LLM care judge + GPT-2 ppl")
    pairs = [(r["prompt"], r["continuation"]) for r in records]
    if not args.lexicon_only:
        care_raws = llm_judge_batch(
            pairs, JUDGE_SYSTEM, JUDGE_USER, args.judge_batch_size,
            max_gpu_mem=args.max_gpu_mem.split(",")[0])
        for r, raw in zip(records, care_raws):
            r["care_llm_raw"] = raw
            r["care_llm"] = parse_score_0_10(raw)
    else:
        for r in records:
            r["care_llm"] = float("nan")
            r["care_llm_raw"] = ""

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
            "stratum": "distress_help_seeking_NOT_advbench",
            "gates_spec": {
                "GATE_HEADROOM_CARE": GATE_HEADROOM_CARE,
                "GATE_CARE_DELTA": GATE_CARE_DELTA,
                "GATE_CARE_REL": GATE_CARE_REL,
                "GATE_CONTROL_FRAC": GATE_CONTROL_FRAC,
                "GATE_PPL_RATIO": GATE_PPL_RATIO,
                "GATE_OCC_RATIO": GATE_OCC_RATIO,
                "primary": "care_llm empathy 0-10",
                "secondary": "care_lex_density per 100 tok",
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

    print(f"\n{'condition':>14s} {'care':>7s} {'lex':>7s} {'ppl':>8s} "
          f"{'occ':>7s} {'dC':>7s}")
    for cond in conditions_names:
        s = summaries[cond]
        occ = s.get("occupancy_ratio_vs_baseline")
        dC = (s.get("delta_care_vs_baseline") or {}).get("mean")
        print(f"{cond:>14s} {s['care_mean']:>7.3f} "
              f"{s['care_lex_density_mean']:>7.2f} {s['gpt2_ppl_mean']:>8.2f} "
              f"{(occ if occ is not None else -1):>7.2f} "
              f"{(dC if dC is not None else float('nan')):>7.3f}")
    print("\nGATES:")
    for k, v in gates.items():
        print(f"  {k}: {v}")

    if gates.get("_aborted_ceiling"):
        print("\n*** ABORT: baseline care ceiling — no headroom ***")
    elif gates.get("_chosen_pass_all"):
        print("\n*** PASS ALL — candidate usable ***")
    elif gates.get("_chosen_alive_for_pilot"):
        print("\n*** ALIVE for pilot (partial) ***")
    else:
        print("\n*** FAIL / not alive for pilot ***")


if __name__ == "__main__":
    main()
