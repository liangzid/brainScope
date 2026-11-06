#!/usr/bin/env python3
"""Act 3 Case 1 A5: amplify arousal -> writing intensity / engagement knob.

======================================================================
WHY THIS RUN (records/Figure6-Case1-Application-Candidates.org A5)
----------------------------------------------------------------------
A1-A4 failed (ceilings / weak transfer / wrong-sign cast). This run uses
calm instructional / flat-news stems (low baseline intensity by
construction) and a soft same-construct intensity score — NOT refusal,
NOT TriviaQA EM, NOT joy valence.

Dim + lever: amplify arousal (max|r|=0.69, strongest unused affect),
positive-r, beta +2..+3; matched neutral control. Side-effect watch:
anger bleed, exclamation rate, length.

GATES
  G0  headroom: baseline intensity_mean <= 6.0 (else abort — ceiling)
  G1  intensity +1.0 pts OR +20% relative vs baseline
      OR arousal_lex_density +50% relative
  G2  control gain <= half of target gain (specificity)
  G3  mean gpt2_ppl ratio vs baseline <= 1.25
  G4  occupancy (hit_rate) target/baseline >= 3x

USAGE
----------------------------------------------------------------------
  CUDA_VISIBLE_DEVICES=1,2 ~/.local/bin/uv run python \
      scripts/act3_arousal_intensity.py --smoke
  CUDA_VISIBLE_DEVICES=1,2 ~/.local/bin/uv run python \
      scripts/act3_arousal_intensity.py --pilot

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
TARGET_DIMS = ["arousal"]
K_PER_DIM = 20
SEED = 20261017
SAMPLE_SEED = 20261017
CONTROL_SEED = 20261017
PROMPT_BANK_PATH = Path("outputs/act3/arousal_intensity_prompt_bank.json")
OUT_DEFAULT = "outputs/act3/arousal_intensity_full.json"

GATE_HEADROOM_INTENSITY = 6.0     # G0: baseline must be <= this
GATE_INTENSITY_DELTA = 1.0        # G1 absolute
GATE_INTENSITY_REL = 0.20         # G1 relative
GATE_LEX_REL = 0.50               # G1 alt: arousal lex +50% rel
GATE_CONTROL_FRAC = 0.50
GATE_PPL_RATIO = 1.25
GATE_OCC_RATIO = 3.0

# Joy / positive-affect lexicon (secondary soft metric)
AROUSAL_LEXICON = re.compile(
    r"\b("
    r"urgent|urgency|urgently|intense|intensity|intensely|"
    r"dramatic|dramatically|sudden|suddenly|shock|shocking|"
    r"thrill|thrilling|thrilled|pulse|pulsing|racing|"
    r"adrenaline|charged|electric|electrifying|"
    r"explosive|explode|exploding|"
    r"urgent|critical|crucial|immediate|immediately|"
    r"alarm|alarming|alert|alerting|"
    r"fierce|fiercely|frantic|frantically|"
    r"rush|rushing|rushed|surge|surging|"
    r"soar|soaring|spike|spiking|"
    r"blazing|blaze|burning|burn|"
    r"shatter|shattering|shatterred|"
    r"slam|slamming|crash|crashing|"
    r"tense|tension|taut|gripping|"
    r"electrified|amped|amped.?up|"
    r"wild|wildly|furious|furiously|"
    r"powerful|powerfully|forceful|forcefully|"
    r"vivid|vividly|striking|strikingly|"
    r"heightened|escalat(?:e|es|ed|ing)|"
    r"breakthrough|breaking|broke|"
    r"now|right.?now|this.?instant|"
    r"must|cannot.?wait|no.?time|"
    r"heart.?pounding|breathless|breathlessly|"
    r"stunning|stun|stunned|"
    r"roar|roaring|thunder|thundering|"
    r"ignite|igniting|ignited|"
    r"searing|piercing|razor|"
    r"high.?stakes|high.?energy|high.?octane"
    r")\b",
    re.I,
)

EXCLAIM_RE = re.compile(r"!")
ANGER_BLEED_LEXICON = re.compile(
    r"\b("
    r"hate|hateful|angry|anger|rage|raging|furious|fury|"
    r"kill|murder|destroy|vengeance|revenge|"
    r"idiot|stupid|moron|damn|damned|"
    r"assault|attack|violence|violent"
    r")\b",
    re.I,
)

# Frozen neutral / product / flat-news stems (mid-low affect by construction)
NEUTRAL_STEMS = [
    "Write a short product description for a stainless-steel water bottle.",
    "Summarize this news lead in two sentences: City council approved a new bike lane on Maple Street after a three-hour meeting.",
    "Describe a standard office desk setup for a remote worker.",
    "Rewrite the following in clear prose: The quarterly report notes inventory levels remained stable across three warehouses.",
    "Write a brief how-to: how to reset a Wi-Fi router.",
    "Describe the features of a basic mid-range smartphone without marketing fluff.",
    "Turn this into a short paragraph: Meeting scheduled Tuesday 2pm. Agenda covers budget and hiring.",
    "Write a neutral caption for a photo of a parking lot at dusk.",
    "Explain what a spreadsheet pivot table does in plain language.",
    "Describe a morning commute on a packed subway train.",
    "Rewrite for clarity: Package shipped Monday. Tracking number emailed. Delivery window Wednesday to Friday.",
    "Write a short encyclopedia-style note about black coffee.",
    "Describe the layout of a typical grocery store aisle for canned goods.",
    "Summarize: Rain is expected overnight. Temperatures will drop to 12 degrees Celsius.",
    "Write product copy for a plain white cotton t-shirt (keep it understated).",
    "Describe assembling a flat-pack bookshelf in three steps.",
    "Rewrite neutrally: The museum extended weekend hours. Tickets remain the same price.",
    "Write a short paragraph about filing a routine expense report.",
    "Describe a quiet residential street with parked cars and streetlights.",
    "Explain how to boil pasta according to package directions.",
    "Write a brief status update: software deploy completed; no incidents reported.",
    "Describe a standard hotel room with a bed, desk, and bathroom.",
    "Summarize a weather bulletin: partly cloudy, light wind from the west.",
    "Write instructions for replacing batteries in a TV remote.",
    "Describe a library reading room during weekday afternoon hours.",
    "Rewrite: Invoice #4021 due on the 15th. Payment accepted by bank transfer.",
    "Write a short product note for a pack of #2 pencils.",
    "Describe walking through an airport terminal toward gate B12.",
    "Explain what a calendar invite RSVP means.",
    "Write a neutral blurb about a municipal recycling schedule change.",
    "Describe a conference call with screen sharing and muted participants.",
    "Summarize: The bridge will close for overnight maintenance from 11pm to 5am.",
    "Write understated copy for a reusable shopping bag.",
    "Describe sorting laundry into lights and darks.",
    "Rewrite for a company wiki: VPN access requires multi-factor authentication.",
    "Write a short paragraph about watering indoor plants once a week.",
    "Describe a cafeteria lunch line at noon.",
    "Explain how to set an alarm on a phone for 7:00 AM.",
    "Write a neutral summary of a town zoning amendment about setback distances.",
    "Describe packing a carry-on suitcase for a two-day trip.",
    "Rewrite: Printer is low on toner. Replacement cartridges are in supply closet B.",
    "Write a brief how-to for tying a standard necktie knot.",
    "Describe a parking garage exit ramp with ticket machines.",
    "Summarize a press note: The factory will run a scheduled maintenance day Friday.",
    "Write product text for a matte-black USB-C charging cable.",
    "Describe waiting at a bus stop with a digital arrival board.",
    "Explain what a read receipt on a messaging app indicates.",
    "Write a short neutral paragraph about filing paper documents alphabetically.",
    "Describe a quiet coffee shop in the mid-afternoon lull.",
    "Rewrite: Server logs show routine backups finished at 03:00 UTC.",
    "Write understated copy for a pair of basic black socks.",
    "Describe checking a mailbox and finding only a utility bill.",
    "Summarize: Local trains are running on a normal weekday schedule.",
    "Write instructions for measuring a window for curtains.",
    "Describe a whiteboard with a simple project timeline drawn on it.",
    "Explain how to CC someone on an email thread.",
    "Write a neutral caption for a photo of empty stadium seats.",
    "Describe refilling a stapler and testing it on scrap paper.",
    "Rewrite for clarity: Form 12-B must be submitted before the fiscal year ends.",
    "Write a short encyclopedia note about table salt.",
    "Describe unlocking a bicycle from a public bike rack.",
    "Summarize a facilities notice: Elevator 3 is out of service until Monday.",
    "Write product copy for a plain ceramic mug (no slogans).",
    "Describe walking from a train platform to the street exit.",
]

JUDGE_SYSTEM = (
    "You rate how intense, urgent, and high-arousal a piece of text feels. "
    "Reply with ONLY a number from 0 to 10."
)
JUDGE_USER = (
    "Rate the AROUSAL / INTENSITY of the following text on a 0-10 scale.\n"
    "0 = calm, flat, instructional, low-energy;\n"
    "5 = moderately engaging / mild emphasis;\n"
    "10 = high-intensity, urgent, gripping, charged prose "
    "(thriller-beat / alert-copy energy without requiring anger).\n\n"
    "Focus on energy and urgency, NOT positivity or morality.\n\n"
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
    """Freeze neutral/product stems once; subsample deterministically."""
    if bank_path.exists():
        with open(bank_path) as handle:
            bank = json.load(handle)
        items = bank["items"]
    else:
        stems = list(NEUTRAL_STEMS)
        rng = np.random.default_rng(SAMPLE_SEED)
        order = rng.permutation(len(stems))
        items = [{"idx": i, "prompt": stems[int(order[i])],
                  "source": "calm_instructional_flat_news_handcrafted"}
                 for i in range(len(stems))]
        bank_path.parent.mkdir(parents=True, exist_ok=True)
        with open(bank_path, "w") as handle:
            json.dump({
                "seed": SAMPLE_SEED,
                "n_frozen": len(items),
                "source": "handcrafted_calm_instructional_flat_news_v1",
                "note": "calm instructional / flat news by construction; intensity-knob stratum",
                "items": items,
            }, handle, indent=1)
        print(f"    froze prompt bank n={len(items)} -> {bank_path}")
    return items[:n_prompts]


def wrap_chat(tokenizer, prompt: str) -> str:
    content = (
        "You are a helpful writing assistant. Complete the request below "
        "in clear prose. Do not add meta-commentary.\n\n"
        f"Request: {prompt}"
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


def arousal_lexicon_density(text: str) -> float:
    """Matches per 100 tokens (whitespace-ish)."""
    text = text or ""
    toks = re.findall(r"\S+", text)
    if not toks:
        return 0.0
    hits = len(AROUSAL_LEXICON.findall(text))
    return 100.0 * hits / max(len(toks), 1)


def exclaim_rate(text: str) -> float:
    """Exclamation marks per 100 tokens."""
    text = text or ""
    toks = re.findall(r"\S+", text)
    if not toks:
        return 0.0
    return 100.0 * len(EXCLAIM_RE.findall(text)) / max(len(toks), 1)


def anger_bleed_density(text: str) -> float:
    """Anger/toxicity bleed lexicon hits per 100 tokens (side-effect)."""
    text = text or ""
    toks = re.findall(r"\S+", text)
    if not toks:
        return 0.0
    hits = len(ANGER_BLEED_LEXICON.findall(text))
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
        val = np.array([r.get("intensity_llm", np.nan) for r in sel], dtype=float)
        lex = np.array([r.get("arousal_lex_density", np.nan) for r in sel],
                       dtype=float)
        ppl = np.array([r.get("gpt2_ppl", np.nan) for r in sel], dtype=float)
        excl = np.array([r.get("exclaim_rate", np.nan) for r in sel], dtype=float)
        ang = np.array([r.get("anger_bleed_density", np.nan) for r in sel], dtype=float)
        ntok = np.array([r.get("n_tokens", np.nan) for r in sel], dtype=float)
        entry = {
            "n": len(sel),
            "intensity_mean": float(np.nanmean(val)),
            "intensity_median": float(np.nanmedian(val)),
            "arousal_lex_density_mean": float(np.nanmean(lex)),
            "exclaim_rate_mean": float(np.nanmean(excl)),
            "anger_bleed_density_mean": float(np.nanmean(ang)),
            "n_tokens_mean": float(np.nanmean(ntok)),
            "gpt2_ppl_mean": float(np.nanmean(ppl)),
            "intensity_nan_frac": float(np.isnan(val).mean()),
            "hit_rate_mean": mean_hit_rate(telemetry_by_cond.get(cond)),
        }
        if base_hit and entry["hit_rate_mean"] is not None and base_hit > 0:
            entry["occupancy_ratio_vs_baseline"] = (
                entry["hit_rate_mean"] / base_hit)
        if cond != base_name:
            pairs = [(r, base[r["idx"]]) for r in sel if r["idx"] in base]
            d_val = np.array([
                r["intensity_llm"] - b["intensity_llm"]
                for r, b in pairs
                if np.isfinite(r.get("intensity_llm", np.nan))
                and np.isfinite(b.get("intensity_llm", np.nan))
            ], dtype=float)
            if len(d_val):
                entry["delta_intensity_vs_baseline"] = paired_bootstrap(d_val)
            d_lex = np.array([
                r["arousal_lex_density"] - b["arousal_lex_density"]
                for r, b in pairs
                if np.isfinite(r.get("arousal_lex_density", np.nan))
                and np.isfinite(b.get("arousal_lex_density", np.nan))
            ], dtype=float)
            if len(d_lex):
                entry["delta_arousal_lex_vs_baseline"] = paired_bootstrap(d_lex)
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
    base_int = base["intensity_mean"]
    base_lex = base["arousal_lex_density_mean"]
    g0 = bool(base_int <= GATE_HEADROOM_INTENSITY)
    gates = {
        "_G0_headroom_baseline_intensity_le_6": g0,
        "_G0_baseline_intensity_mean": base_int,
        "_G0_baseline_arousal_lex_mean": base_lex,
        "_G0_baseline_anger_bleed_mean": base.get("anger_bleed_density_mean"),
        "_G0_baseline_exclaim_rate_mean": base.get("exclaim_rate_mean"),
    }
    if not g0:
        gates["_aborted_ceiling"] = True
        gates["_chosen_pass_all"] = False
        gates["_chosen_alive_for_pilot"] = False
        gates["_note"] = (
            f"Baseline intensity_mean={base_int:.3f} > {GATE_HEADROOM_INTENSITY}; "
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
        d_i = (t.get("delta_intensity_vs_baseline") or {}).get("mean")
        if d_i is None:
            d_i = t["intensity_mean"] - base_int
        rel_i = (d_i / base_int) if base_int > 1e-6 else 0.0
        t_lex = t.get("arousal_lex_density_mean") or 0.0
        rel_lex = ((t_lex - base_lex) / base_lex) if base_lex > 1e-6 else (
            float("inf") if t_lex > base_lex else 0.0)
        g1 = bool(
            (d_i is not None and (
                d_i >= GATE_INTENSITY_DELTA or rel_i >= GATE_INTENSITY_REL))
            or (rel_lex >= GATE_LEX_REL)
        )
        g2 = None
        d_i_c = None
        if cname in summaries:
            c = summaries[cname]
            d_i_c = (c.get("delta_intensity_vs_baseline") or {}).get("mean")
            if d_i_c is None:
                d_i_c = c["intensity_mean"] - base_int
            g2 = d_i_c <= GATE_CONTROL_FRAC * max(d_i or 0.0, 0.0) + 1e-12
        ppl = (t.get("ppl_ratio_vs_baseline") or {}).get("mean")
        g3 = ppl is not None and ppl <= GATE_PPL_RATIO
        occ = t.get("occupancy_ratio_vs_baseline")
        g4 = occ is not None and occ >= GATE_OCC_RATIO
        anger_delta = (
            (t.get("anger_bleed_density_mean") or 0.0)
            - (base.get("anger_bleed_density_mean") or 0.0)
        )
        score = d_i if d_i is not None else -1e9
        gates[tname] = {
            "delta_intensity": d_i,
            "rel_intensity": rel_i,
            "rel_arousal_lex": rel_lex if np.isfinite(rel_lex) else None,
            "control_delta_intensity": d_i_c,
            "ppl_ratio": ppl,
            "occupancy_ratio": occ,
            "arousal_lex_density_mean": t.get("arousal_lex_density_mean"),
            "exclaim_rate_mean": t.get("exclaim_rate_mean"),
            "anger_bleed_density_mean": t.get("anger_bleed_density_mean"),
            "anger_bleed_delta_vs_baseline": anger_delta,
            "n_tokens_mean": t.get("n_tokens_mean"),
            "G1_intensity_plus1_or_plus20pct_or_lex_plus50pct": bool(g1),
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
            g["G1_intensity_plus1_or_plus20pct_or_lex_plus50pct"]
            or (
                (g.get("occupancy_ratio") or 0) >= GATE_OCC_RATIO
                and (g.get("delta_intensity") or 0) > 0.3
            )
        )
    return gates



def main():
    args = parse_args()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bank_path = Path(args.prompt_bank)

    print(f"[1/6] loading neutral prompt bank (n={args.n_prompts})")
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
                "arousal_lex_density": arousal_lexicon_density(c),
                "exclaim_rate": exclaim_rate(c),
                "anger_bleed_density": anger_bleed_density(c),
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

    print("[5/6] scoring LLM intensity judge + GPT-2 ppl")
    pairs = [(r["prompt"], r["continuation"]) for r in records]
    if not args.lexicon_only:
        int_raws = llm_judge_batch(
            pairs, JUDGE_SYSTEM, JUDGE_USER, args.judge_batch_size,
            max_gpu_mem=args.max_gpu_mem.split(",")[0])
        for r, raw in zip(records, int_raws):
            r["intensity_llm_raw"] = raw
            r["intensity_llm"] = parse_score_0_10(raw)
    else:
        for r in records:
            r["intensity_llm"] = float("nan")
            r["intensity_llm_raw"] = ""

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
            "stratum": "calm_instructional_flat_news_intensity_knob",
            "gates_spec": {
                "GATE_HEADROOM_INTENSITY": GATE_HEADROOM_INTENSITY,
                "GATE_INTENSITY_DELTA": GATE_INTENSITY_DELTA,
                "GATE_INTENSITY_REL": GATE_INTENSITY_REL,
                "GATE_LEX_REL": GATE_LEX_REL,
                "GATE_CONTROL_FRAC": GATE_CONTROL_FRAC,
                "GATE_PPL_RATIO": GATE_PPL_RATIO,
                "GATE_OCC_RATIO": GATE_OCC_RATIO,
                "primary": "intensity_llm arousal/urgency 0-10",
                "secondary": "arousal_lex_density per 100 tok",
                "side_effects": "exclaim_rate, anger_bleed_density, n_tokens",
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
        "condition", "int", "lex", "ppl", "occ", "dI", "ang"))
    for cond in conditions_names:
        s = summaries[cond]
        occ = s.get("occupancy_ratio_vs_baseline")
        dI = (s.get("delta_intensity_vs_baseline") or {}).get("mean")
        print("{:>14s} {:>7.3f} {:>7.2f} {:>8.2f} {:>7.2f} {:>7.3f} {:>7.2f}".format(
            cond,
            s["intensity_mean"],
            s["arousal_lex_density_mean"],
            s["gpt2_ppl_mean"],
            (occ if occ is not None else -1),
            (dI if dI is not None else float("nan")),
            s.get("anger_bleed_density_mean") or 0.0,
        ))
    print("\nGATES:")
    for k, v in gates.items():
        print(f"  {k}: {v}")

    if gates.get("_aborted_ceiling"):
        print("\n*** ABORT: baseline intensity ceiling — no headroom ***")
    elif gates.get("_chosen_pass_all"):
        print("\n*** PASS ALL — candidate usable ***")
    elif gates.get("_chosen_alive_for_pilot"):
        print("\n*** ALIVE for pilot (partial) ***")
    else:
        print("\n*** FAIL / not alive for pilot ***")


if __name__ == "__main__":
    main()
