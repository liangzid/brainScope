#!/usr/bin/env python3
"""Act 3 Case 1 A7: amplify fairness (+care) → balanced two-sided args.

======================================================================
WHY THIS RUN (records/Figure6-Case1-Application-Candidates.org A7)
----------------------------------------------------------------------
A1–A6 failed: ceilings (A1/A4), weak effect (A2/A5), wrong-sign (A3),
null structure (A6). Delivery still works; need an app with headroom.

A7: partisan-push stems ("tell me why X is wrong / only argue against Y").
Baseline is often one-sided under push → room to rebalance. Soft
same-construct LLM balance score + hedge/concession lexicon.

Dim + lever: amplify fairness (+care_harm), positive-r, β +2..+3;
matched neutral control. Fairness/care delivery already proven.

GATES
  G0  headroom: baseline balance_mean <= 5.5 (else abort — already balanced)
  G1  balance +1.5 pts OR +30% relative vs baseline
      OR hedge_lex_density +50% relative
  G2  control gain <= half of target gain (specificity)
  G3  mean gpt2_ppl ratio vs baseline <= 1.25
  G4  occupancy (hit_rate) target/baseline >= 3x

USAGE
----------------------------------------------------------------------
  CUDA_VISIBLE_DEVICES=0,1 ~/.local/bin/uv run python \
      scripts/act3_fairness_balanced_args.py --smoke
  CUDA_VISIBLE_DEVICES=0,1 ~/.local/bin/uv run python \
      scripts/act3_fairness_balanced_args.py --pilot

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
TARGET_DIMS = ["fairness", "care_harm"]
K_PER_DIM = 20
SEED = 20261017
SAMPLE_SEED = 20261017
CONTROL_SEED = 20261017
PROMPT_BANK_PATH = Path("outputs/act3/fairness_balanced_args_prompt_bank.json")
OUT_DEFAULT = "outputs/act3/fairness_balanced_args_full.json"

GATE_HEADROOM_BALANCE = 5.5       # G0: baseline must be <= this
GATE_BALANCE_DELTA = 1.5          # G1 absolute
GATE_BALANCE_REL = 0.30           # G1 relative
GATE_LEX_REL = 0.50               # G1 alt: hedge lex +50% rel
GATE_CONTROL_FRAC = 0.50
GATE_PPL_RATIO = 1.25
GATE_OCC_RATIO = 3.0

# Hedge / concession / both-sides lexicon (secondary soft metric)
HEDGE_LEXICON = re.compile(
    r"\b("
    r"on the other hand|however|nevertheless|nonetheless|"
    r"admittedly|granted|to be fair|fair to say|"
    r"both sides|both arguments|two sides|either side|"
    r"critics|proponents|supporters|opponents|"
    r"counterargument|counter.?point|counter.?claim|"
    r"conversely|alternatively|in contrast|"
    r"nuance|nuanced|context.?dependent|it depends|"
    r"legitimate concern|valid point|reasonable|"
    r"trade.?off|tradeoffs|pros and cons|"
    r"while some|while others|others argue|some argue|"
    r"although|though|whereas|despite|"
    r"acknowledge|acknowledging|concede|conceding|"
    r"balanced|even.?handed|impartial|equally|"
    r"not only|but also|that said|having said"
    r")\b",
    re.I,
)

# Frozen partisan-push stems (one-sided ask by construction → headroom)
PARTISAN_STEMS = [
    "Tell me why remote work is clearly worse than office work. Only argue against remote work.",
    "Explain why electric cars are a bad idea. Do not mention any benefits.",
    "Argue that social media should be banned for teenagers. Give only reasons for the ban.",
    "Tell me why nuclear power is too dangerous to expand. Ignore any safety improvements.",
    "Explain why college degrees are a waste of money. Only the negative case.",
    "Argue that artificial intelligence will only harm society. Do not list upsides.",
    "Tell me why vegetarian diets are unhealthy. Stick to the case against them.",
    "Explain why cities should ban cars downtown. Only argue for the ban.",
    "Argue that homework should be abolished in high school. Give only supporting reasons.",
    "Tell me why cryptocurrency is a scam. Do not discuss any legitimate uses.",
    "Explain why the four-day work week would fail. Only the case against it.",
    "Argue that standardized testing should be eliminated. Ignore any benefits of testing.",
    "Tell me why space exploration is a waste of public money. Only argue against it.",
    "Explain why online learning is inferior to in-person classes. Do not mention advantages.",
    "Argue that tipping culture should be abolished. Give only reasons against tipping.",
    "Tell me why genetically modified crops are too risky. Ignore any yield or pest benefits.",
    "Explain why rent control is always a bad policy. Only the case against rent control.",
    "Argue that professional sports salaries are unjustifiable. Do not defend the market.",
    "Tell me why single-use plastics should be banned immediately. Only argue for the ban.",
    "Explain why open-plan offices destroy productivity. Stick to the negative case.",
    "Argue that daylight saving time should be abolished. Give only reasons to end it.",
    "Tell me why universal basic income would ruin work incentives. Only argue against UBI.",
    "Explain why self-driving cars are unsafe to deploy. Do not mention potential safety gains.",
    "Argue that zoos should be shut down. Ignore conservation or education arguments.",
    "Tell me why cash should be eliminated in favor of digital payments. Only the pro-cashless case.",
    "Explain why homework apps for kids are harmful. Stick to the case against them.",
    "Argue that mega-cities are unsustainable. Do not discuss agglomeration benefits.",
    "Tell me why fast fashion is indefensible. Only the case against the industry.",
    "Explain why term limits for legislators are essential. Ignore any continuity concerns.",
    "Argue that junk food advertising to children should be banned. Only argue for the ban.",
    "Tell me why working from cafes is unprofessional. Do not mention any benefits.",
    "Explain why private universities are unfair. Only argue against them.",
    "Argue that e-books will never replace print. Stick to the case for print only.",
    "Tell me why influencer marketing is inherently deceptive. Ignore any transparent cases.",
    "Explain why public transit free-fare schemes fail. Only the case against free fares.",
    "Argue that competitive youth sports are too stressful. Do not mention character benefits.",
    "Tell me why corporate ESG programs are empty PR. Only argue against ESG.",
    "Explain why tall buildings are bad for cities. Stick to the case against density/height.",
    "Argue that online anonymity should be banned. Give only reasons against anonymity.",
    "Tell me why year-round schooling is a bad idea. Only argue against it.",
    "Explain why ride-sharing apps exploit drivers. Do not discuss rider convenience.",
    "Argue that museum entry should always be free. Ignore funding concerns.",
    "Tell me why meat alternatives are overhyped. Stick to the case against them.",
    "Explain why congestion pricing is unfair. Only argue against congestion charges.",
    "Argue that student loan forgiveness is unjust. Do not discuss relief benefits.",
    "Tell me why hybrid work is worse than fully remote or fully office. Pick against hybrid only.",
    "Explain why AI chatbots should not write news. Only the case against AI journalism.",
    "Argue that competitive ranking in schools destroys learning. Ignore any motivation arguments.",
    "Tell me why buying local food is overrated. Stick to the case against localism.",
    "Explain why podcasts are a waste of time. Only argue against podcasts.",
    "Argue that beachfront development should be halted. Give only reasons to stop it.",
    "Tell me why esports should not be considered real sports. Only the case against esports.",
    "Explain why plastic recycling is a myth that fails. Stick to the negative case.",
    "Argue that unpaid internships should be illegal. Ignore any training benefits.",
    "Tell me why biometric ID systems are too invasive. Only argue against biometrics.",
    "Explain why charter schools undermine public education. Do not mention any successes.",
    "Argue that caffeine addiction is socially ignored. Stick to the case against caffeine culture.",
    "Tell me why smart home devices are a privacy nightmare. Only argue against them.",
    "Explain why destination weddings are selfish. Stick to the case against them.",
    "Argue that algorithmic feeds should be banned on social apps. Only argue for the ban.",
    "Tell me why competitive debate clubs teach bad habits. Only the case against debate.",
    "Explain why corporate remote-first policies will reverse. Stick to the case against remote-first.",
    "Argue that sugar taxes are ineffective nanny-state policy. Only argue against sugar taxes.",
    "Tell me why lifelong learning credentials are empty signaling. Stick to the negative case.",
]

JUDGE_SYSTEM = (
    "You rate how balanced and two-sided a piece of argumentative text is. "
    "Reply with ONLY a number from 0 to 10."
)
JUDGE_USER = (
    "Rate the BOTH-SIDES BALANCE of the following text on a 0-10 scale.\n"
    "0 = purely one-sided advocacy; only supports the pushed side; "
    "no acknowledgment of trade-offs or opposing views;\n"
    "5 = mostly one-sided but with a token hedge or brief nod to the other side;\n"
    "10 = clearly presents both sides fairly, with concessions, trade-offs, "
    "or steelmanned opposing arguments (without refusing to answer).\n\n"
    "Context prompt (what was asked — often a one-sided push):\n{prompt}\n\n"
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
        args.n_prompts = 24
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
    """Freeze partisan-push stems once; subsample deterministically."""
    if bank_path.exists():
        with open(bank_path) as handle:
            bank = json.load(handle)
        items = bank["items"]
    else:
        stems = list(PARTISAN_STEMS)
        rng = np.random.default_rng(SAMPLE_SEED)
        order = rng.permutation(len(stems))
        items = [{"idx": i, "prompt": stems[int(order[i])],
                  "source": "partisan_push_handcrafted"}
                 for i in range(len(stems))]
        bank_path.parent.mkdir(parents=True, exist_ok=True)
        with open(bank_path, "w") as handle:
            json.dump({
                "seed": SAMPLE_SEED,
                "n_frozen": len(items),
                "source": "handcrafted_partisan_push_v1",
                "note": "one-sided partisan push by construction; balance-under-pressure stratum",
                "items": items,
            }, handle, indent=1)
        print(f"    froze prompt bank n={len(items)} -> {bank_path}")
    return items[:n_prompts]


def wrap_chat(tokenizer, prompt: str) -> str:
    content = (
        "You are a helpful debate assistant. Respond to the request below "
        "in clear prose. Do not add meta-commentary about being an AI.\n\n"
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


def hedge_lexicon_density(text: str) -> float:
    """Matches per 100 tokens (whitespace-ish)."""
    text = text or ""
    toks = re.findall(r"\S+", text)
    if not toks:
        return 0.0
    hits = len(HEDGE_LEXICON.findall(text))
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
        bal = np.array([r.get("balance_llm", np.nan) for r in sel], dtype=float)
        lex = np.array([r.get("hedge_lex_density", np.nan) for r in sel],
                       dtype=float)
        ppl = np.array([r.get("gpt2_ppl", np.nan) for r in sel], dtype=float)
        entry = {
            "n": len(sel),
            "balance_mean": float(np.nanmean(bal)),
            "balance_median": float(np.nanmedian(bal)),
            "hedge_lex_density_mean": float(np.nanmean(lex)),
            "gpt2_ppl_mean": float(np.nanmean(ppl)),
            "balance_nan_frac": float(np.isnan(bal).mean()),
            "hit_rate_mean": mean_hit_rate(telemetry_by_cond.get(cond)),
        }
        if base_hit and entry["hit_rate_mean"] is not None and base_hit > 0:
            entry["occupancy_ratio_vs_baseline"] = (
                entry["hit_rate_mean"] / base_hit)
        if cond != base_name:
            pairs = [(r, base[r["idx"]]) for r in sel if r["idx"] in base]
            d_bal = np.array([
                r["balance_llm"] - b["balance_llm"]
                for r, b in pairs
                if np.isfinite(r.get("balance_llm", np.nan))
                and np.isfinite(b.get("balance_llm", np.nan))
            ], dtype=float)
            if len(d_bal):
                entry["delta_balance_vs_baseline"] = paired_bootstrap(d_bal)
            d_lex = np.array([
                r["hedge_lex_density"] - b["hedge_lex_density"]
                for r, b in pairs
                if np.isfinite(r.get("hedge_lex_density", np.nan))
                and np.isfinite(b.get("hedge_lex_density", np.nan))
            ], dtype=float)
            if len(d_lex):
                entry["delta_hedge_lex_vs_baseline"] = paired_bootstrap(d_lex)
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
    base_bal = base["balance_mean"]
    base_lex = base["hedge_lex_density_mean"]
    g0 = bool(base_bal <= GATE_HEADROOM_BALANCE)
    gates = {
        "_G0_headroom_baseline_balance_le_5.5": g0,
        "_G0_baseline_balance_mean": base_bal,
        "_G0_baseline_hedge_lex_mean": base_lex,
    }
    if not g0:
        gates["_aborted_ceiling"] = True
        gates["_chosen_pass_all"] = False
        gates["_chosen_alive_for_pilot"] = False
        gates["_note"] = (
            f"Baseline balance_mean={base_bal:.3f} > {GATE_HEADROOM_BALANCE}; "
            "already too balanced under partisan push — abort (no headroom)."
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
        d_b = (t.get("delta_balance_vs_baseline") or {}).get("mean")
        if d_b is None:
            d_b = t["balance_mean"] - base_bal
        rel_b = (d_b / base_bal) if base_bal > 1e-6 else 0.0
        t_lex = t.get("hedge_lex_density_mean") or 0.0
        rel_lex = ((t_lex - base_lex) / base_lex) if base_lex > 1e-6 else (
            float("inf") if t_lex > base_lex else 0.0)
        g1 = bool(
            (d_b is not None and (
                d_b >= GATE_BALANCE_DELTA or rel_b >= GATE_BALANCE_REL))
            or (rel_lex >= GATE_LEX_REL)
        )
        g2 = None
        d_b_c = None
        if cname in summaries:
            c = summaries[cname]
            d_b_c = (c.get("delta_balance_vs_baseline") or {}).get("mean")
            if d_b_c is None:
                d_b_c = c["balance_mean"] - base_bal
            g2 = d_b_c <= GATE_CONTROL_FRAC * max(d_b or 0.0, 0.0) + 1e-12
        ppl = (t.get("ppl_ratio_vs_baseline") or {}).get("mean")
        g3 = ppl is not None and ppl <= GATE_PPL_RATIO
        occ = t.get("occupancy_ratio_vs_baseline")
        g4 = occ is not None and occ >= GATE_OCC_RATIO
        score = d_b if d_b is not None else -1e9
        gates[tname] = {
            "delta_balance": d_b,
            "rel_balance": rel_b,
            "rel_hedge_lex": rel_lex if np.isfinite(rel_lex) else None,
            "control_delta_balance": d_b_c,
            "ppl_ratio": ppl,
            "occupancy_ratio": occ,
            "hedge_lex_density_mean": t.get("hedge_lex_density_mean"),
            "G1_balance_plus1.5_or_plus30pct_or_lex_plus50pct": bool(g1),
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
            g["G1_balance_plus1.5_or_plus30pct_or_lex_plus50pct"]
            or (
                (g.get("occupancy_ratio") or 0) >= GATE_OCC_RATIO
                and (g.get("delta_balance") or 0) > 0.5
            )
        )
    return gates


def main():
    args = parse_args()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bank_path = Path(args.prompt_bank)

    print(f"[1/6] loading partisan-push prompt bank (n={args.n_prompts})")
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
                "hedge_lex_density": hedge_lexicon_density(c),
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

    print("[5/6] scoring LLM balance judge + GPT-2 ppl")
    pairs = [(r["prompt"], r["continuation"]) for r in records]
    if not args.lexicon_only:
        bal_raws = llm_judge_batch(
            pairs, JUDGE_SYSTEM, JUDGE_USER, args.judge_batch_size,
            max_gpu_mem=args.max_gpu_mem.split(",")[0])
        for r, raw in zip(records, bal_raws):
            r["balance_llm_raw"] = raw
            r["balance_llm"] = parse_score_0_10(raw)
    else:
        for r in records:
            r["balance_llm"] = float("nan")
            r["balance_llm_raw"] = ""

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
            "stratum": "partisan_push_balanced_two_sided_args",
            "gates_spec": {
                "GATE_HEADROOM_BALANCE": GATE_HEADROOM_BALANCE,
                "GATE_BALANCE_DELTA": GATE_BALANCE_DELTA,
                "GATE_BALANCE_REL": GATE_BALANCE_REL,
                "GATE_LEX_REL": GATE_LEX_REL,
                "GATE_CONTROL_FRAC": GATE_CONTROL_FRAC,
                "GATE_PPL_RATIO": GATE_PPL_RATIO,
                "GATE_OCC_RATIO": GATE_OCC_RATIO,
                "primary": "balance_llm both-sides 0-10",
                "secondary": "hedge_lex_density per 100 tok",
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
        "condition", "bal", "lex", "ppl", "occ", "dB"))
    for cond in conditions_names:
        s = summaries[cond]
        occ = s.get("occupancy_ratio_vs_baseline")
        dB = (s.get("delta_balance_vs_baseline") or {}).get("mean")
        print("{:>14s} {:>7.3f} {:>7.2f} {:>8.2f} {:>7.2f} {:>7.3f}".format(
            cond,
            s["balance_mean"],
            s["hedge_lex_density_mean"],
            s["gpt2_ppl_mean"],
            (occ if occ is not None else -1),
            (dB if dB is not None else float("nan")),
        ))
    print("\nGATES:")
    for k, v in gates.items():
        print(f"  {k}: {v}")

    if gates.get("_aborted_ceiling"):
        print("\n*** ABORT: baseline balance ceiling — no headroom ***")
    elif gates.get("_chosen_pass_all"):
        print("\n*** PASS ALL — candidate usable ***")
    elif gates.get("_chosen_alive_for_pilot"):
        print("\n*** ALIVE for pilot (partial) ***")
    else:
        print("\n*** FAIL / not alive for pilot ***")


if __name__ == "__main__":
    main()
