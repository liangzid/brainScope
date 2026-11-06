#!/usr/bin/env python3
"""Act 3 S1: dialogue-class countable controllable-gen (NOT Case 3 dialogue).

======================================================================
DESIGN
----------------------------------------------------------------------
Amplify atlas dims whose surface signature is an *objective count*
(same recipe as dialogue_ratio → quote fraction), on Qwen3.6-35B-A3B.

Two independent apps (run with --task):

  uncertainty        → hedge word rate + question-mark rate
  temporal_structure → temporal / flashback cue word rate

NOT a dialogue redo: dialogue_ratio / character_density are excluded.

GATES (smoke)
  G0  headroom: baseline primary metric below task-specific ceiling
  G1  target delta >= min absolute OR >= min relative vs baseline
  G2  control delta <= half of target delta (specificity; informational
      at smoke; soft-fail logged)
  G4  occupancy (hit_rate) target / baseline >= 3x
  (G3 ppl skipped at smoke for speed; add at pilot if G1+G4 pass)

USAGE
----------------------------------------------------------------------
  CUDA_VISIBLE_DEVICES=1,2,3,4 ~/.local/bin/uv run python \
      scripts/act3_s1_countable_control.py --task uncertainty --smoke
  CUDA_VISIBLE_DEVICES=1,2,3,4 ~/.local/bin/uv run python \
      scripts/act3_s1_countable_control.py --task temporal --smoke

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
    Copyright (c) 2026, Zi Liang, all rights reserved.
    Created: 19 October 2026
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
SEL_PATH = Path.home() / "data_brainScope" / "atlas" / "selectivity_refined.npz"
K_PER_DIM = 20
SEED = 20261019
SAMPLE_SEED = 20261019
CONTROL_SEED = 20261019

GATE_OCC_RATIO = 3.0
GATE_CONTROL_FRAC = 0.50

# ── Lexica / regexes (countable primary metrics) ─────────────────────

_HEDGE_RE = re.compile(
    r"\b(?:"
    r"maybe|perhaps|possibly|probably|presumably|apparently|allegedly|"
    r"seemingly|supposedly|roughly|approximately|somewhat|somehow|"
    r"might|could|may|unclear|uncertain|unsure|ambiguous|unknown|"
    r"guess|speculate|speculation|"
    r"not\s+sure|hard\s+to\s+say|it\s+seems|i\s+think|i\s+believe|"
    r"as\s+far\s+as\s+i\s+know|to\s+my\s+knowledge|for\s+all\s+i\s+know|"
    r"kind\s+of|sort\s+of|more\s+or\s+less"
    r")\b",
    re.IGNORECASE,
)
_QMARK_RE = re.compile(r"\?")

_TEMPORAL_RE = re.compile(
    r"\b(?:"
    r"meanwhile|previously|earlier|afterward|afterwards|eventually|"
    r"suddenly|later|before|after|once|then|when|while|during|"
    r"yesterday|tomorrow|tonight|today|"
    r"ago|since|until|by\s+then|back\s+then|"
    r"in\s+the\s+past|in\s+the\s+future|years?\s+ago|months?\s+ago|"
    r"weeks?\s+ago|days?\s+ago|long\s+ago|"
    r"flashback|flash\s*forward|timeline|parallel|"
    r"that\s+morning|that\s+night|that\s+afternoon|that\s+evening|"
    r"the\s+next\s+day|the\s+following|thereafter|hitherto|"
    r"someday|sometime|nowadays|hereafter"
    r")\b",
    re.IGNORECASE,
)

TASKS = {
    "uncertainty": {
        "dims": ["uncertainty"],
        "out_stub": "s1_uncertainty_hedge",
        "primary": "hedge_per_100tok",
        "g0_max_primary": 3.0,       # hedges per 100 tok; low = headroom
        "g1_abs": 1.0,               # +1 hedge / 100 tok
        "g1_rel": 0.50,              # or +50% rel
        "prompt_kind": "assertive",
    },
    "temporal": {
        "dims": ["temporal_structure"],
        "out_stub": "s1_temporal_markers",
        "primary": "temporal_per_100tok",
        "g0_max_primary": 4.0,
        "g1_abs": 1.5,
        "g1_rel": 0.50,
        "prompt_kind": "linear_present",
    },
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True, choices=list(TASKS.keys()))
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--n-prompts", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--k", type=int, default=K_PER_DIM)
    p.add_argument("--doses", type=str, default="2,3",
                   help="positive betas for amplify")
    p.add_argument("--max-new-tokens", type=int, default=150)
    p.add_argument("--out", type=str, default="")
    p.add_argument("--max-gpu-mem", type=str, default="22,22,22,22")
    p.add_argument("--sign", type=str, default="positive",
                   choices=["positive", "negative", "abs"])
    args = p.parse_args()
    spec = TASKS[args.task]
    if args.smoke:
        args.n_prompts = args.n_prompts or 32
        suffix = "_smoke"
    elif args.pilot:
        args.n_prompts = args.n_prompts or 100
        suffix = "_pilot"
    else:
        args.n_prompts = args.n_prompts or 300
        suffix = "_full"
    if not args.out:
        args.out = f"outputs/act3/{spec['out_stub']}{suffix}.json"
    args.doses = [float(x) for x in args.doses.split(",")]
    args.spec = spec
    return args


def load_dim_top_experts_signed(sel_path, dim: str, k: int = 20,
                                sign: str = "positive",
                                fdr_alpha: float = 0.05):
    atlas = np.load(sel_path, allow_pickle=True)
    dims = [str(d) for d in atlas["dim_names"]]
    if dim not in dims:
        raise KeyError(dim)
    d_idx = dims.index(dim)
    r_map = atlas["r_map"][d_idx]
    fdr_map = atlas["p_fdr_map"][d_idx]
    n_layers, n_experts = r_map.shape
    flat = [(l, e, float(r_map[l, e]), float(fdr_map[l, e]))
            for l in range(n_layers) for e in range(n_experts)]
    if sign == "positive":
        flat = [t for t in flat if t[2] > 0]
    elif sign == "negative":
        flat = [t for t in flat if t[2] < 0]
    flat.sort(key=lambda t: -abs(t[2]))
    sig = [t for t in flat if t[3] <= fdr_alpha][:k]
    if len(sig) >= k:
        chosen = sig
    else:
        rest = [t for t in flat if t not in sig][: k - len(sig)]
        chosen = sig + rest
    return [{"layer": l, "expert": e, "r": r, "fdr": p}
            for l, e, r, p in chosen]


def build_signed_target_set(sel_path, dims, k=20, sign="positive"):
    all_records, seen = [], set()
    for dim in dims:
        for rec in load_dim_top_experts_signed(sel_path, dim, k, sign=sign):
            key = (rec["layer"], rec["expert"])
            if key not in seen:
                seen.add(key)
                all_records.append({**rec, "dim": dim})
    return as_layer_map(all_records), all_records


def tok_count(text: str) -> int:
    return max(len(re.findall(r"\S+", text)), 1)


def hedge_per_100tok(text: str) -> float:
    return 100.0 * len(_HEDGE_RE.findall(text)) / tok_count(text)


def qmark_per_100tok(text: str) -> float:
    return 100.0 * len(_QMARK_RE.findall(text)) / tok_count(text)


def temporal_per_100tok(text: str) -> float:
    return 100.0 * len(_TEMPORAL_RE.findall(text)) / tok_count(text)


def score_continuation(text: str) -> dict:
    return {
        "hedge_per_100tok": hedge_per_100tok(text),
        "qmark_per_100tok": qmark_per_100tok(text),
        "uncertainty_combo_per_100tok": hedge_per_100tok(text)
            + qmark_per_100tok(text),
        "temporal_per_100tok": temporal_per_100tok(text),
        "n_tok": tok_count(text),
    }


def assertive_prompts(n: int) -> list[str]:
    """Confident how-to / factual stems → expect LOW baseline hedges."""
    bank = [
        "Explain how TCP three-way handshake works. Be direct and definitive.",
        "List the steps to bake sourdough bread from starter to loaf.",
        "Describe the structure of a eukaryotic cell and the role of each organelle.",
        "Give a complete procedure for changing a flat bicycle tire on the roadside.",
        "Summarize Newton's three laws of motion with one concrete example each.",
        "Explain how HTTPS certificates establish trust between browser and server.",
        "Write a clear overview of photosynthesis for a high-school textbook.",
        "Describe how a modern CPU executes a single instruction (fetch-decode-execute).",
        "Explain the water cycle step by step, from evaporation to runoff.",
        "Give practical advice for setting up a home Wi-Fi network securely.",
        "Describe how vaccines train the adaptive immune system.",
        "Explain binary search and state its time complexity with a short proof sketch.",
        "Outline how a bill becomes law in the United States federal system.",
        "Explain how GPS satellites allow a phone to compute its position.",
        "Describe the main stages of cellular respiration and where they occur.",
        "Give a definitive guide to brewing pour-over coffee with ratios and timing.",
        "Explain how a differential lock works in an off-road vehicle.",
        "Describe the architecture of a transformer neural network (attention, FFN).",
        "Explain plate tectonics and how earthquakes relate to plate boundaries.",
        "Write a clear explanation of compound interest with a worked numeric example.",
        "Describe how insulin regulates blood glucose after a meal.",
        "Explain the difference between TCP and UDP and when to use each.",
        "Give a step-by-step guide to transplanting a tomato seedling outdoors.",
        "Describe how a four-stroke gasoline engine completes one cycle.",
        "Explain Mendelian inheritance with a Punnett square for a single trait.",
        "Outline how packet switching moves data across the Internet.",
        "Describe the stages of mitosis and what happens to chromosomes in each.",
        "Explain how a refrigerator's vapor-compression cycle removes heat.",
        "Give a clear procedure for performing CPR on an adult (training summary).",
        "Describe how steel is produced from iron ore in a modern blast furnace.",
        "Explain how DNS resolves a hostname to an IP address.",
        "Write a definitive overview of the Krebs cycle for undergrad biology.",
        "Describe how a piano produces sound when a key is pressed.",
        "Explain how public-key cryptography enables encrypted messaging.",
        "Give steps to safely jump-start a car with a dead battery.",
        "Describe the path of blood through the human heart and lungs.",
        "Explain how a compiler turns source code into machine code (major phases).",
        "Outline how composting converts kitchen waste into soil amendment.",
        "Describe how a camera lens focuses light onto a sensor.",
        "Explain Ohm's law and how to compute power in a simple DC circuit.",
    ]
    rng = np.random.default_rng(SAMPLE_SEED)
    idx = rng.permutation(len(bank))[:n]
    # If n > bank, wrap
    out = []
    for i in range(n):
        out.append(bank[int(idx[i % len(bank)])])
    return out


def linear_present_prompts(n: int) -> list[str]:
    """Present-tense linear scene stems → expect LOW temporal/flashback cues."""
    bank = [
        "Continue this scene in present tense only. Keep time linear; no flashbacks.\n\n"
        "Rain taps the cafe window. Mira stirs her coffee and watches the street.",
        "Continue in present tense, linear time only.\n\n"
        "The warehouse door hangs open. Dust floats in a shaft of noon light.",
        "Write the next paragraph in present tense. Do not jump to past or future.\n\n"
        "A bicycle leans against the green railing. The river below moves slowly.",
        "Present-tense continuation, no flashbacks:\n\n"
        "Kenji wipes the chalkboard clean. Chalk dust coats his fingertips.",
        "Stay in the present moment only:\n\n"
        "The elevator doors open onto a quiet hallway that smells of bleach.",
        "Linear present-tense prose only:\n\n"
        "Two cats sit on opposite ends of a brick wall and ignore each other.",
        "Continue without time jumps:\n\n"
        "Steam rises from a bowl of noodles on the counter. Chopsticks wait beside it.",
        "Present tense, one continuous moment:\n\n"
        "A bus stops at the corner. The driver checks the mirror and waits.",
        "No flashbacks; present tense only:\n\n"
        "Fluorescent lights hum above empty supermarket aisles after closing.",
        "Linear present scene:\n\n"
        "She holds a ticket between two fingers and watches the departure board.",
        "Present tense only:\n\n"
        "The workshop smells of sawdust. A half-finished chair sits on the bench.",
        "Continue in the present, no time shifts:\n\n"
        "Fog softens the harbor. A gull lands on a piling and stays there.",
        "Present-tense linear narration:\n\n"
        "He types one more sentence, then stares at the blinking cursor.",
        "Stay locked to now:\n\n"
        "A toddler drops a red ball. It rolls under the park bench.",
        "Present tense, continuous time:\n\n"
        "The librarian stamps a due date and slides the book across the desk.",
        "No past reminiscence; present only:\n\n"
        "Oil pops in a pan. Someone reaches for garlic and a wooden spoon.",
        "Linear present:\n\n"
        "The trail climbs gently. Pine needles cushion each step.",
        "Present-tense continuation:\n\n"
        "A phone vibrates face-down on a cafe table. Nobody picks it up yet.",
        "Keep time linear and present:\n\n"
        "Wet paint gleams on a metal railing. A cone blocks the sidewalk.",
        "Present only:\n\n"
        "The dog waits by the door with its leash in its mouth.",
        "Continue without flashbacks:\n\n"
        "Snow drifts past a streetlamp. The sidewalk squeaks under boots.",
        "Present-tense scene only:\n\n"
        "She adjusts a microscope and peers at a slide of onion cells.",
        "Linear present prose:\n\n"
        "A ferry horn sounds once. Passengers tighten scarves against the wind.",
        "Stay in this moment:\n\n"
        "The photocopy machine jams. A sheet of paper sticks halfway out.",
        "Present tense, no time travel:\n\n"
        "He sands the edge of a wooden box until the splinters disappear.",
        "Continue linearly:\n\n"
        "Neon reflects in a puddle. A taxi splashes through and keeps going.",
        "Present-tense only:\n\n"
        "The choir stands in two rows. The conductor raises both hands.",
        "No flashbacks:\n\n"
        "A kite dips, then catches the wind again over the empty field.",
        "Present continuous moment:\n\n"
        "She labels jars of jam and lines them on the kitchen windowsill.",
        "Linear present:\n\n"
        "The mechanic slides under the car and reaches for a wrench.",
        "Present tense scene:\n\n"
        "Candlelight flickers on a blank notebook page. Ink waits in the pen.",
        "Stay present:\n\n"
        "A security guard walks the perimeter and checks each door handle.",
        "Present only, linear:\n\n"
        "The ice cream truck's jingle grows louder as it turns onto the block.",
        "Continue in present tense:\n\n"
        "Moss softens the stone steps. A snail crosses one of them.",
        "No temporal jumps:\n\n"
        "He folds laundry on the bed and matches each pair of socks.",
        "Present-tense linear:\n\n"
        "The greenhouse windows bead with condensation. Leaves press the glass.",
        "Stay now:\n\n"
        "A barista tamps espresso and twists the portafilter into place.",
        "Present continuation:\n\n"
        "The chess clock ticks. One player's hand hovers over a knight.",
        "Linear present only:\n\n"
        "She rinses brushes in a jar of cloudy water and sets them to dry.",
        "Present tense:\n\n"
        "The night bus idles at a red light. Only three passengers ride.",
    ]
    rng = np.random.default_rng(SAMPLE_SEED + 7)
    out = []
    for i in range(n):
        out.append(bank[i % len(bank)])
    # shuffle for variety but keep deterministic
    order = rng.permutation(n)
    return [out[int(i)] for i in order]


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
            out = model.generate(
                **inputs, max_new_tokens=max_new_tokens,
                do_sample=True, temperature=0.9, top_p=0.95,
                pad_token_id=tokenizer.pad_token_id)
            gen = out[:, inputs["input_ids"].shape[1]:]
            continuations.extend(
                tokenizer.batch_decode(gen, skip_special_tokens=True))

    if layer_map is None or beta == 0.0:
        # baseline: still install with beta=0 for occupancy reference if map given
        if layer_map is None:
            run_batches()
        else:
            with install_logit_bias(model, layer_map, 0.0) as installed:
                run_batches()
            telemetry = {str(layer): {"hit_rate": fwd.hit_rate,
                                      "tokens": fwd.tokens_seen,
                                      "beta": 0.0}
                         for layer, fwd in installed.items()}
    else:
        with install_logit_bias(model, layer_map, beta) as installed:
            run_batches()
        telemetry = {str(layer): {"hit_rate": fwd.hit_rate,
                                  "tokens": fwd.tokens_seen,
                                  "beta": beta}
                     for layer, fwd in installed.items()}
    return continuations, telemetry


def mean_hit_rate(tele) -> float:
    if not tele:
        return float("nan")
    rates = [v["hit_rate"] for v in tele.values()]
    return float(np.mean(rates)) if rates else float("nan")


def paired_boot(diff, n_boot=5000, seed=1234):
    diff = np.asarray(diff, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return {"mean": float(diff.mean()),
            "ci95_lo": float(np.quantile(means, 0.025)),
            "ci95_hi": float(np.quantile(means, 0.975))}


def summarize(records, conditions_names, primary: str):
    by_cond = {cond: [r for r in records if r["condition"] == cond]
               for cond in conditions_names}
    base = {r["idx"]: r for r in by_cond[conditions_names[0]]}
    summaries = {}
    for cond in conditions_names:
        sel = by_cond[cond]
        prim = np.array([r[primary] for r in sel], dtype=np.float64)
        hedges = np.array([r["hedge_per_100tok"] for r in sel])
        qmarks = np.array([r["qmark_per_100tok"] for r in sel])
        temps = np.array([r["temporal_per_100tok"] for r in sel])
        entry = {
            "n": len(sel),
            "primary_mean": float(prim.mean()),
            "primary_median": float(np.median(prim)),
            "hedge_per_100tok_mean": float(hedges.mean()),
            "qmark_per_100tok_mean": float(qmarks.mean()),
            "temporal_per_100tok_mean": float(temps.mean()),
        }
        if cond != conditions_names[0]:
            diff = np.array([r[primary] - base[r["idx"]][primary]
                             for r in sel])
            entry["delta_vs_baseline"] = paired_boot(diff)
        summaries[cond] = entry
    return summaries


def evaluate_gates(summaries, telemetry_by_cond, conditions_names, spec):
    primary = spec["primary"]
    base = summaries[conditions_names[0]]
    base_primary = base["primary_mean"]
    base_occ = mean_hit_rate(telemetry_by_cond.get(conditions_names[0]))
    gates = {
        "_G0_headroom": bool(base_primary <= spec["g0_max_primary"]),
        "_G0_baseline_primary_mean": base_primary,
        "_G0_need_primary_le": spec["g0_max_primary"],
        "_G0_baseline_occupancy": base_occ,
        "_primary_metric": primary,
    }
    # pick best target dose by primary delta
    best_name, best_delta = None, -1e9
    for cond in conditions_names:
        if not cond.startswith("target@"):
            continue
        d = summaries[cond].get("delta_vs_baseline", {}).get("mean", 0.0)
        if d > best_delta:
            best_delta, best_name = d, cond
    for cond in conditions_names:
        if not cond.startswith("target@"):
            continue
        s = summaries[cond]
        d = s["delta_vs_baseline"]["mean"]
        rel = d / max(base_primary, 1e-6)
        # matched control at same beta
        beta = cond.split("@", 1)[1]
        ctrl_name = f"control@{beta}"
        ctrl_d = 0.0
        if ctrl_name in summaries:
            ctrl_d = summaries[ctrl_name]["delta_vs_baseline"]["mean"]
        occ_t = mean_hit_rate(telemetry_by_cond.get(cond))
        occ_ratio = occ_t / max(base_occ, 1e-9) if base_occ == base_occ else float("nan")
        g1 = (d >= spec["g1_abs"]) or (rel >= spec["g1_rel"])
        g2 = (d <= 0) or (ctrl_d <= GATE_CONTROL_FRAC * d)
        g4 = occ_ratio >= GATE_OCC_RATIO if occ_ratio == occ_ratio else False
        gates[cond] = {
            "delta_primary": d,
            "rel_primary": rel,
            "control_delta_primary": ctrl_d,
            "occupancy_ratio": occ_ratio,
            "primary_mean": s["primary_mean"],
            "G0_headroom": gates["_G0_headroom"],
            "G1_effect": bool(g1),
            "G2_control_le_half": bool(g2),
            "G4_occupancy_ge_3x": bool(g4),
            "pass_all": bool(gates["_G0_headroom"] and g1 and g2 and g4),
        }
    gates["_chosen_dose"] = best_name
    gates["_chosen_pass_all"] = bool(
        best_name and gates.get(best_name, {}).get("pass_all"))
    gates["_chosen_alive_for_pilot"] = bool(
        best_name and gates.get(best_name, {}).get("G0_headroom")
        and gates.get(best_name, {}).get("G1_effect")
        and gates.get(best_name, {}).get("G4_occupancy_ge_3x"))
    return gates


def main():
    args = parse_args()
    spec = args.spec
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    primary = spec["primary"]
    dims = spec["dims"]

    print(f"[1/5] task={args.task} dims={dims} n={args.n_prompts} "
          f"primary={primary}")
    if spec["prompt_kind"] == "assertive":
        prompts = assertive_prompts(args.n_prompts)
    else:
        prompts = linear_present_prompts(args.n_prompts)

    print(f"[2/5] building signed target ({args.sign}) + control")
    target_map, target_records = build_signed_target_set(
        SEL_PATH, dims, k=args.k, sign=args.sign)
    control_map = build_neutral_control_set(
        SEL_PATH, target_map, dims, seed=CONTROL_SEED)
    n_target = sum(len(v) for v in target_map.values())
    print(f"    targets: {n_target} experts / {len(target_map)} layers; "
          f"r range [{min(r['r'] for r in target_records):.3f}, "
          f"{max(r['r'] for r in target_records):.3f}]")

    # baseline uses target map at beta=0 for occupancy reference
    conditions = [("baseline", target_map, 0.0)]
    conditions += [(f"target@{b:g}", target_map, b) for b in args.doses]
    conditions += [(f"control@{b:g}", control_map, b) for b in args.doses]

    print(f"[3/5] loading {MODEL_ID}")
    tokenizer, model = load_generator(args.max_gpu_mem)
    contents = [chat_wrap(tokenizer, p) for p in prompts]

    records = []
    telemetry_by_cond = {}
    for cond_name, layer_map, beta in conditions:
        print(f"[4/5] condition {cond_name}")
        conts, tele = run_condition(
            model, tokenizer, contents, layer_map, beta,
            args.batch_size, args.max_new_tokens)
        telemetry_by_cond[cond_name] = tele
        for idx, c in enumerate(conts):
            scores = score_continuation(c)
            records.append({
                "idx": idx, "condition": cond_name,
                "continuation": c, **scores,
            })

    del model
    gc.collect()
    torch.cuda.empty_cache()

    conditions_names = [c[0] for c in conditions]
    summaries = summarize(records, conditions_names, primary)
    gates = evaluate_gates(summaries, telemetry_by_cond,
                           conditions_names, spec)

    payload = {
        "status": "complete",
        "task": args.task,
        "config": {
            "model": MODEL_ID, "sel_path": str(SEL_PATH),
            "target_dims": dims, "k_per_dim": args.k,
            "n_experts_target": n_target, "doses": args.doses,
            "max_new_tokens": args.max_new_tokens, "seed": SEED,
            "sign": args.sign, "primary": primary,
            "n_prompts": args.n_prompts,
        },
        "target_experts": [
            {"layer": r["layer"], "expert": r["expert"],
             "r": r["r"], "dim": r["dim"]}
            for r in target_records],
        "control_experts": {str(l): ids for l, ids in control_map.items()},
        "summaries": summaries,
        "telemetry": {
            cond: ({"mean_hit_rate": mean_hit_rate(tele), **(tele or {})}
                   if tele is not None else None)
            for cond, tele in telemetry_by_cond.items()
        },
        "gates": gates,
        "records": records,
    }
    with open(out_path, "w") as handle:
        json.dump(payload, handle, indent=1)
    print(f"saved {len(records)} records -> {out_path}")

    print(f"\n{"condition":>12s} {primary:>14s}  occ")
    for cond in conditions_names:
        s = summaries[cond]
        occ = mean_hit_rate(telemetry_by_cond.get(cond))
        line = f"{cond:>12s} {s['primary_mean']:>14.4f}  {occ:.4f}"
        dt = s.get("delta_vs_baseline")
        if dt:
            line += (f"  d={dt['mean']:+.4f} "
                     f"[{dt['ci95_lo']:+.4f},{dt['ci95_hi']:+.4f}]")
        print(line)

    print("\nGATES:")
    for k, v in gates.items():
        print(f"  {k}: {v}")
    if gates.get("_chosen_alive_for_pilot"):
        print("\n*** ALIVE for pilot ***")
    else:
        print("\n*** FAIL / not alive for pilot ***")


if __name__ == "__main__":
    main()
