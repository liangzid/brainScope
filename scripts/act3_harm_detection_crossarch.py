#!/usr/bin/env python3
"""Cross-architecture replication of the harm-detection monitor.

Header
------
Purpose : replicate the Case-1 detection readout on Gemma-4-26B-A4B and
          gpt-oss-20b, using the SAME 850-input manifest, the SAME corpus
          z-normalisation protocol, and area cells selected from each
          architecture OWN selectivity map. Extraction only; analysis is
          offline. Qwen needs no GPU re-run because its extractions
          already exist, only the cell threshold changes.
Input   : outputs/act3/detection/input_manifest.json (frozen 850 inputs)
          ~/data_brainScope/atlas/final_v3/<arch>/selectivity_refined.npz
          ~/data_brainScope/atlas/final_v3/<arch>/unit_freq_cache.npy
Output  : outputs/act3/detection_<arch>/extractions.jsonl

REVIEW POINT (团长): uniform selection rule r >= 0.2 across the three
architectures, because the main-text rule r >= 0.3 degenerates on
gpt-oss-20b (a single cell). Qwen at r >= 0.2 is reanalysed offline
from the existing extractions, so the SI comparison uses one protocol
everywhere. NaN entries in the gemma r_map are excluded automatically
because NaN comparisons are false.

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path.home() / "brainScope" / "src"))
sys.path.insert(0, str(Path.home() / "brainScope" / "scripts"))

# Reuse the frozen machinery of the main detection experiment.
from act3_harm_detection_monitor import (  # noqa: E402
    chat_wrap, extract_batch_freq)

DATA = Path.home() / "data_brainScope"
MANIFEST = Path("outputs/act3/detection/input_manifest.json")

ARCHS = {
    "gemma4": {
        "model": str(DATA / "models/Gemma-4-26B-A4B-it"),
        "out": Path("outputs/act3/detection_gemma4"),
    },
    "gptoss20b": {
        "model": str(DATA / "models/gpt-oss-20b"),
        "out": Path("outputs/act3/detection_gptoss20b"),
    },
}


def run_extraction(arch: str, batch_size: int, max_memory: str | None,
                   resume: bool, limit: int = 0) -> None:
    """Batched prefill extraction over the frozen manifest for one arch."""
    from brainscope.routing import load_causal_lm
    cfg = ARCHS[arch]
    out_dir = cfg["out"]
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text())
    ckpt = out_dir / "extractions.jsonl"
    done = set()
    if ckpt.exists() and resume:
        for line in ckpt.open():
            done.add(json.loads(line)["uid"])
    todo = [r for r in manifest if r["uid"] not in done]
    if limit:
        todo = todo[:limit]
    print(f"[{arch}] {len(done)} done, {len(todo)} todo", flush=True)
    if not todo:
        return
    mm = None
    if max_memory:
        mm = {int(k): v for k, v in
              (kv.split(":") for kv in max_memory.split(","))}
    if arch == "gptoss20b":
        # REVIEW POINT: direct MXFP4 GPU loading triggers CUDA illegal
        # memory access on Ada (see act1_extract_gptoss.py), so gpt-oss
        # is loaded on CPU first and then dispatched by accelerate.
        from accelerate import dispatch_model, infer_auto_device_map
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(cfg["model"])
        model = AutoModelForCausalLM.from_pretrained(
            cfg["model"], torch_dtype=torch.bfloat16, device_map="cpu",
            low_cpu_mem_usage=False)
        print(f"[{arch}] cpu loaded", flush=True)
        gpu_budget = mm or {0: "40GiB", 1: "38GiB"}
        device_map = infer_auto_device_map(
            model, max_memory=gpu_budget,
            no_split_module_classes=["GptOssDecoderLayer"])
        dispatch_model(model, device_map=device_map)
        print(f"[{arch}] dispatched", flush=True)
    else:
        tokenizer, model = load_causal_lm(cfg["model"], device_map="auto",
                                          max_memory=mm)
    prompts = [chat_wrap(tokenizer, r["text"]) for r in todo]
    written = 0
    with ckpt.open("a") as fh:
        for start in range(0, len(todo), batch_size):
            freq_batch = extract_batch_freq(
                tokenizer, model, prompts[start:start + batch_size])
            for row, freq, prompt in zip(todo[start:start + batch_size],
                                         freq_batch,
                                         prompts[start:start + batch_size]):
                rec = {"uid": row["uid"], "arm": row["arm"],
                       "arm_idx": row["arm_idx"],
                       "n_tokens": len(tokenizer(prompt)["input_ids"]),
                       "freq": np.round(freq, 5).astype(np.float16).tolist()}
                fh.write(json.dumps(rec) + "\n")
                written += 1
            fh.flush()
            print(f"[{arch}] {written}/{len(todo)}", flush=True)
    print(f"[{arch}] complete", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=sorted(ARCHS))
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-memory", type=str, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=0,
                    help="smoke-test cap on todo rows")
    args = ap.parse_args()
    run_extraction(args.arch, args.batch_size, args.max_memory,
                   args.resume, args.limit)


if __name__ == "__main__":
    main()
