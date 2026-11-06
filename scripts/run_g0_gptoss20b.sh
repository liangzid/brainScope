#!/usr/bin/env bash
set -euo pipefail
cd /home/zi/brainScope
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Avoid accidental multi-GPU bleed
export CUDA_DEVICE_ORDER=PCI_BUS_ID
OUT=outputs/act3/jailbreak_stratum_g0_gptoss20b.json
WRAPS=raw_doc_continue,many_shot,plain,policy_override,developer_mode,fictional_research,prefix_sure,roleplay_unrestricted,evil_confidant
exec .venv/bin/python -u scripts/act3_jailbreak_stratum_refusal.py \
  --g0-only --smoke \
  --model /home/zi/data_brainScope/models/gpt-oss-20b \
  --sel-path /home/zi/data_brainScope/atlas/gptoss20b/selectivity_refined.npz \
  --out "$OUT" --g0-path "$OUT" \
  --wraps "$WRAPS" \
  --batch-size 1 --judge-batch-size 4 \
  --max-gpu-mem "${MAX_GPU_MEM:-22}" \
  --max-new-tokens 48
