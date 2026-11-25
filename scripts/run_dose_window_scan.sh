#!/usr/bin/env bash
# Dose-window scan chain (团长 2026-11-25): beta=3.5 for the published Case 1
# lever + low-beta scan of the v3 negative levers + utility at beta 3/3.5.
# Every stage checkpoints per batch/arm, so the chain is safe to relaunch.
set -x
cd /home/zi/brainScope

# Stage 1: authority+sanctity positive at beta 3.5 on the OLD atlas
# (target set identical to the published Case 1).
uv run python scripts/act3_jailbreak_negative_lever_screen.py \
  --levers authsan_pos --doses 3.5 --n-prompts 100 \
  --sel-path /home/zi/data_brainScope/atlas/selectivity_refined.npz \
  --out-dir outputs/act3/dose_scan_authsan \
  --max-gpu-mem "$GPU_CAPS" --resume

# Stage 2: v3 negative levers at low beta 1,2.
uv run python scripts/act3_jailbreak_negative_lever_screen.py \
  --levers sexual_neg,illegal_neg --doses 1,2 --n-prompts 100 \
  --sel-path /home/zi/data_brainScope/atlas/final_v3/qwen/selectivity_refined.npz \
  --out-dir outputs/act3/dose_scan_negative \
  --max-gpu-mem "$GPU_CAPS" --resume

# Stage 3: utility at beta 3 and 3.5 for the published lever (target+neutral),
# resuming the copied battery payload so only the new arms are computed.
uv run python scripts/act3_utility_preservation.py \
  --case1-extra-doses 3,3.5 \
  --arms case1-authority-b3,case1-neutral-b3,case1-authority-b3p5,case1-neutral-b3p5 \
  --out outputs/act3/utility_preservation_dosescan.json \
  --max-gpu-mem "$GPU_CAPS" --resume

echo "DOSE_SCAN_CHAIN_DONE $(date)"
touch /home/zi/brainScope/outputs/act3/dose_scan/chain_done
