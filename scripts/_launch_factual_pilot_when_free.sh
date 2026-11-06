#!/bin/bash
set -euo pipefail
cd /home/zi/brainScope
export PATH="$HOME/.local/bin:$PATH"
LOG=outputs/act3/factual_grounding_pilot.log
OUT=outputs/act3/factual_grounding_pilot.json
echo "[launcher $(date -Is)] waiting for free GPUs" >> "$LOG"
while true; do
  free=()
  while IFS= read -r line; do
    idx=${line%%,*}
    mem=${line#*,}
    mem=${mem// /}
    if [ "$mem" -le 200 ]; then
      free+=("$idx")
    fi
  done < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits)
  if [ ${#free[@]} -ge 2 ]; then
    g1=${free[0]}
    g2=${free[1]}
    echo "[launcher $(date -Is)] launching on GPUs $g1,$g2" >> "$LOG"
    export CUDA_VISIBLE_DEVICES="$g1,$g2"
    exec /home/zi/.local/bin/uv run python -u scripts/act3_factual_grounding.py --pilot --greedy --dims factual_density,logical_reasoning --max-gpu-mem 40,40 --out "$OUT" >> "$LOG" 2>&1
  fi
  sleep 30
done
