#!/bin/bash
# Analysis chain (v2, gpt-oss-20b): waits for the 20b extraction log to
# print DONE, then runs the per-model selectivity analysis with dims
# inferred from the routing parquet.
GOSS_LOG=/home/zi/data_brainScope/routing/gptoss20b_full.log
OUT_LOG=/home/zi/data_brainScope/atlas/gptoss20b/analysis.log

while ! grep -q "DONE" "$GOSS_LOG" 2>/dev/null; do sleep 600; done
mkdir -p /home/zi/data_brainScope/atlas/gptoss20b
cd /home/zi/brainScope
echo "$(date) gpt-oss-20b DONE; running selectivity analysis" >> "$OUT_LOG"
uv run python scripts/act2_crossarch_selectivity.py \
  --model-key gptoss20b \
  --routing-dir /home/zi/data_brainScope/routing/gpt-oss-20b_benchmark_full >> "$OUT_LOG" 2>&1
echo "$(date) analysis chain complete" >> "$OUT_LOG"
