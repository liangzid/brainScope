#!/bin/bash
# Analysis chain for cross-architecture replication.
# 1. Waits for the Gemma-4 extraction (pid arg 1) to exit, then runs the
#    per-model selectivity analysis for Gemma-4 (CPU only, safe while
#    gpt-oss occupies the GPUs).
# 2. Polls the gpt-oss extraction log for DONE, then runs the same
#    analysis with dims inferred from its routing parquet.
GEMMA_PID="$1"
LOG_GEMMA=/home/zi/data_brainScope/atlas/gemma4/analysis.log
LOG_GOSS=/home/zi/data_brainScope/atlas/gptoss120b/analysis.log
GOSS_LOG_DIR=/home/zi/data_brainScope/routing/gptoss_benchmark_full.log

while kill -0 "$GEMMA_PID" 2>/dev/null; do sleep 300; done
mkdir -p /home/zi/data_brainScope/atlas/gemma4
cd /home/zi/brainScope
echo "$(date) Gemma exited; running Gemma-4 selectivity analysis" >> "$LOG_GEMMA"
uv run python scripts/act2_crossarch_selectivity.py \
  --model-key gemma4 \
  --routing-dir /home/zi/data_brainScope/routing/Gemma-4-26B-A4B_benchmark_full \
  --n-layers 30 --n-experts 128 >> "$LOG_GEMMA" 2>&1

while ! grep -q "DONE" "$GOSS_LOG_DIR" 2>/dev/null; do sleep 600; done
mkdir -p /home/zi/data_brainScope/atlas/gptoss120b
echo "$(date) gpt-oss DONE; running gpt-oss selectivity analysis" >> "$LOG_GOSS"
uv run python scripts/act2_crossarch_selectivity.py \
  --model-key gptoss120b \
  --routing-dir /home/zi/data_brainScope/routing/gpt-oss-120b_benchmark_full >> "$LOG_GOSS" 2>&1
echo "$(date) analysis chain complete" >> "$LOG_GOSS"
