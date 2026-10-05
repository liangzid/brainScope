#!/bin/bash
# Chain watcher: wait for the Gemma-4 full extraction (pid arg 1) to exit,
# then launch the queued gpt-oss-120b benchmark extraction on GPUs 2,3.
# Launched detached with nohup. Safe to ignore if gpt-oss was started manually.
GEMMA_PID="$1"
LOG=/home/zi/data_brainScope/routing/gptoss_benchmark_full.log
while kill -0 "$GEMMA_PID" 2>/dev/null; do sleep 300; done
echo "$(date) Gemma pid $GEMMA_PID exited; starting gpt-oss-120b benchmark extraction" >> "$LOG"
cd /home/zi/brainScope
nohup uv run python scripts/act2_extract_gptoss_benchmark.py >> "$LOG" 2>&1 &
echo "$(date) gpt-oss launched pid $!" >> "$LOG"
