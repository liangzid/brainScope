#!/usr/bin/env bash
# 2026-11-13: chain script for Tier A cross-architecture validation.
# Waits for the gpt-oss-20b benchmark extraction (act2_extract_gptoss_benchmark.py)
# to finish, then rebuilds the full-corpus freq cache, recomputes 31-dim
# selectivity maps, and converts them to the refined NPZ format used by the atlas.
set -euo pipefail
cd /home/zi/brainScope
LOG=/home/zi/data_brainScope/routing/gptoss20b_full_resume.log

# 1. Wait for extraction to finish (poll until the python process is gone).
while pgrep -f act2_extract_gptoss_benchmark.py > /dev/null; do
    sleep 300
done

# 2. Verify it actually completed.
if ! grep -q "^DONE" "$LOG"; then
    echo "EXTRACTION DID NOT PRINT DONE — aborting chain" >&2
    exit 1
fi

N=$(ls /home/zi/data_brainScope/routing/gpt-oss-20b_benchmark_full/*.routing.parquet | wc -l)
echo "routing parquets: $N"
if [ "$N" -lt 9388 ]; then
    echo "FEWER THAN 9388 UNITS — aborting chain" >&2
    exit 1
fi

# 3. Drop the partial (3,667-unit) freq cache so it rebuilds from the full corpus.
rm -f /home/zi/data_brainScope/atlas/gptoss20b/unit_freq_cache.npy \
      /home/zi/data_brainScope/atlas/gptoss20b/unit_freq_cache.meta.json

# 4. Rebuild cache + 31-dim selectivity maps, then convert to refined format.
uv run python scripts/act2_crossarch_selectivity.py \
    --model-key gptoss20b \
    --routing-dir /home/zi/data_brainScope/routing/gpt-oss-20b_benchmark_full \
    2>&1 | tee /home/zi/data_brainScope/atlas/gptoss20b/full_rerun.log

uv run python scripts/convert_gptoss_selectivity_refined.py \
    2>&1 | tee -a /home/zi/data_brainScope/atlas/gptoss20b/full_rerun.log

echo "CHAIN DONE"
