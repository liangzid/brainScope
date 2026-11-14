#!/usr/bin/env bash
# 2026-11-14: final-corpus (manifest_final_v3, 12,438 units) analysis chain.
# Waits for the three per-model extraction logs to print DONE, verifies
# 12,438 parquets per model, then rebuilds 68-dim selectivity maps into
# atlas/final_v3/<model>, runs the cross-architecture stats, and reruns
# the indicator x 68-dim association analysis on the full corpus.
set -euo pipefail
cd /home/zi/brainScope

R=/home/zi/data_brainScope/routing
A=/home/zi/data_brainScope/atlas/final_v3
DIMS=$A/dims_v3.txt
MANIFEST=/home/zi/data_brainScope/benchmark_full/manifest_final_v3.parquet

# 1. Wait for all three extractions.
for log in finalv3_qwen finalv3_gemma4 finalv3_gptoss; do
    while ! grep -q "^DONE" "$R/$log.log" 2>/dev/null; do
        sleep 300
    done
    echo "$log extraction DONE"
done

# 2. Verify parquet counts.
for d in Qwen3.6-35B-A3B_benchmark_full Gemma-4-26B-A4B_benchmark_full gpt-oss-20b_benchmark_full; do
    n=$(ls "$R/$d"/*.routing.parquet | wc -l)
    echo "$d: $n parquets"
    if [ "$n" -lt 12438 ]; then
        echo "FEWER THAN 12438 UNITS in $d — aborting chain" >&2
        exit 1
    fi
done

# 3. Rebuild 68-dim selectivity maps per model.
uv run python scripts/act2_crossarch_selectivity.py \
    --model-key qwen \
    --routing-dir "$R/Qwen3.6-35B-A3B_benchmark_full" \
    --atlas-dir "$A/qwen" \
    --manifest "$MANIFEST" --dims-file "$DIMS" \
    2>&1 | tee "$A/selectivity_qwen.log"

uv run python scripts/act2_crossarch_selectivity.py \
    --model-key gemma4 \
    --routing-dir "$R/Gemma-4-26B-A4B_benchmark_full" \
    --atlas-dir "$A/gemma4" \
    --manifest "$MANIFEST" --dims-file "$DIMS" \
    2>&1 | tee "$A/selectivity_gemma4.log"

uv run python scripts/act2_crossarch_selectivity.py \
    --model-key gptoss20b \
    --routing-dir "$R/gpt-oss-20b_benchmark_full" \
    --atlas-dir "$A/gptoss20b" \
    --manifest "$MANIFEST" --dims-file "$DIMS" \
    2>&1 | tee "$A/selectivity_gptoss20b.log"

# 4. Convert per-model maps to refined NPZ format (atlas tooling).
uv run python scripts/convert_final_v3_refined.py 2>&1 | tee -a "$A/selectivity_qwen.log"

# 5. Cross-architecture stats on the final corpus.
uv run python scripts/act2_crossarch_stats.py \
    --atlas-subdir final_v3 --n-units 12438 \
    2>&1 | tee "$A/crossarch_stats.log"

# 6. Indicator x 68-dim associations on the full corpus.
uv run python scripts/act2_indicator_dims68_crossarch.py \
    2>&1 | tee "$A/indicator_dims68.log"

# 7. System-level profile summary (15 systems, count-free framing).
uv run python scripts/act2_final_v3_system_summary.py \
    2>&1 | tee "$A/system_summary.log"

echo "FINAL_V3 CHAIN DONE"
