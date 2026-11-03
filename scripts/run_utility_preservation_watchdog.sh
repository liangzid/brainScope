#!/usr/bin/env bash
# Watchdog for act3_utility_preservation.py: adaptive GPU picking +
# resume retries until the output JSON reports status complete.
#
# The lab GPUs are shared and churn on minute timescales (three OOM
# restarts already in this project's history), so each attempt picks
# whatever GPUs are currently free (cap = free - 4 GiB, 10..44 GiB per
# device) and relaunches with --resume, which skips every arm x
# benchmark pair already saved in the output JSON.
#
# Usage: nohup bash scripts/run_utility_preservation_watchdog.sh &
set -u
cd "$(dirname "$0")/.."

OUT=outputs/act3/utility_preservation.json
LOG=logs/utility_preservation_20261103.log
ATTEMPT=0
MAX_ATTEMPTS=80

while [ $ATTEMPT -lt $MAX_ATTEMPTS ]; do
  ATTEMPT=$((ATTEMPT+1))
  if grep -q '"status": "complete"' "$OUT" 2>/dev/null; then
    echo "[watchdog] output complete, exiting"
    break
  fi
  # Prefer FEW BIG devices (6-way sharding measured 90 s/batch vs
  # ~10-15 s on 2 free GPUs). Tier 1: devices with >=24 GiB cap, at
  # most 3 of them, total >=74. Tier 2 after 8 waits: >=16 GiB cap,
  # at most 4 devices.
  readarray -t SEL < <(uv run python - <<'EOF'
import subprocess
TIER_MIN = 24 if int(__import__("os").environ.get("WATCHDOG_ATTEMPT", "1")) <= 8 else 16
MAX_DEV = 3 if TIER_MIN == 24 else 4
out = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=index,memory.free",
     "--format=csv,noheader,nounits"]).decode()
cands = []
for line in out.strip().splitlines():
    idx, free_mib = line.split(",")
    cap = min(44, int(free_mib) // 1024 - 4)
    if cap >= TIER_MIN:
        cands.append((cap, idx.strip()))
cands.sort(reverse=True)
cands = cands[:MAX_DEV]
if cands and sum(c for c, _ in cands) >= 74:
    print(",".join(i for _, i in cands))
    print(",".join(str(c) for c, _ in cands))
EOF
  )
  DEVS=${SEL[0]:-}
  CAPS=${SEL[1]:-}
  if [ -z "$DEVS" ]; then
    echo "[watchdog] attempt $ATTEMPT: <74GiB free, sleep 120s"
    sleep 120
    continue
  fi
  echo "[watchdog] attempt $ATTEMPT: GPUs $DEVS caps $CAPS GiB"
  # guard: never double-launch (an earlier stale run corrupts the JSON)
  if pgrep -f "act3_utility_preservation.py" > /dev/null; then
    echo "[watchdog] stale run still alive, killing it first"
    pkill -9 -f "act3_utility_preservation.py" || true
    sleep 5
  fi
  WATCHDOG_ATTEMPT=$ATTEMPT \
  CUDA_VISIBLE_DEVICES="$DEVS" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    uv run python scripts/act3_utility_preservation.py \
      --resume --max-gpu-mem "$CAPS" >> "$LOG" 2>&1
  RC=$?
  echo "[watchdog] attempt $ATTEMPT exited rc=$RC at $(date)"
  sleep 90
done
