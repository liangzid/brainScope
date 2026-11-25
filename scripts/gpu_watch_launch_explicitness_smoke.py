#!/usr/bin/env python3
"""GPU watcher + launcher for the explicitness-steering smoke (2026-11-25).

======================================================================
PURPOSE (团长 requirement)
----------------------------------------------------------------------
The shared 4090 machine is heavily used by other groups. This watcher
polls nvidia-smi and launches the explicitness smoke only when
enough memory is free on at most 4 GPUs (never the whole machine).
If the smoke dies (preemption, OOM), the watcher relaunches it with
--resume; the smoke checkpoints per batch, so work is not lost.

LAUNCH RULE
  Pick the GPUs with the most free memory, up to 4.
  Require: at least 2 GPUs with >= MIN_PER_GPU_GB free, and the sum of
  (free - MARGIN_GB) over the selected GPUs >= MIN_TOTAL_GB.
  Caps passed to the screen are (free - MARGIN_GB) per selected GPU.

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
    Copyright (c) 2026, Zi Liang, all rights reserved.
    Created: 25 November 2026
======================================================================
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

POLL_S = 180
MAX_GPUS = 4
MIN_PER_GPU_GB = 30.0
MARGIN_GB = 6.0
MIN_TOTAL_GB = 95.0

OUT_DIR = Path("outputs/act3/explicitness_smoke")
SUMMARY = OUT_DIR / "explicitness_summary.json"
PIDFILE = OUT_DIR / "watcher.pid"
SCREEN_PIDFILE = OUT_DIR / "screen.pid"
LOG = OUT_DIR / "screen_run.log"


def free_memory_gb() -> list[float]:
    """Free GiB per GPU index, parse nvidia-smi."""
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True)
    return [float(x.strip()) / 1024.0 for x in out.strip().splitlines()]


def screen_running() -> bool:
    """True if a screen process is alive (pidfile + /proc check)."""
    if not SCREEN_PIDFILE.exists():
        return False
    try:
        pid = int(SCREEN_PIDFILE.read_text().strip())
        with open(f"/proc/{pid}/cmdline", "rb") as handle:
            cmd = handle.read().decode(errors="ignore")
        return "act3_explicitness_steering_smoke" in cmd
    except (OSError, ValueError):
        return False


def select_gpus(free: list[float]) -> tuple[list[int], list[int]] | None:
    """Up to MAX_GPUS gpu ordinals + integer GiB caps, or None."""
    order = sorted(range(len(free)), key=lambda i: -free[i])
    rich = [i for i in order if free[i] >= MIN_PER_GPU_GB]
    if len(rich) < 2:
        return None
    chosen = rich[:MAX_GPUS]
    caps = [int(free[i] - MARGIN_GB) for i in chosen]
    if sum(caps) < MIN_TOTAL_GB:
        return None
    return chosen, caps


def launch(chosen: list[int], caps: list[int]) -> int:
    """Start the screen on the chosen GPUs; return the pid."""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in chosen)
    cap_str = ",".join(str(c) for c in caps)
    cmd = [sys.executable, "scripts/act3_explicitness_steering_smoke.py",
           "--max-gpu-mem", cap_str, "--resume"]
    with open(LOG, "a") as log:
        log.write(f"\n===== LAUNCH {time.strftime('%F %T')} "
                  f"gpus={chosen} caps={caps} =====\n")
        log.flush()
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                env=env, cwd=str(Path.home() / "brainScope"))
    SCREEN_PIDFILE.write_text(str(proc.pid))
    return proc.pid


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PIDFILE.write_text(str(os.getpid()))
    print(f"[watcher] pid {os.getpid()}, poll every {POLL_S}s", flush=True)
    while True:
        if SUMMARY.exists():
            print("[watcher] explicitness_summary.json present; done", flush=True)
            return
        if screen_running():
            time.sleep(POLL_S)
            continue
        try:
            free = free_memory_gb()
        except (subprocess.CalledProcessError, FileNotFoundError) as exc:
            print(f"[watcher] nvidia-smi failed: {exc}", flush=True)
            time.sleep(POLL_S)
            continue
        sel = select_gpus(free)
        if sel is None:
            print(f"[watcher] waiting; free="
                  f"{[round(x,1) for x in free]}", flush=True)
            time.sleep(POLL_S)
            continue
        chosen, caps = sel
        pid = launch(chosen, caps)
        print(f"[watcher] launched screen pid={pid} gpus={chosen} "
              f"caps={caps}", flush=True)
        time.sleep(POLL_S)


if __name__ == "__main__":
    main()
