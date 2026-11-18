#!/usr/bin/env python3
"""Rebuild the expert co-occurrence tensor on the final corpus (v3).

Input : 12,438 routing parquets under routing/Qwen3.6-35B-A3B_benchmark_full,
        unit list from manifest_final_v3.parquet.
Output: atlas/final_v3/cooccurrence_final_v3.npz (key "global" only).

Reuses src/brainscope/cooccurrence.py unchanged by overriding its module
constants. Per-dimension co-occurrence accumulation is switched off
(ALL_DIMS = []) because the final-v3 atlas needs only the global tensor
for block flows and the modularity null.
"""
from __future__ import annotations

from pathlib import Path

from brainscope import cooccurrence as cooc

ROUTING_DIR = Path(
    "~/data_brainScope/routing/Qwen3.6-35B-A3B_benchmark_full"
).expanduser()
MANIFEST = Path(
    "~/data_brainScope/benchmark_full/manifest_final_v3.parquet"
).expanduser()
OUT_FILE = Path(
    "~/data_brainScope/atlas/final_v3/cooccurrence_final_v3.npz"
).expanduser()


def main() -> None:
    n_parquets = len(list(ROUTING_DIR.glob("*.routing.parquet")))
    print(f"routing parquets found: {n_parquets}")
    if n_parquets < 12438:
        raise SystemExit(
            f"expected >= 12438 routing parquets, found {n_parquets}"
        )
    cooc.ROUTING_DIR = ROUTING_DIR
    cooc.MANIFEST = MANIFEST
    cooc.OUT_FILE = OUT_FILE
    cooc.ALL_DIMS = []
    cooc.main()


if __name__ == "__main__":
    main()
