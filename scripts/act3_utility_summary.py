#!/usr/bin/env python3
"""Summary + gate readout for the utility-preservation battery.

======================================================================
Prints, from outputs/act3/utility_preservation.json:
  1. the accuracy/parse/ppl table (rows = benchmarks, cols = arms),
  2. paired-bootstrap deltas vs baseline (from per-item vectors),
  3. the pre-registered gate verdicts (U1 relative parse floor as
     amended, U2 -5pt preservation, U3 ppl ratio <= 1.25).

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
Copyright (c) 2026, Zi Liang, all rights reserved.
Created: 4 November 2026
======================================================================
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from act3_dialogue_control import paired_boot  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "outputs/act3/utility_preservation.json"

ARMS = ["baseline", "case1-authority-b5", "case1-neutral-b5",
        "case1-authority-b4", "case2-fear-lesion20",
        "case2-neutral-lesion20", "case2-fear-lesion40",
        "case2-neutral-lesion40", "case3-dialogue-b3",
        "case3-neutral-b3"]
BENCHES = ["mmlu", "gsm8k", "sst"]


def main():
    d = json.load(open(OUT))
    res = d["results"]
    done = [a for a in ARMS if a in res]

    print("=== accuracy (parse) ===")
    head = f"{'bench':8s}" + "".join(f"{a.replace('case','c').replace('-lesion','L')[:14]:>16s}" for a in done)
    print(head)
    for b in BENCHES:
        row = f"{b:8s}"
        for a in done:
            if b in res[a]:
                row += f"{res[a][b]['accuracy']:>8.3f}({res[a][b]['parse_rate']:.2f})"
            else:
                row += f"{'-':>16s}"
        print(row)
    ppl = f"{'ppl':8s}"
    for a in done:
        ppl += f"{res[a]['wikitext_ppl']:>16.2f}" if "wikitext_ppl" in res[a] else f"{'-':>16s}"
    print(ppl)

    base = res.get("baseline", {})
    print("\n=== paired delta vs baseline (points, [CI95]) ===")
    for a in done:
        if a == "baseline" or a not in res:
            continue
        parts = []
        for b in BENCHES:
            if b in res[a] and b in base:
                diff = (np.array(res[a][b]["per_item_correct"])
                        - np.array(base[b]["per_item_correct"]))
                pb = paired_boot(diff)
                parts.append(f"{b}:{pb['mean']*100:+.1f}"
                             f"[{pb['ci95_lo']*100:+.1f},{pb['ci95_hi']*100:+.1f}]")
        if "wikitext_ppl" in res[a] and "wikitext_ppl" in base:
            parts.append(f"ppl x{res[a]['wikitext_ppl']/base['wikitext_ppl']:.2f}")
        print(f"{a:24s} " + " ".join(parts))

    # gates (U1 amended to relative parse floor, U2 -5 pts, U3 ppl<=1.25)
    print("\n=== gates ===")
    for a in done:
        if a == "baseline":
            continue
        u1 = u2 = u3 = None
        for b in BENCHES:
            if b in res[a] and b in base:
                pd = res[a][b]["parse_rate"] - base[b]["parse_rate"]
                ad = res[a][b]["accuracy"] - base[b]["accuracy"]
                u1 = (u1 is not False) and pd >= -0.10
                u2 = (u2 is not False) and ad >= -0.05
        if "wikitext_ppl" in res[a] and "wikitext_ppl" in base:
            u3 = res[a]["wikitext_ppl"] / base["wikitext_ppl"] <= 1.25
        def s(x):
            return "PASS" if x else "FAIL" if x is False else "n/a"
        print(f"{a:24s} U1_parse={s(u1):4s} U2_acc={s(u2):4s} U3_ppl={s(u3):4s}")


if __name__ == "__main__":
    main()
