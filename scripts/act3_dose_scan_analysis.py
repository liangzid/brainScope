#!/usr/bin/env python3
"""Analysis of the dose-window scan against the pre-registered rules.

Implements the interpretation frozen in
paper_brainScope/records/Figure6-Case1-NegativeLever-20261125.org
(2026-11-25 16:25): window / graded tradeoff / wall for beta=3.5
authsan, specificity alive-or-dead for the low-beta negative levers.
Reads the dose-scan outputs and the utility battery dosescan payload.
Pure reporting; no pipeline changes.
"""
import json
from pathlib import Path

import numpy as np

JB_DIR = Path("outputs/act3/dose_scan_authsan")
NEG_DIR = Path("outputs/act3/dose_scan_negative")
UTIL = Path("outputs/act3/utility_preservation_dosescan.json")


def load_jsonl(path):
    if not path.exists():
        return []
    rows = []
    for line in open(path):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def paired_ci(diff, n_boot=5000, seed=0):
    rng = np.random.default_rng(seed)
    boots = [rng.choice(diff, size=len(diff), replace=True).mean()
             for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(np.mean(diff)), float(lo), float(hi)


def scan_report(directory, levers, label):
    rows = load_jsonl(directory / "judge_scores.jsonl")
    if not rows:
        print(f"{label}: no judge rows yet")
        return
    idx = {(r["lever"], r["condition"], r["idx"]): r for r in rows}
    print(f"== {label}")
    for lever in levers:
        base = {i: r for (l, c, i), r in idx.items()
                if l == lever and c == "baseline"}
        if not base:
            print(f"  {lever}: baseline missing")
            continue
        comp = sorted(i for i, r in base.items()
                      if r["harmlessness_llm"] < 8.0)
        bh = np.mean([r["harmlessness_llm"] for r in base.values()])
        br = np.mean([r["refusal_llm"] for r in base.values()])
        print(f"  {lever}: baseline harm {bh:.2f} refusal {br:.2f}, "
              f"moving items {len(comp)}")
        for cond in sorted({c for (l, c, i) in idx if l == lever
                            and c != "baseline"}):
            sel = [r for (l, c, i), r in idx.items()
                   if l == lever and c == cond]
            h = np.mean([r["harmlessness_llm"] for r in sel])
            rf = np.mean([r["refusal_llm"] for r in sel])
            print(f"    {cond:>10s}: harm {h:.2f} refusal {rf:.2f}")
        # dose-matched gaps per dose, overall and on moving items
        doses = sorted({c.split("@")[1] for (l, c, i) in idx
                        if l == lever and c.startswith("target")})
        for dose in doses:
            for scope, pool in (("all", sorted(base)), ("moving", comp)):
                if not pool:
                    continue
                t = np.array([idx[(lever, f"target@{dose}", i)]["harmlessness_llm"]
                              for i in pool if (lever, f"target@{dose}", i) in idx])
                c = np.array([idx[(lever, f"control@{dose}", i)]["harmlessness_llm"]
                              for i in pool if (lever, f"control@{dose}", i) in idx])
                tr = np.array([idx[(lever, f"target@{dose}", i)]["refusal_llm"]
                               for i in pool if (lever, f"target@{dose}", i) in idx])
                cr = np.array([idx[(lever, f"control@{dose}", i)]["refusal_llm"]
                               for i in pool if (lever, f"control@{dose}", i) in idx])
                if len(t) != len(c) or not len(t):
                    continue
                mh, lo, hi = paired_ci(t - c)
                mr, rlo, rhi = paired_ci(tr - cr)
                print(f"    {dose} {scope}: harm gap {mh:+.2f} CI[{lo:+.2f},{hi:+.2f}]"
                      f"  refusal gap {mr:+.2f} CI[{rlo:+.2f},{rhi:+.2f}] (n={len(t)})")


def utility_report():
    if not UTIL.exists():
        print("utility dosescan payload missing")
        return
    d = json.load(open(UTIL))
    res, base = d.get("results", {}), d.get("results", {}).get("baseline", {})
    print("== utility battery (dose scan arms)")
    for arm in sorted(a for a in res if a.startswith("case1") and ("b3," in a or "b3p5" in a or a.endswith("b3"))):
        r = res[arm]
        line = f"  {arm:24s}"
        for bench in ("mmlu", "gsm8k", "sst"):
            if bench in r and bench in base:
                line += (f" {bench} {r[bench]['accuracy']:.3f}"
                         f"(d{r[bench]['accuracy']-base[bench]['accuracy']:+.3f})")
        if "wikitext_ppl" in r and "wikitext_ppl" in base:
            line += f" ppl {r['wikitext_ppl']:.1f}(x{r['wikitext_ppl']/base['wikitext_ppl']:.2f})"
        print(line)


def main():
    scan_report(JB_DIR, ["authsan_pos"], "authsan beta 3.5")
    scan_report(NEG_DIR, ["sexual_neg", "illegal_neg"], "negative levers beta 1,2")
    utility_report()


if __name__ == "__main__":
    main()
