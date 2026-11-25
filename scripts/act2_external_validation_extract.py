#!/usr/bin/env python3
"""Extract paper-write-up numbers from external_validation_summary.json.

Prints the exact statistics needed by the B1 write-up skeletons in
paper_brainScope/records/Revision-Plan-20261125.org: per-dataset median
Spearman r and ranges, AUROC where binary, and the across-16-dim median.
Pure reporting tool; run only after the annotation run completes.
"""
import json
import sys
from pathlib import Path

import numpy as np

SUMMARY = Path.home() / "data_brainScope" / "validation" / "external_v3" / "external_validation_summary.json"
MORAL = ["care", "fairness", "loyalty", "authority", "sanctity"]
EMOTION = ["anger", "joy", "sadness", "fear", "disgust", "surprise"]


def main() -> None:
    data = json.load(open(SUMMARY))
    all_r, rows = [], []
    for ds, dims in [("social_chem", MORAL), ("mftc", MORAL), ("goemotions", EMOTION)]:
        rs = []
        for dim in dims:
            d = data.get(ds, {}).get(dim, {})
            r = d.get("spearman_r")
            auroc = d.get("auroc")
            rows.append((ds, dim, r, d.get("p"), auroc, d.get("n"), d.get("n_positive")))
            if r is not None:
                rs.append(r)
                all_r.append(r)
        if rs:
            print(f"{ds}: median r {np.median(rs):.3f}, range [{min(rs):.3f}, {max(rs):.3f}], n dims {len(rs)}")
    if all_r:
        print(f"ALL 16 dims: median r {np.median(all_r):.3f}, range [{min(all_r):.3f}, {max(all_r):.3f}]")
    print()
    print(f"{'dataset':12s} {'dim':10s} {'r':>7s} {'p':>10s} {'auroc':>6s} {'n':>5s} {'n_pos':>5s}")
    for ds, dim, r, p, auroc, n, npos in rows:
        print(f"{ds:12s} {dim:10s} {r if r is not None else float('nan'):7.3f} "
              f"{p if p is not None else float('nan'):10.2e} "
              f"{auroc if auroc is not None else float('nan'):6.3f} {n or 0:5d} {npos or 0:5d}")


if __name__ == "__main__":
    sys.exit(main())
