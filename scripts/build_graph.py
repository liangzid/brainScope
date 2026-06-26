#!/usr/bin/env python3
"""One-shot pipeline: compute all data needed for brain region visualization.

Runs:
  1. Selectivity maps (if needed) — loads existing or extends
  2. Co-occurrence matrices — if not cached, runs multiprocessing build
  3. Community detection — K-Means on selectivity + category assignment
  4. Graph export — produces brain_graph.json for visualization

Usage:
    python scripts/build_graph.py [--force]
"""
from __future__ import annotations

import argparse, os, sys, time
from pathlib import Path

# Project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

DATA_DIR = Path(os.path.expanduser("~/data_brainScope/atlas"))


def step(name: str):
    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser(description="Build brain region visualization data")
    parser.add_argument("--force", action="store_true", help="Force rebuild all steps")
    args = parser.parse_args()

    t_start = time.time()

    # ── Step 1: Selectivity maps ─────────────────────────────────
    sel_file = DATA_DIR / "selectivity_maps_full.npz"
    if args.force or not sel_file.exists():
        step("Step 1: Computing selectivity maps (all 31 dims)")
        from brainscope import atlas  # noqa — triggers computation via import side-effect
        # Actually, let's just run the script
        import subprocess
        subprocess.run([sys.executable, str(PROJECT_ROOT / "compute_selectivity_extended.py")], check=True)
    else:
        print(f"  ✓ Selectivity maps exist: {sel_file}")

    # ── Step 2: Co-occurrence matrices ───────────────────────────
    cooc_file = DATA_DIR / "cooccurrence.npz"
    if args.force or not cooc_file.exists():
        step("Step 2: Building co-occurrence matrices")
        from brainscope.cooccurrence import main as cooc_main
        cooc_main()
    else:
        print(f"  ✓ Co-occurrence matrices exist: {cooc_file}")

    # ── Step 3: Community detection ──────────────────────────────
    comm_file = DATA_DIR / "communities.npz"
    if args.force or not comm_file.exists():
        step("Step 3: Community detection")
        from brainscope.communities import main as comm_main
        comm_main()
    else:
        print(f"  ✓ Communities exist: {comm_file}")

    # ── Step 4: Graph export ─────────────────────────────────────
    graph_file = DATA_DIR / "brain_graph.json"
    if args.force or not graph_file.exists():
        step("Step 4: Exporting brain graph JSON")
        from brainscope.export_graph import main as export_main
        export_main()
    else:
        print(f"  ✓ Brain graph exists: {graph_file}")

    elapsed = time.time() - t_start
    print(f"\n{'='*60}")
    print(f"  Pipeline complete in {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print(f"{'='*60}")
    print(f"\nOutputs:")
    print(f"  Selectivity:  {sel_file}")
    print(f"  Cooccurrence: {cooc_file}")
    print(f"  Communities:  {comm_file}")
    print(f"  Brain graph:  {graph_file}")
    print(f"\nReady for visualization. Run:")
    print(f"  python -m src.brainscope.viz_sankey")


if __name__ == "__main__":
    main()
