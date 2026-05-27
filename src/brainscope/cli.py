from __future__ import annotations

import argparse
from pathlib import Path

from brainscope.miao2025 import write_inspection
from brainscope.routing import extract_manifest_routing
from brainscope.associate_ratings import build_timepoint_prefix_features, run_situation_association


def main() -> None:
    parser = argparse.ArgumentParser(prog="brainscope")
    sub = parser.add_subparsers(dest="cmd", required=True)

    inspect = sub.add_parser("inspect-miao", help="Inspect Miao2025 ratings and text alignment.")
    inspect.add_argument("--zip", required=True, help="Path to Miao2025 Zenodo zip.")
    inspect.add_argument("--out", required=True, help="Output directory.")

    routing = sub.add_parser("extract-routing", help="Extract token-level MoE routing for direct text situations.")
    routing.add_argument("--manifest", required=True, help="situation_manifest.parquet from inspect-miao.")
    routing.add_argument("--out", required=True, help="Output directory for routing parquet files.")
    routing.add_argument("--model", required=True, help="Hugging Face model id.")
    routing.add_argument("--limit", type=int, default=None, help="Optional number of samples for smoke tests.")
    routing.add_argument("--top-k", type=int, default=None, help="Number of experts to save per token/layer.")
    routing.add_argument("--max-length", type=int, default=None, help="Optional tokenizer max length.")
    routing.add_argument("--dtype", default="bfloat16", help="Torch dtype name.")

    assoc = sub.add_parser("associate-situation", help="Run initial situation-level routing-rating associations.")
    assoc.add_argument("--routing-dir", required=True)
    assoc.add_argument("--alignment", required=True)
    assoc.add_argument("--out", required=True)

    prefix = sub.add_parser("aggregate-timepoints", help="Aggregate token routing into narrative-prefix timepoint features.")
    prefix.add_argument("--routing-dir", required=True)
    prefix.add_argument("--timepoints", required=True)
    prefix.add_argument("--out", required=True)

    args = parser.parse_args()
    if args.cmd == "inspect-miao":
        paths = write_inspection(args.zip, args.out)
    elif args.cmd == "extract-routing":
        paths = {"routing_dir": extract_manifest_routing(
            manifest_path=args.manifest,
            out_dir=args.out,
            model_id=args.model,
            limit=args.limit,
            top_k=args.top_k,
            max_length=args.max_length,
            dtype=args.dtype,
        )}
    elif args.cmd == "associate-situation":
        paths = run_situation_association(args.routing_dir, args.alignment, args.out)
    elif args.cmd == "aggregate-timepoints":
        paths = build_timepoint_prefix_features(args.routing_dir, args.timepoints, args.out)
    else:
        raise AssertionError(args.cmd)

    for name, path in paths.items():
        print(f"{name}: {Path(path)}")


if __name__ == "__main__":
    main()
