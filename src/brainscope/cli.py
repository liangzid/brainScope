from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from brainscope.miao2025 import write_inspection
from brainscope.routing import extract_manifest_routing, extract_routing_multi_gpu
from brainscope.associate_ratings import build_timepoint_prefix_features, run_situation_association
from brainscope.expert_path import (
    build_expert_vectors,
    select_experts,
    cross_narrative_validate,
    summarize_cross_narrative,
    path_similarity_matrix,
    layer_expert_map,
)
from brainscope.benchmark import (
    download_all,
    segment_all,
    run_quality_pipeline,
    cluster_narratives,
)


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

    bench_routing = sub.add_parser(
        "extract-benchmark-routing",
        help="Extract token-level MoE routing for benchmark narrative units (multi-GPU).",
    )
    bench_routing.add_argument("--manifest", required=True, help="Benchmark manifest parquet (e.g. manifest_annotated.parquet).")
    bench_routing.add_argument("--out", required=True, help="Output directory for routing parquet files.")
    bench_routing.add_argument("--model", required=True, help="Hugging Face model id.")
    bench_routing.add_argument("--gpus", type=int, nargs="+", required=True, help="GPU device ids, e.g. 2 3 4 5 6 7.")
    bench_routing.add_argument("--gpus-per-instance", type=int, default=2, help="GPUs per model instance (default 2).")
    bench_routing.add_argument("--id-column", default="unit_id", help="Column for sample identifier.")
    bench_routing.add_argument("--text-column", default="text", help="Column for input text.")
    bench_routing.add_argument("--meta-columns", nargs="*", default=None, help="Extra columns to store in routing rows (e.g. source).")
    bench_routing.add_argument("--limit", type=int, default=None, help="Optional number of samples for smoke tests.")
    bench_routing.add_argument("--top-k", type=int, default=None, help="Number of experts to save per token/layer.")
    bench_routing.add_argument("--max-length", type=int, default=None, help="Optional tokenizer max length.")
    bench_routing.add_argument("--dtype", default="bfloat16", help="Torch dtype name.")

    assoc = sub.add_parser("associate-situation", help="Run initial situation-level routing-rating associations.")
    assoc.add_argument("--routing-dir", required=True)
    assoc.add_argument("--alignment", required=True)
    assoc.add_argument("--out", required=True)

    prefix = sub.add_parser("aggregate-timepoints", help="Aggregate token routing into narrative-prefix timepoint features.")
    prefix.add_argument("--routing-dir", required=True)
    prefix.add_argument("--timepoints", required=True)
    prefix.add_argument("--out", required=True)

    ep = sub.add_parser("expert-path", help="Systematic expert-path analysis: build vectors, select experts, cross-validate.")
    ep.add_argument("--routing-dir", required=True)
    ep.add_argument("--timepoints", required=True)
    ep.add_argument("--out", required=True)
    ep.add_argument("--target", default="social", choices=["social", "tom"])
    ep.add_argument("--n-experts", type=int, default=40, help="Number of top experts to select.")

    bench = sub.add_parser("benchmark-build", help="Download, segment, and quality-filter narrative units.")
    bench.add_argument("--data-dir", required=True, help="Output directory for raw text files.")
    bench.add_argument("--manifest-out", required=True, help="Path to save segmented manifest parquet.")
    bench.add_argument("--gutenberg-books", type=int, default=500)
    bench.add_argument("--reddit-posts", type=int, default=5000)
    bench.add_argument("--fanfiction-works", type=int, default=1000)
    bench.add_argument("--skip-download", action="store_true")

    cluster_cmd = sub.add_parser("benchmark-cluster", help="Embed and cluster narrative units.")
    cluster_cmd.add_argument("--manifest", required=True, help="Segmented manifest parquet.")
    cluster_cmd.add_argument("--out", required=True, help="Output parquet with topic_cluster column.")
    cluster_cmd.add_argument("--n-clusters", type=int, default=70)
    cluster_cmd.add_argument("--cache-dir", default=None)

    annotate_cmd = sub.add_parser("benchmark-annotate", help="Annotate narrative units with LLM (DeepSeek-V4-Flash).")
    annotate_cmd.add_argument("--manifest", required=True, help="Quality-filtered manifest parquet.")
    annotate_cmd.add_argument("--out", required=True, help="Output parquet with LLM annotation columns.")
    annotate_cmd.add_argument("--max-workers", type=int, default=20)

    classify_cmd = sub.add_parser("benchmark-classify", help="Hierarchical taxonomy classification.")
    classify_cmd.add_argument("--manifest", required=True, help="Annotated manifest parquet.")
    classify_cmd.add_argument("--out", required=True, help="Output parquet with dominant dimension columns.")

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
    elif args.cmd == "extract-benchmark-routing":
        paths = {"routing_dir": extract_routing_multi_gpu(
            manifest_path=args.manifest,
            out_dir=args.out,
            model_id=args.model,
            gpu_ids=args.gpus,
            gpus_per_instance=args.gpus_per_instance,
            id_column=args.id_column,
            text_column=args.text_column,
            extra_meta_columns=args.meta_columns,
            limit=args.limit,
            top_k=args.top_k,
            max_length=args.max_length,
            dtype=args.dtype,
        )}
    elif args.cmd == "associate-situation":
        paths = run_situation_association(args.routing_dir, args.alignment, args.out)
    elif args.cmd == "aggregate-timepoints":
        paths = build_timepoint_prefix_features(args.routing_dir, args.timepoints, args.out)
    elif args.cmd == "expert-path":
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)

        df = build_expert_vectors(args.routing_dir, args.timepoints)
        df.to_parquet(out / "expert_vectors.parquet", index=False)
        print(f"expert_vectors: {len(df)} timepoints, 256 experts")

        experts, coefs = select_experts(df, target=args.target, n_experts=args.n_experts)
        pd.DataFrame({"expert": experts, "coefficient": coefs[np.argsort(np.abs(coefs))[::-1][:len(experts)]]}).to_csv(
            out / f"selected_experts_{args.target}.csv", index=False
        )
        print(f"selected {len(experts)} experts for {args.target}")

        cv_results = cross_narrative_validate(df, target=args.target, expert_indices=experts)
        cv_results.to_csv(out / f"cross_narrative_{args.target}.csv", index=False)
        summary = summarize_cross_narrative(cv_results)
        for k, v in summary.items():
            print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

        sim = path_similarity_matrix(df, expert_indices=experts, target=args.target)
        sim.to_csv(out / f"path_similarity_{args.target}.csv", index=False)

        layers = layer_expert_map(args.routing_dir, expert_indices=experts, target=args.target)
        layers.to_csv(out / f"layer_map_{args.target}.csv", index=False)

        paths = {
            "vectors": out / "expert_vectors.parquet",
            "selected_experts": out / f"selected_experts_{args.target}.csv",
            "cross_narrative": out / f"cross_narrative_{args.target}.csv",
            "path_similarity": out / f"path_similarity_{args.target}.csv",
            "layer_map": out / f"layer_map_{args.target}.csv",
        }
    elif args.cmd == "benchmark-build":
        if not args.skip_download:
            results = download_all(
                args.data_dir,
                gutenberg_books=args.gutenberg_books,
                reddit_posts=args.reddit_posts,
                fanfiction_works=args.fanfiction_works,
            )
        else:
            results = {"data_dir": args.data_dir}

        manifest = segment_all(args.data_dir)
        manifest = run_quality_pipeline(manifest)
        manifest.to_parquet(args.manifest_out, index=False)
        print(f"Manifest saved: {args.manifest_out} ({len(manifest)} units)")
        paths = {"manifest": args.manifest_out}
    elif args.cmd == "benchmark-cluster":
        manifest = pd.read_parquet(args.manifest)
        manifest = cluster_narratives(
            manifest,
            text_col="text",
            n_clusters=args.n_clusters,
            method="kmeans",
            cache_dir=args.cache_dir,
        )
        manifest.to_parquet(args.out, index=False)
        print(f"Clustered manifest saved: {args.out}")
        paths = {"clustered": args.out}
    elif args.cmd == "benchmark-annotate":
        from brainscope.benchmark.annotate_deepseek import annotate_dataframe
        manifest = pd.read_parquet(args.manifest)
        manifest = annotate_dataframe(manifest, text_col="text", max_workers=args.max_workers)
        manifest.to_parquet(args.out, index=False)
        print(f"Annotated manifest saved: {args.out}")
        paths = {"annotated": args.out}
    elif args.cmd == "benchmark-classify":
        manifest = pd.read_parquet(args.manifest)
        taxonomy = {
            "social_cognition": ["social_presence","social_hierarchy","cooperation","conflict","ingroup_outgroup"],
            "theory_of_mind": ["tom_overall","tom_emotion","tom_deception"],
            "emotion": ["fear","anger","joy","sadness","disgust","surprise","valence","arousal"],
            "moral_judgment": ["care_harm","fairness","loyalty","authority","sanctity","liberty"],
            "narrative_structure": ["narrative_complexity","temporal_structure","dialogue_ratio","character_density","causality"],
            "epistemic": ["factual_density","logical_reasoning","uncertainty","planning"],
        }
        for father, dims in taxonomy.items():
            available = [d for d in dims if d in manifest.columns]
            if available:
                manifest[f"{father}_dominant"] = manifest[available].idxmax(axis=1)
                manifest[f"{father}_dominant_score"] = manifest[available].max(axis=1)
        manifest.to_parquet(args.out, index=False)
        print(f"Classified manifest saved: {args.out}")
        paths = {"classified": args.out}
    else:
        raise AssertionError(args.cmd)

    for name, path in paths.items():
        print(f"{name}: {Path(path)}")


if __name__ == "__main__":
    main()
