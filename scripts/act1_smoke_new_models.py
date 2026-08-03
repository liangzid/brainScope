"""Smoke test for the three replacement MoE models.

Verifies that routing.py can load each model and capture router logits
(native or via forward hooks), then runs one Miao2025 direct-text situation.
Run after the model weights finish downloading.

Usage:
    uv run python scripts/act1_smoke_new_models.py <model_path_or_id>
"""

from __future__ import annotations

import sys

import pandas as pd

from brainscope.routing import extract_text_routing, load_causal_lm


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    model_id = sys.argv[1]

    manifest = pd.read_parquet("/home/zi/data_brainScope/miao2025/inspection/situation_manifest.parquet")
    sample = manifest[manifest["has_direct_text_file"] & manifest["text"].notna()].iloc[0]

    tokenizer, model = load_causal_lm(model_id, dtype="bfloat16", device_map="auto")
    print(f"Loaded {model_id}")
    print(f"model_type={model.config.model_type} arch={model.config.architectures}")

    df, meta = extract_text_routing(
        tokenizer,
        model,
        text=sample.text,
        sample_id=sample.sample_id,
        extra_meta={"narrative": int(sample.narrative), "situation": int(sample.situation)},
    )
    print(f"sample={sample.sample_id} n_tokens={meta['n_tokens']} n_router_layers={meta['n_router_layers']} top_k={meta['top_k']}")
    print(f"routing rows={len(df)}")
    print(df.head(3).to_string())
    assert len(df) > 0, "no routing rows produced"
    assert df["routing_entropy"].notna().all(), "routing entropy contains NaN"
    assert df["routing_margin"].notna().all(), "routing margin contains NaN"
    print("SMOKE OK")


if __name__ == "__main__":
    main()
