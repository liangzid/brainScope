"""
Run ablation experiment: zero-out selective experts, measure probing degradation.

Usage: uv run python scripts/run_ablation.py
"""
import sys
sys.path.insert(0, 'src')

import numpy as np
import pandas as pd
import torch
from pathlib import Path

from brainscope.act2.ablation import run_ablation, get_top_experts_for_dim
from brainscope.act2.config import MANIFEST_PATH, SEL_MAPS_FULL, ALL_DIMS, CAUSAL_RESULTS, OUTPUT_DIR
from brainscope.act1.features import load_model

# Config
N_TEXTS = 500
K_VALUES = [5, 10, 20, 50]
TARGET_DIMS = ["social_presence", "dialogue_ratio", "factual_density", "tom_emotion"]
SEED = 42

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Load model
    print("Loading Qwen3.6-35B-A3B...")
    tokenizer, model = load_model()
    device = next(model.parameters()).device
    print(f"Model loaded on {device}")
    
    # Load benchmark texts and scores
    manifest = pd.read_parquet(MANIFEST_PATH)
    
    # Sample N_TEXTS randomly
    rng = np.random.default_rng(SEED)
    sample_idx = rng.choice(len(manifest), size=N_TEXTS, replace=False)
    texts = manifest.iloc[sample_idx]["text"].tolist()
    
    results = []
    
    for dim in TARGET_DIMS:
        print(f"\n{'='*60}")
        print(f"DIMENSION: {dim}")
        print(f"{'='*60}")
        
        dim_scores = manifest.iloc[sample_idx][dim].values.astype(np.float64)
        
        for k in K_VALUES:
            print(f"\n--- k={k} ---")
            target_experts = get_top_experts_for_dim(dim, k=k)
            print(f"Target experts: {target_experts}")
            
            result = run_ablation(
                model, tokenizer,
                texts, dim_scores,
                target_experts=target_experts,
                dim_name=dim,
                n_control_samples=2,
                device=device,
                batch_size=2,
                max_length=256,
            )
            results.append(result)
    
    # Save results
    results_data = {
        "dims": [r.dim for r in results],
        "k_values": [r.k for r in results],
        "original_probe_r": [r.original_probe_r for r in results],
        "ablated_probe_r": [r.ablated_probe_r for r in results],
        "probe_r_drop": [r.probe_r_drop for r in results],
        "cosine_dist": [r.cosine_dist for r in results],
        "cosine_dist_control": [r.cosine_dist_control for r in results],
    }
    
    print("\n" + "="*60)
    print("ABLATION RESULTS")
    print("="*60)
    print(f"{'Dim':20s} {'k':>3s} {'orig_r':>8s} {'ablate_r':>8s} {'drop':>8s} {'cos_dist':>8s} {'ctrl_dist':>8s}")
    print("-" * 70)
    for r in results:
        print(f"{r.dim:20s} {r.k:3d} {r.original_probe_r:8.4f} {r.ablated_probe_r:8.4f} "
              f"{r.probe_r_drop:8.4f} {r.cosine_dist:8.4f} {r.cosine_dist_control:8.4f}")
    
    # Save
    np.savez(
        OUTPUT_DIR / "ablation_results.npz",
        **{k: np.array(v) for k, v in results_data.items()},
    )
    print(f"\nSaved to {OUTPUT_DIR / 'ablation_results.npz'}")

if __name__ == "__main__":
    main()
