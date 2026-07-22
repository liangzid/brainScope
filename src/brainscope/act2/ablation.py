"""
ABLATION

1. Causal ablation of MoE expert outputs: zero-out selective experts
   and measure probing performance degradation.
2. run_ablation() -> dict[str, AblationResult]
   - Hooks into Qwen2MoeSparseMoeBlock to zero specific expert outputs
   - Extracts hidden states with/without ablation
   - Runs probing comparison
3. 2026-07-20: Initial version.

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
    Copyright (c) 2026, Zi Liang, all rights reserved.
    Created: 20 July 2026
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from .config import N_LAYERS, N_EXPERTS, ALL_DIMS, SEL_MAPS_FULL


@dataclass
class AblationResult:
    """Results for one dimension at one k value."""
    dim: str
    k: int
    ablated_experts: list[tuple[int, int]]  # [(layer, expert_id), ...]

    # Probing
    original_probe_r: float = 0.0
    ablated_probe_r: float = 0.0
    probe_r_drop: float = 0.0

    # Hidden state shift
    cosine_dist: float = 0.0
    cosine_dist_control: float = 0.0  # random ablation control

    n_texts: int = 0


def _get_moe_blocks(model) -> list[tuple[int, nn.Module]]:
    """Find all MoE (SparseMoeBlock) layers in the model.

    Returns list of (layer_index, moe_module).
    """
    moe_blocks = []
    for layer_idx in range(N_LAYERS):
        try:
            layer = model.model.layers[layer_idx]
            mlp = layer.mlp
            # Check for Qwen2MoeSparseMoeBlock or similar
            if hasattr(mlp, 'experts') and hasattr(mlp, 'gate'):
                moe_blocks.append((layer_idx, mlp))
        except (AttributeError, IndexError):
            continue
    return moe_blocks


def _patch_moe_forward(
    moe_block,
    zero_expert_ids: set[int],
) -> Callable:
    """Monkey-patch the MoE block's forward to zero routing weights for
    specified expert IDs.

    Works by intercepting the router output (selected_experts and
    routing_weights), zeroing weights for ablated experts, and
    re-normalizing the remaining weights.

    Returns the original forward function for restoration.
    """
    original_forward = moe_block.forward

    def ablated_forward(self, hidden_states):
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        hidden_states_reshaped = hidden_states.view(-1, hidden_dim)
        shared_expert_output = self.shared_expert(hidden_states_reshaped)

        # Run the gate/router
        _, routing_weights, selected_experts = self.gate(hidden_states_reshaped)

        # Zero out routing weights for ablated experts
        # Cast to float32 for boolean masking (bfloat16 doesn't support bitwise ops)
        mask = torch.ones_like(routing_weights, dtype=torch.float32)
        for eid in zero_expert_ids:
            mask = mask * (selected_experts.float() != float(eid)).float()
        ablated_weights = routing_weights.float() * mask
        # Re-normalize
        weight_sum = ablated_weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        ablated_weights = (ablated_weights / weight_sum).to(routing_weights.dtype)

        # Run experts with ablated weights
        expert_output = self.experts(
            hidden_states_reshaped, selected_experts, ablated_weights
        )

        shared_expert_output = (
            torch.nn.functional.sigmoid(self.shared_expert_gate(hidden_states_reshaped))
            * shared_expert_output
        )
        expert_output = expert_output + shared_expert_output
        expert_output = expert_output.reshape(batch_size, sequence_length, hidden_dim)
        return expert_output

    moe_block.forward = ablated_forward.__get__(moe_block, type(moe_block))
    return original_forward


def _restore_moe_forward(moe_block, original_forward: Callable) -> None:
    """Restore the original MoE block forward method."""
    moe_block.forward = original_forward


def _extract_last_hidden(
    model,
    tokenizer,
    texts: list[str],
    *,
    batch_size: int = 4,
    max_length: int = 256,
    device: str = "cuda",
) -> np.ndarray:
    """Extract last-token hidden states for a list of texts."""
    hidden_dim = model.config.hidden_size
    n_texts = len(texts)
    all_hidden = np.zeros((n_texts, hidden_dim), dtype=np.float32)

    for batch_start in tqdm(range(0, n_texts, batch_size), desc="extract hidden"):
        batch_end = min(batch_start + batch_size, n_texts)
        batch_texts = texts[batch_start:batch_end]

        encoded = tokenizer(
            batch_texts, return_tensors="pt", padding=True,
            truncation=True, max_length=max_length,
        ).to(device)

        with torch.inference_mode():
            outputs = model(
                **encoded,
                output_hidden_states=True,
                return_dict=True,
            )

        hs_last = outputs.hidden_states[-1]
        for j in range(len(batch_texts)):
            attn = encoded["attention_mask"][j]
            last_pos = attn.sum().item() - 1
            all_hidden[batch_start + j] = hs_last[j, last_pos].cpu().float().numpy()

    return all_hidden


def run_ablation(
    model,
    tokenizer,
    texts: list[str],
    dim_scores: np.ndarray,        # (n_texts,) score array
    target_experts: list[tuple[int, int]],  # [(layer, expert_id), ...]
    *,
    dim_name: str = "",
    n_control_samples: int = 3,
    probe_alpha: float = 1.0,
    device: str = "cuda",
    batch_size: int = 4,
    max_length: int = 256,
) -> AblationResult:
    """Run ablation: zero-out target experts and measure probing degradation.

    Parameters
    ----------
    model : loaded Qwen model
    tokenizer : loaded tokenizer
    texts : list of text strings
    dim_scores : (n_texts,) LLM annotation scores for the target dimension
    target_experts : list of (layer, expert_id) to ablate
    dim_name : dimension name for logging
    n_control_samples : number of random ablation controls
    probe_alpha : ridge regularization for probing
    device : torch device
    batch_size : forward pass batch size
    max_length : tokenizer max length

    Returns
    -------
    AblationResult
    """
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import r2_score

    n_texts = len(texts)
    rng = np.random.default_rng(42)

    # --- Original hidden states ---
    print(f"  Extracting original hidden states ({n_texts} texts)...")
    original_hs = _extract_last_hidden(
        model, tokenizer, texts,
        batch_size=batch_size, max_length=max_length, device=device,
    )

    # Original probing performance
    ridge = Ridge(alpha=probe_alpha)
    cv_scores = cross_val_score(ridge, original_hs, dim_scores, cv=5, scoring='r2')
    original_probe_r = float(np.sqrt(max(0, cv_scores.mean())))

    # --- Ablation ---
    # Group target experts by layer
    experts_by_layer: dict[int, set[int]] = {}
    for layer, eid in target_experts:
        experts_by_layer.setdefault(layer, set()).add(eid)

    # Find MoE blocks and patch
    moe_blocks = _get_moe_blocks(model)
    print(f"  Found {len(moe_blocks)} MoE blocks, ablating {len(target_experts)} experts")

    # Patch MoE forwards for ablation
    original_forwards: dict[int, Callable] = {}
    for layer_idx, moe_block in moe_blocks:
        if layer_idx in experts_by_layer:
            original_forwards[layer_idx] = _patch_moe_forward(
                moe_block, experts_by_layer[layer_idx]
            )

    # Extract ablated hidden states
    print("  Extracting ablated hidden states...")
    ablated_hs = _extract_last_hidden(
        model, tokenizer, texts,
        batch_size=batch_size, max_length=max_length, device=device,
    )

    # Restore MoE forwards
    for layer_idx, orig_fwd in original_forwards.items():
        for li, moe_block in moe_blocks:
            if li == layer_idx:
                _restore_moe_forward(moe_block, orig_fwd)

    # Validate model is restored by doing one more forward pass
    _extract_last_hidden(
        model, tokenizer, texts[:1],
        batch_size=1, max_length=max_length, device=device,
    )

    # Ablated probing performance
    cv_scores_ab = cross_val_score(ridge, ablated_hs, dim_scores, cv=5, scoring='r2')
    ablated_probe_r = float(np.sqrt(max(0, cv_scores_ab.mean())))

    # Cosine distance between original and ablated
    cosine_dist = float(1 - np.mean([
        np.dot(original_hs[i], ablated_hs[i]) /
        (np.linalg.norm(original_hs[i]) * np.linalg.norm(ablated_hs[i]) + 1e-8)
        for i in range(n_texts)
    ]))

    # --- Random ablation controls ---
    control_dists = []
    for ci in range(n_control_samples):
        random_experts: dict[int, set[int]] = {}
        for layer in experts_by_layer:
            n_ablate = len(experts_by_layer[layer])
            available = list(set(range(N_EXPERTS)) - experts_by_layer[layer])
            random_experts[layer] = set(
                rng.choice(available, size=min(n_ablate, len(available)), replace=False)
            )

        # Patch with random experts
        for layer_idx, moe_block in moe_blocks:
            if layer_idx in random_experts:
                original_forwards[layer_idx] = _patch_moe_forward(
                    moe_block, random_experts[layer_idx]
                )

        control_hs = _extract_last_hidden(
            model, tokenizer, texts,
            batch_size=batch_size, max_length=max_length, device=device,
        )

        # Restore
        for layer_idx, orig_fwd in original_forwards.items():
            for li, moe_block in moe_blocks:
                if li == layer_idx:
                    _restore_moe_forward(moe_block, orig_fwd)

        control_dist = float(1 - np.mean([
            np.dot(original_hs[i], control_hs[i]) /
            (np.linalg.norm(original_hs[i]) * np.linalg.norm(control_hs[i]) + 1e-8)
            for i in range(n_texts)
        ]))
        control_dists.append(control_dist)

    result = AblationResult(
        dim=dim_name,
        k=len(target_experts),
        ablated_experts=target_experts,
        original_probe_r=original_probe_r,
        ablated_probe_r=ablated_probe_r,
        probe_r_drop=original_probe_r - ablated_probe_r,
        cosine_dist=cosine_dist,
        cosine_dist_control=float(np.mean(control_dists)) if control_dists else 0.0,
        n_texts=n_texts,
    )

    print(f"  {dim_name} (k={len(target_experts)}): "
          f"probe_r {original_probe_r:.4f} -> {ablated_probe_r:.4f} "
          f"(drop={original_probe_r - ablated_probe_r:.4f}), "
          f"cos_dist={cosine_dist:.4f}")

    return result


def get_top_experts_for_dim(
    dim: str,
    k: int = 10,
    sel_path: str | None = None,
) -> list[tuple[int, int]]:
    """Get top-k selective experts for a dimension from selectivity maps.

    Returns list of (layer, expert_id) sorted by |r| descending.
    """
    path = sel_path or str(SEL_MAPS_FULL)
    data = np.load(path, allow_pickle=True)
    r_mat = data[dim]

    abs_r = np.abs(r_mat)
    flat_idx = np.argsort(abs_r.ravel())[::-1]

    experts = []
    for idx in flat_idx[:k]:
        l = idx // N_EXPERTS
        e = idx % N_EXPERTS
        if not np.isnan(r_mat[l, e]):
            experts.append((int(l), int(e)))
    return experts
