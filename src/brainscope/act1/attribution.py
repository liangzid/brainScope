"""Expert contribution attribution for Act 1 probing - decomposing MoE output.

======================================================================
ATTRIBUTION

1. `attribute_experts_from_probe`: the core method. Uses forward hooks
   to capture MoE block routing info, manually computes each activated
   expert's SwiGLU output, and projects it onto the probing direction.
   contrib_e = mean over items of Sigma g_e x (E_e(x) dot w_probe).
2. `attribute_experts_from_routing`: lightweight fallback using only
   routing metadata (gating weights x label correlation).
3. `attribute_experts_gating`: raw gating-label correlation.
4. Produces per-expert contribution ranking for cross-validation
   with selectivity maps.

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
    Copyright (C) 2026, Zi Liang, all rights reserved.
    Created: 20 July 2026
======================================================================
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.stats import pearsonr
from tqdm import tqdm


@dataclass
class ExpertAttr:
    """Expert contribution attribution results."""
    contributions: np.ndarray       # (n_experts,) mean contribution
    contributions_std: np.ndarray   # (n_experts,) std across items
    ranking: np.ndarray             # (n_experts,) sorted by |contrib| desc
    best_layer: int


def attribute_experts_gating(
    gating_weights: np.ndarray,     # (n_items, n_experts)
    y: np.ndarray,                  # (n_items,)
    *,
    top_k: int = 256,
) -> ExpertAttr:
    """Attribute probing relevance via gating-label correlation.

    For each expert i:
        contrib_i = mean(gating_weight_i) x sign(corr(gating_weight_i, y))
    """
    n_items, n_experts = gating_weights.shape
    valid = np.isfinite(y)
    gw = gating_weights[valid]
    yv = y[valid]

    contributions = np.zeros(n_experts, dtype=np.float64)
    contributions_std = np.zeros(n_experts, dtype=np.float64)

    for e in tqdm(range(n_experts), desc="expert attr", leave=False):
        g_e = gw[:, e]
        mean_g = float(np.mean(g_e))
        if g_e.std() > 1e-12 and yv.std() > 1e-12:
            r, _ = pearsonr(g_e, yv)
        else:
            r = 0.0
        contributions[e] = mean_g * np.sign(r)
        contributions_std[e] = float(np.std(g_e))

    ranking = np.argsort(-np.abs(contributions))
    return ExpertAttr(
        contributions=contributions,
        contributions_std=contributions_std,
        ranking=ranking[:top_k],
        best_layer=-1,
    )


def attribute_experts_from_routing(
    top_expert_ids: np.ndarray,     # (n_items, n_layers, top_k)
    top_expert_probs: np.ndarray,   # (n_items, n_layers, top_k)
    y: np.ndarray,                  # (n_items,)
    layer: int,
    *,
    n_experts: int = 256,
) -> ExpertAttr:
    """Attribute to experts using sparse routing data from a layer.

    Dense gating weights are built from sparse top-k routing,
    then gating-label correlation is computed per expert.
    """
    n_items = top_expert_ids.shape[0]
    top_k = top_expert_ids.shape[2]
    gating = np.zeros((n_items, n_experts), dtype=np.float32)
    for i in range(n_items):
        for k in range(top_k):
            eid = int(top_expert_ids[i, layer, k])
            gating[i, eid] = float(top_expert_probs[i, layer, k])
    result = attribute_experts_gating(gating, y)
    result.best_layer = layer
    return result


def attribute_experts_from_probe(
    model,
    tokenizer,
    texts: list[str],
    probing_weights: np.ndarray,      # (hidden_dim,) ridge probing direction
    layer: int,
    *,
    device: str | torch.device = "cuda",
    max_length: int = 128,
    n_experts: int = 256,
) -> ExpertAttr:
    """Attribute probing scores to individual MoE experts via output decomposition.

    For each text, hooks the MoE block at `layer` during a forward pass,
    captures routing info and input hidden states, then manually computes
    each activated expert's SwiGLU output and projects it onto the probing
    direction:

        contrib_e = mean over items of:
            Sigma_{token routed to e} gating_weight x (E_e(token) dot w_probe)

    This is the true decomposition of the MoE residual stream update
    (delta_h = Sigma_i g_i x E_i(x)) along the probing axis.

    Args:
        model: Loaded Qwen model (eval mode).
        tokenizer: Tokenizer.
        texts: Input texts (one per item).
        probing_weights: (hidden_dim,) ridge probing direction from CV.
        layer: Which MoE layer to attribute at (probing-best layer).
        device: Torch device (used only for probing_w placement).
        max_length: Max token length per text.
        n_experts: Total number of experts.

    Returns:
        ExpertAttr with per-expert mean contribution, std, and ranking.
    """
    moe_block = model.model.layers[layer].mlp
    experts_module = moe_block.experts

    probing_w = torch.from_numpy(probing_weights.astype(np.float32)).to(device)
    n_items = len(texts)

    per_expert_contribs = np.zeros((n_items, n_experts), dtype=np.float64)
    items_processed = 0

    for idx, text in enumerate(tqdm(texts, desc="expert attr")):
        encoded = tokenizer(
            text, return_tensors="pt", truncation=True, max_length=max_length,
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}
        seq_len = encoded["input_ids"].shape[1]

        captured: dict = {}

        def _hook(module, _input, _output):
            hs_in = _input[0]
            with torch.no_grad():
                _, routing_weights, selected_experts = module.gate(hs_in)
            captured["hs_in"] = hs_in.detach()
            captured["routing_weights"] = routing_weights.detach()
            captured["selected_experts"] = selected_experts.detach()

        handle = moe_block.register_forward_hook(_hook)

        with torch.no_grad():
            _ = model(**encoded, output_hidden_states=True)

        handle.remove()

        if not captured:
            continue

        # Last token's MoE input and routing
        last_pos = seq_len - 1
        hs_in = captured["hs_in"]
        if hs_in.ndim == 3:
            last_hs = hs_in[0, last_pos, :]
        else:
            last_hs = hs_in[last_pos, :]
        last_weights = captured["routing_weights"][last_pos]
        last_experts = captured["selected_experts"][last_pos]

        for k in range(last_experts.shape[0]):
            eid = int(last_experts[k].item())
            g = float(last_weights[k].item())

            if g < 1e-8:
                continue

            # Manually compute expert output: SwiGLU(gate_up_proj(x)) @ down_proj
            gate_up_w = experts_module.gate_up_proj[eid]
            down_w = experts_module.down_proj[eid]

            gate, up = torch.nn.functional.linear(last_hs, gate_up_w).chunk(2, dim=-1)
            expert_out = experts_module.act_fn(gate) * up
            expert_out = torch.nn.functional.linear(expert_out, down_w)

            # Project onto probing direction, scale by gating weight
            dot_val = torch.dot(expert_out.float().cpu(), probing_w.cpu()).item()
            per_expert_contribs[idx, eid] += g * dot_val

        items_processed += 1

    if items_processed == 0:
        return ExpertAttr(
            contributions=np.zeros(n_experts),
            contributions_std=np.zeros(n_experts),
            ranking=np.arange(n_experts),
            best_layer=layer,
        )

    mean_contribs = per_expert_contribs[:items_processed].mean(axis=0)
    std_contribs = per_expert_contribs[:items_processed].std(axis=0)
    ranking = np.argsort(-np.abs(mean_contribs))

    return ExpertAttr(
        contributions=mean_contribs.astype(np.float64),
        contributions_std=std_contribs.astype(np.float64),
        ranking=ranking.astype(np.int64),
        best_layer=layer,
    )
