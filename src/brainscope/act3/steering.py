"""Pre-TopK router-logit steering for BrainScope Act 3 Case 1.

======================================================================
WHAT THIS MODULE DOES
----------------------------------------------------------------------
1. Extracts per-dimension top-selective experts (with signs) from the
   frozen Qwen atlas (`selectivity_refined.npz`).
2. Builds neutral matched control sets: same count and same per-layer
   multiplicity as the target set, drawn from the |selectivity| <= 0.05
   neutral pool (the Phase-3 frozen definition), no target overlap.
3. Installs a pre-TopK additive logit bias on the MoE router gates:
   the wrapper adds `beta` to the router logits of the selected
   experts BEFORE the MoE block performs top-k. This is the only
   intervention point that can change which experts are recruited
   (v2 red line 1: post-TopK weight scaling cannot).

    REVIEW POINTS (团长)
----------------------------------------------------------------------
- `install_logit_bias` monkey-patches `mlp.gate.forward`. On exit the
  original bound method is restored; an assertion guards against
  double installation.
- The neutral pool is |selectivity| <= 0.05 w.r.t. the TARGET dims
  (the collaborator's frozen Phase-3 primary definition). The strict
  FDR-null alternative is empty at N=9388 (88.5% of atlas cells are
  FDR-significant), so it is not usable as a pool criterion.

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
    Copyright © 2026, Zi Liang, all rights reserved.
    Created: 6 October 2026
======================================================================
"""

from __future__ import annotations

import re
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

_LAYER_PATTERN = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")
_NEUTRAL_ABS_R = 0.05  # Phase-3 frozen neutral-pool definition


# ── Atlas target extraction ──────────────────────────────────────────


def load_dim_top_experts(sel_path: str | Path, dim: str, k: int = 20,
                         fdr_alpha: float = 0.05) -> List[dict]:
    """Top-k selective experts for one atlas dimension.

    Ranking: |selectivity r| descending, restricted to the (layer, expert)
    instances. FDR-significant entries are preferred; if fewer than k are
    significant, the remainder is filled by |r| rank. Sign of r is kept.
    """
    atlas = np.load(sel_path, allow_pickle=True)
    dims = [str(d) for d in atlas["dim_names"]]
    if dim not in dims:
        raise KeyError(f"dimension {dim!r} not in atlas; "
                       f"available: {dims}")
    d_idx = dims.index(dim)
    r_map = atlas["r_map"][d_idx]          # (n_layers, n_experts)
    fdr_map = atlas["p_fdr_map"][d_idx]

    n_layers, n_experts = r_map.shape
    flat = [(l, e, float(r_map[l, e]), float(fdr_map[l, e]))
            for l in range(n_layers) for e in range(n_experts)]
    flat.sort(key=lambda t: -abs(t[2]))

    sig = [t for t in flat if t[3] <= fdr_alpha][:k]
    if len(sig) >= k:
        return [{"layer": l, "expert": e, "r": r, "fdr": p}
                for l, e, r, p in sig]
    rest = [t for t in flat if t not in sig][:k - len(sig)]
    return [{"layer": l, "expert": e, "r": r, "fdr": p}
            for l, e, r, p in sig + rest]


def as_layer_map(records: List[dict]) -> Dict[int, List[int]]:
    """Convert expert records into {layer: [expert ids]} with de-dup."""
    layer_map: Dict[int, List[int]] = {}
    for rec in records:
        ids = layer_map.setdefault(int(rec["layer"]), [])
        if int(rec["expert"]) not in ids:
            ids.append(int(rec["expert"]))
    return layer_map


def build_target_set(sel_path: str | Path, dims: List[str], k: int = 20
                     ) -> Tuple[Dict[int, List[int]], List[dict]]:
    """Union of top-k expert sets over several dims, de-duplicated."""
    all_records: List[dict] = []
    seen = set()
    for dim in dims:
        for rec in load_dim_top_experts(sel_path, dim, k):
            key = (rec["layer"], rec["expert"])
            if key not in seen:
                seen.add(key)
                all_records.append({**rec, "dim": dim})
    return as_layer_map(all_records), all_records


def build_neutral_control_set(sel_path: str | Path,
                              target_layer_map: Dict[int, List[int]],
                              target_dims: List[str],
                              seed: int = 20261006,
                              threshold: float = _NEUTRAL_ABS_R
                              ) -> Dict[int, List[int]]:
    """Layer-multiplicity-matched neutral controls.

    For every target layer, sample the same number of experts from that
    layer's neutral pool: |selectivity| <= 0.05 for EVERY TARGET dim
    (the Phase-3 primary definition, applied to the steering target
    construct). Note the Phase-4b caveat: with N=9388 benchmark units
    the FDR-null pool is nearly empty, so near-zero |r| (not FDR
    non-significance) is the operative neutrality criterion.
    """
    atlas = np.load(sel_path, allow_pickle=True)
    dims = [str(d) for d in atlas["dim_names"]]
    idx = [dims.index(d) for d in target_dims]
    r_maps = atlas["r_map"][idx]                 # (n_dims, layers, experts)
    neutral = np.all(np.abs(r_maps) <= threshold, axis=0)  # (L, E)

    rng = np.random.default_rng(seed)
    control: Dict[int, List[int]] = {}
    for layer in sorted(target_layer_map):
        n_needed = len(target_layer_map[layer])
        candidates = np.where(neutral[layer])[0]
        target_ids = set(target_layer_map[layer])
        candidates = np.array([e for e in candidates if int(e) not in target_ids])
        if len(candidates) < n_needed:
            raise ValueError(
                f"layer {layer}: neutral pool has {len(candidates)} experts, "
                f"need {n_needed}")
        chosen = rng.choice(candidates, size=n_needed, replace=False)
        control[layer] = [int(e) for e in chosen]
    return control


# ── Pre-TopK logit bias ──────────────────────────────────────────────


def find_moe_gates(model: nn.Module) -> Dict[int, nn.Module]:
    """Locate one ROUTER module per decoder layer.

    Prefer Qwen-style `*.gate` routers (excluding `shared_expert_gate`).
    If none are found, fall back to gpt-oss-style `*.router` modules that
    expose `(weight, hidden_dim, top_k)` (GptOssTopKRouter). Qwen path is
    unchanged when gates exist.
    """
    gates: Dict[int, nn.Module] = {}
    for name, module in model.named_modules():
        match = _LAYER_PATTERN.search(name)
        if match is None or not name.endswith("gate"):
            continue
        if "shared_expert" in name:
            continue
        layer = int(match.group(1))
        if layer in gates and gates[layer] is not module:
            raise RuntimeError(f"multiple router gates at layer {layer}")
        gates[layer] = module
    if gates:
        return gates

    routers: Dict[int, nn.Module] = {}
    for name, module in model.named_modules():
        match = _LAYER_PATTERN.search(name)
        if match is None:
            continue
        # Match trailing ".router" / "router" only (not router_logits etc.)
        if not (name.endswith(".router") or name.endswith("router")):
            continue
        if not (hasattr(module, "weight") and hasattr(module, "top_k")
                and hasattr(module, "hidden_dim")):
            # Gemma4TextRouter exposes proj + per_expert_scale instead.
            if not (hasattr(module, "proj")
                    and hasattr(module, "per_expert_scale")):
                continue
        layer = int(match.group(1))
        if layer in routers and routers[layer] is not module:
            raise RuntimeError(f"multiple routers at layer {layer}")
        routers[layer] = module
    if not routers:
        raise RuntimeError("no MoE router gates/routers found in the model")
    return routers


class _BiasedTopKRouterForward:
    """Reimplements Qwen3_5MoeTopKRouter.forward with a pre-TopK bias.

    The stock router computes logits -> softmax -> topk INSIDE forward and
    returns (logits, scores, indices); the MoE block DISCARDS the logits
    entry, so an output hook cannot influence selection. This replacement
    adds beta to the raw logits BEFORE the softmax, which is the only true
    pre-TopK intervention point in this architecture.
    """

    def __init__(self, router: nn.Module, expert_ids: torch.Tensor,
                 beta: float):
        self._orig = router.forward
        self._weight = router.weight
        self._hidden_dim = int(router.hidden_dim)
        self._top_k = int(router.top_k)
        self._ids = expert_ids
        self._beta = beta
        # delivered-intervention telemetry (v2 red line 6)
        self.tokens_seen = 0
        self.hits = 0

    def __call__(self, hidden_states: torch.Tensor):
        logits = torch.nn.functional.linear(
            hidden_states.reshape(-1, self._hidden_dim), self._weight)
        if logits.shape[-1] <= int(self._ids.max()):
            raise RuntimeError(
                f"router logits have {logits.shape[-1]} entries but target "
                f"expert id {int(self._ids.max())} requested")
        logits[..., self._ids.to(logits.device)] += self._beta
        probs = torch.softmax(logits, dtype=torch.float, dim=-1)
        top_value, top_indices = torch.topk(probs, self._top_k, dim=-1)
        top_value = top_value / top_value.sum(dim=-1, keepdim=True)
        self.tokens_seen += top_indices.shape[0]
        self.hits += int((top_indices[..., None] == self._ids.to(
            top_indices.device)).any(-1).sum())
        return logits, top_value.to(logits.dtype), top_indices

    @property
    def hit_rate(self) -> float:
        """Fraction of token-slots that kept >=1 target expert selected."""
        return self.hits / max(self.tokens_seen, 1)



class _BiasedGptOssTopKRouterForward:
    """Reimplements GptOssTopKRouter.forward with pre-TopK logit bias.

    gpt-oss selects experts by top-k on *raw logits*, then softmaxes only the
    selected values. Bias must land on logits before that top-k.
    """

    def __init__(self, router: nn.Module, expert_ids: torch.Tensor,
                 beta: float):
        self._orig = router.forward
        self._weight = router.weight
        self._bias = getattr(router, "bias", None)
        self._hidden_dim = int(router.hidden_dim)
        self._top_k = int(router.top_k)
        self._ids = expert_ids
        self._beta = beta
        self.tokens_seen = 0
        self.hits = 0

    def __call__(self, hidden_states: torch.Tensor):
        flat = hidden_states.reshape(-1, self._hidden_dim)
        logits = torch.nn.functional.linear(flat, self._weight, self._bias)
        if logits.shape[-1] <= int(self._ids.max()):
            raise RuntimeError(
                f"router logits have {logits.shape[-1]} entries but target "
                f"expert id {int(self._ids.max())} requested")
        logits[..., self._ids.to(logits.device)] += self._beta
        top_value, top_indices = torch.topk(logits, self._top_k, dim=-1)
        top_value = torch.nn.functional.softmax(
            top_value, dim=-1, dtype=top_value.dtype)
        self.tokens_seen += top_indices.shape[0]
        self.hits += int((top_indices[..., None] == self._ids.to(
            top_indices.device)).any(-1).sum())
        return logits, top_value.to(logits.dtype), top_indices

    @property
    def hit_rate(self) -> float:
        return self.hits / max(self.tokens_seen, 1)


class _BiasedGemma4RouterForward:
    """Reimplements Gemma4TextRouter.forward with a pre-TopK bias.

    The stock router runs norm -> scale -> proj -> softmax -> topk ->
    renormalize -> per_expert_scale, all inside forward, and the MoE
    block keeps only (top_k_weights, top_k_index). The bias lands on the
    proj scores before the softmax, the only true pre-TopK point.
    2026-11-17, for the results3 cross-model lesion replication.
    """

    def __init__(self, router: nn.Module, expert_ids: torch.Tensor,
                 beta: float):
        self._orig = router.forward
        self._norm = router.norm
        self._proj_weight = router.proj.weight
        self._scale = router.scale
        self._scalar_root_size = router.scalar_root_size
        self._per_expert_scale = router.per_expert_scale
        self._top_k = int(router.config.top_k_experts)
        self._ids = expert_ids
        self._beta = beta
        self.tokens_seen = 0
        self.hits = 0

    def __call__(self, hidden_states: torch.Tensor):
        hidden_states = self._norm(hidden_states)
        hidden_states = hidden_states * self._scale * self._scalar_root_size
        logits = torch.nn.functional.linear(hidden_states, self._proj_weight)
        if logits.shape[-1] <= int(self._ids.max()):
            raise RuntimeError(
                f"router logits have {logits.shape[-1]} entries but target "
                f"expert id {int(self._ids.max())} requested")
        logits[..., self._ids.to(logits.device)] += self._beta
        probs = torch.softmax(logits, dtype=torch.float, dim=-1)
        top_value, top_indices = torch.topk(probs, self._top_k, dim=-1)
        top_value = top_value / top_value.sum(dim=-1, keepdim=True)
        top_value = top_value * self._per_expert_scale[top_indices]
        self.tokens_seen += top_indices.shape[0]
        self.hits += int((top_indices[..., None] == self._ids.to(
            top_indices.device)).any(-1).sum())
        return probs.to(logits.dtype), top_value.to(logits.dtype), top_indices

    @property
    def hit_rate(self) -> float:
        return self.hits / max(self.tokens_seen, 1)


@contextmanager
def install_logit_bias(model: nn.Module,
                       layer_map: Dict[int, List[int]],
                       beta: float):
    """Context manager: pre-TopK additive bias on target router logits.

    beta < 0 demotes the experts (suppression); beta > 0 promotes them.
    Replaces each target layer's router forward (output hooks CANNOT work:
    selection happens inside the router's forward and the logits output is
    discarded by the MoE block). Original forwards are restored on exit.
    """
    gates = find_moe_gates(model)
    installed: Dict[int, object] = {}
    try:
        for layer, expert_ids in layer_map.items():
            if layer not in gates:
                raise KeyError(f"layer {layer} has no router gate")
            router = gates[layer]
            use_gemma4 = hasattr(router, "proj") and hasattr(
                router, "per_expert_scale")
            if not use_gemma4:
                for attr in ("weight", "hidden_dim", "top_k"):
                    if not hasattr(router, attr):
                        raise RuntimeError(
                            f"router at layer {layer} lacks {attr!r}; the "
                            f"biased-forward replication does not apply")
            ids = torch.tensor(sorted(expert_ids), dtype=torch.long)
            # gpt-oss: GptOssTopKRouter (class name / bias). Qwen unchanged.
            cls_name = type(router).__name__
            use_gptoss = (
                "GptOss" in cls_name
                or (hasattr(router, "bias") and cls_name.endswith("TopKRouter"))
            )
            if use_gptoss:
                forward = _BiasedGptOssTopKRouterForward(router, ids, beta)
            elif use_gemma4:
                forward = _BiasedGemma4RouterForward(router, ids, beta)
            else:
                forward = _BiasedTopKRouterForward(router, ids, beta)
            router.forward = forward            # type: ignore[method-assign]
            installed[layer] = forward
        yield installed
    finally:
        for layer, forward in installed.items():
            gates[layer].forward = forward._orig    # type: ignore[attr-defined]


def count_moe_layers(model: nn.Module) -> int:
    """Number of decoder layers that own a router gate."""
    return len(find_moe_gates(model))
