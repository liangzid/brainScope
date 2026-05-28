from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from brainscope.miao2025 import text_word_spans


def _patch_transformers_remote_compatibility() -> None:
    """Patch small import-path drift for remote model code generated from Transformers."""
    import transformers.utils.generic as generic
    import transformers.modeling_utils as modeling_utils
    import transformers.masking_utils as masking_utils
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
    from transformers.utils.output_capturing import OutputRecorder

    if not hasattr(generic, "OutputRecorder"):
        generic.OutputRecorder = OutputRecorder
    if "default" not in ROPE_INIT_FUNCTIONS:
        def _compute_default_rope_parameters(config=None, device=None, seq_len=None, layer_type=None):
            del seq_len, layer_type
            base = getattr(config, "rope_theta", getattr(config, "default_theta", 10000.0))
            head_dim = getattr(config, "head_dim", None)
            if head_dim is None:
                head_dim = config.hidden_size // config.num_attention_heads
            partial_rotary_factor = getattr(config, "partial_rotary_factor", 1.0)
            dim = int(head_dim * partial_rotary_factor)
            inv_freq = 1.0 / (
                base ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim)
            )
            return inv_freq, 1.0

        ROPE_INIT_FUNCTIONS["default"] = _compute_default_rope_parameters

    if not getattr(modeling_utils.PreTrainedModel, "_brainscope_rope_patch", False):
        original_init_weights = modeling_utils.PreTrainedModel._init_weights

        def _init_weights_with_remote_rope_compat(self, module, *args, **kwargs):
            if (
                "RotaryEmbedding" in module.__class__.__name__
                and hasattr(module, "original_inv_freq")
                and getattr(module, "rope_type", None) == "default"
                and not hasattr(module, "compute_default_rope_parameters")
            ):
                buffer_value, _ = ROPE_INIT_FUNCTIONS["default"](module.config, device=module.inv_freq.device)
                torch.nn.init.zeros_(module.inv_freq)
                module.inv_freq.copy_(buffer_value)
                torch.nn.init.zeros_(module.original_inv_freq)
                module.original_inv_freq.copy_(buffer_value)
                return
            return original_init_weights(self, module, *args, **kwargs)

        modeling_utils.PreTrainedModel._init_weights = _init_weights_with_remote_rope_compat
        modeling_utils.PreTrainedModel._brainscope_rope_patch = True

    if not getattr(masking_utils.create_causal_mask, "_brainscope_input_embeds_patch", False):
        original_create_causal_mask = masking_utils.create_causal_mask

        def _create_causal_mask_compat(*args, **kwargs):
            if "input_embeds" in kwargs and "inputs_embeds" not in kwargs:
                kwargs["inputs_embeds"] = kwargs.pop("input_embeds")
            kwargs.pop("cache_position", None)
            return original_create_causal_mask(*args, **kwargs)

        _create_causal_mask_compat._brainscope_input_embeds_patch = True
        masking_utils.create_causal_mask = _create_causal_mask_compat


def _as_layer_router_list(router_logits: Any) -> list[torch.Tensor]:
    if router_logits is None:
        raise ValueError("Model output did not contain router logits.")
    if isinstance(router_logits, torch.Tensor):
        return [router_logits]
    if isinstance(router_logits, (tuple, list)):
        tensors = [item for item in router_logits if isinstance(item, torch.Tensor)]
        if tensors:
            return tensors
    raise TypeError(f"Unsupported router logits type: {type(router_logits)!r}")


def _reshape_router_logits(logits: torch.Tensor, batch_size: int, seq_len: int) -> torch.Tensor:
    if logits.ndim == 3:
        return logits
    if logits.ndim == 2 and logits.shape[0] == batch_size * seq_len:
        return logits.reshape(batch_size, seq_len, logits.shape[-1])
    if logits.ndim == 2 and batch_size == 1:
        return logits.reshape(1, logits.shape[0], logits.shape[-1])
    raise ValueError(f"Cannot reshape router logits with shape {tuple(logits.shape)}")


def _router_probs(logits: torch.Tensor, expert_selection_fn: str | None = None) -> torch.Tensor:
    if expert_selection_fn == "sigmoid":
        probs = torch.sigmoid(logits)
        return probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return torch.softmax(logits, dim=-1)


def load_causal_lm(model_id: str, dtype: str = "bfloat16", device_map: str = "auto"):
    is_remote_code_model = _model_uses_remote_code(model_id)
    if is_remote_code_model:
        _patch_transformers_remote_compatibility()
    torch_dtype = getattr(torch, dtype)
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        trust_remote_code=True,
        torch_dtype=torch_dtype,
        device_map=device_map,
    )
    if hasattr(model.config, "output_router_logits"):
        model.config.output_router_logits = True
    _try_set_text_config_router_logits(model.config)
    if is_remote_code_model:
        _patch_remote_output_capture(model)
        _patch_remote_load_balancing_loss(model)
    model.eval()
    return tokenizer, model


def _model_uses_remote_code(model_id: str) -> bool:
    """Detect whether a Hugging Face model uses remote code (e.g., EMO/StdMoE)."""
    from huggingface_hub import list_repo_files
    try:
        files = list_repo_files(model_id)
        return "modeling_emo.py" in files or "modeling_olmoe.py" in files or "modeling_std_moe.py" in files
    except Exception:
        return False


def _try_set_text_config_router_logits(config) -> None:
    try:
        tc = config.get_text_config()
    except Exception:
        tc = getattr(config, "text_config", None)
    if tc is not None and hasattr(tc, "output_router_logits"):
        tc.output_router_logits = True


def _patch_remote_output_capture(model) -> None:
    base_model = getattr(model, "model", None)
    if base_model is None or getattr(base_model, "_output_capturing_hooks_installed", False):
        return
    model_class = base_model.__class__
    if not getattr(model_class, "_can_record_outputs", None):
        return
    if getattr(model_class.forward, "_brainscope_capture_patch", False):
        return
    from transformers.utils.output_capturing import capture_outputs

    wrapped_forward = capture_outputs(model_class.forward)
    wrapped_forward._brainscope_capture_patch = True
    model_class.forward = wrapped_forward


def _patch_remote_load_balancing_loss(model) -> None:
    module = sys.modules.get(model.__class__.__module__)
    if module is None or not hasattr(module, "load_balancing_loss_func_olmoe"):
        return
    original = module.load_balancing_loss_func_olmoe
    if getattr(original, "_brainscope_router_list_patch", False):
        return

    def _load_balancing_loss_compat(gate_logits, *args, **kwargs):
        if isinstance(gate_logits, list):
            gate_logits = tuple(gate_logits)
        loss = original(gate_logits, *args, **kwargs)
        if isinstance(loss, int):
            if isinstance(gate_logits, tuple) and gate_logits and isinstance(gate_logits[0], torch.Tensor):
                return gate_logits[0].new_tensor(float(loss))
            return torch.tensor(float(loss))
        return loss

    _load_balancing_loss_compat._brainscope_router_list_patch = True
    module.load_balancing_loss_func_olmoe = _load_balancing_loss_compat


def extract_text_routing(
    tokenizer,
    model,
    text: str,
    sample_id: str,
    narrative: int,
    situation: int,
    top_k: int | None = None,
    max_length: int | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    encoded = tokenizer(
        text,
        return_tensors="pt",
        return_offsets_mapping=True,
        truncation=max_length is not None,
        max_length=max_length,
        return_token_type_ids=False,
    )
    offsets = encoded.pop("offset_mapping")[0].tolist()
    input_ids = encoded["input_ids"][0].tolist()
    device = next(model.parameters()).device
    model_inputs = {key: value.to(device) for key, value in encoded.items()}

    with torch.inference_mode():
        outputs = model(
            **model_inputs,
            labels=model_inputs["input_ids"],
            output_router_logits=True,
            return_dict=True,
        )

    router_layers = _as_layer_router_list(getattr(outputs, "router_logits", None))
    expert_selection_fn = getattr(getattr(model.config, "text_config", model.config), "expert_selection_fn", None)
    config_top_k = getattr(getattr(model.config, "text_config", model.config), "num_experts_per_tok", None)
    top_k = int(top_k or config_top_k or 8)

    rows = []
    batch_size, seq_len = model_inputs["input_ids"].shape
    tokens = tokenizer.convert_ids_to_tokens(input_ids)
    spans = text_word_spans(text)

    def token_word_index(char_start: int, char_end: int) -> int | None:
        if char_end <= char_start:
            return None
        for span in spans:
            if int(span["char_start"]) <= char_start < int(span["char_end"]):
                return int(span["word_index"])
            if char_start < int(span["char_start"]) and char_end <= int(span["char_end"]):
                return int(span["word_index"])
        return None

    for layer_idx, raw_logits in enumerate(router_layers):
        logits = _reshape_router_logits(raw_logits.detach().float().cpu(), batch_size, seq_len)[0]
        probs = _router_probs(logits, expert_selection_fn=expert_selection_fn)
        values, indices = torch.topk(probs, k=min(top_k, probs.shape[-1]), dim=-1)
        entropy = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1)
        margin = values[:, 0] - values[:, 1] if values.shape[1] > 1 else values[:, 0]
        for token_idx in range(seq_len):
            start, end = offsets[token_idx]
            word_index = token_word_index(int(start), int(end))
            rows.append(
                {
                    "sample_id": sample_id,
                    "narrative": narrative,
                    "situation": situation,
                    "token_index": token_idx,
                    "token_id": input_ids[token_idx],
                    "token_text": tokens[token_idx],
                    "char_start": int(start),
                    "char_end": int(end),
                    "text_word_index": word_index,
                    "layer": layer_idx,
                    "top_expert_ids": indices[token_idx].numpy().astype(np.int16).tolist(),
                    "top_expert_probs": values[token_idx].numpy().astype(np.float32).tolist(),
                    "routing_entropy": float(entropy[token_idx].item()),
                    "routing_margin": float(margin[token_idx].item()),
                }
            )
    metadata = {
        "sample_id": sample_id,
        "n_tokens": seq_len,
        "n_router_layers": len(router_layers),
        "top_k": top_k,
        "model_type": getattr(model.config, "model_type", None),
    }
    return pd.DataFrame(rows), metadata


def extract_manifest_routing(
    manifest_path: str | Path,
    out_dir: str | Path,
    model_id: str,
    limit: int | None = None,
    top_k: int | None = None,
    max_length: int | None = None,
    dtype: str = "bfloat16",
) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer, model = load_causal_lm(model_id, dtype=dtype)
    manifest = pd.read_parquet(manifest_path)
    manifest = manifest[manifest["has_direct_text_file"] & manifest["text"].notna()].copy()
    if limit is not None:
        manifest = manifest.head(limit)

    metadata = {"model_id": model_id, "samples": []}
    for row in tqdm(list(manifest.itertuples()), desc="routing"):
        df, sample_meta = extract_text_routing(
            tokenizer,
            model,
            text=row.text,
            sample_id=row.sample_id,
            narrative=int(row.narrative),
            situation=int(row.situation),
            top_k=top_k,
            max_length=max_length,
        )
        df.to_parquet(out / f"{row.sample_id}.routing.parquet", index=False)
        metadata["samples"].append(sample_meta)
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return out
