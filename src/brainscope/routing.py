from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer
from transformers import AutoConfig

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


def load_causal_lm(model_id: str, dtype: str = "bfloat16", device_map: str = "auto", max_memory: dict | None = None):
    is_remote_code_model = _model_uses_remote_code(model_id)
    if is_remote_code_model:
        _patch_transformers_remote_compatibility()
    torch_dtype = getattr(torch, dtype)
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    architectures = getattr(config, "architectures", []) or []
    auto_cls = (
        AutoModelForImageTextToText
        if any("ConditionalGeneration" in arch for arch in architectures)
        else AutoModelForCausalLM
    )
    model = auto_cls.from_pretrained(
        model_id,
        trust_remote_code=True,
        torch_dtype=torch_dtype,
        device_map=device_map,
        **({"max_memory": max_memory} if max_memory else {}),
    )
    if hasattr(model.config, "output_router_logits"):
        model.config.output_router_logits = True
    _try_set_text_config_router_logits(model.config)
    if is_remote_code_model:
        _patch_remote_output_capture(model)
        _patch_remote_load_balancing_loss(model)
    _install_router_capture_hooks(model)
    model.eval()
    return tokenizer, model


def _install_router_capture_hooks(model) -> None:
    """Capture router logits with forward hooks for architectures whose forward
    does not expose ``output_router_logits`` (Mistral4, Gemma4, GLM-4.7-Flash).

    The captured tensors are stored on the model as
    ``model._brainscope_router_capture = (captured, handles)`` where ``captured``
    holds ``(layer_idx, logits_tensor)`` pairs in forward order.
    """
    captured: list[tuple[int, torch.Tensor]] = []
    handles: list[Any] = []

    def make_hook(layer_idx: int):
        def forward_hook(module, args, output):
            del module, args
            tensor = output[0] if isinstance(output, (tuple, list)) else output
            if tensor is not None:
                captured.append((layer_idx, tensor.detach().float().cpu()))
        return forward_hook

    model_type = getattr(model.config, "model_type", "")
    if model_type in ("mistral4", "glm4_moe_lite"):
        text_model = model.model
        hook_kind = "gate"
    elif model_type == "mistral3":
        text_model = model.model.language_model
        hook_kind = "gate"
    elif "gemma4" in model_type:
        text_model = model.model.language_model
        hook_kind = "proj"
    else:
        text_model = None
        hook_kind = None

    if text_model is not None:
        for idx, layer in enumerate(text_model.layers):
            if hook_kind == "gate":
                mlp = getattr(layer, "mlp", None)
                if mlp is not None and hasattr(mlp, "gate"):
                    handles.append(mlp.gate.register_forward_hook(make_hook(idx)))
            elif hook_kind == "proj":
                router = getattr(layer, "router", None)
                if router is not None and hasattr(router, "proj"):
                    handles.append(router.proj.register_forward_hook(make_hook(idx)))

    if captured or handles:
        setattr(model, "_brainscope_router_capture", (captured, handles))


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
    extra_meta: dict | None = None,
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

    capture_state = getattr(model, "_brainscope_router_capture", None)
    # REVIEW POINT (Zi, 2026-10-06): forward through the transformer trunk
    # (model.model) instead of the CausalLM wrapper. The wrapper always
    # runs lm_head over the full sequence and upcasts logits to fp32
    # (~2.1 GB at a 201k vocab x 2.6k tokens), which OOMed the
    # single-GPU gpt-oss-20b benchmark run after 42 units. Routing
    # capture lives in the decoder layers, so skipping lm_head and the
    # loss loses nothing. use_cache=False avoids KV-cache memory.
    base_model = getattr(model, "model", model)
    if capture_state is not None:
        captured, _handles = capture_state
        captured.clear()
        with torch.inference_mode():
            base_model(
                **model_inputs,
                use_cache=False,
                return_dict=True,
            )
        router_layers = _as_layer_router_list(
            [tensor for _, tensor in sorted(captured, key=lambda item: item[0])]
        )
    else:
        with torch.inference_mode():
            outputs = base_model(
                **model_inputs,
                use_cache=False,
                output_router_logits=True,
                return_dict=True,
            )
        router_layers = _as_layer_router_list(getattr(outputs, "router_logits", None))

    text_config = getattr(model.config, "text_config", model.config)
    expert_selection_fn = getattr(text_config, "expert_selection_fn", None)
    config_top_k = getattr(text_config, "num_experts_per_tok", None) or getattr(text_config, "top_k_experts", None)
    top_k = int(top_k or config_top_k or 8)

    extra_meta = extra_meta or {}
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
            row = {
                "sample_id": sample_id,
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
            row.update(extra_meta)
            rows.append(row)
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
    """Extract token-level MoE routing for Miao2025 direct-text situations (legacy).

    This function remains for backward compatibility. It filters the manifest
    for ``has_direct_text_file`` and passes ``narrative``, ``situation`` as
    extra_meta so downstream code expecting those columns continues to work.
    """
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
            extra_meta={"narrative": int(row.narrative), "situation": int(row.situation)},
            top_k=top_k,
            max_length=max_length,
        )
        df.to_parquet(out / f"{row.sample_id}.routing.parquet", index=False)
        metadata["samples"].append(sample_meta)
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return out


def extract_routing_from_manifest(
    manifest_path: str | Path,
    out_dir: str | Path,
    model_id: str,
    id_column: str = "sample_id",
    text_column: str = "text",
    extra_meta_columns: list[str] | None = None,
    limit: int | None = None,
    top_k: int | None = None,
    max_length: int | None = None,
    dtype: str = "bfloat16",
    device_map: str = "auto",
) -> Path:
    """Generic single-GPU token-level MoE routing extraction from a manifest.

    Reads a parquet manifest containing text samples, extracts per-token MoE
    routing for each, and writes one parquet per sample to ``out_dir``.
    Existing files (keyed by ``id_column``) are skipped, making re-runs safe.

    Parameters
    ----------
    manifest_path : path
        Parquet manifest. Must contain at least ``id_column`` and ``text_column``.
    out_dir : path
        Output directory for ``{id}.routing.parquet`` files.
    model_id : str
        Hugging Face model id.
    id_column : str
        Column used as unique sample identifier (default ``"sample_id"``).
    text_column : str
        Column containing the input text.
    extra_meta_columns : list[str] | None
        Additional columns to store in each routing row (e.g. ``["source"]``).
    limit, top_k, max_length, dtype, device_map
        Forwarded to model loading / routing extraction.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer, model = load_causal_lm(model_id, dtype=dtype, device_map=device_map)
    manifest = pd.read_parquet(manifest_path)
    manifest = manifest[manifest[text_column].notna()].copy()
    if limit is not None:
        manifest = manifest.head(limit)

    n_done = 0
    n_skip = 0
    for row in tqdm(list(manifest.itertuples()), desc="routing"):
        unit_id = str(getattr(row, id_column))
        out_file = out / f"{unit_id}.routing.parquet"
        if out_file.exists():
            n_skip += 1
            continue

        text = getattr(row, text_column)
        extra_meta = {}
        if extra_meta_columns:
            for col in extra_meta_columns:
                val = getattr(row, col, None)
                if val is not None and (not isinstance(val, float) or not pd.isna(val)):
                    extra_meta[col] = val

        df, _sample_meta = extract_text_routing(
            tokenizer,
            model,
            text=text,
            sample_id=unit_id,
            extra_meta=extra_meta,
            top_k=top_k,
            max_length=max_length,
        )
        df.to_parquet(out_file, index=False)
        n_done += 1

    if n_skip:
        print(f"Skipped {n_skip} existing routing files.")
    print(f"Extracted routing for {n_done} units → {out}")
    return out


def _routing_worker(
    gpu_ids_str: str,
    manifest_chunk_json: str,
    out_dir: str,
    model_id: str,
    id_column: str,
    text_column: str,
    extra_meta_columns: list[str] | None,
    top_k: int | None,
    max_length: int | None,
    dtype: str,
) -> tuple[int, int]:
    """Multi-GPU worker entry point (spawned in a fresh process).

    Must be defined at module level for ``multiprocessing`` pickleability.
    Sets ``CUDA_VISIBLE_DEVICES`` *before* any torch import.
    """
    import os as _os
    _os.environ["CUDA_VISIBLE_DEVICES"] = gpu_ids_str
    _os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    import json as _json
    from pathlib import Path as _Path

    import pandas as _pd

    # Only import torch-dependent code after CUDA_VISIBLE_DEVICES is set
    from brainscope.routing import load_causal_lm as _load_causal_lm
    from brainscope.routing import extract_text_routing as _extract_text_routing

    manifest_chunk = _pd.read_json(manifest_chunk_json, orient="records")
    tokenizer, model = _load_causal_lm(model_id, dtype=dtype, device_map="auto")

    out = _Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    n_done = 0
    n_skip = 0
    for row in manifest_chunk.itertuples():
        unit_id = str(getattr(row, id_column))
        out_file = out / f"{unit_id}.routing.parquet"
        if out_file.exists():
            n_skip += 1
            continue

        text = getattr(row, text_column)
        if _pd.isna(text) or not text:
            continue

        extra_meta = {}
        if extra_meta_columns:
            for col in extra_meta_columns:
                val = getattr(row, col, None)
                if val is not None and (not isinstance(val, float) or not _pd.isna(val)):
                    extra_meta[col] = val

        try:
            df, _meta = _extract_text_routing(
                tokenizer,
                model,
                text=text,
                sample_id=unit_id,
                extra_meta=extra_meta,
                top_k=top_k,
                max_length=max_length,
            )
            df.to_parquet(out_file, index=False)
            n_done += 1
        except Exception as exc:
            print(f"[GPU {gpu_ids_str}] ERROR on {unit_id}: {exc}", flush=True)
        finally:
            # Help PyTorch release fragmented memory between units
            import torch as _torch
            _torch.cuda.empty_cache()

    print(f"[GPU {gpu_ids_str}] Done: {n_done} units, Skipped: {n_skip} units", flush=True)
    return n_done, n_skip


def extract_routing_multi_gpu(
    manifest_path: str | Path,
    out_dir: str | Path,
    model_id: str,
    gpu_ids: list[int],
    gpus_per_instance: int = 2,
    id_column: str = "sample_id",
    text_column: str = "text",
    extra_meta_columns: list[str] | None = None,
    limit: int | None = None,
    top_k: int | None = None,
    max_length: int | None = None,
    dtype: str = "bfloat16",
) -> Path:
    """Multi-GPU token-level MoE routing extraction.

    Splits the manifest into chunks, spawns one process per GPU group, and
    writes per-sample routing parquet files to ``out_dir``. Existing files are
    skipped so that the extraction is safe to resume.

    Parameters
    ----------
    gpu_ids : list[int]
        Ordered GPU device ids, e.g. ``[2, 3, 4, 5, 6, 7]``.
    gpus_per_instance : int
        Number of GPUs to allocate per model instance (default 2).
    All other parameters are forwarded to :func:`extract_routing_from_manifest`.
    """
    import multiprocessing as _mp
    import tempfile as _tempfile
    import numpy as np

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_parquet(manifest_path)
    manifest = manifest[manifest[text_column].notna()].copy()
    if limit is not None:
        manifest = manifest.head(limit)

    # Build GPU groups
    gpu_pairs = []
    for i in range(0, len(gpu_ids), gpus_per_instance):
        pair = gpu_ids[i : i + gpus_per_instance]
        if len(pair) == gpus_per_instance:
            gpu_pairs.append(pair)

    if not gpu_pairs:
        raise ValueError(
            f"Cannot form GPU groups from {gpu_ids} with {gpus_per_instance} GPU(s) per instance"
        )

    # Split manifest (preserve DataFrame type by splitting indices)
    indices = np.array_split(np.arange(len(manifest)), len(gpu_pairs))
    chunks = [manifest.iloc[idx] for idx in indices]

    # Serialise chunks to temp JSON (more reliable than pickle for spawn)
    temp_files = []
    for i, chunk in enumerate(chunks):
        tmp = _tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w")
        chunk.to_json(tmp.name, orient="records")
        temp_files.append(tmp.name)

    # Spawn workers
    processes = []
    for i, (gpu_pair, tmp_file) in enumerate(zip(gpu_pairs, temp_files)):
        gpu_str = ",".join(str(g) for g in gpu_pair)
        p = _mp.Process(
            target=_routing_worker,
            args=(
                gpu_str,
                tmp_file,
                str(out),
                model_id,
                id_column,
                text_column,
                extra_meta_columns,
                top_k,
                max_length,
                dtype,
            ),
            name=f"routing-worker-{i}",
        )
        p.start()
        processes.append(p)
        print(f"Started worker {i}: GPUs {gpu_str}, {len(chunks[i])} units")

    # Wait for completion
    for p in processes:
        p.join()

    # Cleanup temp files
    for tmp in temp_files:
        Path(tmp).unlink(missing_ok=True)

    n_outputs = len(list(out.glob("*.routing.parquet")))
    print(f"\nTotal routing files: {n_outputs}")
    return out
