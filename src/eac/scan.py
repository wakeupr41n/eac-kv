#!/usr/bin/env python3
"""Generate Edit-Aligned Capacity Curve rows on HuggingFace causal LMs."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

try:
    from eac.edits import fit_activation_low_rank_bases, fit_output_affine_healing_for_edits, patched_policy_layers
    from eac.measure import (
        DEFAULT_TEXTS,
        MODEL_REGISTRY,
        centered_linear_cka,
        evaluate_model,
        get_attention_module,
        infer_model_info,
        load_hf_model,
        masked_lm_labels,
        parse_layer_spec,
    )
    from eac.capacity import compute_layer_need, unique_edit_configs
except ImportError:  # pragma: no cover
    from eac.edits import fit_activation_low_rank_bases, fit_output_affine_healing_for_edits, patched_policy_layers
    from eac.measure import (
        DEFAULT_TEXTS,
        MODEL_REGISTRY,
        centered_linear_cka,
        evaluate_model,
        get_attention_module,
        infer_model_info,
        load_hf_model,
        masked_lm_labels,
        parse_layer_spec,
    )
    from eac.capacity import compute_layer_need, unique_edit_configs


RESULT_DIR = os.environ.get("RESULT_DIR", "./results")


def dtype_bytes(model) -> int:
    try:
        return int(next(model.parameters()).element_size())
    except StopIteration:  # pragma: no cover
        return 4


def model_device_counts(model) -> dict[str, int]:
    counts: dict[str, int] = {}
    for param in model.parameters():
        device = str(param.device)
        counts[device] = counts.get(device, 0) + int(param.numel())
    return counts


def token_mean_kl(clean_logits: torch.Tensor, edited_logits: torch.Tensor, attention_mask: torch.Tensor) -> float:
    """Mean KL(clean || edited) over next-token prediction positions."""

    clean = clean_logits[:, :-1].float()
    edited = edited_logits[:, :-1].float()
    mask = attention_mask[:, 1:].to(clean.device).bool()
    clean_logp = F.log_softmax(clean, dim=-1)
    edited_logp = F.log_softmax(edited, dim=-1)
    kl = (clean_logp.exp() * (clean_logp - edited_logp)).sum(dim=-1)
    if int(mask.sum().detach().cpu()) == 0:
        return 0.0
    return float(kl[mask].mean().detach().float().cpu())


def token_kl_sum(
    clean_logits: torch.Tensor,
    edited_logits: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    token_chunk_size: int | None = None,
) -> tuple[float, int]:
    """Return summed KL and token count for streaming evaluation.

    The straightforward full-vocabulary log-softmax can exceed 48GB on 14B
    models. Chunk only masked prediction positions; this preserves the exact KL
    while bounding the temporary float32 tensors.
    """

    if token_chunk_size is None:
        token_chunk_size = int(os.environ.get("KV_CAPACITY_KL_TOKEN_CHUNK", "256"))
    token_chunk_size = max(1, int(token_chunk_size))

    clean = clean_logits[:, :-1]
    edited = edited_logits[:, :-1]
    mask = attention_mask[:, 1:].bool().reshape(-1).detach().cpu()
    token_indices_cpu = mask.nonzero(as_tuple=False).flatten()
    count = int(token_indices_cpu.numel())
    if count == 0:
        return 0.0, 0

    clean_flat = clean.reshape(-1, clean.shape[-1])
    edited_flat = edited.reshape(-1, edited.shape[-1])
    device = edited_logits.device
    kl_sum = 0.0
    for start in range(0, count, token_chunk_size):
        idx_cpu = token_indices_cpu[start:start + token_chunk_size]
        idx_device = idx_cpu.to(device=device, non_blocking=True)
        clean_chunk = clean_flat.index_select(0, idx_cpu).to(device=device, dtype=torch.float32, non_blocking=True)
        edited_chunk = edited_flat.index_select(0, idx_device).float()
        clean_logp = F.log_softmax(clean_chunk, dim=-1)
        edited_logp = F.log_softmax(edited_chunk, dim=-1)
        kl_sum += float((clean_logp.exp() * (clean_logp - edited_logp)).sum().detach().float().cpu())
        del idx_device, clean_chunk, edited_chunk, clean_logp, edited_logp
    return kl_sum, count


def iter_text_batches(texts: list[str], batch_size: int | None):
    size = len(texts) if not batch_size or batch_size <= 0 else max(1, int(batch_size))
    for start in range(0, len(texts), size):
        yield texts[start:start + size]


def _pool_hidden_tensor(hidden: torch.Tensor, mask: torch.Tensor, pooling: str) -> torch.Tensor:
    if pooling == "mean":
        weights = mask.unsqueeze(-1).to(hidden.dtype)
        return (hidden * weights).sum(dim=1) / (weights.sum(dim=1) + 1e-8)
    if pooling == "last":
        idx = mask.sum(dim=1).clamp(min=1).long() - 1
        return hidden[torch.arange(hidden.shape[0], device=hidden.device), idx]
    raise ValueError(f"unknown pooling: {pooling}")


@torch.no_grad()
def evaluate_model_reps_batched(
    model,
    tokenizer,
    texts: list[str],
    *,
    max_length: int,
    pooling: str,
    eval_batch_size: int | None,
    n_layers: int,
) -> tuple[np.ndarray, float, float]:
    """Return layer representations with bounded activation/logit memory."""

    model.eval()
    rep_batches = []
    weighted_loss = 0.0
    total_tokens = 0
    for batch_texts in iter_text_batches(texts, eval_batch_size):
        inputs = tokenizer(batch_texts, return_tensors="pt", truncation=True, max_length=max_length, padding=True)
        inputs = {key: value.to(model.device) for key, value in inputs.items()}
        labels = masked_lm_labels(inputs["input_ids"], inputs["attention_mask"])
        outputs = model(**inputs, labels=labels, output_hidden_states=True, use_cache=False)
        token_count = int(inputs["attention_mask"][:, 1:].sum().detach().cpu())
        weighted_loss += float(outputs.loss.detach().float().cpu()) * max(token_count, 1)
        total_tokens += max(token_count, 1)
        layer_states = list(outputs.hidden_states)[1:1 + n_layers]
        pooled = [
            _pool_hidden_tensor(hidden, inputs["attention_mask"], pooling).detach().float().cpu().numpy()
            for hidden in layer_states
        ]
        rep_batches.append(np.stack(pooled, axis=1))
        del outputs, inputs, labels, layer_states, pooled
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    reps = np.concatenate(rep_batches, axis=0) if rep_batches else np.zeros((0, n_layers, 0), dtype=np.float32)
    loss = float(weighted_loss / max(total_tokens, 1))
    return reps, loss, float(np.exp(loss))


@torch.no_grad()
def evaluate_logits_loss(model, tokenizer, texts: list[str], *, max_length: int) -> tuple[torch.Tensor, float, torch.Tensor]:
    model.eval()
    inputs = tokenizer(texts, return_tensors="pt", truncation=True, max_length=max_length, padding=True)
    inputs = {key: value.to(model.device) for key, value in inputs.items()}
    labels = masked_lm_labels(inputs["input_ids"], inputs["attention_mask"])
    outputs = model(**inputs, labels=labels, use_cache=False)
    return outputs.logits.detach(), float(outputs.loss.detach().float().cpu()), inputs["attention_mask"]


@torch.no_grad()
def evaluate_loss_batched(
    model,
    tokenizer,
    texts: list[str],
    *,
    max_length: int,
    eval_batch_size: int | None,
) -> tuple[float, float]:
    """Evaluate causal-LM loss without retaining hidden states or large logits."""

    model.eval()
    weighted_loss = 0.0
    total_tokens = 0
    for batch_texts in iter_text_batches(texts, eval_batch_size):
        inputs = tokenizer(batch_texts, return_tensors="pt", truncation=True, max_length=max_length, padding=True)
        inputs = {key: value.to(model.device) for key, value in inputs.items()}
        labels = masked_lm_labels(inputs["input_ids"], inputs["attention_mask"])
        outputs = model(**inputs, labels=labels, use_cache=False)
        token_count = int(inputs["attention_mask"][:, 1:].sum().detach().cpu())
        weighted_loss += float(outputs.loss.detach().float().cpu()) * max(token_count, 1)
        total_tokens += max(token_count, 1)
        del outputs, inputs, labels
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    loss = float(weighted_loss / max(total_tokens, 1))
    return loss, float(np.exp(loss))


@torch.no_grad()
def build_clean_logit_batches(
    model,
    tokenizer,
    texts: list[str],
    *,
    max_length: int,
    eval_batch_size: int | None,
) -> tuple[list[dict[str, Any]], float]:
    """Cache clean logits on CPU in small batches for memory-safe KL scans."""

    model.eval()
    batches: list[dict[str, Any]] = []
    weighted_loss = 0.0
    total_tokens = 0
    for batch_texts in iter_text_batches(texts, eval_batch_size):
        inputs_cpu = tokenizer(batch_texts, return_tensors="pt", truncation=True, max_length=max_length, padding=True)
        inputs = {key: value.to(model.device) for key, value in inputs_cpu.items()}
        labels = masked_lm_labels(inputs["input_ids"], inputs["attention_mask"])
        outputs = model(**inputs, labels=labels, use_cache=False)
        token_count = int(inputs["attention_mask"][:, 1:].sum().detach().cpu())
        weighted_loss += float(outputs.loss.detach().float().cpu()) * max(token_count, 1)
        total_tokens += max(token_count, 1)
        batches.append({
            "input_ids": inputs_cpu["input_ids"].detach().cpu(),
            "attention_mask": inputs_cpu["attention_mask"].detach().cpu(),
            "clean_logits": outputs.logits.detach().cpu(),
            "token_count": token_count,
        })
        del outputs, inputs, labels
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return batches, float(weighted_loss / max(total_tokens, 1))


@torch.no_grad()
def evaluate_against_clean_batches(model, clean_batches: list[dict[str, Any]]) -> tuple[float, float]:
    """Evaluate edited model loss and KL against cached clean logits."""

    model.eval()
    weighted_loss = 0.0
    total_tokens = 0
    kl_sum = 0.0
    kl_tokens = 0
    for batch in clean_batches:
        inputs = {
            "input_ids": batch["input_ids"].to(model.device),
            "attention_mask": batch["attention_mask"].to(model.device),
        }
        labels = masked_lm_labels(inputs["input_ids"], inputs["attention_mask"])
        outputs = model(**inputs, labels=labels, use_cache=False)
        token_count = int(batch.get("token_count", 0))
        weighted_loss += float(outputs.loss.detach().float().cpu()) * max(token_count, 1)
        total_tokens += max(token_count, 1)
        batch_kl, batch_kl_tokens = token_kl_sum(batch["clean_logits"], outputs.logits.detach(), inputs["attention_mask"])
        kl_sum += batch_kl
        kl_tokens += batch_kl_tokens
        del outputs, inputs, labels
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return float(weighted_loss / max(total_tokens, 1)), float(kl_sum / max(kl_tokens, 1))


def effective_rank(values: np.ndarray) -> float:
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2 or min(matrix.shape) == 0:
        return 0.0
    matrix = matrix - matrix.mean(axis=0, keepdims=True)
    singular = np.linalg.svd(matrix, compute_uv=False)
    singular = singular[singular > 1e-12]
    if len(singular) == 0:
        return 0.0
    probs = singular / singular.sum()
    return float(np.exp(-(probs * np.log(probs + 1e-12)).sum()))


def kv_projection_weight_matrices(attn, info=None) -> tuple[torch.Tensor, torch.Tensor]:
    if hasattr(attn, "k_proj") and hasattr(attn, "v_proj"):
        return attn.k_proj.weight.detach().float(), attn.v_proj.weight.detach().float()
    if hasattr(attn, "query_key_value"):
        if info is None:
            raise ValueError("fused query_key_value attention requires model info for KV weight extraction")
        qkv = attn.query_key_value.weight.detach().float()
        qkv = qkv.view(info.n_heads, 3 * info.head_dim, -1)
        k_weight = qkv[:, info.head_dim: 2 * info.head_dim, :].reshape(info.n_heads * info.head_dim, -1)
        v_weight = qkv[:, 2 * info.head_dim: 3 * info.head_dim, :].reshape(info.n_heads * info.head_dim, -1)
        return k_weight, v_weight
    raise ValueError(f"unsupported attention projection layout for KV weights: {attn.__class__.__name__}")


def weight_svd_error(attn, *, rank: int | None, info=None) -> float:
    cache = getattr(attn, "_kv_capacity_weight_svd_error_cache", None)
    if cache is None:
        cache = {}
        setattr(attn, "_kv_capacity_weight_svd_error_cache", cache)
    cache_key = None if rank is None else int(rank)
    if "singular_values" not in cache:
        k_weight, v_weight = kv_projection_weight_matrices(attn, info=info)
        k_weight = k_weight.cpu()
        v_weight = v_weight.cpu()
        matrix = torch.cat([k_weight, v_weight], dim=0)
        cache["singular_values"] = torch.linalg.svdvals(matrix)
    singular = cache["singular_values"]
    full_rank = int(singular.numel())
    if rank is None:
        rank = max(1, full_rank // 2)
    rank = max(1, min(int(rank), full_rank))
    cache_key = int(rank)
    if cache_key in cache:
        return float(cache[cache_key])
    total = torch.sum(singular.pow(2)).item()
    tail = torch.sum(singular[rank:].pow(2)).item()
    value = float(tail / (total + 1e-12))
    cache[cache_key] = value
    return value


def layer_baseline_scores(
    model,
    info,
    clean_reps: np.ndarray,
    *,
    layer: int,
    rank: int | None,
    sn_by_layer: dict[int, float],
    include_svd_baseline: bool = False,
) -> dict:
    attn = get_attention_module(model, info, layer)
    rep = clean_reps[:, layer, :]
    activation_rank = effective_rank(rep)
    rep_var = float(np.var(rep))
    k_weight, v_weight = kv_projection_weight_matrices(attn, info=info)
    k_norm = float(k_weight.norm().cpu())
    v_norm = float(v_weight.norm().cpu())
    # This is a cheap calibration-set proxy; full attention entropy can be added
    # as a slower baseline without changing the result schema.
    entropy_proxy = float(np.log1p(activation_rank) / max(np.log1p(rep.shape[-1]), 1e-12))
    return {
        "sn_sym": float(sn_by_layer.get(layer, np.nan)),
        "activation_covariance": rep_var,
        "activation_effective_rank": activation_rank,
        "svd_error": weight_svd_error(attn, rank=rank, info=info) if include_svd_baseline else None,
        "attention_entropy": entropy_proxy,
        "head_norm": float((k_norm + v_norm) / 2.0),
        "sota_heuristic_score": entropy_proxy,
        "centered_cka_self": centered_linear_cka(rep, rep),
    }


def load_sn_scores(sn_json: str | None) -> dict[int, float]:
    if not sn_json:
        return {}
    with open(sn_json) as f:
        payload = json.load(f)
    scores: dict[int, list[float]] = {}
    for row in payload.get("rows", []):
        if "layer" in row and "sn_diff" in row:
            scores.setdefault(int(row["layer"]), []).append(float(row["sn_diff"]))
    return {layer: float(np.mean(values)) for layer, values in scores.items()}


def base_kv_bytes_for_inputs(*, n_examples: int, max_length: int, n_kv_heads: int, head_dim: int, bytes_per_value: int) -> float:
    return float(n_examples * max_length * n_kv_heads * head_dim * 2 * bytes_per_value)


def split_calibration_heldout_texts(texts: list[str], *, max_examples: int, heldout_examples: int) -> tuple[list[str], list[str]]:
    """Split texts without silently reusing calibration examples as heldout."""

    if max_examples <= 0:
        raise ValueError("max_examples must be positive")
    if heldout_examples < 0:
        raise ValueError("heldout_examples must be non-negative")
    calibration = list(texts)[:max_examples]
    heldout = list(texts)[max_examples:max_examples + heldout_examples]
    if heldout_examples > 0 and len(heldout) < heldout_examples:
        raise ValueError(
            f"requested {heldout_examples} heldout examples after {max_examples} calibration examples, "
            f"but only {len(heldout)} are available"
        )
    return calibration, heldout


def load_texts_from_file(path: str, *, text_column: str = "text", max_texts: int | None = None, min_chars: int = 1) -> list[str]:
    """Load plain-text prompts from txt/jsonl/parquet files."""

    suffix = Path(path).suffix.lower()
    texts: list[str] = []
    if suffix in {".txt", ".text"}:
        with open(path, encoding="utf-8") as f:
            for line in f:
                text = line.strip()
                if len(text) >= min_chars:
                    texts.append(text)
                    if max_texts is not None and len(texts) >= max_texts:
                        break
    elif suffix == ".jsonl":
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                record = json.loads(line)
                text = str(record.get(text_column, "")).strip()
                if len(text) >= min_chars:
                    texts.append(text)
                    if max_texts is not None and len(texts) >= max_texts:
                        break
    elif suffix == ".parquet":
        try:
            import pandas as pd
        except Exception as exc:  # pragma: no cover - depends on optional env
            raise RuntimeError("parquet text loading requires pandas/pyarrow") from exc
        frame = pd.read_parquet(path, columns=[text_column])
        for value in frame[text_column].tolist():
            text = str(value).strip()
            if len(text) >= min_chars:
                texts.append(text)
                if max_texts is not None and len(texts) >= max_texts:
                    break
    else:
        raise ValueError(f"unsupported text file extension: {suffix or '<none>'}")
    if not texts:
        raise ValueError(f"no usable texts loaded from {path}")
    return texts


def _progress(enabled: bool, event: str, **fields: Any) -> None:
    if not enabled:
        return
    payload = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "event": event,
        **fields,
    }
    print(json.dumps(payload, ensure_ascii=False), file=sys.stderr, flush=True)


def _append_jsonl(path: str | None, row: dict[str, Any]) -> None:
    if not path:
        return
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _resume_float(value: Any) -> float | None:
    if value is None:
        return None
    return round(float(value), 12)


def _resume_int(value: Any) -> int | None:
    if value is None:
        return None
    return int(value)


def _scan_resume_key(
    *,
    model_key: Any,
    dataset: Any,
    edit_family: Any,
    max_length: Any,
    layer: Any,
    edit_mode: Any,
    edit_target: Any,
    factor: Any,
    rank: Any,
    quant_bits: Any,
    budget: Any,
    actual_budget: Any,
    saved_fraction: Any,
    rank_basis_source: Any,
    output_healing: Any,
) -> tuple[Any, ...]:
    return (
        str(model_key),
        str(dataset),
        str(edit_family),
        int(max_length),
        int(layer),
        str(edit_mode),
        str(edit_target or "kv"),
        int(factor or 1),
        _resume_int(rank),
        _resume_int(quant_bits),
        _resume_float(budget),
        _resume_float(actual_budget),
        _resume_float(saved_fraction),
        str(rank_basis_source or "none"),
        str(output_healing or "none"),
    )


def _row_resume_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return _scan_resume_key(
        model_key=row.get("model_key"),
        dataset=row.get("dataset"),
        edit_family=row.get("edit_family"),
        max_length=row.get("max_length"),
        layer=row.get("layer"),
        edit_mode=row.get("edit_mode"),
        edit_target=row.get("edit_target"),
        factor=row.get("factor"),
        rank=row.get("rank"),
        quant_bits=row.get("quant_bits"),
        budget=row.get("budget"),
        actual_budget=row.get("actual_budget"),
        saved_fraction=row.get("saved_fraction"),
        rank_basis_source=row.get("rank_basis_source"),
        output_healing=row.get("output_healing"),
    )


def _load_completed_partial_rows(path: str | None) -> dict[tuple[Any, ...], dict[str, Any]]:
    if not path:
        return {}
    partial = Path(path)
    if not partial.exists():
        return {}
    completed: dict[tuple[Any, ...], dict[str, Any]] = {}
    for line in partial.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            completed[_row_resume_key(row)] = row
        except (json.JSONDecodeError, TypeError, KeyError, ValueError):
            # Keep resumption robust to a truncated final line from a killed job.
            continue
    return completed


def _planned_resume_key(
    *,
    model_key: str,
    dataset: str,
    edit_family: str,
    max_length: int,
    layer: int,
    edit_target: str,
    config,
    rank_basis_source: str,
    output_healing: str | None,
) -> tuple[Any, ...]:
    return _scan_resume_key(
        model_key=model_key,
        dataset=dataset,
        edit_family=edit_family,
        max_length=max_length,
        layer=layer,
        edit_mode=config.edit_mode,
        edit_target=edit_target,
        factor=config.factor,
        rank=config.rank,
        quant_bits=config.quant_bits,
        budget=config.requested_budget,
        actual_budget=config.actual_budget,
        saved_fraction=config.saved_fraction,
        rank_basis_source=rank_basis_source if config.edit_mode in {"low_rank", "rank_convert"} else None,
        output_healing=output_healing or "none",
    )


def _scan_healing_edits(*, selected_layers: list[int], configs, rank_basis_source: str) -> list[dict[str, Any]]:
    edits: list[dict[str, Any]] = []
    for layer in selected_layers:
        for config in configs:
            if config.saved_fraction <= 1e-12:
                continue
            edits.append({
                "layer": int(layer),
                "edit_mode": config.edit_mode,
                "factor": config.factor,
                "rank": config.rank,
                "quant_bits": config.quant_bits,
                "rank_basis_source": rank_basis_source if config.edit_mode in {"low_rank", "rank_convert"} else None,
            })
    return edits


def run_kv_capacity_scan_hf(
    *,
    model_key: str,
    edit_family: str,
    budgets: str,
    layers: str = "all",
    dataset: str = "prompt_smoke",
    texts: list[str] | None = None,
    text_file: str | None = None,
    text_column: str = "text",
    min_text_chars: int = 1,
    sn_json: str | None = None,
    edit_target: str = "kv",
    max_examples: int = 8,
    heldout_examples: int = 0,
    max_length: int = 128,
    pooling: str = "mean",
    dtype: str = "auto",
    device_map: str | None = None,
    include_svd_baseline: bool = False,
    rank_basis_source: str = "weight_svd",
    output_healing: str | None = None,
    healing_ridge: float = 1e-4,
    healing_low_rank: int = 64,
    eval_batch_size: int | None = None,
    progress: bool = False,
    partial_rows_jsonl: str | None = None,
) -> dict:
    _progress(
        progress,
        "scan_start",
        model_key=model_key,
        edit_family=edit_family,
        budgets=budgets,
        layers=layers,
        dataset=dataset,
        max_examples=int(max_examples),
        heldout_examples=int(heldout_examples),
        max_length=int(max_length),
        rank_basis_source=rank_basis_source,
        output_healing=output_healing or "none",
        partial_rows_jsonl=partial_rows_jsonl,
    )
    if text_file:
        needed = max_examples + heldout_examples
        all_texts = load_texts_from_file(
            text_file,
            text_column=text_column,
            max_texts=needed if needed > 0 else None,
            min_chars=min_text_chars,
        )
    else:
        all_texts = list(texts or DEFAULT_TEXTS)
    texts, heldout_texts = split_calibration_heldout_texts(
        all_texts,
        max_examples=max_examples,
        heldout_examples=heldout_examples,
    )
    _progress(progress, "texts_loaded", n_calibration=len(texts), n_heldout=len(heldout_texts), text_file=text_file)
    _progress(progress, "model_load_start", model_key=model_key, dtype=dtype, device_map=device_map or os.environ.get("KV_CAPACITY_DEVICE_MAP") or "auto")
    model, tokenizer, registry = load_hf_model(model_key, dtype=dtype, device_map=device_map)
    info = infer_model_info(model)
    device_counts = model_device_counts(model)
    selected_layers = parse_layer_spec(layers, n_layers=info.n_layers)
    configs = unique_edit_configs(edit_family, budgets, n_kv_heads=info.n_kv_heads, head_dim=info.head_dim)
    _progress(
        progress,
        "model_load_done",
        model_id=registry["id"],
        n_layers=info.n_layers,
        n_heads=info.n_heads,
        n_kv_heads=info.n_kv_heads,
        n_selected_layers=len(selected_layers),
        n_configs=len(configs),
        device_counts=device_counts,
    )
    rank_basis_fit = None
    if edit_family in {"rank-compress", "rank-convert"} and rank_basis_source in {"activation_pca", "activation_pca_mean"}:
        rank_basis_fit = fit_activation_low_rank_bases(
            model,
            tokenizer,
            info,
            texts,
            layers=selected_layers,
            edit_target=edit_target,
            max_length=max_length,
            eval_batch_size=eval_batch_size,
            progress_callback=(lambda event, **fields: _progress(progress, event, **fields)),
        )
    output_healing_fit = None
    if output_healing and output_healing != "none":
        healing_edits = _scan_healing_edits(selected_layers=selected_layers, configs=configs, rank_basis_source=rank_basis_source)
        output_healing_fit = fit_output_affine_healing_for_edits(
            model,
            tokenizer,
            info,
            texts,
            healing_edits,
            edit_target=edit_target,
            max_length=max_length,
            eval_batch_size=eval_batch_size,
            rank_basis_source=rank_basis_source,
            source=output_healing,
            ridge=float(healing_ridge),
            low_rank_residual_rank=int(healing_low_rank),
            progress_callback=(lambda event, **fields: _progress(progress, event, **fields)),
        )
    _progress(progress, "clean_reps_start")
    clean_reps, clean_loss, clean_ppl = evaluate_model_reps_batched(
        model,
        tokenizer,
        texts,
        max_length=max_length,
        pooling=pooling,
        eval_batch_size=eval_batch_size,
        n_layers=info.n_layers,
    )
    _progress(progress, "clean_reps_done", clean_loss=float(clean_loss), clean_ppl=float(clean_ppl))
    _progress(progress, "clean_logits_start", split="calibration")
    clean_batches, clean_loss_for_kl = build_clean_logit_batches(
        model,
        tokenizer,
        texts,
        max_length=max_length,
        eval_batch_size=eval_batch_size,
    )
    clean_loss = float(clean_loss_for_kl)
    clean_ppl = float(np.exp(clean_loss))
    heldout_clean_batches = None
    heldout_clean_loss = None
    if heldout_texts:
        _progress(progress, "clean_logits_start", split="heldout")
        heldout_clean_batches, heldout_clean_loss = build_clean_logit_batches(
            model,
            tokenizer,
            heldout_texts,
            max_length=max_length,
            eval_batch_size=eval_batch_size,
        )
    _progress(progress, "clean_logits_done", clean_loss=clean_loss, heldout_clean_loss=heldout_clean_loss)
    base_kv_bytes = base_kv_bytes_for_inputs(
        n_examples=len(texts),
        max_length=max_length,
        n_kv_heads=info.n_kv_heads,
        head_dim=info.head_dim,
        bytes_per_value=dtype_bytes(model),
    )
    sn_by_layer = load_sn_scores(sn_json)
    completed_partial_rows = _load_completed_partial_rows(partial_rows_jsonl)
    rows = list(completed_partial_rows.values())
    if completed_partial_rows:
        _progress(progress, "partial_rows_resume", n_completed=len(completed_partial_rows), partial_rows_jsonl=partial_rows_jsonl)
    total_edits = sum(1 for layer in selected_layers for config in configs if not (edit_family == "depth-reuse" and int(layer) == 0) and config.saved_fraction > 1e-12)
    edit_index = 0
    for layer_index, layer in enumerate(selected_layers, start=1):
        _progress(progress, "layer_start", layer=int(layer), layer_index=layer_index, n_layers=len(selected_layers))
        if edit_family == "depth-reuse" and int(layer) == 0:
            clean_resume_key = _scan_resume_key(
                model_key=model_key,
                dataset=dataset,
                edit_family=edit_family,
                max_length=max_length,
                layer=int(layer),
                edit_mode="clean_only",
                edit_target=edit_target,
                factor=1,
                rank=None,
                quant_bits=None,
                budget=1.0,
                actual_budget=1.0,
                saved_fraction=0.0,
                rank_basis_source=None,
                output_healing=output_healing or "none",
            )
            if clean_resume_key in completed_partial_rows:
                _progress(progress, "clean_row_skip_completed", layer=int(layer), layer_index=layer_index, n_rows=len(rows))
                continue
            baselines = layer_baseline_scores(
                model,
                info,
                clean_reps,
                layer=layer,
                rank=None,
                sn_by_layer=sn_by_layer,
                include_svd_baseline=include_svd_baseline,
            )
            rows.append({
                "metric_name": "eac_depth_reuse",
                "edit_family": edit_family,
                "model_key": model_key,
                "model_id": registry["id"],
                "model": registry["name"],
                "dataset": dataset,
                "layer": int(layer),
                "head_or_group": "layer",
                "budget": 1.0,
                "actual_budget": 1.0,
                "saved_fraction": 0.0,
                "base_kv_bytes": base_kv_bytes,
                "saved_kv_bytes": 0.0,
                "local_kl": 0.0,
                "local_nll_delta": 0.0,
                "heldout_kl": 0.0 if heldout_texts else None,
                "full_edit_nll_delta": 0.0 if heldout_texts else None,
                "allocation_policy": None,
                "edit_mode": "clean_only",
                "edit_target": edit_target,
                "factor": 1,
                "rank": None,
                "rank_basis_source": None,
                "output_healing": output_healing or "none",
                "healing_ridge": float(healing_ridge) if output_healing and output_healing != "none" else None,
                "healing_low_rank": int(healing_low_rank) if output_healing and output_healing == "low_rank_residual" else None,
                "clean_loss": clean_loss,
                "edited_loss": clean_loss,
                "clean_ppl": clean_ppl,
                "edited_ppl": clean_ppl,
                "n_layers": info.n_layers,
                "n_heads": info.n_heads,
                "n_kv_heads": info.n_kv_heads,
                "head_dim": info.head_dim,
                "max_length": int(max_length),
                "n_examples": len(texts),
                **baselines,
            })
            _append_jsonl(partial_rows_jsonl, rows[-1])
            _progress(progress, "layer_done", layer=int(layer), layer_index=layer_index, n_rows=len(rows))
            continue
        for config in configs:
            if config.saved_fraction <= 1e-12:
                continue
            edit_index += 1
            resume_key = _planned_resume_key(
                model_key=model_key,
                dataset=dataset,
                edit_family=edit_family,
                max_length=max_length,
                layer=int(layer),
                edit_target=edit_target,
                config=config,
                rank_basis_source=rank_basis_source,
                output_healing=output_healing,
            )
            if resume_key in completed_partial_rows:
                _progress(
                    progress,
                    "edit_skip_completed",
                    edit_index=edit_index,
                    total_edits=total_edits,
                    layer=int(layer),
                    budget=config.requested_budget,
                    actual_budget=config.actual_budget,
                    saved_fraction=config.saved_fraction,
                    rank=config.rank,
                    quant_bits=config.quant_bits,
                    edit_mode=config.edit_mode,
                )
                continue
            _progress(
                progress,
                "edit_start",
                edit_index=edit_index,
                total_edits=total_edits,
                layer=int(layer),
                budget=config.requested_budget,
                actual_budget=config.actual_budget,
                saved_fraction=config.saved_fraction,
                rank=config.rank,
                quant_bits=config.quant_bits,
                edit_mode=config.edit_mode,
            )
            with patched_policy_layers(
                model,
                info,
                [layer],
                factor=config.factor,
                edit_mode=config.edit_mode,
                edit_target=edit_target,
                rank=config.rank,
                quant_bits=config.quant_bits,
                rank_basis_source=rank_basis_source,
                output_healing=output_healing,
            ):
                edited_loss, local_kl = evaluate_against_clean_batches(model, clean_batches)
                if heldout_texts and heldout_clean_batches is not None:
                    heldout_edited_loss, heldout_kl = evaluate_against_clean_batches(model, heldout_clean_batches)
                else:
                    heldout_edited_loss = None
                    heldout_kl = None
            _progress(
                progress,
                "edit_eval_done",
                edit_index=edit_index,
                total_edits=total_edits,
                layer=int(layer),
                local_nll_delta=float(edited_loss - clean_loss),
                local_kl=float(local_kl),
                heldout_kl=heldout_kl,
            )
            heldout_nll_delta = None
            if heldout_texts and heldout_edited_loss is not None and heldout_clean_loss is not None:
                heldout_nll_delta = float(heldout_edited_loss - heldout_clean_loss)
            baselines = layer_baseline_scores(
                model,
                info,
                clean_reps,
                layer=layer,
                rank=config.rank,
                sn_by_layer=sn_by_layer,
                include_svd_baseline=include_svd_baseline,
            )
            rows.append({
                "metric_name": f"eac_{edit_family.replace('-', '_')}",
                "edit_family": edit_family,
                "model_key": model_key,
                "model_id": registry["id"],
                "model": registry["name"],
                "dataset": dataset,
                "layer": int(layer),
                "head_or_group": "layer",
                "budget": config.requested_budget,
                "actual_budget": config.actual_budget,
                "saved_fraction": config.saved_fraction,
                "base_kv_bytes": base_kv_bytes,
                "saved_kv_bytes": float(base_kv_bytes * config.saved_fraction),
                "local_kl": local_kl,
                "local_nll_delta": float(edited_loss - clean_loss),
                "heldout_kl": heldout_kl,
                "full_edit_nll_delta": heldout_nll_delta,
                "allocation_policy": None,
                "edit_mode": config.edit_mode,
                "edit_target": edit_target,
                "factor": config.factor,
                "rank": config.rank,
                "quant_bits": config.quant_bits,
                "rank_basis_source": rank_basis_source if config.edit_mode in {"low_rank", "rank_convert"} else None,
                "output_healing": output_healing or "none",
                "healing_ridge": float(healing_ridge) if output_healing and output_healing != "none" else None,
                "healing_low_rank": int(healing_low_rank) if output_healing and output_healing == "low_rank_residual" else None,
                "clean_loss": clean_loss,
                "edited_loss": float(edited_loss),
                "clean_ppl": clean_ppl,
                "edited_ppl": float(np.exp(edited_loss)),
                "n_layers": info.n_layers,
                "n_heads": info.n_heads,
                "n_kv_heads": info.n_kv_heads,
                "head_dim": info.head_dim,
                "max_length": int(max_length),
                "n_examples": len(texts),
                **baselines,
            })
            _append_jsonl(partial_rows_jsonl, rows[-1])
            _progress(
                progress,
                "row_done",
                edit_index=edit_index,
                total_edits=total_edits,
                layer=int(layer),
                n_rows=len(rows),
                full_edit_nll_delta=heldout_nll_delta,
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        _progress(progress, "layer_done", layer=int(layer), layer_index=layer_index, n_rows=len(rows))
    needs = compute_layer_need(rows)
    _progress(progress, "scan_done", n_rows=len(rows), n_layers=len(selected_layers), total_edits=total_edits)
    return {
        "experiment": "KV_capacity_scan_hf",
        "mode": "hf_measured",
        "note": "Edit-Aligned Capacity Curve scan; old SharedNoise scores are optional baseline features only.",
        "model_registry_entry": registry,
        "model_info": info.__dict__,
        "measurement_config": {
            "edit_family": edit_family,
            "budgets": budgets,
            "dataset": dataset,
            "edit_target": edit_target,
            "max_examples": int(max_examples),
            "heldout_examples": int(len(heldout_texts)),
            "max_length": int(max_length),
            "pooling": pooling,
            "dtype": dtype,
            "device_map": device_map or os.environ.get("KV_CAPACITY_DEVICE_MAP") or "auto",
            "model_device_counts": device_counts,
            "sn_json": sn_json,
            "text_file": text_file,
            "text_column": text_column,
            "min_text_chars": int(min_text_chars),
            "include_svd_baseline": bool(include_svd_baseline),
            "rank_basis_source": rank_basis_source,
            "rank_basis_fit": rank_basis_fit,
            "output_healing": output_healing or "none",
            "output_healing_fit": output_healing_fit,
            "healing_ridge": float(healing_ridge),
            "healing_low_rank": int(healing_low_rank),
            "eval_batch_size": None if eval_batch_size is None else int(eval_batch_size),
            "partial_rows_jsonl": partial_rows_jsonl,
            "primary_metric": "EAC local KL/NLL curve, not SN-diff",
        },
        "layers": selected_layers,
        "texts": texts,
        "heldout_texts": heldout_texts,
        "rows": rows,
        "layer_needs": needs,
        "summary": {
            "n_rows": len(rows),
            "n_layers": len(selected_layers),
            "n_budget_points": len(configs),
            "clean_loss": clean_loss,
            "clean_ppl": clean_ppl,
            "mean_local_nll_delta": float(np.mean([row["local_nll_delta"] for row in rows])) if rows else float("nan"),
            "mean_local_kl": float(np.mean([row["local_kl"] for row in rows])) if rows else float("nan"),
            "mean_heldout_nll_delta": float(np.mean([row["full_edit_nll_delta"] for row in rows if row["full_edit_nll_delta"] is not None])) if any(row["full_edit_nll_delta"] is not None for row in rows) else None,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen05", choices=sorted(MODEL_REGISTRY))
    parser.add_argument("--edit-family", choices=["head-share", "rank-compress", "rank-convert", "depth-reuse", "precision-quant"], default="head-share")
    parser.add_argument("--budgets", default="1.0,0.75,0.5,0.25")
    parser.add_argument("--layers", default="all")
    parser.add_argument("--dataset", default="prompt_smoke")
    parser.add_argument("--sn-json", default=None)
    parser.add_argument("--text-file", default=None)
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--min-text-chars", type=int, default=1)
    parser.add_argument("--edit-target", choices=["k", "v", "kv"], default="kv")
    parser.add_argument("--max-examples", type=int, default=8)
    parser.add_argument("--heldout-examples", type=int, default=0)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--pooling", choices=["mean", "last"], default="mean")
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--device-map", choices=["auto", "cuda", "none", "cpu"], default=None, help="HF device_map strategy; cuda forces all weights onto the current CUDA device")
    parser.add_argument("--include-svd-baseline", action="store_true", help="Compute slow Wk/Wv SVD baseline; off by default for large models")
    parser.add_argument("--rank-basis-source", choices=["weight_svd", "activation_pca", "activation_pca_mean"], default="weight_svd")
    parser.add_argument("--output-healing", choices=["none", "diagonal_affine", "low_rank_residual"], default="none", help="Optional calibration-fitted post-edit output healing for local scan rows")
    parser.add_argument("--healing-ridge", type=float, default=1e-4, help="Ridge term for output healing")
    parser.add_argument("--healing-low-rank", type=int, default=64, help="Projection rank for low_rank_residual output healing")
    parser.add_argument("--eval-batch-size", type=int, default=None, help="Batch size for loss/KL evaluation; use for large calibration sets")
    parser.add_argument("--progress", action="store_true", help="Emit JSON progress events to stderr for long GPU scans")
    parser.add_argument("--partial-rows-jsonl", default=None, help="Append each completed scan row to this JSONL file")
    parser.add_argument("--output", default=os.path.join(RESULT_DIR, "kv_capacity_scan_hf.json"))
    args = parser.parse_args()
    result = run_kv_capacity_scan_hf(
        model_key=args.model,
        edit_family=args.edit_family,
        budgets=args.budgets,
        layers=args.layers,
        dataset=args.dataset,
        text_file=args.text_file,
        text_column=args.text_column,
        min_text_chars=args.min_text_chars,
        sn_json=args.sn_json,
        edit_target=args.edit_target,
        max_examples=args.max_examples,
        heldout_examples=args.heldout_examples,
        max_length=args.max_length,
        pooling=args.pooling,
        dtype=args.dtype,
        device_map=args.device_map,
        include_svd_baseline=args.include_svd_baseline,
        rank_basis_source=args.rank_basis_source,
        output_healing=None if args.output_healing == "none" else args.output_healing,
        healing_ridge=args.healing_ridge,
        healing_low_rank=args.healing_low_rank,
        eval_batch_size=args.eval_batch_size,
        progress=args.progress,
        partial_rows_jsonl=args.partial_rows_jsonl,
    )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({"output": args.output, **result["summary"]}, indent=2))


if __name__ == "__main__":
    main()
