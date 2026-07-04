#!/usr/bin/env python3
"""Measured SharedNoise diagnostics for HuggingFace causal LMs.

This module is the empirical E3 bridge: it keeps the simulator outputs separate
from real model measurements and implements the energy-matched signed SN-diff
contract on cached/downloaded HF checkpoints.
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import types
from types import SimpleNamespace
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F

try:
    from eac.metrics import bootstrap_spearman_ci, normalized_l2_change, sn_diff_from_deltas
except ImportError:  # pragma: no cover
    from eac.metrics import bootstrap_spearman_ci, normalized_l2_change, sn_diff_from_deltas


RESULT_DIR = os.environ.get("RESULT_DIR", "./results")

MODEL_REGISTRY = {
    "opt125": {"id": "facebook/opt-125m", "name": "OPT-125M", "attn_type": "mha", "local_dir": "OPT-125M"},
    "opt350": {"id": "facebook/opt-350m", "name": "OPT-350M", "attn_type": "mha", "local_dir": "OPT-350M"},
    "pythia160": {"id": "EleutherAI/pythia-160m", "name": "Pythia-160M", "attn_type": "mha", "local_dir": "Pythia-160M"},
    "pythia410": {"id": "EleutherAI/pythia-410m", "name": "Pythia-410M", "attn_type": "mha", "local_dir": "Pythia-410M"},
    "pythia1b": {"id": "EleutherAI/pythia-1b", "name": "Pythia-1B", "attn_type": "mha", "local_dir": "Pythia-1B"},
    "qwen05": {"id": "Qwen/Qwen2.5-0.5B", "name": "Qwen2.5-0.5B", "attn_type": "gqa", "local_dir": "Qwen2.5-0.5B"},
    "qwen17": {"id": "Qwen/Qwen3-1.7B", "name": "Qwen3-1.7B", "attn_type": "gqa", "local_dir": "Qwen3-1.7B"},
    "smollm3": {"id": "HuggingFaceTB/SmolLM3-3B", "name": "SmolLM3-3B", "attn_type": "gqa", "local_dir": "SmolLM3-3B"},
    "qwen8b": {"id": "Qwen/Qwen3-8B", "name": "Qwen3-8B", "attn_type": "gqa", "local_dir": "Qwen3-8B"},
    "qwen25_14b_inst": {"id": "Qwen/Qwen2.5-14B-Instruct", "name": "Qwen2.5-14B-Instruct", "attn_type": "gqa", "local_dir": "Qwen2.5-14B-Instruct"},
    "mistral7b": {"id": "mistralai/Mistral-7B-v0.3", "name": "Mistral-7B-v0.3", "attn_type": "gqa", "local_dir": "Mistral-7B-v0.3"},
}

DEFAULT_TEXTS = [
    "The history of machine learning includes statistical pattern recognition, neural networks, and modern transformer language models.",
    "A careful scientific claim needs controls, ablations, and measurements that distinguish correlation from intervention.",
    "When a language model solves a math problem, intermediate reasoning can depend on long range context and precise token order.",
    "Grouped-query attention reduces key value cache size by sharing key and value projections across multiple query heads.",
    "Architecture decisions in large language models often trade memory bandwidth, latency, and downstream accuracy.",
    "The committee asked whether the diagnostic could predict which layers are safe to compress without fine-tuning.",
    "In a long document, the model must keep track of entities, dates, and causal relations across many paragraphs.",
    "Robust experimental design reports uncertainty, checks null controls, and avoids relying on a single model family.",
]


@dataclass(frozen=True)
class ModelInfo:
    n_layers: int
    d_model: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    attn_path: str
    attention_impl: str


def combined_energy(k_tensor: torch.Tensor, v_tensor: torch.Tensor) -> torch.Tensor:
    """Combined Frobenius norm for K and V perturbations."""

    return torch.sqrt(k_tensor.float().pow(2).sum() + v_tensor.float().pow(2).sum())


def scale_pair_to_energy(k_tensor: torch.Tensor, v_tensor: torch.Tensor, target_energy: torch.Tensor | float) -> tuple[torch.Tensor, torch.Tensor]:
    """Scale a K/V tensor pair to an exact combined Frobenius energy."""

    current = combined_energy(k_tensor, v_tensor)
    target = torch.as_tensor(target_energy, device=k_tensor.device, dtype=torch.float32)
    if float(current.detach().cpu()) <= 1e-12:
        return torch.zeros_like(k_tensor), torch.zeros_like(v_tensor)
    scale = (target / current).to(dtype=k_tensor.dtype)
    return k_tensor * scale, v_tensor * scale


def centered_linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Centered linear CKA for row-wise representations."""

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    y = y - y.mean(axis=0, keepdims=True)
    hsic = np.linalg.norm(x.T @ y, ord="fro") ** 2
    denom = (np.linalg.norm(x.T @ x, ord="fro") * np.linalg.norm(y.T @ y, ord="fro")) + 1e-12
    return float(hsic / denom)


def parse_layer_spec(spec: str, *, n_layers: int) -> list[int]:
    """Parse ``all`` or comma-separated layer ids."""

    if spec == "all":
        return list(range(n_layers))
    layers = [int(part.strip()) for part in spec.split(",") if part.strip()]
    bad = [layer for layer in layers if layer < 0 or layer >= n_layers]
    if bad:
        raise ValueError(f"layer ids out of range for {n_layers} layers: {bad}")
    return layers


def _get_nested_attr(obj: object, path: str) -> object:
    current = obj
    for part in path.split("."):
        current = getattr(current, part)
    return current


def infer_model_info(model) -> ModelInfo:
    cfg = model.config
    n_layers = int(getattr(cfg, "num_hidden_layers", getattr(cfg, "n_layer", 0)))
    d_model = int(getattr(cfg, "hidden_size", getattr(cfg, "n_embd", 0)))
    n_heads = int(getattr(cfg, "num_attention_heads", getattr(cfg, "n_head", 0)))
    n_kv_heads = int(getattr(cfg, "num_key_value_heads", n_heads))
    head_dim = int(getattr(cfg, "head_dim", d_model // max(n_heads, 1)))
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        attn_path = "model.layers"
    elif hasattr(model, "model") and hasattr(model.model, "decoder") and hasattr(model.model.decoder, "layers"):
        attn_path = "model.decoder.layers"
    elif hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        attn_path = "gpt_neox.layers"
    else:
        raise ValueError("unsupported model layout: expected model.layers, model.decoder.layers, or gpt_neox.layers")
    return ModelInfo(
        n_layers=n_layers,
        d_model=d_model,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        attn_path=attn_path,
        attention_impl=getattr(cfg, "_attn_implementation", "unknown"),
    )


def get_attention_module(model, info: ModelInfo, layer: int):
    layers = _get_nested_attr(model, info.attn_path)
    block = layers[layer]
    if hasattr(block, "self_attn"):
        return block.self_attn
    if hasattr(block, "attention"):
        return block.attention
    raise ValueError(f"unsupported layer attention layout at layer {layer}")


def _expanded_kv_tensor(tensor: torch.Tensor, *, n_heads: int, n_kv_heads: int, head_dim: int) -> torch.Tensor:
    shaped = tensor.reshape(n_kv_heads, head_dim, *tensor.shape[1:])
    group_size = n_heads // n_kv_heads
    expanded = shaped.repeat_interleave(group_size, dim=0)
    return expanded.reshape(n_heads * head_dim, *tensor.shape[1:]).contiguous()


def _make_virtual_noise_pair(
    k_weight: torch.Tensor,
    v_weight: torch.Tensor,
    *,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    sigma: float,
    seed: int,
    mode: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    if n_heads % n_kv_heads != 0:
        raise ValueError(f"n_heads={n_heads} must be divisible by n_kv_heads={n_kv_heads}")
    gen = torch.Generator(device=k_weight.device).manual_seed(seed)
    dtype = k_weight.dtype
    device = k_weight.device
    if mode == "preserve":
        base_k = torch.randn((n_kv_heads, head_dim, k_weight.shape[1]), generator=gen, device=device, dtype=dtype)
        base_v = torch.randn((n_kv_heads, head_dim, v_weight.shape[1]), generator=gen, device=device, dtype=dtype)
        group_size = n_heads // n_kv_heads
        noise_k = base_k.repeat_interleave(group_size, dim=0).reshape(n_heads * head_dim, k_weight.shape[1])
        noise_v = base_v.repeat_interleave(group_size, dim=0).reshape(n_heads * head_dim, v_weight.shape[1])
    elif mode == "break":
        noise_k = torch.randn((n_heads * head_dim, k_weight.shape[1]), generator=gen, device=device, dtype=dtype)
        noise_v = torch.randn((n_heads * head_dim, v_weight.shape[1]), generator=gen, device=device, dtype=dtype)
    else:
        raise ValueError(f"unknown noise mode: {mode}")
    target = sigma * math.sqrt(float(noise_k.numel() + noise_v.numel()))
    return scale_pair_to_energy(noise_k, noise_v, target)


def _noise_energy_space(*, n_heads: int, n_kv_heads: int) -> str:
    if n_kv_heads < n_heads:
        return "expanded_query_head_weight_view"
    return "original_kv_parameter_space"


def make_noise_energy_audit(
    k_weight: torch.Tensor,
    v_weight: torch.Tensor,
    *,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    sigma: float,
    seed: int,
) -> dict[str, float | str]:
    """Return perturbation energy accounting for preserve/break directions.

    Existing GQA checkpoints do not expose separate per-query-head K/V
    parameters. The measured HF bridge therefore audits energy in the virtual
    expanded query-head weight view used by the patched forward path.
    """

    preserve_k, preserve_v = _make_virtual_noise_pair(
        k_weight,
        v_weight,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        sigma=sigma,
        seed=seed,
        mode="preserve",
    )
    break_k, break_v = _make_virtual_noise_pair(
        k_weight,
        v_weight,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        sigma=sigma,
        seed=seed,
        mode="break",
    )
    target = sigma * math.sqrt(float(preserve_k.numel() + preserve_v.numel()))
    preserve_energy = float(combined_energy(preserve_k, preserve_v).detach().cpu())
    break_energy = float(combined_energy(break_k, break_v).detach().cpu())
    denom = max(abs(target), 1e-12)
    return {
        "energy_space": _noise_energy_space(n_heads=n_heads, n_kv_heads=n_kv_heads),
        "target_energy": float(target),
        "preserve_energy": preserve_energy,
        "break_energy": break_energy,
        "relative_energy_gap": float(abs(preserve_energy - break_energy) / denom),
    }


def _gcs(clean: np.ndarray, perturbed: np.ndarray) -> float:
    clean_flat = clean.reshape(clean.shape[0], -1)
    pert_flat = perturbed.reshape(perturbed.shape[0], -1)
    clean_flat = clean_flat / (np.linalg.norm(clean_flat, axis=1, keepdims=True) + 1e-12)
    pert_flat = pert_flat / (np.linalg.norm(pert_flat, axis=1, keepdims=True) + 1e-12)
    return float(np.mean(np.sum(clean_flat * pert_flat, axis=1)))


@contextmanager
def _patched_qwen_llama_attention(attn, info: ModelInfo, *, noise_mode: str, sigma: float, seed: int):
    try:
        from transformers.models.llama.modeling_llama import apply_rotary_pos_emb as llama_rope
    except Exception:  # pragma: no cover
        llama_rope = None
    try:
        from transformers.models.llama.modeling_llama import eager_attention_forward as llama_eager_attention
    except Exception:  # pragma: no cover
        llama_eager_attention = None
    try:
        from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb as qwen2_rope
    except Exception:  # pragma: no cover
        qwen2_rope = None
    try:
        from transformers.models.qwen2.modeling_qwen2 import eager_attention_forward as qwen2_eager_attention
    except Exception:  # pragma: no cover
        qwen2_eager_attention = None
    try:
        from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb as qwen3_rope
    except Exception:  # pragma: no cover
        qwen3_rope = None
    try:
        from transformers.models.qwen3.modeling_qwen3 import eager_attention_forward as qwen3_eager_attention
    except Exception:  # pragma: no cover
        qwen3_eager_attention = None
    try:
        from transformers.models.smollm3.modeling_smollm3 import apply_rotary_pos_emb as smollm3_rope
    except Exception:  # pragma: no cover
        smollm3_rope = None
    try:
        from transformers.models.smollm3.modeling_smollm3 import eager_attention_forward as smollm3_eager_attention
    except Exception:  # pragma: no cover
        smollm3_eager_attention = None

    module_name = attn.__class__.__module__
    if "qwen3" in module_name:
        apply_rotary_pos_emb = qwen3_rope
        eager_attention = qwen3_eager_attention
    elif "smollm3" in module_name:
        apply_rotary_pos_emb = smollm3_rope
        eager_attention = smollm3_eager_attention
    elif "qwen2" in module_name:
        apply_rotary_pos_emb = qwen2_rope
        eager_attention = qwen2_eager_attention
    elif "llama" in module_name:
        apply_rotary_pos_emb = llama_rope
        eager_attention = llama_eager_attention
    else:
        apply_rotary_pos_emb = None
        eager_attention = None
    if apply_rotary_pos_emb is None:
        raise ValueError(f"unsupported rotary attention module for virtual break/preserve: {module_name}")

    original_forward = attn.forward
    original_params = inspect.signature(original_forward).parameters
    returns_v5_tuple = "past_key_values" in original_params
    noise_k, noise_v = _make_virtual_noise_pair(
        attn.k_proj.weight.detach(),
        attn.v_proj.weight.detach(),
        n_heads=info.n_heads,
        n_kv_heads=info.n_kv_heads,
        head_dim=info.head_dim,
        sigma=sigma,
        seed=seed,
        mode=noise_mode,
    )
    noise_k = noise_k.detach()
    noise_v = noise_v.detach()

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs):
        attention_mask = kwargs.pop("attention_mask", None)
        position_ids = kwargs.pop("position_ids", None)
        past_key_value = kwargs.pop("past_key_value", None)
        past_key_values = kwargs.pop("past_key_values", None)
        output_attentions = kwargs.pop("output_attentions", False)
        cache_position = kwargs.pop("cache_position", None)
        position_embeddings = kwargs.pop("position_embeddings", None)
        # Transformers v5 calls attention as (hidden, position_embeddings, mask, cache).
        # Transformers v4 calls attention as (hidden, mask, position_ids, cache, ...).
        if args:
            if isinstance(args[0], tuple):
                position_embeddings = args[0]
                if len(args) > 1:
                    attention_mask = args[1]
                if len(args) > 2:
                    past_key_values = args[2]
            else:
                attention_mask = args[0]
                if len(args) > 1:
                    position_ids = args[1]
                if len(args) > 2:
                    past_key_value = args[2]
        active_cache = past_key_values if past_key_values is not None else past_key_value
        bsz, q_len, _ = hidden_states.size()
        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)
        if hasattr(self, "q_norm"):
            query_states = self.q_norm(query_states.view(bsz, q_len, info.n_heads, info.head_dim)).reshape(bsz, q_len, -1)
        if hasattr(self, "k_norm"):
            key_states = self.k_norm(key_states.view(bsz, q_len, info.n_kv_heads, info.head_dim)).reshape(bsz, q_len, -1)
        query_states = query_states.view(bsz, q_len, info.n_heads, info.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, info.n_kv_heads, info.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, info.n_kv_heads, info.head_dim).transpose(1, 2)
        if getattr(self, "use_rope", True):
            if position_embeddings is None:
                cos, sin = self.rotary_emb(value_states, position_ids)
            else:
                cos, sin = position_embeddings
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        else:
            cos = sin = None
        if active_cache is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            try:
                key_states, value_states = active_cache.update(key_states, value_states, self.layer_idx, cache_kwargs)
            except TypeError:
                key_states, value_states = active_cache.update(key_states, value_states, self.layer_idx)
        group_size = info.n_heads // info.n_kv_heads
        key_states = key_states.repeat_interleave(group_size, dim=1)
        value_states = value_states.repeat_interleave(group_size, dim=1)
        if sigma != 0.0:
            noise_key_states = F.linear(hidden_states, noise_k, None).view(bsz, q_len, info.n_heads, info.head_dim).transpose(1, 2)
            noise_value_states = F.linear(hidden_states, noise_v, None).view(bsz, q_len, info.n_heads, info.head_dim).transpose(1, 2)
            if getattr(self, "use_rope", True):
                _, noise_key_states = apply_rotary_pos_emb(query_states, noise_key_states, cos, sin)
            key_states = key_states + noise_key_states
            value_states = value_states + noise_value_states
        if eager_attention is not None:
            # K/V are already expanded to one virtual K/V head per query head;
            # disable the model's normal repeat_kv inside the official eager path.
            expanded_module = SimpleNamespace(
                num_key_value_groups=1,
                training=self.training,
            )
            attn_output, attn_weights = eager_attention(
                expanded_module,
                query_states,
                key_states,
                value_states,
                attention_mask,
                dropout=0.0 if not self.training else getattr(self, "attention_dropout", 0.0),
                scaling=getattr(self, "scaling", 1.0 / math.sqrt(info.head_dim)),
                sliding_window=getattr(self, "sliding_window", None),
            )
            attn_output = attn_output.reshape(bsz, q_len, -1).contiguous()
        else:
            attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(info.head_dim)
            if attention_mask is not None:
                attn_weights = attn_weights + attention_mask[:, :, :, : key_states.shape[-2]]
            attn_weights = torch.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
            attn_weights = torch.dropout(attn_weights, p=getattr(self, "attention_dropout", 0.0), train=self.training)
            attn_output = torch.matmul(attn_weights, value_states)
            attn_output = attn_output.transpose(1, 2).contiguous().reshape(bsz, q_len, -1)
        attn_output = self.o_proj(attn_output)
        returned_weights = attn_weights if output_attentions else None
        if returns_v5_tuple:
            return attn_output, returned_weights
        return attn_output, returned_weights, active_cache

    attn.forward = types.MethodType(forward, attn)
    try:
        yield
    finally:
        attn.forward = original_forward


@contextmanager
def _real_split_weight_perturbation(attn, info: ModelInfo, *, noise_mode: str, sigma: float, seed: int):
    original_k = attn.k_proj.weight.data.clone()
    original_v = attn.v_proj.weight.data.clone()
    noise_k, noise_v = _make_virtual_noise_pair(
        original_k,
        original_v,
        n_heads=info.n_heads,
        n_kv_heads=info.n_kv_heads,
        head_dim=info.head_dim,
        sigma=sigma,
        seed=seed,
        mode=noise_mode,
    )
    if noise_k.shape != original_k.shape:
        raise ValueError("real split perturbation only supports n_kv_heads == n_heads")
    attn.k_proj.weight.data.add_(noise_k)
    attn.v_proj.weight.data.add_(noise_v)
    try:
        yield
    finally:
        attn.k_proj.weight.data.copy_(original_k)
        attn.v_proj.weight.data.copy_(original_v)


@contextmanager
def perturb_attention(model, info: ModelInfo, layer: int, *, noise_mode: str, sigma: float, seed: int):
    attn = get_attention_module(model, info, layer)
    if info.n_kv_heads < info.n_heads:
        with _patched_qwen_llama_attention(attn, info, noise_mode=noise_mode, sigma=sigma, seed=seed):
            yield
    else:
        with _real_split_weight_perturbation(attn, info, noise_mode=noise_mode, sigma=sigma, seed=seed):
            yield


def _pool_hidden(hidden: torch.Tensor, mask: torch.Tensor, pooling: str) -> torch.Tensor:
    if pooling == "mean":
        weights = mask.unsqueeze(-1).to(hidden.dtype)
        return (hidden * weights).sum(dim=1) / (weights.sum(dim=1) + 1e-8)
    if pooling == "last":
        idx = mask.sum(dim=1).clamp(min=1).long() - 1
        return hidden[torch.arange(hidden.shape[0], device=hidden.device), idx]
    raise ValueError(f"unknown pooling: {pooling}")


def masked_lm_labels(input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Create causal-LM labels that ignore padding tokens."""

    labels = input_ids.clone()
    labels = labels.masked_fill(attention_mask == 0, -100)
    return labels


def select_layer_hidden_states(hidden_states: Iterable[torch.Tensor], *, n_layers: int, hidden_size: int | None = None) -> list[torch.Tensor]:
    """Return block hidden states only, excluding embeddings and extra heads.

    Some HF models, notably OPT variants with projection layers, append a final
    representation whose width differs from decoder block states. E3 is a
    per-layer diagnostic, so it should consume exactly the transformer block
    outputs: hidden_states[1 : 1 + n_layers].
    """

    candidates = list(hidden_states)[1:]
    if hidden_size is not None:
        same_width = [state for state in candidates if state.shape[-1] == hidden_size]
        if len(same_width) >= n_layers:
            candidates = same_width
    if len(candidates) < n_layers:
        by_width: dict[int, list[torch.Tensor]] = {}
        for state in list(hidden_states):
            by_width.setdefault(int(state.shape[-1]), []).append(state)
        candidates = max(by_width.values(), key=len)
    selected = candidates[:n_layers]
    if len(selected) != n_layers:
        raise ValueError(f"expected {n_layers} layer hidden states, got {len(selected)}")
    return selected


@torch.no_grad()
def evaluate_model(model, tokenizer, texts: list[str], *, max_length: int, pooling: str) -> tuple[np.ndarray, float, float]:
    model.eval()
    inputs = tokenizer(texts, return_tensors="pt", truncation=True, max_length=max_length, padding=True)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    labels = masked_lm_labels(inputs["input_ids"], inputs["attention_mask"])
    outputs = model(**inputs, labels=labels, output_hidden_states=True, use_cache=False)
    n_layers = int(getattr(model.config, "num_hidden_layers", getattr(model.config, "n_layer", 0)))
    layer_states = select_layer_hidden_states(
        outputs.hidden_states,
        n_layers=n_layers,
        hidden_size=int(getattr(model.config, "hidden_size", getattr(model.config, "n_embd", 0))) or None,
    )
    pooled = [
        _pool_hidden(h, inputs["attention_mask"], pooling).detach().float().cpu().numpy()
        for h in layer_states
    ]
    reps = np.stack(pooled, axis=1)
    loss = float(outputs.loss.detach().float().cpu())
    return reps, loss, float(np.exp(loss))


@torch.no_grad()
def evaluate_logits_and_loss(model, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Return logits and causal-LM loss for implementation identity audits."""

    model.eval()
    labels = masked_lm_labels(input_ids, attention_mask)
    outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels, use_cache=False)
    return outputs.logits.detach().float().cpu(), float(outputs.loss.detach().float().cpu())


@torch.no_grad()
def audit_perturbation_identity(
    model,
    info: ModelInfo,
    *,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    layers: Iterable[int],
    tolerance: float = 1e-6,
) -> dict:
    """Check that sigma=0 preserve/break patched forwards are clean identities."""

    clean_logits, clean_loss = evaluate_logits_and_loss(model, input_ids, attention_mask)
    rows = []
    for layer in layers:
        attn = get_attention_module(model, info, int(layer))
        energy_audit = make_noise_energy_audit(
            attn.k_proj.weight.detach(),
            attn.v_proj.weight.detach(),
            n_heads=info.n_heads,
            n_kv_heads=info.n_kv_heads,
            head_dim=info.head_dim,
            sigma=0.0,
            seed=12345 + int(layer),
        )
        for mode in ["preserve", "break"]:
            with perturb_attention(model, info, int(layer), noise_mode=mode, sigma=0.0, seed=12345 + int(layer)):
                patched_logits, patched_loss = evaluate_logits_and_loss(model, input_ids, attention_mask)
            max_abs_logit_diff = float(torch.max(torch.abs(clean_logits - patched_logits)).cpu())
            loss_abs_diff = float(abs(clean_loss - patched_loss))
            rows.append({
                "layer": int(layer),
                "mode": mode,
                "clean_loss": clean_loss,
                "patched_loss": patched_loss,
                "loss_abs_diff": loss_abs_diff,
                "max_abs_logit_diff": max_abs_logit_diff,
                "passed": bool(max_abs_logit_diff <= tolerance and loss_abs_diff <= tolerance),
                "energy_audit": energy_audit,
            })
    return {
        "experiment": "HF_SN_identity_audit",
        "mode": "sigma_zero_identity",
        "metric_space": _noise_energy_space(n_heads=info.n_heads, n_kv_heads=info.n_kv_heads),
        "tolerance": float(tolerance),
        "rows": rows,
        "summary": {
            "n_rows": len(rows),
            "max_abs_logit_diff": float(max((row["max_abs_logit_diff"] for row in rows), default=0.0)),
            "max_loss_abs_diff": float(max((row["loss_abs_diff"] for row in rows), default=0.0)),
            "success": bool(all(row["passed"] for row in rows)),
        },
    }


def audit_model_identity(
    model_key: str,
    *,
    layers: str = "all",
    texts: list[str] | None = None,
    max_examples: int = 8,
    max_length: int = 128,
    dtype: str = "auto",
    tolerance: float = 1e-6,
) -> dict:
    """Load an HF model and run the sigma=0 implementation identity audit."""

    texts = list(texts or DEFAULT_TEXTS)[:max_examples]
    model, tokenizer, registry = load_hf_model(model_key, dtype=dtype)
    info = infer_model_info(model)
    selected_layers = parse_layer_spec(layers, n_layers=info.n_layers)
    inputs = tokenizer(texts, return_tensors="pt", truncation=True, max_length=max_length, padding=True)
    inputs = {key: value.to(model.device) for key, value in inputs.items()}
    result = audit_perturbation_identity(
        model,
        info,
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        layers=selected_layers,
        tolerance=tolerance,
    )
    result.update({
        "model_key": model_key,
        "model_registry_entry": registry,
        "model_info": info.__dict__,
        "layers": selected_layers,
        "texts": texts,
        "measurement_config": {
            "max_examples": int(max_examples),
            "max_length": int(max_length),
            "dtype": dtype,
            "tolerance": float(tolerance),
        },
    })
    return result


def _resolve_hf_device_map(strategy: str | None):
    strategy = (strategy or os.environ.get("KV_CAPACITY_DEVICE_MAP") or "auto").strip().lower()
    if not torch.cuda.is_available():
        return None
    if strategy == "auto":
        return "auto"
    if strategy in {"cuda", "single_cuda", "cuda:0"}:
        return {"": f"cuda:{torch.cuda.current_device()}"}
    if strategy in {"none", "cpu"}:
        return None
    raise ValueError("device map must be one of: auto, cuda, none, cpu")


def load_hf_model(model_key: str, *, dtype: str = "auto", device_map: str | None = None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"unknown model key {model_key!r}; choose one of {sorted(MODEL_REGISTRY)}")
    model_id = resolve_model_source(model_key)
    torch_dtype = "auto"
    if dtype == "float16":
        torch_dtype = torch.float16
    elif dtype == "bfloat16":
        torch_dtype = torch.bfloat16
    elif dtype == "float32":
        torch_dtype = torch.float32
    local_only = os.path.exists(os.path.join(model_id, "config.json"))
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, local_files_only=local_only)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        device_map=_resolve_hf_device_map(device_map),
        trust_remote_code=True,
        attn_implementation="eager",
        local_files_only=local_only,
    )
    model.eval()
    return model, tokenizer, MODEL_REGISTRY[model_key]


def resolve_model_source(model_key: str) -> str:
    """Return local model directory when present, else the HF repo id."""

    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"unknown model key {model_key!r}; choose one of {sorted(MODEL_REGISTRY)}")
    entry = MODEL_REGISTRY[model_key]
    root = os.environ.get("HF_MODEL_ROOT")
    if root:
        candidate = os.path.join(root, entry["local_dir"])
        if os.path.exists(os.path.join(candidate, "config.json")):
            return candidate
    repo_cache_name = f"models--{entry['id'].replace('/', '--')}"
    cache_roots = [
        os.environ.get("HF_HUB_CACHE"),
        os.environ.get("HF_HOME"),
        os.path.join(os.environ["HF_HOME"], "hub") if os.environ.get("HF_HOME") else None,
        os.path.join(os.environ["HF_HOME"], "huggingface", "hub") if os.environ.get("HF_HOME") else None,
        os.path.expanduser("~/.cache/huggingface/hub"),
    ]
    for cache_root in [root for root in cache_roots if root]:
        repo_dir = os.path.join(cache_root, repo_cache_name)
        refs_main = os.path.join(repo_dir, "refs", "main")
        snapshots_dir = os.path.join(repo_dir, "snapshots")
        candidates = []
        if os.path.exists(refs_main):
            with open(refs_main) as f:
                candidates.append(os.path.join(snapshots_dir, f.read().strip()))
        if os.path.isdir(snapshots_dir):
            candidates.extend(
                os.path.join(snapshots_dir, name)
                for name in sorted(os.listdir(snapshots_dir), reverse=True)
            )
        for candidate in candidates:
            if os.path.exists(os.path.join(candidate, "config.json")):
                return candidate
    return entry["id"]


def measure_model(
    model_key: str,
    *,
    layers: str = "all",
    texts: list[str] | None = None,
    max_examples: int = 8,
    max_length: int = 128,
    sigma: float = 0.01,
    seeds: Iterable[int] = (0,),
    pooling: str = "mean",
    dtype: str = "auto",
) -> dict:
    texts = list(texts or DEFAULT_TEXTS)[:max_examples]
    model, tokenizer, registry = load_hf_model(model_key, dtype=dtype)
    info = infer_model_info(model)
    selected_layers = parse_layer_spec(layers, n_layers=info.n_layers)
    clean_reps, clean_loss, clean_ppl = evaluate_model(model, tokenizer, texts, max_length=max_length, pooling=pooling)
    metric_space = _noise_energy_space(n_heads=info.n_heads, n_kv_heads=info.n_kv_heads)
    parameter_intervention = "virtual_unshared_kv_projection" if info.n_kv_heads < info.n_heads else "direct_kv_parameter_noise"
    rows = []
    for layer in selected_layers:
        attn = get_attention_module(model, info, layer)
        preserve_deltas = []
        break_deltas = []
        preserve_losses = []
        break_losses = []
        preserve_reps_all = []
        break_reps_all = []
        energy_audits = []
        for seed in seeds:
            paired_seed = 10_000 + layer * 97 + int(seed)
            energy_audits.append(make_noise_energy_audit(
                attn.k_proj.weight.detach(),
                attn.v_proj.weight.detach(),
                n_heads=info.n_heads,
                n_kv_heads=info.n_kv_heads,
                head_dim=info.head_dim,
                sigma=sigma,
                seed=paired_seed,
            ))
            with perturb_attention(model, info, layer, noise_mode="preserve", sigma=sigma, seed=paired_seed):
                preserve_reps, preserve_loss, _ = evaluate_model(model, tokenizer, texts, max_length=max_length, pooling=pooling)
            with perturb_attention(model, info, layer, noise_mode="break", sigma=sigma, seed=paired_seed):
                break_reps, break_loss, _ = evaluate_model(model, tokenizer, texts, max_length=max_length, pooling=pooling)
            preserve_deltas.append(normalized_l2_change(clean_reps[:, layer, :], preserve_reps[:, layer, :]))
            break_deltas.append(normalized_l2_change(clean_reps[:, layer, :], break_reps[:, layer, :]))
            preserve_losses.append(preserve_loss)
            break_losses.append(break_loss)
            preserve_reps_all.append(preserve_reps[:, layer, :])
            break_reps_all.append(break_reps[:, layer, :])
        delta_preserve = float(np.mean(preserve_deltas))
        delta_break = float(np.mean(break_deltas))
        score = sn_diff_from_deltas(delta_break=delta_break, delta_preserve=delta_preserve, sigma=sigma)
        preserve_rep = np.mean(np.stack(preserve_reps_all, axis=0), axis=0)
        break_rep = np.mean(np.stack(break_reps_all, axis=0), axis=0)
        matched_loss_degradation = float(np.mean(break_losses) - np.mean(preserve_losses))
        break_clean_loss_degradation = float(np.mean(break_losses) - clean_loss)
        preserve_clean_loss_degradation = float(np.mean(preserve_losses) - clean_loss)
        ppl_degradation = float(np.exp(np.mean(break_losses)) - clean_ppl)
        rows.append({
            "model_key": model_key,
            "model": registry["name"],
            "model_id": registry["id"],
            "attn_type": "gqa" if info.n_kv_heads < info.n_heads else "mha",
            "dataset": "prompt_smoke",
            "layer": int(layer),
            "n_layers": info.n_layers,
            "d_model": info.d_model,
            "n_heads": info.n_heads,
            "n_kv_heads": info.n_kv_heads,
            "gqa_ratio": int(info.n_heads // max(info.n_kv_heads, 1)),
            "sigma": float(sigma),
            "seeds": [int(s) for s in seeds],
            "sn_diff": score.sn_diff,
            "sn_ratio": score.sn_ratio,
            "delta_break": delta_break,
            "delta_preserve": delta_preserve,
            "metric_space": metric_space,
            "energy_matched_space": metric_space,
            "parameter_intervention": parameter_intervention,
            "degradation_endpoint": "matched_virtual_noise_loss_delta",
            "energy_audit": {
                "energy_space": metric_space,
                "target_energy": float(np.mean([audit["target_energy"] for audit in energy_audits])),
                "preserve_energy": float(np.mean([audit["preserve_energy"] for audit in energy_audits])),
                "break_energy": float(np.mean([audit["break_energy"] for audit in energy_audits])),
                "max_relative_energy_gap": float(max(audit["relative_energy_gap"] for audit in energy_audits)),
            },
            "kv_sensitivity": float(delta_preserve / sigma),
            "centered_cka": centered_linear_cka(clean_reps[:, layer, :], preserve_rep),
            "gcs": _gcs(clean_reps[:, layer, :], preserve_rep),
            "clean_loss": clean_loss,
            "clean_ppl": clean_ppl,
            "preserve_loss": float(np.mean(preserve_losses)),
            "break_loss": float(np.mean(break_losses)),
            "intervention_degradation": matched_loss_degradation,
            "break_clean_loss_degradation": break_clean_loss_degradation,
            "preserve_clean_loss_degradation": preserve_clean_loss_degradation,
            "ppl_degradation": ppl_degradation,
            "intervention_type": "virtual_break_kv_noise" if info.n_kv_heads < info.n_heads else "mha_matched_kv_noise",
            "pooling": pooling,
            "max_length": int(max_length),
            "n_examples": len(texts),
        })
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    corr = None
    if len(rows) >= 3 and len({r["sn_diff"] for r in rows}) >= 2:
        corr = bootstrap_spearman_ci(
            [r["sn_diff"] for r in rows],
            [r["intervention_degradation"] for r in rows],
            n_boot=200,
            seed=97,
        ).to_dict()
    return {
        "experiment": "HF_SN_measured_model",
        "mode": "hf_measured",
        "model_registry_entry": registry,
        "model_info": info.__dict__,
        "measurement_config": {
            "metric_space": metric_space,
            "energy_matched_space": metric_space,
            "parameter_intervention": parameter_intervention,
            "degradation_endpoint": "matched_virtual_noise_loss_delta",
            "sigma": float(sigma),
            "seeds": [int(s) for s in seeds],
            "max_examples": int(max_examples),
            "max_length": int(max_length),
            "pooling": pooling,
        },
        "layers": selected_layers,
        "texts": texts,
        "rows": rows,
        "summary": {
            "n_rows": len(rows),
            "clean_loss": clean_loss,
            "clean_ppl": clean_ppl,
            "sn_degradation_spearman": corr,
            "mean_sn_diff": float(np.mean([r["sn_diff"] for r in rows])) if rows else float("nan"),
            "mean_intervention_degradation": float(np.mean([r["intervention_degradation"] for r in rows])) if rows else float("nan"),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen05", choices=sorted(MODEL_REGISTRY))
    parser.add_argument("--audit-identity", action="store_true", help="Run sigma=0 patched-forward identity audit instead of SN measurement")
    parser.add_argument("--layers", default="all")
    parser.add_argument("--sigma", type=float, default=0.01)
    parser.add_argument("--seeds", default="0", help="Comma-separated integer seeds")
    parser.add_argument("--max-examples", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--pooling", choices=["mean", "last"], default="mean")
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--tolerance", type=float, default=1e-6)
    parser.add_argument("--output", default=os.path.join(RESULT_DIR, "hf_sn_measured.json"))
    args = parser.parse_args()
    seeds = [int(part.strip()) for part in args.seeds.split(",") if part.strip()]
    if args.audit_identity:
        result = audit_model_identity(
            args.model,
            layers=args.layers,
            max_examples=args.max_examples,
            max_length=args.max_length,
            dtype=args.dtype,
            tolerance=args.tolerance,
        )
    else:
        result = measure_model(
            args.model,
            layers=args.layers,
            max_examples=args.max_examples,
            max_length=args.max_length,
            sigma=args.sigma,
            seeds=seeds,
            pooling=args.pooling,
            dtype=args.dtype,
        )
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({"output": args.output, **result["summary"]}, indent=2))


if __name__ == "__main__":
    main()
