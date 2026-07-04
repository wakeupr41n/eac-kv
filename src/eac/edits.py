#!/usr/bin/env python3
"""Measured E4: SN-guided layer-wise KV sharing decisions on HF models."""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
import types
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace

import numpy as np
import torch

try:
    from eac.measure import evaluate_model, get_attention_module, infer_model_info, load_hf_model
    from eac.metrics import bootstrap_spearman_ci
except ImportError:  # pragma: no cover
    from eac.measure import evaluate_model, get_attention_module, infer_model_info, load_hf_model
    from eac.metrics import bootstrap_spearman_ci


RESULT_DIR = os.environ.get("RESULT_DIR", "./results")


def layer_sn_scores(rows: list[dict]) -> list[tuple[int, float]]:
    by_layer = {}
    for row in rows:
        by_layer.setdefault(int(row["layer"]), []).append(float(row["sn_diff"]))
    layer_scores = [(layer, float(np.mean(scores))) for layer, scores in by_layer.items()]
    layer_scores.sort(key=lambda item: item[1])
    return layer_scores


def select_policy_layers(rows: list[dict], *, policy: str, fraction: float = 0.25, seed: int = 42) -> list[int]:
    layer_scores = layer_sn_scores(rows)
    k = max(1, int(round(len(layer_scores) * fraction)))
    if policy == "protect_high":
        return sorted(layer for layer, _ in layer_scores[:k])
    if policy == "damage_high":
        return sorted(layer for layer, _ in layer_scores[-k:])
    if policy == "random":
        rng = np.random.default_rng(seed)
        layers = [layer for layer, _ in layer_scores]
        return sorted(int(x) for x in rng.choice(layers, size=k, replace=False))
    raise ValueError(f"unknown policy: {policy}")


def coarsen_kv_states(states: torch.Tensor, *, factor: int = 2) -> torch.Tensor:
    """Make neighboring KV/query-head states share their group mean."""

    if factor <= 1:
        return states
    n_heads = states.shape[1]
    if n_heads % factor != 0:
        raise ValueError(f"n_heads={n_heads} must be divisible by factor={factor}")
    grouped = states.reshape(states.shape[0], n_heads // factor, factor, *states.shape[2:])
    mean = grouped.mean(dim=2, keepdim=True)
    return mean.expand_as(grouped).reshape_as(states)


def reuse_kv_states(states: torch.Tensor, *, factor: int = 2) -> torch.Tensor:
    """Reuse the first KV head in each group as a runtime KV-cache edit."""

    if factor <= 1:
        return states
    n_heads = states.shape[1]
    if n_heads % factor != 0:
        raise ValueError(f"n_heads={n_heads} must be divisible by factor={factor}")
    grouped = states.reshape(states.shape[0], n_heads // factor, factor, *states.shape[2:])
    representative = grouped[:, :, :1]
    return representative.expand_as(grouped).reshape_as(states)


def drop_kv_heads(states: torch.Tensor, *, head_indices: list[int] | tuple[int, ...]) -> torch.Tensor:
    """Zero selected KV heads while preserving the tensor shape expected by attention."""

    if not head_indices:
        return states
    n_heads = states.shape[1]
    indices = sorted({int(index) for index in head_indices})
    bad = [index for index in indices if index < 0 or index >= n_heads]
    if bad:
        raise ValueError(f"KV head indices out of range for {n_heads} heads: {bad}")
    edited = states.clone()
    edited[:, indices] = 0
    return edited


def token_budget_keep_mask(
    *,
    q_len: int,
    key_len: int,
    n_kv_heads: int,
    head_token_budgets: dict[int | str, float],
    sink_tokens: int = 1,
    device: torch.device,
) -> torch.Tensor:
    """Build a causal per-KV-head token retention mask.

    Each head keeps sink/boundary tokens plus the most recent visible tokens up
    to its retained budget. The causal attention mask still handles future and
    padding positions; this mask models cache eviction under a head-specific
    budget.
    """

    q_len = int(q_len)
    key_len = int(key_len)
    n_kv_heads = int(n_kv_heads)
    if q_len <= 0 or key_len <= 0 or n_kv_heads <= 0:
        raise ValueError("q_len, key_len, and n_kv_heads must be positive")
    normalized = {int(head): float(value) for head, value in (head_token_budgets or {}).items()}
    query_positions = torch.arange(key_len - q_len, key_len, device=device).clamp_min(0)
    key_positions = torch.arange(key_len, device=device)
    visible = key_positions[None, :] <= query_positions[:, None]
    masks = []
    protected = max(0, int(sink_tokens))
    for head in range(n_kv_heads):
        retained = max(0.0, min(1.0, float(normalized.get(head, 1.0))))
        if retained >= 1.0 - 1e-12:
            masks.append(torch.ones((q_len, key_len), device=device, dtype=torch.bool))
            continue
        keep_count = max(1, int(math.ceil(retained * key_len)))
        recent_count = max(1, keep_count - protected)
        recent_start = (query_positions - recent_count + 1).clamp_min(0)
        recent = key_positions[None, :] >= recent_start[:, None]
        sink = key_positions[None, :] < protected
        masks.append(visible & (recent | sink))
    return torch.stack(masks, dim=0).unsqueeze(0)


def token_budget_attention_topk_mask(
    attn_scores: torch.Tensor,
    *,
    n_kv_heads: int,
    group_size: int,
    head_token_budgets: dict[int | str, float],
    sink_tokens: int = 1,
) -> torch.Tensor:
    """Build a query-aware top-k token retention mask from attention logits."""

    if attn_scores.ndim != 4:
        raise ValueError(f"expected [batch, heads, query, key] scores, got {tuple(attn_scores.shape)}")
    n_q_heads = int(attn_scores.shape[1])
    key_len = int(attn_scores.shape[-1])
    normalized = {int(head): float(value) for head, value in (head_token_budgets or {}).items()}
    keep = torch.zeros_like(attn_scores, dtype=torch.bool)
    protected = max(0, int(sink_tokens))
    if protected > 0:
        keep[..., :protected] = True
    for q_head in range(n_q_heads):
        kv_head = min(int(q_head // max(group_size, 1)), int(n_kv_heads) - 1)
        retained = max(0.0, min(1.0, float(normalized.get(kv_head, 1.0))))
        if retained >= 1.0 - 1e-12:
            keep[:, q_head] = True
            continue
        keep_count = max(1, int(math.ceil(retained * key_len)))
        dynamic_count = max(0, keep_count - protected)
        if dynamic_count <= 0:
            continue
        scores = attn_scores[:, q_head]
        if protected > 0:
            scores = scores.clone()
            scores[..., :protected] = torch.finfo(scores.dtype).min
        dynamic_count = min(dynamic_count, key_len)
        indices = torch.topk(scores, k=dynamic_count, dim=-1).indices
        keep[:, q_head].scatter_(dim=-1, index=indices, value=True)
    return keep


def low_rank_kv_states(states: torch.Tensor, *, rank: int) -> torch.Tensor:
    """Low-rank reconstruct KV states across batch-token examples.

    States are shaped [batch, kv_heads, seq, head_dim]. The matrix view treats
    each token as an example and the concatenated KV-head channels as features.
    """

    if rank <= 0:
        raise ValueError("rank must be positive")
    original_dtype = states.dtype
    matrix = states.permute(0, 2, 1, 3).reshape(states.shape[0] * states.shape[2], -1).float()
    full_rank = min(matrix.shape)
    if rank >= full_rank:
        return states
    try:
        u, s, vh = torch.linalg.svd(matrix, full_matrices=False)
        reconstructed = (u[:, :rank] * s[:rank]) @ vh[:rank]
    except RuntimeError:
        # CPU fallback keeps the endpoint usable on CUDA SVD corner cases.
        cpu = matrix.cpu()
        u, s, vh = torch.linalg.svd(cpu, full_matrices=False)
        reconstructed = ((u[:, :rank] * s[:rank]) @ vh[:rank]).to(matrix.device)
    return reconstructed.reshape(states.shape[0], states.shape[2], states.shape[1], states.shape[3]).permute(0, 2, 1, 3).to(original_dtype)


def project_kv_states_to_basis(states: torch.Tensor, *, basis: torch.Tensor, mean: torch.Tensor | None = None) -> torch.Tensor:
    """Project KV states onto a fixed channel basis.

    This is the rank-compress edit used by EAC. Unlike ``low_rank_kv_states``,
    the basis is fixed before seeing the current examples, so the edit is a
    realistic capacity reduction instead of an adaptive per-batch reconstruction.
    """

    if basis.ndim != 2:
        raise ValueError("basis must be a 2D [features, rank] tensor")
    original_dtype = states.dtype
    matrix = states.permute(0, 2, 1, 3).reshape(states.shape[0] * states.shape[2], -1).float()
    if matrix.shape[1] != basis.shape[0]:
        raise ValueError(f"basis feature dimension {basis.shape[0]} does not match KV features {matrix.shape[1]}")
    basis = basis.to(device=matrix.device, dtype=matrix.dtype)
    if mean is not None:
        if mean.ndim != 1 or int(mean.shape[0]) != int(matrix.shape[1]):
            raise ValueError(f"mean feature dimension {tuple(mean.shape)} does not match KV features {matrix.shape[1]}")
        mean = mean.to(device=matrix.device, dtype=matrix.dtype)
        projected = ((matrix - mean) @ basis) @ basis.transpose(0, 1) + mean
    else:
        projected = (matrix @ basis) @ basis.transpose(0, 1)
    return projected.reshape(states.shape[0], states.shape[2], states.shape[1], states.shape[3]).permute(0, 2, 1, 3).to(original_dtype)


def fake_quant_kv_states(states: torch.Tensor, *, quant_bits: int) -> torch.Tensor:
    """Apply symmetric per-token fake quantization to KV states.

    This models precision allocation as a quality endpoint only; it does not
    provide an integer attention kernel or actual runtime bandwidth savings.
    """

    quant_bits = int(quant_bits)
    if quant_bits >= 16:
        return states
    if quant_bits < 2:
        raise ValueError("quant_bits must be at least 2")
    original_dtype = states.dtype
    values = states.float()
    qmax = float((1 << (quant_bits - 1)) - 1)
    scale = values.abs().amax(dim=-1, keepdim=True) / max(qmax, 1.0)
    safe_scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    quantized = torch.round(values / safe_scale).clamp(min=-qmax, max=qmax)
    dequantized = quantized * safe_scale
    return torch.where(scale > 0, dequantized, torch.zeros_like(dequantized)).to(original_dtype)


def activation_pca_basis(matrix: torch.Tensor, *, center: bool = True) -> torch.Tensor:
    """Return PCA channel basis for activation-aware KV rank edits."""

    if matrix.ndim != 2:
        raise ValueError("matrix must be a 2D [examples, features] tensor")
    if matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError("matrix must have at least one example and one feature")
    data = matrix.detach().float()
    if center:
        data = data - data.mean(dim=0, keepdim=True)
    try:
        _, _, vh = torch.linalg.svd(data, full_matrices=False)
        basis = vh.transpose(0, 1).contiguous()
    except RuntimeError:
        cpu = data.cpu()
        _, _, vh = torch.linalg.svd(cpu, full_matrices=False)
        basis = vh.transpose(0, 1).contiguous().to(matrix.device)
    return basis


def _activation_pca_basis_from_moments(sum_x: torch.Tensor, xtx: torch.Tensor, count: int, *, center: bool = True) -> torch.Tensor:
    if count <= 0:
        raise ValueError("cannot build activation PCA basis from zero examples")
    eig_device = torch.device(os.environ.get("KV_CAPACITY_PCA_EIG_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))
    covariance = xtx.float()
    if center:
        mean = sum_x.float() / float(count)
        covariance = covariance - float(count) * torch.outer(mean, mean)
    covariance = 0.5 * (covariance + covariance.transpose(0, 1))
    try:
        covariance = covariance.to(eig_device)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    except RuntimeError:
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance.cpu())
    order = torch.argsort(eigenvalues, descending=True)
    return eigenvectors[:, order].cpu().contiguous()


def install_low_rank_basis(attn, *, which: str, basis: torch.Tensor, source: str = "activation_pca", mean: torch.Tensor | None = None) -> None:
    """Install a fixed KV channel basis on an attention module."""

    if which not in {"k", "v"}:
        raise ValueError(f"unknown KV basis target: {which}")
    if basis.ndim != 2:
        raise ValueError("basis must be a 2D [features, rank] tensor")
    cache = getattr(attn, "_kv_capacity_low_rank_basis_cache", None)
    if cache is None:
        cache = {}
        setattr(attn, "_kv_capacity_low_rank_basis_cache", cache)
    cache[(which, f"{source}_full")] = basis.detach().float().cpu().contiguous()
    if mean is not None:
        cache[(which, f"{source}_mean")] = mean.detach().float().cpu().contiguous()


def _tuple_head_indices(head_indices: list[int] | tuple[int, ...] | None) -> tuple[int, ...]:
    if not head_indices:
        return ()
    return tuple(sorted({int(index) for index in head_indices}))


def _output_healing_key(
    *,
    edit_mode: str,
    edit_target: str,
    rank: int | None,
    rank_basis_source: str,
    quant_bits: int | None,
    factor: int,
    head_indices: list[int] | tuple[int, ...] | None,
) -> tuple:
    return (
        str(edit_mode),
        str(edit_target),
        None if rank is None else int(rank),
        str(rank_basis_source),
        None if quant_bits is None else int(quant_bits),
        int(factor),
        _tuple_head_indices(head_indices),
    )


def install_output_affine_healing(
    attn,
    *,
    scale: torch.Tensor,
    bias: torch.Tensor,
    source: str = "diagonal_affine",
    edit_mode: str,
    edit_target: str,
    rank: int | None,
    rank_basis_source: str,
    quant_bits: int | None = None,
    factor: int = 1,
    head_indices: list[int] | tuple[int, ...] | None = None,
) -> None:
    """Install a post-edit diagonal affine output repair map.

    This is a lightweight conversion-healing proxy: the map is fitted on
    calibration examples after a concrete KV edit and then reused on heldout
    examples. It is deliberately explicit and opt-in so existing EAC results
    remain pure edit-drift measurements.
    """

    if scale.ndim != 1 or bias.ndim != 1 or int(scale.shape[0]) != int(bias.shape[0]):
        raise ValueError("scale and bias must be 1D tensors with the same hidden dimension")
    cache = getattr(attn, "_kv_capacity_output_healing_cache", None)
    if cache is None:
        cache = {}
        setattr(attn, "_kv_capacity_output_healing_cache", cache)
    key = _output_healing_key(
        edit_mode=edit_mode,
        edit_target=edit_target,
        rank=rank,
        rank_basis_source=rank_basis_source,
        quant_bits=quant_bits,
        factor=factor,
        head_indices=head_indices,
    )
    cache[(str(source), key)] = (
        scale.detach().float().cpu().contiguous(),
        bias.detach().float().cpu().contiguous(),
    )


def install_output_low_rank_residual_healing(
    attn,
    *,
    projection: torch.Tensor,
    residual_weight: torch.Tensor,
    bias: torch.Tensor,
    source: str = "low_rank_residual",
    edit_mode: str,
    edit_target: str,
    rank: int | None,
    rank_basis_source: str,
    quant_bits: int | None = None,
    factor: int = 1,
    head_indices: list[int] | tuple[int, ...] | None = None,
) -> None:
    """Install a low-rank residual output repair map for one concrete edit."""

    if projection.ndim != 2 or residual_weight.ndim != 2 or bias.ndim != 1:
        raise ValueError("projection/residual_weight must be 2D and bias must be 1D")
    if int(projection.shape[1]) != int(residual_weight.shape[0]):
        raise ValueError("projection rank must match residual weight rank")
    if int(projection.shape[0]) != int(residual_weight.shape[1]) or int(bias.shape[0]) != int(projection.shape[0]):
        raise ValueError("low-rank residual dimensions must match hidden dimension")
    cache = getattr(attn, "_kv_capacity_output_healing_cache", None)
    if cache is None:
        cache = {}
        setattr(attn, "_kv_capacity_output_healing_cache", cache)
    key = _output_healing_key(
        edit_mode=edit_mode,
        edit_target=edit_target,
        rank=rank,
        rank_basis_source=rank_basis_source,
        quant_bits=quant_bits,
        factor=factor,
        head_indices=head_indices,
    )
    cache[(str(source), key)] = (
        projection.detach().float().cpu().contiguous(),
        residual_weight.detach().float().cpu().contiguous(),
        bias.detach().float().cpu().contiguous(),
    )


def _output_healing_from_cache(
    attn,
    *,
    source: str,
    edit_mode: str,
    edit_target: str,
    rank: int | None,
    rank_basis_source: str,
    quant_bits: int | None,
    factor: int,
    head_indices: list[int] | tuple[int, ...] | None,
) -> tuple[torch.Tensor, ...] | None:
    cache = getattr(attn, "_kv_capacity_output_healing_cache", None)
    if cache is None:
        return None
    key = _output_healing_key(
        edit_mode=edit_mode,
        edit_target=edit_target,
        rank=rank,
        rank_basis_source=rank_basis_source,
        quant_bits=quant_bits,
        factor=factor,
        head_indices=head_indices,
    )
    healing = cache.get((str(source), key))
    if healing is None:
        return None
    return healing


def _output_affine_healing_from_cache(
    attn,
    *,
    source: str,
    edit_mode: str,
    edit_target: str,
    rank_basis_source: str,
    rank: int | None,
    quant_bits: int | None,
    factor: int,
    head_indices: list[int] | tuple[int, ...] | None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    healing = _output_healing_from_cache(
        attn,
        source=source,
        edit_mode=edit_mode,
        edit_target=edit_target,
        rank=rank,
        rank_basis_source=rank_basis_source,
        quant_bits=quant_bits,
        factor=factor,
        head_indices=head_indices,
    )
    if healing is None:
        return None
    scale, bias = healing
    return scale, bias


def _healing_seed(source: str, key: tuple) -> int:
    payload = json.dumps([str(source), list(key)], sort_keys=True, default=str).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "little") % (2**31 - 1)


def _random_orthonormal_projection(features: int, rank: int, *, seed: int) -> torch.Tensor:
    """Build a deterministic CPU random projection with orthonormal columns."""

    features = int(features)
    rank = int(rank)
    if features <= 0 or rank <= 0:
        raise ValueError("features and rank must be positive")
    rank = min(features, rank)
    if rank == features:
        return torch.eye(features, dtype=torch.float32)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    matrix = torch.randn(features, rank, generator=generator, dtype=torch.float32)
    q, _ = torch.linalg.qr(matrix, mode="reduced")
    return q[:, :rank].contiguous()


@torch.no_grad()
def fit_activation_low_rank_bases(
    model,
    tokenizer,
    info,
    texts: list[str],
    *,
    layers: list[int] | None = None,
    edit_target: str = "kv",
    max_length: int = 128,
    eval_batch_size: int | None = None,
    center: bool = True,
    progress_callback=None,
) -> dict:
    """Fit per-layer K/V activation PCA bases from calibration texts.

    This is a CARE-style proxy for rank-compress/rank-convert experiments: the
    low-rank subspace is fitted on calibration activations, not on Wk/Wv weights
    and not on the heldout batch being evaluated.
    """

    if edit_target not in {"k", "v", "kv"}:
        raise ValueError(f"unknown KV edit target: {edit_target}")
    selected_layers = sorted(set(range(info.n_layers) if layers is None else [int(layer) for layer in layers]))
    if not selected_layers:
        return {"rank_basis_source": "activation_pca", "layers": [], "count": 0}
    targets = [which for which in ("k", "v") if edit_target in {which, "kv"}]
    if progress_callback is not None:
        progress_callback(
            "activation_pca_start",
            n_layers=len(selected_layers),
            n_texts=len(texts),
            max_length=int(max_length),
            edit_target=edit_target,
            targets=targets,
        )
    stats: dict[tuple[int, str], dict[str, torch.Tensor | int]] = {}
    hooks = []

    def update_stats(layer: int, which: str, states: torch.Tensor) -> None:
        matrix = states.permute(0, 2, 1, 3).reshape(states.shape[0] * states.shape[2], -1).detach().float()
        if matrix.numel() == 0:
            return
        key = (int(layer), which)
        current = stats.get(key)
        batch_sum = matrix.sum(dim=0).detach().cpu()
        batch_xtx = (matrix.transpose(0, 1) @ matrix).detach().cpu()
        if current is None:
            features = int(matrix.shape[1])
            current = {
                "sum_x": torch.zeros(features, dtype=torch.float32),
                "xtx": torch.zeros((features, features), dtype=torch.float32),
                "count": 0,
            }
            stats[key] = current
        current["sum_x"] += batch_sum
        current["xtx"] += batch_xtx
        current["count"] = int(current["count"]) + int(matrix.shape[0])

    def make_hook(layer: int):
        def hook(module, args, kwargs):
            hidden_states = kwargs.get("hidden_states") if isinstance(kwargs, dict) else None
            if hidden_states is None and args:
                hidden_states = args[0]
            if hidden_states is None:
                return
            query_states, key_states, value_states = _project_qkv_states(module, hidden_states, info=info)
            if hasattr(module, "q_norm"):
                query_states = module.q_norm(query_states)
            if hasattr(module, "k_norm"):
                key_states = module.k_norm(key_states)
            query_states = query_states.transpose(1, 2)
            key_states = key_states.transpose(1, 2)
            value_states = value_states.transpose(1, 2)
            position_ids = kwargs.get("position_ids") if isinstance(kwargs, dict) else None
            position_embeddings = kwargs.get("position_embeddings") if isinstance(kwargs, dict) else None
            if position_embeddings is None and args:
                for item in args:
                    if isinstance(item, tuple) and len(item) == 2:
                        position_embeddings = item
                        break
            uses_rope = getattr(module, "use_rope", hasattr(module, "rotary_emb") or position_embeddings is not None)
            if uses_rope:
                if position_embeddings is None:
                    try:
                        position_embeddings = module.rotary_emb(value_states, position_ids)
                    except Exception:
                        position_embeddings = None
                if position_embeddings is not None:
                    cos, sin = position_embeddings
                    query_states, key_states = _resolve_rope(module)(query_states, key_states, cos, sin)
            if "k" in targets:
                update_stats(layer, "k", key_states)
            if "v" in targets:
                update_stats(layer, "v", value_states)

        return hook

    try:
        for layer in selected_layers:
            attn = get_attention_module(model, info, layer)
            hooks.append(attn.register_forward_pre_hook(make_hook(layer), with_kwargs=True))
        model.eval()
        batch_size = len(texts) if not eval_batch_size or eval_batch_size <= 0 else max(1, int(eval_batch_size))
        n_batches = int(math.ceil(len(texts) / max(batch_size, 1)))
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start:start + batch_size]
            if progress_callback is not None:
                progress_callback(
                    "activation_pca_batch_start",
                    batch_index=int(start // batch_size + 1),
                    n_batches=n_batches,
                    batch_size=len(batch_texts),
                )
            inputs = tokenizer(batch_texts, return_tensors="pt", truncation=True, max_length=max_length, padding=True)
            inputs = {key: value.to(model.device) for key, value in inputs.items()}
            _ = model(**inputs, use_cache=False)
            del inputs
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if progress_callback is not None:
                progress_callback(
                    "activation_pca_batch_done",
                    batch_index=int(start // batch_size + 1),
                    n_batches=n_batches,
                    observed_stats=len(stats),
                )
    finally:
        for hook in hooks:
            hook.remove()

    installed = []
    for layer in selected_layers:
        attn = get_attention_module(model, info, layer)
        for which in targets:
            current = stats.get((layer, which))
            if current is None:
                continue
            if progress_callback is not None:
                progress_callback(
                    "activation_pca_basis_start",
                    layer=int(layer),
                    which=which,
                    count=int(current["count"]),
                )
            basis = _activation_pca_basis_from_moments(
                current["sum_x"],
                current["xtx"],
                int(current["count"]),
                center=center,
            )
            mean = current["sum_x"].float() / float(current["count"])
            install_low_rank_basis(attn, which=which, basis=basis, source="activation_pca", mean=mean)
            install_low_rank_basis(attn, which=which, basis=basis, source="activation_pca_mean", mean=mean)
            installed.append({"layer": int(layer), "which": which, "features": int(basis.shape[0]), "count": int(current["count"])})
            if progress_callback is not None:
                progress_callback(
                    "activation_pca_basis_done",
                    layer=int(layer),
                    which=which,
                    features=int(basis.shape[0]),
                    count=int(current["count"]),
                )
    if progress_callback is not None:
        progress_callback("activation_pca_done", installed=len(installed), total_count=int(sum(item["count"] for item in installed)))
    return {
        "rank_basis_source": "activation_pca",
        "layers": selected_layers,
        "edit_target": edit_target,
        "count": int(sum(item["count"] for item in installed)),
        "installed": installed,
    }


def _low_rank_basis_from_projection(attn, *, which: str, rank: int, device: torch.device) -> torch.Tensor | None:
    if rank <= 0:
        raise ValueError("rank must be positive")
    proj = getattr(attn, f"{which}_proj")
    features = int(proj.weight.shape[0])
    if rank >= features:
        return None
    cache = getattr(attn, "_kv_capacity_low_rank_basis_cache", None)
    if cache is None:
        cache = {}
        setattr(attn, "_kv_capacity_low_rank_basis_cache", cache)
    full_key = (which, "full_u", str(device))
    if full_key not in cache:
        weight = proj.weight.detach().to(device=device, dtype=torch.float32)
        try:
            full_basis = torch.linalg.svd(weight, full_matrices=False).U.contiguous()
        except RuntimeError:
            full_basis = torch.linalg.svd(weight.cpu(), full_matrices=False).U.to(device).contiguous()
        cache[full_key] = full_basis
    return cache[full_key][:, :rank].contiguous()


def _low_rank_basis_from_activation_cache(attn, *, which: str, rank: int, device: torch.device, source: str = "activation_pca") -> torch.Tensor | None:
    if rank <= 0:
        raise ValueError("rank must be positive")
    cache = getattr(attn, "_kv_capacity_low_rank_basis_cache", None)
    full_key = (which, f"{source}_full")
    if cache is None or full_key not in cache:
        raise ValueError(f"{source} rank basis requested before fitting calibration bases")
    full_basis = cache[full_key]
    features = int(full_basis.shape[0])
    if rank >= features:
        return None
    return full_basis[:, :rank].to(device=device, dtype=torch.float32).contiguous()


def _low_rank_mean_from_activation_cache(attn, *, which: str, device: torch.device, source: str) -> torch.Tensor | None:
    cache = getattr(attn, "_kv_capacity_low_rank_basis_cache", None)
    if cache is None:
        return None
    mean = cache.get((which, f"{source}_mean"))
    if mean is None:
        return None
    return mean.to(device=device, dtype=torch.float32).contiguous()


def _low_rank_basis(attn, *, which: str, rank: int, device: torch.device, source: str) -> torch.Tensor | None:
    if source == "weight_svd":
        return _low_rank_basis_from_projection(attn, which=which, rank=rank, device=device)
    if source in {"activation_pca", "activation_pca_mean"}:
        return _low_rank_basis_from_activation_cache(attn, which=which, rank=rank, device=device, source=source)
    raise ValueError(f"unknown rank basis source: {source}")


def _attention_output_tensor(output) -> torch.Tensor:
    if isinstance(output, tuple):
        return output[0]
    return output


@torch.no_grad()
def fit_output_affine_healing_for_edits(
    model,
    tokenizer,
    info,
    texts: list[str],
    layer_edits: list[dict],
    *,
    edit_target: str = "kv",
    max_length: int = 128,
    eval_batch_size: int | None = None,
    rank_basis_source: str = "weight_svd",
    source: str = "diagonal_affine",
    ridge: float = 1e-4,
    low_rank_residual_rank: int = 64,
    progress_callback=None,
) -> dict:
    """Fit per-edited-layer output healing on calibration texts.

    The fitted map repairs the attention module output after applying the exact
    local KV edit. It is a lightweight post-conversion healing proxy: it does
    not train model weights, does not see heldout examples, and is keyed by the
    concrete edit configuration.
    """

    if source not in {"diagonal_affine", "low_rank_residual", "none", None}:
        raise ValueError(f"unknown output healing source: {source}")
    if source in {"none", None}:
        return {"output_healing": "none", "installed": [], "count": 0}
    if edit_target not in {"k", "v", "kv"}:
        raise ValueError(f"unknown KV edit target: {edit_target}")
    combined_edits = _combine_layer_edits(layer_edits)
    if not combined_edits:
        return {"output_healing": source, "installed": [], "count": 0}
    if progress_callback is not None:
        progress_callback("output_healing_start", n_edits=len(combined_edits), n_texts=len(texts), max_length=int(max_length))
    batch_size = len(texts) if not eval_batch_size or eval_batch_size <= 0 else max(1, int(eval_batch_size))
    installed = []
    model.eval()
    for edit_index, edit in enumerate(combined_edits, start=1):
        layer = int(edit["layer"])
        edit_mode = str(edit.get("edit_mode", "reuse"))
        edit_rank_basis_source = str(edit.get("rank_basis_source") or rank_basis_source)
        factor = int(edit.get("factor", 1) or 1)
        rank = edit.get("rank")
        quant_bits = edit.get("quant_bits")
        head_indices = edit.get("head_indices")
        attn = get_attention_module(model, info, layer)
        sum_x = None
        sum_y = None
        sum_xx = None
        sum_xy = None
        projection = None
        ztz = None
        ztr = None
        count = 0

        if progress_callback is not None:
            progress_callback("output_healing_edit_start", edit_index=edit_index, n_edits=len(combined_edits), layer=layer, edit_mode=edit_mode, rank=rank)
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start:start + batch_size]
            inputs_cpu = tokenizer(batch_texts, return_tensors="pt", truncation=True, max_length=max_length, padding=True)
            inputs = {key: value.to(model.device) for key, value in inputs_cpu.items()}
            mask = inputs["attention_mask"].detach().cpu().bool()
            captured_clean = []
            captured_edited = []

            def clean_hook(_module, _args, output):
                captured_clean.append(_attention_output_tensor(output).detach().float().cpu())

            hook = attn.register_forward_hook(clean_hook)
            try:
                _ = model(**inputs, use_cache=False)
            finally:
                hook.remove()

            def edited_hook(_module, _args, output):
                captured_edited.append(_attention_output_tensor(output).detach().float().cpu())

            with patched_layerwise_kv_edits(
                model,
                info,
                [edit],
                edit_target=edit_target,
                rank_basis_source=rank_basis_source,
                output_healing=None,
            ):
                hook = attn.register_forward_hook(edited_hook)
                try:
                    _ = model(**inputs, use_cache=False)
                finally:
                    hook.remove()
            if not captured_clean or not captured_edited:
                raise RuntimeError(f"failed to capture attention outputs for layer {layer}")
            clean = captured_clean[-1]
            edited = captured_edited[-1]
            if clean.shape != edited.shape:
                raise RuntimeError(f"clean/edited output shape mismatch for layer {layer}: {tuple(clean.shape)} vs {tuple(edited.shape)}")
            flat_mask = mask.reshape(-1)
            clean_flat = clean.reshape(-1, clean.shape[-1])[flat_mask]
            edited_flat = edited.reshape(-1, edited.shape[-1])[flat_mask]
            if edited_flat.numel() == 0:
                continue
            if sum_x is None:
                features = int(edited_flat.shape[-1])
                sum_x = torch.zeros(features, dtype=torch.float64)
                sum_y = torch.zeros(features, dtype=torch.float64)
                if source == "diagonal_affine":
                    sum_xx = torch.zeros(features, dtype=torch.float64)
                    sum_xy = torch.zeros(features, dtype=torch.float64)
                elif source == "low_rank_residual":
                    key = _output_healing_key(
                        edit_mode=edit_mode,
                        edit_target=edit_target,
                        rank=None if rank is None else int(rank),
                        rank_basis_source=edit_rank_basis_source,
                        quant_bits=None if quant_bits is None else int(quant_bits),
                        factor=factor,
                        head_indices=head_indices,
                    )
                    residual_rank = max(1, min(features, int(low_rank_residual_rank)))
                    projection = _random_orthonormal_projection(features, residual_rank, seed=_healing_seed(source, key)).double()
                    ztz = torch.zeros((residual_rank, residual_rank), dtype=torch.float64)
                    ztr = torch.zeros((residual_rank, features), dtype=torch.float64)
            x = edited_flat.double()
            y = clean_flat.double()
            sum_x += x.sum(dim=0)
            sum_y += y.sum(dim=0)
            if source == "diagonal_affine":
                sum_xx += (x * x).sum(dim=0)
                sum_xy += (x * y).sum(dim=0)
            elif source == "low_rank_residual":
                z = x @ projection
                residual = y - x
                ztz += z.transpose(0, 1) @ z
                ztr += z.transpose(0, 1) @ residual
            count += int(x.shape[0])
            del inputs, inputs_cpu, captured_clean, captured_edited, clean, edited, clean_flat, edited_flat
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if count <= 0 or sum_x is None or sum_y is None:
            continue
        mean_x = sum_x / float(count)
        mean_y = sum_y / float(count)
        installed_rank = None
        if source == "diagonal_affine":
            if sum_xx is None or sum_xy is None:
                continue
            var_x = (sum_xx / float(count)) - mean_x * mean_x
            cov_xy = (sum_xy / float(count)) - mean_x * mean_y
            scale = cov_xy / (var_x + float(ridge))
            scale = torch.where(torch.isfinite(scale), scale, torch.ones_like(scale))
            bias = mean_y - scale * mean_x
            install_output_affine_healing(
                attn,
                scale=scale.float(),
                bias=bias.float(),
                source=source,
                edit_mode=edit_mode,
                edit_target=edit_target,
                rank=None if rank is None else int(rank),
                rank_basis_source=edit_rank_basis_source,
                quant_bits=None if quant_bits is None else int(quant_bits),
                factor=factor,
                head_indices=head_indices,
            )
        elif source == "low_rank_residual":
            if projection is None or ztz is None or ztr is None:
                continue
            installed_rank = int(projection.shape[1])
            eye = torch.eye(installed_rank, dtype=torch.float64)
            try:
                residual_weight = torch.linalg.solve(ztz + float(ridge) * eye, ztr)
            except RuntimeError:
                residual_weight = torch.linalg.pinv(ztz + float(ridge) * eye) @ ztr
            bias = mean_y - mean_x - (mean_x @ projection) @ residual_weight
            install_output_low_rank_residual_healing(
                attn,
                projection=projection.float(),
                residual_weight=residual_weight.float(),
                bias=bias.float(),
                source=source,
                edit_mode=edit_mode,
                edit_target=edit_target,
                rank=None if rank is None else int(rank),
                rank_basis_source=edit_rank_basis_source,
                quant_bits=None if quant_bits is None else int(quant_bits),
                factor=factor,
                head_indices=head_indices,
            )
        installed.append({
            "layer": layer,
            "edit_mode": edit_mode,
            "edit_target": edit_target,
            "rank": None if rank is None else int(rank),
            "rank_basis_source": edit_rank_basis_source,
            "quant_bits": None if quant_bits is None else int(quant_bits),
            "factor": factor,
            "head_indices": list(_tuple_head_indices(head_indices)),
            "count": int(count),
            "ridge": float(ridge),
            "low_rank_residual_rank": installed_rank,
        })
        if progress_callback is not None:
            progress_callback("output_healing_edit_done", edit_index=edit_index, n_edits=len(combined_edits), layer=layer, count=int(count))
    if progress_callback is not None:
        progress_callback("output_healing_done", installed=len(installed), total_count=int(sum(item["count"] for item in installed)))
    return {"output_healing": source, "installed": installed, "count": int(sum(item["count"] for item in installed))}


def edit_kv_states(
    states: torch.Tensor,
    *,
    factor: int = 2,
    mode: str = "reuse",
    rank: int | None = None,
    basis: torch.Tensor | None = None,
    mean: torch.Tensor | None = None,
    head_indices: list[int] | tuple[int, ...] | None = None,
    quant_bits: int | None = None,
) -> torch.Tensor:
    if mode == "drop_heads":
        return drop_kv_heads(states, head_indices=head_indices or [])
    if mode == "token_budget":
        return states
    if mode == "reuse":
        return reuse_kv_states(states, factor=factor)
    if mode == "mean":
        return coarsen_kv_states(states, factor=factor)
    if mode in {"low_rank", "rank_convert"}:
        if rank is None:
            raise ValueError(f"rank is required for {mode} KV edit mode")
        if basis is not None:
            return project_kv_states_to_basis(states, basis=basis, mean=mean)
        return low_rank_kv_states(states, rank=rank)
    if mode == "fake_quant":
        if quant_bits is None:
            raise ValueError("quant_bits is required for fake_quant KV edit mode")
        return fake_quant_kv_states(states, quant_bits=int(quant_bits))
    if mode in {"identity", "prev_layer"}:
        return states
    raise ValueError(f"unknown KV edit mode: {mode}")


def _attention_forward_with_kv_edit(
    attn,
    info,
    *,
    factor: int,
    edit_mode: str,
    edit_target: str,
    rank: int | None,
    quant_bits: int | None = None,
    rank_basis_source: str = "weight_svd",
    layer: int | None = None,
    depth_reuse_store: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
    capture_depth_reuse: bool = False,
    reuse_source_layer: int | None = None,
    head_indices: list[int] | tuple[int, ...] | None = None,
    head_token_budgets: dict[int | str, float] | None = None,
    token_budget_sink_tokens: int = 1,
    token_budget_selector: str = "recent",
    output_healing: str | None = None,
):
    original_forward = attn.forward
    returns_v5_tuple = "past_key_values" in inspect.signature(original_forward).parameters
    returns_two_tuple = returns_v5_tuple or "layer_past" in inspect.signature(original_forward).parameters
    eager_attention = _resolve_eager_attention(attn)
    device = next(attn.parameters()).device
    k_low_rank_basis = None
    v_low_rank_basis = None
    k_low_rank_mean = None
    v_low_rank_mean = None
    if edit_mode in {"low_rank", "rank_convert"}:
        if rank is None:
            raise ValueError(f"rank is required for {edit_mode} KV edit mode")
        if edit_target in {"k", "kv"}:
            k_low_rank_basis = _low_rank_basis(attn, which="k", rank=rank, device=device, source=rank_basis_source)
            if rank_basis_source == "activation_pca_mean":
                k_low_rank_mean = _low_rank_mean_from_activation_cache(attn, which="k", device=device, source=rank_basis_source)
        if edit_target in {"v", "kv"}:
            v_low_rank_basis = _low_rank_basis(attn, which="v", rank=rank, device=device, source=rank_basis_source)
            if rank_basis_source == "activation_pca_mean":
                v_low_rank_mean = _low_rank_mean_from_activation_cache(attn, which="v", device=device, source=rank_basis_source)
    output_healing_scale = None
    output_healing_bias = None
    output_healing_projection = None
    output_healing_residual_weight = None
    if output_healing and output_healing != "none":
        healing = _output_healing_from_cache(
            attn,
            source=output_healing,
            edit_mode=edit_mode,
            edit_target=edit_target,
            rank=rank,
            rank_basis_source=rank_basis_source,
            quant_bits=quant_bits,
            factor=factor,
            head_indices=head_indices,
        )
        if healing is not None:
            if output_healing == "diagonal_affine":
                output_healing_scale, output_healing_bias = healing
            elif output_healing == "low_rank_residual":
                output_healing_projection, output_healing_residual_weight, output_healing_bias = healing

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs):
        attention_mask = kwargs.pop("attention_mask", None)
        position_ids = kwargs.pop("position_ids", None)
        past_key_value = kwargs.pop("past_key_value", None)
        past_key_values = kwargs.pop("past_key_values", None)
        layer_past = kwargs.pop("layer_past", None)
        output_attentions = kwargs.pop("output_attentions", False)
        cache_position = kwargs.pop("cache_position", None)
        position_embeddings = kwargs.pop("position_embeddings", None)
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
        active_cache = past_key_values if past_key_values is not None else (past_key_value if past_key_value is not None else layer_past)
        bsz, q_len, _ = hidden_states.size()
        query_states, key_states, value_states = _project_qkv_states(self, hidden_states, info=info)
        if hasattr(self, "q_norm"):
            query_states = self.q_norm(query_states)
        if hasattr(self, "k_norm"):
            key_states = self.k_norm(key_states)
        query_states = query_states.transpose(1, 2)
        key_states = key_states.transpose(1, 2)
        value_states = value_states.transpose(1, 2)
        uses_rope = getattr(self, "use_rope", hasattr(self, "rotary_emb") or position_embeddings is not None)
        if uses_rope:
            if position_embeddings is None:
                cos, sin = self.rotary_emb(value_states, position_ids)
            else:
                cos, sin = position_embeddings
            apply_rotary = _resolve_rope(self)
            query_states, key_states = apply_rotary(query_states, key_states, cos, sin)
        else:
            cos = sin = None
        if active_cache is not None:
            try:
                key_states, value_states = active_cache.update(
                    key_states, value_states, self.layer_idx, {"sin": sin, "cos": cos, "cache_position": cache_position}
                )
            except TypeError:
                key_states, value_states = active_cache.update(key_states, value_states, self.layer_idx)
        if capture_depth_reuse:
            if layer is None or depth_reuse_store is None:
                raise ValueError("depth reuse capture requires layer and shared store")
            depth_reuse_store[int(layer)] = (key_states, value_states)
        if edit_mode == "prev_layer":
            if reuse_source_layer is None or depth_reuse_store is None:
                raise ValueError("prev_layer edit requires reuse_source_layer and shared store")
            try:
                source_key_states, source_value_states = depth_reuse_store[int(reuse_source_layer)]
            except KeyError as exc:
                raise RuntimeError(f"missing depth-reuse source layer {reuse_source_layer} for target layer {layer}") from exc
            if source_key_states.shape != key_states.shape or source_value_states.shape != value_states.shape:
                raise RuntimeError("depth-reuse source and target KV states have incompatible shapes")
            if edit_target in {"k", "kv"}:
                key_states = source_key_states.to(dtype=key_states.dtype, device=key_states.device)
            if edit_target in {"v", "kv"}:
                value_states = source_value_states.to(dtype=value_states.dtype, device=value_states.device)
        if edit_target in {"k", "kv"}:
            key_states = edit_kv_states(
                key_states,
                factor=factor,
                mode=edit_mode,
                rank=rank,
                basis=k_low_rank_basis,
                mean=k_low_rank_mean,
                head_indices=head_indices,
                quant_bits=quant_bits,
            )
        if edit_target in {"v", "kv"}:
            value_states = edit_kv_states(
                value_states,
                factor=factor,
                mode=edit_mode,
                rank=rank,
                basis=v_low_rank_basis,
                mean=v_low_rank_mean,
                head_indices=head_indices,
                quant_bits=quant_bits,
            )
        scaling = getattr(self, "scaling", 1.0 / math.sqrt(info.head_dim))
        num_key_value_groups = int(getattr(self, "num_key_value_groups", max(1, info.n_heads // max(info.n_kv_heads, 1))))
        if eager_attention is not None and edit_mode != "token_budget":
            attn_output, attn_weights = eager_attention(
                self,
                query_states,
                key_states,
                value_states,
                attention_mask,
                dropout=0.0 if not self.training else getattr(self, "attention_dropout", 0.0),
                scaling=scaling,
                sliding_window=getattr(self, "sliding_window", None),
            )
            attn_output = attn_output.reshape(bsz, q_len, -1).contiguous()
        else:
            token_keep_mask = None
            if edit_mode == "token_budget":
                if token_budget_selector not in {"recent", "attention_topk"}:
                    raise ValueError(f"unknown token budget selector: {token_budget_selector}")
                n_kv_heads_before_repeat = key_states.shape[1]
            key_states = key_states.repeat_interleave(num_key_value_groups, dim=1)
            value_states = value_states.repeat_interleave(num_key_value_groups, dim=1)
            attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) * scaling
            if attention_mask is not None:
                attn_weights = attn_weights + attention_mask[:, :, :, : key_states.shape[-2]]
            if edit_mode == "token_budget" and token_budget_selector == "recent":
                token_keep_mask = token_budget_keep_mask(
                    q_len=q_len,
                    key_len=key_states.shape[-2],
                    n_kv_heads=n_kv_heads_before_repeat,
                    head_token_budgets=head_token_budgets or {},
                    sink_tokens=token_budget_sink_tokens,
                    device=key_states.device,
                ).repeat_interleave(num_key_value_groups, dim=1)
            elif edit_mode == "token_budget" and token_budget_selector == "attention_topk":
                token_keep_mask = token_budget_attention_topk_mask(
                    attn_weights,
                    n_kv_heads=n_kv_heads_before_repeat,
                    group_size=num_key_value_groups,
                    head_token_budgets=head_token_budgets or {},
                    sink_tokens=token_budget_sink_tokens,
                )
            if token_keep_mask is not None:
                min_value = torch.finfo(attn_weights.dtype).min
                attn_weights = attn_weights.masked_fill(~token_keep_mask, min_value)
            attn_weights = torch.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
            attn_output = torch.matmul(attn_weights, value_states)
            attn_output = attn_output.transpose(1, 2).contiguous().reshape(bsz, q_len, -1)
        out_proj = getattr(self, "o_proj", None) or getattr(self, "out_proj", None) or getattr(self, "dense")
        attn_output = out_proj(attn_output)
        if output_healing_scale is not None and output_healing_bias is not None:
            scale = output_healing_scale.to(device=attn_output.device, dtype=attn_output.dtype)
            bias = output_healing_bias.to(device=attn_output.device, dtype=attn_output.dtype)
            attn_output = attn_output * scale.view(1, 1, -1) + bias.view(1, 1, -1)
        elif output_healing_projection is not None and output_healing_residual_weight is not None and output_healing_bias is not None:
            projection = output_healing_projection.to(device=attn_output.device, dtype=attn_output.dtype)
            residual_weight = output_healing_residual_weight.to(device=attn_output.device, dtype=attn_output.dtype)
            bias = output_healing_bias.to(device=attn_output.device, dtype=attn_output.dtype)
            residual = (attn_output @ projection) @ residual_weight + bias.view(1, 1, -1)
            attn_output = attn_output + residual
        if returns_two_tuple:
            return attn_output, attn_weights if output_attentions else None
        return attn_output, attn_weights if output_attentions else None, active_cache

    attn.forward = types.MethodType(forward, attn)
    return original_forward


def _project_qkv_states(attn, hidden_states: torch.Tensor, *, info):
    bsz, q_len, _ = hidden_states.size()
    if hasattr(attn, "q_proj") and hasattr(attn, "k_proj") and hasattr(attn, "v_proj"):
        hidden_shape = (bsz, q_len, -1, info.head_dim)
        return (
            attn.q_proj(hidden_states).view(hidden_shape),
            attn.k_proj(hidden_states).view(hidden_shape),
            attn.v_proj(hidden_states).view(hidden_shape),
        )
    if hasattr(attn, "query_key_value"):
        qkv = attn.query_key_value(hidden_states)
        qkv = qkv.view(bsz, q_len, -1, 3 * info.head_dim)
        query_states, key_states, value_states = qkv.chunk(3, dim=-1)
        return query_states, key_states, value_states
    raise ValueError(f"unsupported attention projection layout: {attn.__class__.__module__}.{attn.__class__.__name__}")


def _resolve_rope(attn):
    module_name = attn.__class__.__module__
    if "qwen3" in module_name:
        from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
    elif "qwen2" in module_name:
        from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
    elif "smollm3" in module_name:
        from transformers.models.smollm3.modeling_smollm3 import apply_rotary_pos_emb
    elif "gpt_neox" in module_name:
        from transformers.models.gpt_neox.modeling_gpt_neox import apply_rotary_pos_emb
    else:
        from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
    return apply_rotary_pos_emb


def _resolve_eager_attention(attn):
    module_name = attn.__class__.__module__
    try:
        if "qwen3" in module_name:
            from transformers.models.qwen3.modeling_qwen3 import eager_attention_forward
        elif "qwen2" in module_name:
            from transformers.models.qwen2.modeling_qwen2 import eager_attention_forward
        elif "smollm3" in module_name:
            from transformers.models.smollm3.modeling_smollm3 import eager_attention_forward
        elif "gpt_neox" in module_name:
            from transformers.models.gpt_neox.modeling_gpt_neox import eager_attention_forward
        elif "llama" in module_name:
            from transformers.models.llama.modeling_llama import eager_attention_forward
        else:
            return None
        return eager_attention_forward
    except Exception:  # pragma: no cover
        return None


@contextmanager
def patched_policy_layers(
    model,
    info,
    layers: list[int],
    *,
    factor: int,
    edit_mode: str = "reuse",
    edit_target: str = "kv",
    rank: int | None = None,
    quant_bits: int | None = None,
    rank_basis_source: str = "weight_svd",
    output_healing: str | None = None,
):
    if edit_target not in {"k", "v", "kv"}:
        raise ValueError(f"unknown KV edit target: {edit_target}")
    originals = []
    depth_reuse_store: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    try:
        source_layers = sorted({int(layer) - 1 for layer in layers if edit_mode == "prev_layer" and int(layer) > 0})
        target_layers = sorted(int(layer) for layer in layers)
        if edit_mode == "prev_layer":
            bad = [layer for layer in target_layers if layer <= 0]
            if bad:
                raise ValueError(f"prev_layer depth reuse cannot edit first layer(s): {bad}")
            overlap = set(source_layers) & set(target_layers)
            if overlap:
                raise ValueError(f"adjacent depth-reuse edits are unsupported because layer(s) {sorted(overlap)} must be clean sources")
        for layer in source_layers:
            attn = get_attention_module(model, info, layer)
            originals.append((attn, attn.forward))
            _attention_forward_with_kv_edit(
                attn,
                info,
                factor=1,
                edit_mode="identity",
                edit_target=edit_target,
                rank=None,
                quant_bits=None,
                rank_basis_source=rank_basis_source,
                layer=layer,
                depth_reuse_store=depth_reuse_store,
                capture_depth_reuse=True,
                output_healing=output_healing,
            )
        for layer in target_layers:
            attn = get_attention_module(model, info, layer)
            originals.append((attn, attn.forward))
            _attention_forward_with_kv_edit(
                attn,
                info,
                factor=factor,
                edit_mode=edit_mode,
                edit_target=edit_target,
                rank=rank,
                quant_bits=quant_bits,
                rank_basis_source=rank_basis_source,
                layer=layer,
                depth_reuse_store=depth_reuse_store if edit_mode == "prev_layer" else None,
                reuse_source_layer=layer - 1 if edit_mode == "prev_layer" else None,
                output_healing=output_healing,
            )
        yield
    finally:
        for attn, original in originals:
            attn.forward = original


@contextmanager
def patched_layerwise_kv_edits(
    model,
    info,
    layer_edits: list[dict],
    *,
    edit_target: str = "kv",
    rank_basis_source: str = "weight_svd",
    output_healing: str | None = None,
):
    """Patch multiple attention layers with heterogeneous KV edit configs."""

    if edit_target not in {"k", "v", "kv"}:
        raise ValueError(f"unknown KV edit target: {edit_target}")
    originals = []
    depth_reuse_store: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    try:
        combined_edits = _combine_layer_edits(layer_edits)
        target_layers = {int(edit["layer"]) for edit in combined_edits}
        depth_reuse_layers = {int(edit["layer"]) for edit in combined_edits if str(edit.get("edit_mode", "reuse")) == "prev_layer"}
        bad = [layer for layer in depth_reuse_layers if layer <= 0]
        if bad:
            raise ValueError(f"prev_layer depth reuse cannot edit first layer(s): {bad}")
        source_layers = {layer - 1 for layer in depth_reuse_layers}
        overlap = source_layers & target_layers
        if overlap:
            raise ValueError(f"adjacent depth-reuse edits are unsupported because layer(s) {sorted(overlap)} must be clean sources")
        for layer in sorted(source_layers):
            attn = get_attention_module(model, info, layer)
            originals.append((attn, attn.forward))
            _attention_forward_with_kv_edit(
                attn,
                info,
                factor=1,
                edit_mode="identity",
                edit_target=edit_target,
                rank=None,
                quant_bits=None,
                rank_basis_source=rank_basis_source,
                layer=layer,
                depth_reuse_store=depth_reuse_store,
                capture_depth_reuse=True,
                output_healing=output_healing,
            )
        for edit in combined_edits:
            layer = int(edit["layer"])
            attn = get_attention_module(model, info, layer)
            originals.append((attn, attn.forward))
            edit_mode = str(edit.get("edit_mode", "reuse"))
            edit_rank_basis_source = edit.get("rank_basis_source") or rank_basis_source
            edit_rank_basis_source = str(edit_rank_basis_source)
            _attention_forward_with_kv_edit(
                attn,
                info,
                factor=int(edit.get("factor", 1) or 1),
                edit_mode=edit_mode,
                edit_target=edit_target,
                rank=edit.get("rank"),
                quant_bits=edit.get("quant_bits"),
                rank_basis_source=edit_rank_basis_source,
                layer=layer,
                depth_reuse_store=depth_reuse_store if edit_mode == "prev_layer" else None,
                reuse_source_layer=layer - 1 if edit_mode == "prev_layer" else None,
                head_indices=edit.get("head_indices"),
                head_token_budgets=edit.get("head_token_budgets"),
                token_budget_sink_tokens=int(edit.get("token_budget_sink_tokens", 1) or 1),
                token_budget_selector=str(edit.get("token_budget_selector", "recent")),
                output_healing=output_healing,
            )
        yield
    finally:
        for attn, original in originals:
            attn.forward = original


def _parse_head_indices(edit: dict) -> list[int]:
    if edit.get("head_indices") is not None:
        value = edit.get("head_indices")
        if isinstance(value, (list, tuple)):
            return [int(item) for item in value]
        return [int(value)]
    head_or_group = edit.get("head_or_group")
    if isinstance(head_or_group, int):
        return [int(head_or_group)]
    if isinstance(head_or_group, str) and head_or_group.startswith("kv_head_"):
        return [int(head_or_group.rsplit("_", 1)[-1])]
    return []


def _combine_layer_edits(layer_edits: list[dict]) -> list[dict]:
    """Merge multiple per-head rows that target the same layer."""

    combined: list[dict] = []
    drop_by_layer: dict[tuple[int, str, str], dict] = {}
    token_by_layer: dict[tuple[int, str, str], dict] = {}
    for edit in layer_edits:
        mode = str(edit.get("edit_mode", "reuse"))
        if mode not in {"drop_heads", "token_budget"}:
            combined.append(dict(edit))
            continue
        layer = int(edit["layer"])
        key = (layer, mode, str(edit.get("edit_target", "kv")))
        if mode == "token_budget":
            current = token_by_layer.get(key)
            if current is None:
                current = dict(edit)
                current["head_token_budgets"] = {}
                current["saved_kv_bytes"] = 0.0
                current["saved_fraction"] = 0.0
                token_by_layer[key] = current
            retained = float(edit.get("retained_fraction", edit.get("actual_budget", edit.get("budget", 1.0))))
            for head in _parse_head_indices(edit):
                previous = current["head_token_budgets"].get(int(head), 1.0)
                current["head_token_budgets"][int(head)] = min(float(previous), retained)
            current["saved_kv_bytes"] = float(current.get("saved_kv_bytes", 0.0)) + float(edit.get("saved_kv_bytes", 0.0))
            current["saved_fraction"] = float(current.get("saved_fraction", 0.0)) + float(edit.get("saved_fraction", 0.0))
            current["token_budget_sink_tokens"] = int(edit.get("token_budget_sink_tokens", current.get("token_budget_sink_tokens", 1)) or 1)
            current["token_budget_selector"] = str(edit.get("token_budget_selector", current.get("token_budget_selector", "recent")))
            continue
        current = drop_by_layer.get(key)
        if current is None:
            current = dict(edit)
            current["head_indices"] = []
            current["saved_kv_bytes"] = 0.0
            current["saved_fraction"] = 0.0
            drop_by_layer[key] = current
        current["head_indices"] = sorted(set(current["head_indices"]) | set(_parse_head_indices(edit)))
        current["saved_kv_bytes"] = float(current.get("saved_kv_bytes", 0.0)) + float(edit.get("saved_kv_bytes", 0.0))
        current["saved_fraction"] = float(current.get("saved_fraction", 0.0)) + float(edit.get("saved_fraction", 0.0))
    combined.extend(drop_by_layer.values())
    combined.extend(token_by_layer.values())
    return sorted(combined, key=lambda row: int(row["layer"]))


def run_hf_architecture_decision(
    *,
    e3_json: str,
    model_key: str,
    factor: int,
    edit_mode: str,
    edit_target: str,
    rank: int | None,
    rank_basis_source: str,
    fraction: float,
    seed: int,
    max_examples: int,
    max_length: int,
    pooling: str,
    dtype: str,
) -> dict:
    with open(e3_json) as f:
        e3 = json.load(f)
    rows = e3["rows"]
    texts = e3.get("texts") or [
        "Grouped-query attention reduces key value cache memory but can damage layers that depend strongly on shared KV states.",
        "A diagnostic should predict which architecture edits cause quality degradation before expensive fine tuning.",
        "Layer specific interventions reveal whether preserving high score layers protects language model quality.",
        "Random layer compression should sit between targeted protection and targeted damage if the score is meaningful.",
    ]
    texts = texts[:max_examples]
    model, tokenizer, registry = load_hf_model(model_key, dtype=dtype)
    info = infer_model_info(model)
    _, clean_loss, clean_ppl = evaluate_model(model, tokenizer, texts, max_length=max_length, pooling=pooling)
    policy_rows = []
    for policy in ["protect_high", "damage_high", "random"]:
        layers = select_policy_layers(rows, policy=policy, fraction=fraction, seed=seed)
        with patched_policy_layers(
            model,
            info,
            layers,
            factor=factor,
            edit_mode=edit_mode,
            edit_target=edit_target,
            rank=rank,
            rank_basis_source=rank_basis_source,
        ):
            _, loss, ppl = evaluate_model(model, tokenizer, texts, max_length=max_length, pooling=pooling)
        policy_rows.append({
            "model_key": model_key,
            "model": registry["name"],
            "policy": policy,
            "edited_layers": layers,
            "edited_fraction": fraction,
            "kv_edit_factor": factor,
            "kv_edit_mode": edit_mode,
            "kv_edit_target": edit_target,
            "kv_edit_rank": rank,
            "rank_basis_source": rank_basis_source,
            "endpoint_type": f"runtime_kv_head_{edit_mode}_{edit_target}",
            "kv_saving_proxy": float(fraction * (1.0 - 1.0 / max(factor, 1))),
            "clean_loss": clean_loss,
            "policy_loss": loss,
            "mean_degradation": float(loss - clean_loss),
            "clean_ppl": clean_ppl,
            "policy_ppl": ppl,
            "ppl_degradation": float(ppl - clean_ppl),
        })
    by_policy = {row["policy"]: row["mean_degradation"] for row in policy_rows}
    return {
        "experiment": "E4_hf_architecture_decision",
        "mode": "hf_measured",
        "note": "Measured layer-wise runtime KV reuse policies using E3 SN rankings. This is a structural-edit proxy, not fine-tuned architecture retraining.",
        "source_e3_json": e3_json,
        "policy_rows": policy_rows,
        "summary": {
            "n_policy_rows": len(policy_rows),
            "protect_high_mean_degradation": by_policy["protect_high"],
            "damage_high_mean_degradation": by_policy["damage_high"],
            "random_mean_degradation": by_policy["random"],
            "protect_vs_random_delta": float(by_policy["random"] - by_policy["protect_high"]),
            "damage_vs_random_delta": float(by_policy["damage_high"] - by_policy["random"]),
            "success": bool(by_policy["protect_high"] < by_policy["random"] < by_policy["damage_high"]),
        },
    }


def run_hf_layerwise_edit_scan(
    *,
    e3_json: str,
    model_key: str,
    factor: int,
    edit_mode: str,
    edit_target: str,
    rank: int | None,
    rank_basis_source: str,
    max_examples: int,
    max_length: int,
    pooling: str,
    dtype: str,
) -> dict:
    with open(e3_json) as f:
        e3 = json.load(f)
    rows = e3["rows"]
    texts = e3.get("texts") or [
        "Grouped-query attention reduces key value cache memory but can damage layers that depend strongly on shared KV states.",
        "A diagnostic should predict which architecture edits cause quality degradation before expensive fine tuning.",
        "Layer specific interventions reveal whether preserving high score layers protects language model quality.",
        "Random layer compression should sit between targeted protection and targeted damage if the score is meaningful.",
    ]
    texts = texts[:max_examples]
    model, tokenizer, registry = load_hf_model(model_key, dtype=dtype)
    info = infer_model_info(model)
    _, clean_loss, clean_ppl = evaluate_model(model, tokenizer, texts, max_length=max_length, pooling=pooling)
    scan_rows = []
    for layer, sn_score in layer_sn_scores(rows):
        with patched_policy_layers(
            model,
            info,
            [layer],
            factor=factor,
            edit_mode=edit_mode,
            edit_target=edit_target,
            rank=rank,
            rank_basis_source=rank_basis_source,
        ):
            _, loss, ppl = evaluate_model(model, tokenizer, texts, max_length=max_length, pooling=pooling)
        scan_rows.append({
            "model_key": model_key,
            "model": registry["name"],
            "layer": int(layer),
            "sn_diff": float(sn_score),
            "kv_edit_factor": factor,
            "kv_edit_mode": edit_mode,
            "kv_edit_target": edit_target,
            "kv_edit_rank": rank,
            "rank_basis_source": rank_basis_source,
            "endpoint_type": f"runtime_kv_head_{edit_mode}_{edit_target}",
            "clean_loss": clean_loss,
            "edited_loss": loss,
            "mean_degradation": float(loss - clean_loss),
            "clean_ppl": clean_ppl,
            "edited_ppl": ppl,
            "ppl_degradation": float(ppl - clean_ppl),
        })
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    corr = None
    if len(scan_rows) >= 3 and len({row["sn_diff"] for row in scan_rows}) >= 2:
        corr = bootstrap_spearman_ci(
            [row["sn_diff"] for row in scan_rows],
            [row["mean_degradation"] for row in scan_rows],
            n_boot=500,
            seed=141,
        ).to_dict()
    return {
        "experiment": "E4_hf_layerwise_edit_scan",
        "mode": "hf_measured",
        "note": "Layerwise single-layer structural edit scan for checking whether SN ranks the requested KV-cache-saving endpoint.",
        "source_e3_json": e3_json,
        "rows": scan_rows,
        "summary": {
            "n_rows": len(scan_rows),
            "clean_loss": clean_loss,
            "clean_ppl": clean_ppl,
            "sn_structural_edit_spearman": corr,
            "mean_degradation": float(np.mean([row["mean_degradation"] for row in scan_rows])) if scan_rows else float("nan"),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--e3-json", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--factor", type=int, default=2)
    parser.add_argument("--edit-mode", choices=["reuse", "mean", "low_rank", "prev_layer"], default="reuse")
    parser.add_argument("--edit-target", choices=["k", "v", "kv"], default="kv")
    parser.add_argument("--rank", type=int, default=None)
    parser.add_argument("--rank-basis-source", choices=["weight_svd", "activation_pca", "activation_pca_mean"], default="weight_svd")
    parser.add_argument("--scan-layers", action="store_true", help="Measure every layer edited alone instead of three E4 policies")
    parser.add_argument("--fraction", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-examples", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--pooling", choices=["mean", "last"], default="mean")
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--output", default=os.path.join(RESULT_DIR, "e4_hf_architecture_decision.json"))
    args = parser.parse_args()
    if args.scan_layers:
        result = run_hf_layerwise_edit_scan(
            e3_json=args.e3_json,
            model_key=args.model,
            factor=args.factor,
            edit_mode=args.edit_mode,
            edit_target=args.edit_target,
            rank=args.rank,
            rank_basis_source=args.rank_basis_source,
            max_examples=args.max_examples,
            max_length=args.max_length,
            pooling=args.pooling,
            dtype=args.dtype,
        )
    else:
        result = run_hf_architecture_decision(
            e3_json=args.e3_json,
            model_key=args.model,
            factor=args.factor,
            edit_mode=args.edit_mode,
            edit_target=args.edit_target,
            rank=args.rank,
            rank_basis_source=args.rank_basis_source,
            fraction=args.fraction,
            seed=args.seed,
            max_examples=args.max_examples,
            max_length=args.max_length,
            pooling=args.pooling,
            dtype=args.dtype,
        )
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
