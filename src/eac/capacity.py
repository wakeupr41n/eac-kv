#!/usr/bin/env python3
"""Utilities for edit-aligned KV capacity diagnostics.

The EAC track treats every architecture edit as a budgeted intervention.  A
scan row records the local degradation for one layer under one retained KV
budget; policy code then combines those rows into equal-saving allocations.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

import numpy as np


EPS = 1e-12

EDIT_FAMILIES = {"head-share", "rank-compress", "rank-convert", "depth-reuse", "precision-quant"}
POLICIES = {
    "eac",
    "eac_knapsack",
    "uniform",
    "random",
    "sn",
    "entropy",
    "svd",
    "covariance",
    "effective_rank",
    "sota_heuristic",
    "sn_greedy",
    "entropy_greedy",
    "svd_greedy",
    "covariance_greedy",
    "effective_rank_greedy",
    "sota_greedy",
    "pyramid",
    "yoco_static",
}
POLICY_SCORE_FIELDS = {
    "sn": "sn_sym",
    "entropy": "attention_entropy",
    "svd": "svd_error",
    "covariance": "activation_covariance",
    "effective_rank": "activation_effective_rank",
    "sota_heuristic": "sota_heuristic_score",
    "sn_greedy": "sn_sym",
    "entropy_greedy": "attention_entropy",
    "svd_greedy": "svd_error",
    "covariance_greedy": "activation_covariance",
    "effective_rank_greedy": "activation_effective_rank",
    "sota_greedy": "sota_heuristic_score",
}
PROXY_GREEDY_POLICIES = {
    "sn_greedy",
    "entropy_greedy",
    "svd_greedy",
    "covariance_greedy",
    "effective_rank_greedy",
    "sota_greedy",
}


@dataclass(frozen=True)
class EditConfig:
    """Concrete runtime edit settings for one abstract retained budget."""

    edit_family: str
    requested_budget: float
    actual_budget: float
    saved_fraction: float
    edit_mode: str
    factor: int
    rank: int | None
    quant_bits: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def parse_float_list(spec: str | Iterable[float]) -> list[float]:
    """Parse comma-separated floats and keep unique values in descending order."""

    if isinstance(spec, str):
        values = [float(part.strip()) for part in spec.split(",") if part.strip()]
    else:
        values = [float(value) for value in spec]
    if not values:
        raise ValueError("at least one budget is required")
    for value in values:
        if value <= 0.0 or value > 1.0:
            raise ValueError(f"budgets must be in (0, 1], got {value}")
    return sorted(set(values), reverse=True)


def parse_budget_list_for_edit_family(edit_family: str, spec: str | Iterable[float]) -> list[float]:
    """Parse retained-budget values with edit-family-specific bounds."""

    if isinstance(spec, str):
        values = [float(part.strip()) for part in spec.split(",") if part.strip()]
    else:
        values = [float(value) for value in spec]
    if not values:
        raise ValueError("at least one budget is required")
    for value in values:
        lower_ok = value >= 0.0 if edit_family == "depth-reuse" else value > 0.0
        if not lower_ok or value > 1.0:
            bound = "[0, 1]" if edit_family == "depth-reuse" else "(0, 1]"
            raise ValueError(f"{edit_family} budgets must be in {bound}, got {value}")
    return sorted(set(values), reverse=True)


def _nearest_divisor_factor(requested_factor: int, n_units: int) -> int:
    if requested_factor <= 1 or n_units <= 1:
        return 1
    divisors = [div for div in range(2, n_units + 1) if n_units % div == 0]
    if not divisors:
        return 1
    below = [div for div in divisors if div <= requested_factor]
    if below:
        return max(below)
    return min(divisors)


def edit_config_for_budget(
    edit_family: str,
    budget: float,
    *,
    n_kv_heads: int,
    head_dim: int,
) -> EditConfig:
    """Map an abstract retained KV fraction to a feasible edit config.

    ``budget`` is retained capacity, so ``0.5`` means a 50% KV saving target for
    that layer. Head-sharing and depth-reuse are quantized by available KV-head
    divisors; rank-compress/rank-convert are quantized by the retained channel
    rank; precision quantization is quantized to an integer bit width relative
    to fp16 storage.
    """

    if edit_family not in EDIT_FAMILIES:
        raise ValueError(f"unknown edit family: {edit_family}")
    if edit_family == "depth-reuse":
        if budget < 0.0 or budget > 1.0:
            raise ValueError(f"depth-reuse budget must be in [0, 1], got {budget}")
    elif budget <= 0.0 or budget > 1.0:
        raise ValueError(f"budget must be in (0, 1], got {budget}")
    n_kv_heads = max(1, int(n_kv_heads))
    head_dim = max(1, int(head_dim))
    if edit_family == "head-share":
        requested_factor = max(1, int(round(1.0 / budget)))
        factor = _nearest_divisor_factor(requested_factor, n_kv_heads)
        actual_budget = 1.0 / factor
        return EditConfig(edit_family, float(budget), actual_budget, 1.0 - actual_budget, "reuse", factor, None)
    if edit_family in {"rank-compress", "rank-convert"}:
        full_rank_proxy = n_kv_heads * head_dim
        rank = max(1, int(np.ceil(full_rank_proxy * budget)))
        rank = min(rank, full_rank_proxy)
        actual_budget = rank / float(full_rank_proxy)
        edit_mode = "low_rank" if edit_family == "rank-compress" else "rank_convert"
        return EditConfig(edit_family, float(budget), actual_budget, 1.0 - actual_budget, edit_mode, 1, rank, None)
    if edit_family == "precision-quant":
        quant_bits = max(2, int(np.ceil(16.0 * budget)))
        quant_bits = min(16, quant_bits)
        actual_budget = quant_bits / 16.0
        return EditConfig(edit_family, float(budget), actual_budget, 1.0 - actual_budget, "fake_quant", 1, None, quant_bits)
    if budget >= 1.0:
        return EditConfig(edit_family, float(budget), 1.0, 0.0, "prev_layer", 1, None, None)
    # A layer that reuses the previous layer's K/V no longer needs its own K/V
    # cache entry. The source layer must remain unedited; policy code enforces
    # this adjacent-layer exclusion.
    return EditConfig(edit_family, float(budget), 0.0, 1.0, "prev_layer", 1, None, None)


def unique_edit_configs(
    edit_family: str,
    budgets: str | Iterable[float],
    *,
    n_kv_heads: int,
    head_dim: int,
) -> list[EditConfig]:
    """Return feasible, de-duplicated edit configs for a model."""

    configs = [
        edit_config_for_budget(edit_family, budget, n_kv_heads=n_kv_heads, head_dim=head_dim)
        for budget in parse_budget_list_for_edit_family(edit_family, budgets)
    ]
    by_key: dict[tuple, EditConfig] = {}
    for config in configs:
        key = (config.edit_mode, config.factor, config.rank, config.quant_bits, round(config.actual_budget, 12))
        by_key.setdefault(key, config)
    return sorted(by_key.values(), key=lambda item: item.actual_budget, reverse=True)


def layer_base_kv_bytes(row: dict) -> float:
    """Infer original per-layer KV bytes from a scan row."""

    saved_fraction = float(row.get("saved_fraction", 0.0))
    saved_bytes = float(row.get("saved_kv_bytes", 0.0))
    if saved_fraction > EPS and saved_bytes > 0.0:
        return saved_bytes / saved_fraction
    return float(row.get("base_kv_bytes", 0.0))


def positive_degradation(row: dict, endpoint: str = "local_nll_delta") -> float:
    """Return a non-negative degradation for allocation costs."""

    return max(0.0, float(row.get(endpoint, row.get("local_nll_delta", 0.0))))


def compute_layer_need(rows: Iterable[dict], *, endpoint: str = "local_nll_delta") -> list[dict]:
    """Compute EAC AUC and marginal costs per layer from scan rows."""

    grouped: dict[tuple, list[dict]] = {}
    for row in rows:
        key = (row.get("model_id"), row.get("dataset"), row.get("edit_family"), int(row["layer"]))
        grouped.setdefault(key, []).append(dict(row))
    needs = []
    for (model_id, dataset, edit_family, layer), layer_rows in sorted(grouped.items(), key=lambda item: item[0]):
        options = _layer_options(layer_rows, endpoint=endpoint)
        x = np.asarray([opt["saved_fraction"] for opt in options], dtype=np.float64)
        y = np.asarray([positive_degradation(opt, endpoint=endpoint) for opt in options], dtype=np.float64)
        kv_need_auc = _trapezoid_auc(y, x) if len(options) >= 2 else float(y[0] if len(y) else 0.0)
        base_bytes = max((layer_base_kv_bytes(opt) for opt in options), default=0.0)
        needs.append({
            "model_id": model_id,
            "dataset": dataset,
            "edit_family": edit_family,
            "layer": int(layer),
            "metric_name": f"eac_{str(edit_family).replace('-', '_')}",
            "kv_need_auc": kv_need_auc,
            "max_local_degradation": float(max(y) if len(y) else 0.0),
            "base_kv_bytes": float(base_bytes),
            "n_budget_points": int(len(options)),
        })
    return needs


def _trapezoid_auc(y: np.ndarray, x: np.ndarray) -> float:
    """NumPy-version-safe trapezoid integration."""

    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))


def _clean_option(example: dict) -> dict:
    clean = dict(example)
    clean.update({
        "budget": 1.0,
        "actual_budget": 1.0,
        "saved_fraction": 0.0,
        "saved_kv_bytes": 0.0,
        "local_kl": 0.0,
        "local_nll_delta": 0.0,
    })
    return clean


def _layer_options(layer_rows: list[dict], *, endpoint: str) -> list[dict]:
    by_saved: dict[float, dict] = {0.0: _clean_option(layer_rows[0])}
    for row in layer_rows:
        saved = float(row.get("saved_fraction", 0.0))
        current = by_saved.get(saved)
        if current is None or positive_degradation(row, endpoint=endpoint) < positive_degradation(current, endpoint=endpoint):
            by_saved[saved] = dict(row)
    return [by_saved[key] for key in sorted(by_saved)]


def _group_options_by_layer(rows: Iterable[dict], *, endpoint: str) -> dict[int, list[dict]]:
    grouped: dict[int, list[dict]] = {}
    for row in rows:
        grouped.setdefault(int(row["layer"]), []).append(dict(row))
    return {layer: _layer_options(layer_rows, endpoint=endpoint) for layer, layer_rows in grouped.items()}


def allocate_capacity_policy(
    rows: Iterable[dict],
    *,
    target_saving: float,
    policy: str = "eac",
    endpoint: str = "local_nll_delta",
    seed: int = 42,
) -> dict:
    """Allocate layer budgets at a fixed total KV-saving target."""

    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}; choose one of {sorted(POLICIES)}")
    if target_saving < 0.0 or target_saving > 1.0:
        raise ValueError("target_saving must be in [0, 1]")
    rows = [dict(row) for row in rows]
    if not rows:
        return _empty_allocation(target_saving=target_saving, policy=policy, endpoint=endpoint)
    by_layer = _group_options_by_layer(rows, endpoint=endpoint)
    base_by_layer = {
        layer: max((layer_base_kv_bytes(option) for option in options), default=0.0)
        for layer, options in by_layer.items()
    }
    fallback_base = max((value for value in base_by_layer.values() if value > 0.0), default=1.0)
    base_by_layer = {layer: (value if value > 0.0 else fallback_base) for layer, value in base_by_layer.items()}
    total_base = float(sum(base_by_layer.values()))
    target_bytes = float(target_saving * total_base)
    if policy == "uniform":
        if _is_depth_reuse_group(rows):
            selected = _depth_reuse_uniform_selection(by_layer, base_by_layer, target_bytes)
        else:
            selected = _uniform_selection(by_layer, base_by_layer, target_bytes)
    elif policy == "random":
        if _is_depth_reuse_group(rows):
            selected = _depth_reuse_greedy_selection(by_layer, base_by_layer, target_bytes, endpoint=endpoint, seed=seed, randomize=True)
        else:
            selected = _greedy_selection(by_layer, base_by_layer, target_bytes, endpoint=endpoint, seed=seed, randomize=True)
    elif policy == "eac":
        if _is_depth_reuse_group(rows):
            selected = _depth_reuse_greedy_selection(by_layer, base_by_layer, target_bytes, endpoint=endpoint, seed=seed, randomize=False)
        else:
            selected = _greedy_selection(by_layer, base_by_layer, target_bytes, endpoint=endpoint, seed=seed, randomize=False)
    elif policy == "eac_knapsack":
        if _is_depth_reuse_group(rows):
            selected = _depth_reuse_greedy_selection(by_layer, base_by_layer, target_bytes, endpoint=endpoint, seed=seed, randomize=False)
        else:
            selected = _knapsack_selection(by_layer, base_by_layer, target_bytes, endpoint=endpoint)
    elif policy == "pyramid":
        layer_order = _pyramid_layer_order(by_layer)
        if _is_depth_reuse_group(rows):
            selected = _depth_reuse_order_selection(by_layer, base_by_layer, target_bytes, layer_order=layer_order)
        else:
            selected = _ordered_incremental_selection(by_layer, base_by_layer, target_bytes, layer_order=layer_order)
    elif policy == "yoco_static":
        layer_order = _upper_alternating_layer_order(by_layer)
        if _is_depth_reuse_group(rows):
            selected = _depth_reuse_order_selection(by_layer, base_by_layer, target_bytes, layer_order=layer_order)
        else:
            selected = _ordered_incremental_selection(by_layer, base_by_layer, target_bytes, layer_order=layer_order)
    elif policy in PROXY_GREEDY_POLICIES:
        if _is_depth_reuse_group(rows):
            selected = _depth_reuse_proxy_greedy_selection(by_layer, base_by_layer, target_bytes, policy=policy, seed=seed)
        else:
            selected = _proxy_greedy_selection(by_layer, base_by_layer, target_bytes, policy=policy, seed=seed)
    else:
        if _is_depth_reuse_group(rows):
            selected = _depth_reuse_score_order_selection(by_layer, base_by_layer, target_bytes, policy=policy)
        else:
            selected = _score_order_selection(by_layer, base_by_layer, target_bytes, policy=policy)
    allocation_rows = _selected_rows(selected, base_by_layer, endpoint=endpoint)
    achieved_bytes = float(sum(row["saved_kv_bytes"] for row in allocation_rows))
    predicted_nll_delta = float(sum(row["predicted_local_nll_delta"] for row in allocation_rows))
    predicted_kl = float(sum(row["predicted_local_kl"] for row in allocation_rows))
    endpoint_field = "predicted_local_kl" if endpoint == "local_kl" else "predicted_local_nll_delta"
    predicted_endpoint = float(sum(row[endpoint_field] for row in allocation_rows))
    return {
        "allocation_policy": policy,
        "allocation_endpoint": endpoint,
        "target_saving_fraction": float(target_saving),
        "achieved_saving_fraction": float(achieved_bytes / (total_base + EPS)),
        "target_saved_kv_bytes": target_bytes,
        "achieved_saved_kv_bytes": achieved_bytes,
        "predicted_local_endpoint_sum": predicted_endpoint,
        "predicted_local_nll_delta_sum": predicted_nll_delta,
        "predicted_local_kl_sum": predicted_kl,
        "allocation_rows": allocation_rows,
        "n_layers": int(len(by_layer)),
    }


def _empty_allocation(*, target_saving: float, policy: str, endpoint: str = "local_nll_delta") -> dict:
    return {
        "allocation_policy": policy,
        "target_saving_fraction": float(target_saving),
        "allocation_endpoint": endpoint,
        "achieved_saving_fraction": 0.0,
        "target_saved_kv_bytes": 0.0,
        "achieved_saved_kv_bytes": 0.0,
        "predicted_local_endpoint_sum": 0.0,
        "predicted_local_nll_delta_sum": 0.0,
        "predicted_local_kl_sum": 0.0,
        "allocation_rows": [],
        "n_layers": 0,
    }


def _uniform_selection(by_layer: dict[int, list[dict]], base_by_layer: dict[int, float], target_bytes: float) -> dict[int, dict]:
    """Allocate budget without looking at quality scores.

    A naive per-layer nearest-budget rule can select the clean option for every
    layer when the target sits between two discrete budgets. This round-robin
    rule keeps the achieved saving comparable to scored policies while staying
    intentionally blind to degradation estimates.
    """

    layers = sorted(by_layer)
    positions = {layer: 0 for layer in layers}
    saved = 0.0
    cursor = 0
    while saved + EPS < target_bytes:
        candidates = []
        for offset in range(len(layers)):
            layer = layers[(cursor + offset) % len(layers)]
            pos = positions[layer]
            options = by_layer[layer]
            if pos + 1 >= len(options):
                continue
            current = options[pos]
            nxt = options[pos + 1]
            delta_saved = (float(nxt.get("saved_fraction", 0.0)) - float(current.get("saved_fraction", 0.0))) * base_by_layer[layer]
            if delta_saved > EPS:
                candidates.append((layer, delta_saved, offset))
        if not candidates:
            break
        layer, delta_saved, offset = min(candidates, key=lambda item: item[2])
        positions[layer] += 1
        saved += delta_saved
        cursor = (layers.index(layer) + 1) % len(layers)
    return {layer: by_layer[layer][pos] for layer, pos in positions.items()}


def _is_depth_reuse_group(rows: list[dict]) -> bool:
    families = {row.get("edit_family") for row in rows}
    modes = {row.get("edit_mode") for row in rows if row.get("edit_mode") is not None}
    return families == {"depth-reuse"} or modes == {"prev_layer"}


def _depth_reuse_edit_option(options: list[dict]) -> dict | None:
    candidates = [option for option in options if float(option.get("saved_fraction", 0.0)) > EPS]
    if not candidates:
        return None
    return max(candidates, key=lambda option: float(option.get("saved_fraction", 0.0)))


def _depth_reuse_can_select(layer: int, selected_layers: set[int]) -> bool:
    return layer > 0 and (layer - 1) not in selected_layers and (layer + 1) not in selected_layers


def _depth_reuse_uniform_selection(by_layer: dict[int, list[dict]], base_by_layer: dict[int, float], target_bytes: float) -> dict[int, dict]:
    selected = {layer: options[0] for layer, options in by_layer.items()}
    selected_layers: set[int] = set()
    saved = 0.0
    for layer in sorted(by_layer):
        option = _depth_reuse_edit_option(by_layer[layer])
        if option is None or not _depth_reuse_can_select(layer, selected_layers):
            continue
        selected[layer] = option
        selected_layers.add(layer)
        saved += float(option.get("saved_fraction", 0.0)) * base_by_layer[layer]
        if saved + EPS >= target_bytes:
            break
    return selected


def _depth_reuse_order_selection(
    by_layer: dict[int, list[dict]],
    base_by_layer: dict[int, float],
    target_bytes: float,
    *,
    layer_order: list[int],
) -> dict[int, dict]:
    selected = {layer: options[0] for layer, options in by_layer.items()}
    selected_layers: set[int] = set()
    saved = 0.0
    for layer in layer_order:
        if layer not in by_layer:
            continue
        option = _depth_reuse_edit_option(by_layer[layer])
        if option is None or not _depth_reuse_can_select(layer, selected_layers):
            continue
        selected[layer] = option
        selected_layers.add(layer)
        saved += float(option.get("saved_fraction", 0.0)) * base_by_layer[layer]
        if saved + EPS >= target_bytes:
            break
    return selected


def _depth_reuse_greedy_selection(
    by_layer: dict[int, list[dict]],
    base_by_layer: dict[int, float],
    target_bytes: float,
    *,
    endpoint: str,
    seed: int,
    randomize: bool,
) -> dict[int, dict]:
    rng = np.random.default_rng(seed)
    selected = {layer: options[0] for layer, options in by_layer.items()}
    selected_layers: set[int] = set()
    saved = 0.0
    while saved + EPS < target_bytes:
        candidates = []
        for layer, options in by_layer.items():
            if layer in selected_layers or not _depth_reuse_can_select(layer, selected_layers):
                continue
            option = _depth_reuse_edit_option(options)
            if option is None:
                continue
            delta_saved = float(option.get("saved_fraction", 0.0)) * base_by_layer[layer]
            if delta_saved <= EPS:
                continue
            delta_cost = positive_degradation(option, endpoint=endpoint)
            candidates.append((max(0.0, delta_cost) / delta_saved, float(rng.random()), layer, delta_saved, option))
        if not candidates:
            break
        if randomize:
            _, _, layer, delta_saved, option = candidates[int(rng.integers(0, len(candidates)))]
        else:
            _, _, layer, delta_saved, option = min(candidates, key=lambda item: (item[0], item[1]))
        selected[layer] = option
        selected_layers.add(layer)
        saved += delta_saved
    return selected


def _finite_score(value, *, default: float = float("inf")) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        return default
    return score if np.isfinite(score) else default


def _proxy_option_score(option: dict, *, policy: str) -> float:
    score_field = POLICY_SCORE_FIELDS[policy]
    return _finite_score(option.get(score_field))


def _proxy_delta_cost(current: dict, nxt: dict, *, policy: str) -> float:
    """Proxy-only marginal cost; does not inspect EAC local degradation fields."""

    current_saved = float(current.get("saved_fraction", 0.0))
    next_saved = float(nxt.get("saved_fraction", 0.0))
    delta_saved_fraction = max(0.0, next_saved - current_saved)
    current_score = _proxy_option_score(current, policy=policy)
    next_score = _proxy_option_score(nxt, policy=policy)
    if not np.isfinite(next_score):
        return float("inf")
    if not np.isfinite(current_score):
        current_score = next_score
    return max(0.0, next_score - current_score) + next_score * delta_saved_fraction


def _depth_reuse_proxy_greedy_selection(
    by_layer: dict[int, list[dict]],
    base_by_layer: dict[int, float],
    target_bytes: float,
    *,
    policy: str,
    seed: int,
) -> dict[int, dict]:
    rng = np.random.default_rng(seed)
    selected = {layer: options[0] for layer, options in by_layer.items()}
    selected_layers: set[int] = set()
    saved = 0.0
    while saved + EPS < target_bytes:
        candidates = []
        for layer, options in by_layer.items():
            if layer in selected_layers or not _depth_reuse_can_select(layer, selected_layers):
                continue
            option = _depth_reuse_edit_option(options)
            if option is None:
                continue
            delta_saved = float(option.get("saved_fraction", 0.0)) * base_by_layer[layer]
            if delta_saved <= EPS:
                continue
            score = _proxy_option_score(option, policy=policy)
            candidates.append((score / delta_saved, float(rng.random()), layer, delta_saved, option))
        if not candidates:
            break
        _, _, layer, delta_saved, option = min(candidates, key=lambda item: (item[0], item[1]))
        if not np.isfinite(_proxy_option_score(option, policy=policy)):
            break
        selected[layer] = option
        selected_layers.add(layer)
        saved += delta_saved
    return selected


def _depth_reuse_score_order_selection(
    by_layer: dict[int, list[dict]],
    base_by_layer: dict[int, float],
    target_bytes: float,
    *,
    policy: str,
) -> dict[int, dict]:
    score_field = POLICY_SCORE_FIELDS[policy]
    selected = {layer: options[0] for layer, options in by_layer.items()}
    selected_layers: set[int] = set()

    def layer_score(item: tuple[int, list[dict]]) -> float:
        values = []
        for row in item[1]:
            value = row.get(score_field)
            if value is None:
                continue
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                continue
            if np.isfinite(numeric):
                values.append(numeric)
        return float(np.mean(values)) if values else float("inf")

    saved = 0.0
    for layer, options in sorted(by_layer.items(), key=layer_score):
        option = _depth_reuse_edit_option(options)
        if option is None or not _depth_reuse_can_select(layer, selected_layers):
            continue
        selected[layer] = option
        selected_layers.add(layer)
        saved += float(option.get("saved_fraction", 0.0)) * base_by_layer[layer]
        if saved + EPS >= target_bytes:
            break
    return selected


def _greedy_selection(
    by_layer: dict[int, list[dict]],
    base_by_layer: dict[int, float],
    target_bytes: float,
    *,
    endpoint: str,
    seed: int,
    randomize: bool,
) -> dict[int, dict]:
    rng = np.random.default_rng(seed)
    positions = {layer: 0 for layer in by_layer}
    saved = 0.0
    while saved + EPS < target_bytes:
        candidates = []
        for layer, options in by_layer.items():
            pos = positions[layer]
            if pos + 1 >= len(options):
                continue
            current = options[pos]
            nxt = options[pos + 1]
            delta_saved = (float(nxt.get("saved_fraction", 0.0)) - float(current.get("saved_fraction", 0.0))) * base_by_layer[layer]
            if delta_saved <= EPS:
                continue
            delta_cost = positive_degradation(nxt, endpoint=endpoint) - positive_degradation(current, endpoint=endpoint)
            candidates.append((max(0.0, delta_cost) / delta_saved, float(rng.random()), layer, delta_saved))
        if not candidates:
            break
        if randomize:
            _, _, layer, delta_saved = candidates[int(rng.integers(0, len(candidates)))]
        else:
            _, _, layer, delta_saved = min(candidates, key=lambda item: (item[0], item[1]))
        positions[layer] += 1
        saved += delta_saved
    return {layer: by_layer[layer][pos] for layer, pos in positions.items()}


def _knapsack_selection(
    by_layer: dict[int, list[dict]],
    base_by_layer: dict[int, float],
    target_bytes: float,
    *,
    endpoint: str,
) -> dict[int, dict]:
    """Globally minimize predicted EAC cost under the scanned layer budgets."""

    states: dict[float, tuple[float, dict[int, dict]]] = {0.0: (0.0, {})}
    for layer in sorted(by_layer):
        next_states: dict[float, tuple[float, dict[int, dict]]] = {}
        for saved_so_far, (cost_so_far, selected_so_far) in states.items():
            for option in by_layer[layer]:
                saved = float(option.get("saved_fraction", 0.0)) * base_by_layer[layer]
                total_saved = round(saved_so_far + saved, 9)
                total_cost = cost_so_far + positive_degradation(option, endpoint=endpoint)
                selected = dict(selected_so_far)
                selected[layer] = option
                current = next_states.get(total_saved)
                if current is None or (total_cost, abs(total_saved - target_bytes)) < (current[0], abs(total_saved - target_bytes)):
                    next_states[total_saved] = (float(total_cost), selected)
        states = next_states
    feasible = [
        (cost, abs(saved - target_bytes), saved, selected)
        for saved, (cost, selected) in states.items()
        if saved + EPS >= target_bytes
    ]
    if not feasible:
        feasible = [(cost, abs(saved - target_bytes), saved, selected) for saved, (cost, selected) in states.items()]
    _, _, _, selected = min(feasible, key=lambda item: (item[1], item[0], item[2]))
    return selected


def _ordered_incremental_selection(
    by_layer: dict[int, list[dict]],
    base_by_layer: dict[int, float],
    target_bytes: float,
    *,
    layer_order: list[int],
) -> dict[int, dict]:
    """Spend KV-saving budget in a fixed layer order, ignoring measured EAC costs."""

    positions = {layer: 0 for layer in by_layer}
    saved = 0.0
    for layer in layer_order:
        if layer not in by_layer:
            continue
        options = by_layer[layer]
        while saved + EPS < target_bytes and positions[layer] + 1 < len(options):
            current = options[positions[layer]]
            nxt = options[positions[layer] + 1]
            delta_saved = (float(nxt.get("saved_fraction", 0.0)) - float(current.get("saved_fraction", 0.0))) * base_by_layer[layer]
            if delta_saved <= EPS:
                break
            positions[layer] += 1
            saved += delta_saved
        if saved + EPS >= target_bytes:
            break
    return {layer: by_layer[layer][pos] for layer, pos in positions.items()}


def _proxy_greedy_selection(
    by_layer: dict[int, list[dict]],
    base_by_layer: dict[int, float],
    target_bytes: float,
    *,
    policy: str,
    seed: int,
) -> dict[int, dict]:
    rng = np.random.default_rng(seed)
    positions = {layer: 0 for layer in by_layer}
    saved = 0.0
    while saved + EPS < target_bytes:
        candidates = []
        for layer, options in by_layer.items():
            pos = positions[layer]
            if pos + 1 >= len(options):
                continue
            current = options[pos]
            nxt = options[pos + 1]
            delta_saved = (float(nxt.get("saved_fraction", 0.0)) - float(current.get("saved_fraction", 0.0))) * base_by_layer[layer]
            if delta_saved <= EPS:
                continue
            delta_cost = _proxy_delta_cost(current, nxt, policy=policy)
            candidates.append((delta_cost / delta_saved, float(rng.random()), layer, delta_saved))
        if not candidates:
            break
        best = min(candidates, key=lambda item: (item[0], item[1]))
        if not np.isfinite(best[0]):
            break
        _, _, layer, delta_saved = best
        positions[layer] += 1
        saved += delta_saved
    return {layer: by_layer[layer][pos] for layer, pos in positions.items()}


def _pyramid_layer_order(by_layer: dict[int, list[dict]]) -> list[int]:
    """PyramidKV-style static prior: later layers receive more aggressive compression."""

    return sorted(by_layer, reverse=True)


def _upper_alternating_layer_order(by_layer: dict[int, list[dict]]) -> list[int]:
    """YOCO-style static prior: reuse/compress alternating upper layers first."""

    layers = sorted(by_layer)
    if not layers:
        return []
    split = len(layers) // 2
    upper = layers[split:]
    lower = layers[:split]
    anchor_parity = upper[-1] % 2
    primary = [layer for layer in reversed(upper) if layer % 2 == anchor_parity]
    secondary = [layer for layer in reversed(upper) if layer % 2 != anchor_parity]
    return primary + secondary + list(reversed(lower))


def _score_order_selection(
    by_layer: dict[int, list[dict]],
    base_by_layer: dict[int, float],
    target_bytes: float,
    *,
    policy: str,
) -> dict[int, dict]:
    score_field = POLICY_SCORE_FIELDS[policy]
    selected = {layer: options[0] for layer, options in by_layer.items()}
    def layer_score(item: tuple[int, list[dict]]) -> float:
        values = []
        for row in item[1]:
            value = row.get(score_field)
            if value is None:
                continue
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                continue
            if np.isfinite(numeric):
                values.append(numeric)
        return float(np.mean(values)) if values else float("inf")
    saved = 0.0
    for layer, options in sorted(by_layer.items(), key=layer_score):
        selected[layer] = options[-1]
        saved += float(options[-1].get("saved_fraction", 0.0)) * base_by_layer[layer]
        if saved + EPS >= target_bytes:
            break
    return selected


def _selected_rows(selected: dict[int, dict], base_by_layer: dict[int, float], *, endpoint: str) -> list[dict]:
    rows = []
    for layer, option in sorted(selected.items()):
        saved_fraction = float(option.get("saved_fraction", 0.0))
        if saved_fraction <= EPS:
            continue
        predicted_nll_delta = max(0.0, float(option.get("local_nll_delta", 0.0)))
        predicted_kl = max(0.0, float(option.get("local_kl", 0.0)))
        predicted_endpoint = predicted_kl if endpoint == "local_kl" else predicted_nll_delta
        rows.append({
            "layer": int(layer),
            "edit_family": option.get("edit_family"),
            "budget": float(option.get("budget", option.get("actual_budget", 1.0))),
            "actual_budget": float(option.get("actual_budget", option.get("budget", 1.0))),
            "saved_fraction": saved_fraction,
            "saved_kv_bytes": float(saved_fraction * base_by_layer[layer]),
            "edit_mode": option.get("edit_mode"),
            "factor": int(option.get("factor", 1) or 1),
            "rank": option.get("rank"),
            "quant_bits": option.get("quant_bits"),
            "rank_basis_source": option.get("rank_basis_source"),
            "predicted_local_endpoint": predicted_endpoint,
            "predicted_local_nll_delta": predicted_nll_delta,
            "predicted_local_kl": predicted_kl,
        })
    return rows
