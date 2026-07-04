#!/usr/bin/env python3
"""Build and evaluate per-head token-budget policies from EAC scans."""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

try:
    from eac.edits import patched_layerwise_kv_edits
    from eac.measure import DEFAULT_TEXTS, MODEL_REGISTRY, infer_model_info, load_hf_model
    from eac.capacity import EPS, parse_float_list
    from eac.policy import _texts_for_group
    from eac.scan import evaluate_loss_batched
except ImportError:  # pragma: no cover
    from e4_hf_architecture_decision import patched_layerwise_kv_edits
    from hf_sn_measure import DEFAULT_TEXTS, MODEL_REGISTRY, infer_model_info, load_hf_model
    from kv_capacity import EPS, parse_float_list
    from kv_capacity_policy import _texts_for_group
    from kv_capacity_scan_hf import evaluate_loss_batched


RESULT_DIR = os.environ.get("RESULT_DIR", "./results")

TOKEN_POLICIES = {
    "eac",
    "uniform",
    "random",
    "sn",
    "entropy",
    "attention_mass",
    "head_norm",
    "pyramid",
    "tangram_static",
}

TOKEN_POLICY_FIELDS = {
    "sn": "sn_sym",
    "entropy": "attention_entropy",
    "attention_mass": "attention_mass",
    "head_norm": "head_norm",
}


def parse_int_list(spec: str) -> list[int]:
    values = [int(part.strip()) for part in spec.split(",") if part.strip()]
    if not values:
        raise ValueError("at least one seed is required")
    return sorted(set(values))


def load_scan_payloads(paths: list[str]) -> list[dict]:
    payloads = []
    for path in paths:
        with open(path) as f:
            payloads.append(json.load(f))
    return payloads


def rows_from_payloads(payloads: list[dict]) -> list[dict]:
    rows = []
    for payload in payloads:
        rows.extend(dict(row) for row in payload.get("rows", []))
    return rows


def group_token_rows(rows: list[dict]) -> dict[tuple, list[dict]]:
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        key = (
            row.get("model_key"),
            row.get("model_id"),
            row.get("dataset"),
            row.get("edit_family"),
            row.get("edit_target", "kv"),
        )
        grouped[key].append(dict(row))
    return dict(grouped)


def _finite(value, *, default: float = float("inf")) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return default
    return numeric if np.isfinite(numeric) else default


def _head_index(row: dict) -> int:
    if row.get("kv_head") is not None:
        return int(row["kv_head"])
    value = row.get("head_or_group", "")
    if isinstance(value, str) and value.startswith("kv_head_"):
        return int(value.rsplit("_", 1)[-1])
    if isinstance(value, int):
        return int(value)
    return 0


def _endpoint_cost(row: dict, *, endpoint: str) -> float:
    return max(0.0, _finite(row.get(endpoint, row.get("local_kl", 0.0)), default=0.0))


def _unit_bytes(row: dict) -> float:
    value = _finite(row.get("unit_kv_bytes"), default=0.0)
    if value > EPS:
        return value
    saved = _finite(row.get("saved_kv_bytes"), default=0.0)
    saved_fraction = max(EPS, 1.0 - float(row.get("retained_fraction", row.get("actual_budget", 1.0))))
    if saved > EPS:
        return saved / saved_fraction
    base = _finite(row.get("base_kv_bytes"), default=0.0)
    n_heads = max(1, int(row.get("n_kv_heads", 1) or 1))
    return base / n_heads if base > 0 else 1.0


def _option_saved_bytes(row: dict) -> float:
    value = _finite(row.get("saved_kv_bytes"), default=0.0)
    if value > EPS:
        return value
    retained = float(row.get("retained_fraction", row.get("actual_budget", 1.0)))
    return _unit_bytes(row) * max(0.0, 1.0 - retained)


def _group_options(rows: list[dict], *, endpoint: str) -> dict[tuple[int, int], list[dict]]:
    grouped: dict[tuple[int, int], dict[float, dict]] = defaultdict(dict)
    for row in rows:
        layer = int(row["layer"])
        head = _head_index(row)
        clean = dict(row)
        clean.update({
            "layer": layer,
            "kv_head": head,
            "head_or_group": f"kv_head_{head}",
            "head_indices": [head],
            "edit_mode": "token_budget",
            "retained_fraction": 1.0,
            "actual_budget": 1.0,
            "budget": 1.0,
            "saved_fraction": 0.0,
            "saved_kv_bytes": 0.0,
            "local_kl": 0.0,
            "local_nll_delta": 0.0,
        })
        grouped[(layer, head)].setdefault(1.0, clean)
        retained = float(row.get("retained_fraction", row.get("actual_budget", row.get("budget", 1.0))))
        current = grouped[(layer, head)].get(retained)
        if current is None or _endpoint_cost(row, endpoint=endpoint) < _endpoint_cost(current, endpoint=endpoint):
            updated = dict(row)
            updated.update({
                "layer": layer,
                "kv_head": head,
                "head_or_group": f"kv_head_{head}",
                "head_indices": [head],
                "edit_mode": "token_budget",
                "retained_fraction": retained,
                "actual_budget": retained,
                "budget": retained,
            })
            grouped[(layer, head)][retained] = updated
    return {
        key: [options[retained] for retained in sorted(options, reverse=True)]
        for key, options in grouped.items()
    }


def _proxy_score(option: dict, *, policy: str, n_layers: int) -> float:
    layer = int(option.get("layer", 0))
    if policy == "pyramid":
        return -layer + _head_index(option) / max(1, int(option.get("n_kv_heads", 1) or 1))
    if policy == "tangram_static":
        entropy = _finite(option.get("attention_entropy"), default=0.5)
        norm = _finite(option.get("head_norm"), default=1.0)
        layer_bonus = 1.0 - (layer / max(n_layers - 1, 1))
        return entropy + 0.05 * norm + layer_bonus
    field = TOKEN_POLICY_FIELDS[policy]
    return _finite(option.get(field))


def allocate_token_budget_policy(
    rows: list[dict],
    *,
    target_saving: float,
    policy: str,
    endpoint: str = "local_kl",
    seed: int = 42,
) -> dict:
    if policy not in TOKEN_POLICIES:
        raise ValueError(f"unknown token-budget policy {policy!r}; choose one of {sorted(TOKEN_POLICIES)}")
    if target_saving < 0.0 or target_saving > 1.0:
        raise ValueError("target_saving must be in [0, 1]")
    by_unit = _group_options(rows, endpoint=endpoint)
    if not by_unit:
        return _empty_allocation(policy=policy, target_saving=target_saving, endpoint=endpoint)
    base_bytes = sum(_unit_bytes(options[0]) for options in by_unit.values())
    target_bytes = target_saving * base_bytes
    rng = np.random.default_rng(seed)
    n_layers = max(layer for layer, _ in by_unit) + 1
    positions = {unit: 0 for unit in by_unit}
    saved = 0.0
    while saved + EPS < target_bytes:
        candidates = []
        units = list(by_unit)
        if policy == "random":
            rng.shuffle(units)
        for unit in units:
            pos = positions[unit]
            options = by_unit[unit]
            if pos + 1 >= len(options):
                continue
            current = options[pos]
            nxt = options[pos + 1]
            delta_saved = _option_saved_bytes(nxt) - _option_saved_bytes(current)
            if delta_saved <= EPS:
                continue
            if policy == "eac":
                delta_cost = _endpoint_cost(nxt, endpoint=endpoint) - _endpoint_cost(current, endpoint=endpoint)
                score = max(0.0, delta_cost) / delta_saved
            elif policy == "uniform":
                score = len(candidates)
            elif policy == "random":
                score = float(rng.random())
            else:
                proxy = _proxy_score(nxt, policy=policy, n_layers=n_layers)
                if not np.isfinite(proxy):
                    continue
                score = proxy / delta_saved
            candidates.append((score, int(nxt["layer"]), _head_index(nxt), delta_saved, unit))
        if not candidates:
            break
        _, _, _, delta_saved, unit = min(candidates, key=lambda item: (item[0], item[1], item[2]))
        positions[unit] += 1
        saved += delta_saved
    selected = [by_unit[unit][pos] for unit, pos in positions.items() if pos > 0]
    allocation_rows = [_allocation_row(row, endpoint=endpoint) for row in selected]
    achieved = sum(row["saved_kv_bytes"] for row in allocation_rows)
    return {
        "allocation_policy": policy,
        "allocation_endpoint": endpoint,
        "target_saving_fraction": float(target_saving),
        "achieved_saving_fraction": float(achieved / max(base_bytes, EPS)),
        "target_saved_kv_bytes": float(target_bytes),
        "achieved_saved_kv_bytes": float(achieved),
        "predicted_local_endpoint_sum": float(sum(row["predicted_local_endpoint"] for row in allocation_rows)),
        "predicted_local_nll_delta_sum": float(sum(row["predicted_local_nll_delta"] for row in allocation_rows)),
        "predicted_local_kl_sum": float(sum(row["predicted_local_kl"] for row in allocation_rows)),
        "allocation_rows": allocation_rows,
        "n_units": int(len(by_unit)),
    }


def _allocation_row(row: dict, *, endpoint: str) -> dict:
    retained = float(row.get("retained_fraction", row.get("actual_budget", 1.0)))
    saved_bytes = _option_saved_bytes(row)
    n_heads = max(1, int(row.get("n_kv_heads", 1) or 1))
    return {
        "layer": int(row["layer"]),
        "edit_family": row.get("edit_family", "token-budget"),
        "head_or_group": f"kv_head_{_head_index(row)}",
        "kv_head": _head_index(row),
        "head_indices": [_head_index(row)],
        "budget": retained,
        "actual_budget": retained,
        "retained_fraction": retained,
        "saved_fraction": float((1.0 - retained) / n_heads),
        "saved_kv_bytes": saved_bytes,
        "edit_mode": "token_budget",
        "token_budget_sink_tokens": int(row.get("token_budget_sink_tokens", 1) or 1),
        "token_budget_selector": str(row.get("token_budget_selector", "recent")),
        "factor": 1,
        "rank": None,
        "predicted_local_endpoint": _endpoint_cost(row, endpoint=endpoint),
        "predicted_local_nll_delta": _endpoint_cost(row, endpoint="local_nll_delta"),
        "predicted_local_kl": _endpoint_cost(row, endpoint="local_kl"),
    }


def _empty_allocation(*, policy: str, target_saving: float, endpoint: str) -> dict:
    return {
        "allocation_policy": policy,
        "allocation_endpoint": endpoint,
        "target_saving_fraction": float(target_saving),
        "achieved_saving_fraction": 0.0,
        "target_saved_kv_bytes": 0.0,
        "achieved_saved_kv_bytes": 0.0,
        "predicted_local_endpoint_sum": 0.0,
        "predicted_local_nll_delta_sum": 0.0,
        "predicted_local_kl_sum": 0.0,
        "allocation_rows": [],
        "n_units": 0,
    }


def evaluate_full_token_policy(
    *,
    model_key: str | None,
    texts: list[str],
    allocation_rows: list[dict],
    edit_target: str,
    max_length: int,
    dtype: str,
    model=None,
    tokenizer=None,
    info=None,
    registry: dict | None = None,
    clean_loss: float | None = None,
    clean_ppl: float | None = None,
    eval_batch_size: int | None = None,
) -> dict:
    if model is None or tokenizer is None or info is None:
        if model_key is None:
            raise ValueError("model_key is required when model/tokenizer/info are not supplied")
        model, tokenizer, registry = load_hf_model(model_key, dtype=dtype)
        info = infer_model_info(model)
    if registry is None:
        registry = {"name": str(model_key)}
    if clean_loss is None or clean_ppl is None:
        clean_loss, clean_ppl = evaluate_loss_batched(model, tokenizer, texts, max_length=max_length, eval_batch_size=eval_batch_size)
    with patched_layerwise_kv_edits(model, info, allocation_rows, edit_target=edit_target):
        edited_loss, edited_ppl = evaluate_loss_batched(model, tokenizer, texts, max_length=max_length, eval_batch_size=eval_batch_size)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "model": registry["name"],
        "clean_loss": clean_loss,
        "clean_ppl": clean_ppl,
        "policy_loss": edited_loss,
        "policy_ppl": edited_ppl,
        "full_edit_nll_delta": float(edited_loss - clean_loss),
        "full_edit_ppl_delta": float(edited_ppl - clean_ppl),
    }


def run_kv_token_budget_policy(
    *,
    scan_jsons: list[str],
    target_savings: str = "0.25,0.4,0.6",
    policies: str = "eac,uniform,random,sn,entropy,attention_mass,head_norm,pyramid,tangram_static",
    endpoint: str = "local_kl",
    seed: int = 42,
    random_seeds: str | None = None,
    evaluate_full: bool = False,
    max_examples: int | None = None,
    max_length: int | None = None,
    dtype: str = "auto",
    eval_batch_size: int | None = None,
) -> dict:
    payloads = load_scan_payloads(scan_jsons)
    rows = rows_from_payloads(payloads)
    policy_names = [part.strip() for part in policies.split(",") if part.strip()]
    unknown = [policy for policy in policy_names if policy not in TOKEN_POLICIES]
    if unknown:
        raise ValueError(f"unknown policies: {unknown}")
    targets = parse_float_list(target_savings)
    random_seed_values = parse_int_list(random_seeds) if random_seeds else [int(seed)]
    policy_rows = []
    for (model_key, model_id, dataset, edit_family, edit_target), group_rows in group_token_rows(rows).items():
        measurement_config = next((payload.get("measurement_config", {}) for payload in payloads if payload.get("rows")), {})
        texts = _texts_for_group(payloads, model_key=model_key, prefer_heldout=evaluate_full) or list(DEFAULT_TEXTS)
        if max_examples is not None:
            texts = texts[:max_examples]
        eval_max_length = int(max_length or measurement_config.get("max_length", 128))
        loaded = None
        if evaluate_full:
            if model_key not in MODEL_REGISTRY:
                raise ValueError(f"full evaluation requires known model_key, got {model_key!r}")
            model, tokenizer, registry = load_hf_model(model_key, dtype=dtype)
            info = infer_model_info(model)
            clean_loss, clean_ppl = evaluate_loss_batched(model, tokenizer, texts, max_length=eval_max_length, eval_batch_size=eval_batch_size)
            loaded = (model, tokenizer, registry, info, clean_loss, clean_ppl)
        for target in targets:
            for policy in policy_names:
                seeds_for_policy = random_seed_values if policy == "random" else [int(seed)]
                for policy_seed in seeds_for_policy:
                    allocation = allocate_token_budget_policy(
                        group_rows,
                        target_saving=target,
                        policy=policy,
                        endpoint=endpoint,
                        seed=policy_seed,
                    )
                    row = {
                        "model_key": model_key,
                        "model_id": model_id,
                        "dataset": dataset,
                        "edit_family": edit_family,
                        "edit_target": edit_target,
                        "allocation_endpoint": endpoint,
                        "allocation_policy": policy,
                        "policy_seed": int(policy_seed),
                        "target_saving_fraction": allocation["target_saving_fraction"],
                        "achieved_saving_fraction": allocation["achieved_saving_fraction"],
                        "target_saved_kv_bytes": allocation["target_saved_kv_bytes"],
                        "achieved_saved_kv_bytes": allocation["achieved_saved_kv_bytes"],
                        "predicted_local_endpoint_sum": allocation["predicted_local_endpoint_sum"],
                        "predicted_local_kl_sum": allocation["predicted_local_kl_sum"],
                        "predicted_local_nll_delta_sum": allocation["predicted_local_nll_delta_sum"],
                        "full_edit_nll_delta": None,
                        "full_edit_ppl_delta": None,
                        "edited_layers": sorted({int(item["layer"]) for item in allocation["allocation_rows"]}),
                        "edited_heads": [(int(item["layer"]), int(item["kv_head"]), float(item["retained_fraction"])) for item in allocation["allocation_rows"]],
                        "allocation_rows": allocation["allocation_rows"],
                        "n_units": allocation["n_units"],
                    }
                    if evaluate_full:
                        model, tokenizer, registry, info, clean_loss, clean_ppl = loaded
                        measured = evaluate_full_token_policy(
                            model_key=model_key,
                            texts=texts,
                            allocation_rows=allocation["allocation_rows"],
                            edit_target=str(edit_target or "kv"),
                            max_length=eval_max_length,
                            dtype=dtype,
                            model=model,
                            tokenizer=tokenizer,
                            info=info,
                            registry=registry,
                            clean_loss=clean_loss,
                            clean_ppl=clean_ppl,
                            eval_batch_size=eval_batch_size,
                        )
                        row.update(measured)
                    policy_rows.append(row)
        if loaded is not None and torch.cuda.is_available():
            del loaded
            torch.cuda.empty_cache()
    return {
        "experiment": "KV_token_budget_policy",
        "mode": "hf_measured_full" if evaluate_full else "offline_from_scan",
        "note": "Per-head token-budget EAC allocation with sink-token protection and recent-token retention.",
        "source_scan_jsons": scan_jsons,
        "policy_rows": policy_rows,
        "summary": summarize_policy_rows(policy_rows),
    }


def summarize_policy_rows(policy_rows: list[dict]) -> dict:
    if not policy_rows:
        return {"n_policy_rows": 0, "evaluated_full_model": False}
    evaluated = all(row.get("full_edit_nll_delta") is not None for row in policy_rows)
    endpoint = "full_edit_nll_delta" if evaluated else "predicted_local_kl_sum"
    groups = defaultdict(list)
    for row in policy_rows:
        key = (row.get("model_id"), row.get("dataset"), row.get("edit_family"), row.get("target_saving_fraction"))
        groups[key].append(row)
    wins = 0
    for rows in groups.values():
        eac_values = [float(row[endpoint]) for row in rows if row.get("allocation_policy") == "eac"]
        if not eac_values:
            continue
        eac_value = float(np.nanmean(eac_values))
        baseline_values = []
        for policy in sorted({row.get("allocation_policy") for row in rows if row.get("allocation_policy") != "eac"}):
            values = [float(row[endpoint]) for row in rows if row.get("allocation_policy") == policy]
            baseline_values.append(float(np.nanmean(values)))
        wins += int(eac_value <= min(baseline_values, default=np.inf) + 1e-12)
    values = [float(row.get(endpoint, np.nan)) for row in policy_rows]
    return {
        "n_policy_rows": len(policy_rows),
        "evaluated_full_model": evaluated,
        "primary_endpoint": endpoint,
        "eac_group_wins": int(wins),
        "n_comparison_groups": int(len(groups)),
        "mean_endpoint": float(np.nanmean(values)) if values else float("nan"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scan-json", action="append", required=True)
    parser.add_argument("--target-savings", default="0.25,0.4,0.6")
    parser.add_argument("--policies", default="eac,uniform,random,sn,entropy,attention_mass,head_norm,pyramid,tangram_static")
    parser.add_argument("--endpoint", choices=["local_nll_delta", "local_kl"], default="local_kl")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--random-seeds", default=None)
    parser.add_argument("--evaluate-full", action="store_true")
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--output", default=os.path.join(RESULT_DIR, "kv_token_budget_policy.json"))
    args = parser.parse_args()
    result = run_kv_token_budget_policy(
        scan_jsons=args.scan_json,
        target_savings=args.target_savings,
        policies=args.policies,
        endpoint=args.endpoint,
        seed=args.seed,
        random_seeds=args.random_seeds,
        evaluate_full=args.evaluate_full,
        max_examples=args.max_examples,
        max_length=args.max_length,
        dtype=args.dtype,
        eval_batch_size=args.eval_batch_size,
    )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({"output": args.output, **result["summary"]}, indent=2))


if __name__ == "__main__":
    main()
