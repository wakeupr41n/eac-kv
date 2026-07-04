#!/usr/bin/env python3
"""Build and optionally evaluate EAC-guided KV capacity policies."""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

try:
    from eac.edits import fit_activation_low_rank_bases, fit_output_affine_healing_for_edits, patched_layerwise_kv_edits
    from eac.measure import DEFAULT_TEXTS, MODEL_REGISTRY, evaluate_model, infer_model_info, load_hf_model
    from eac.capacity import POLICIES, allocate_capacity_policy, parse_float_list
    from eac.scan import evaluate_loss_batched
except ImportError:  # pragma: no cover
    from eac.edits import fit_activation_low_rank_bases, fit_output_affine_healing_for_edits, patched_layerwise_kv_edits
    from eac.measure import DEFAULT_TEXTS, MODEL_REGISTRY, evaluate_model, infer_model_info, load_hf_model
    from eac.capacity import POLICIES, allocate_capacity_policy, parse_float_list
    from eac.scan import evaluate_loss_batched


RESULT_DIR = os.environ.get("RESULT_DIR", "./results")


def parse_int_list(spec: str) -> list[int]:
    values = [int(part.strip()) for part in spec.split(",") if part.strip()]
    if not values:
        raise ValueError("at least one random seed is required")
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
        for row in payload.get("rows", []):
            rows.append(dict(row))
    return rows


def group_scan_rows(rows: list[dict]) -> dict[tuple, list[dict]]:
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


def evaluate_full_policy(
    *,
    model_key: str | None = None,
    texts: list[str],
    allocation_rows: list[dict],
    edit_target: str,
    max_length: int,
    pooling: str,
    dtype: str,
    device_map: str | None = None,
    model=None,
    tokenizer=None,
    info=None,
    registry: dict | None = None,
    clean_loss: float | None = None,
    clean_ppl: float | None = None,
    eval_batch_size: int | None = None,
    output_healing: str | None = None,
) -> dict:
    if model is None or tokenizer is None or info is None:
        if model_key is None:
            raise ValueError("model_key is required when model/tokenizer/info are not supplied")
        model, tokenizer, registry = load_hf_model(model_key, dtype=dtype, device_map=device_map)
        info = infer_model_info(model)
    if registry is None:
        registry = {"name": str(model_key)}
    if clean_loss is None or clean_ppl is None:
        clean_loss, clean_ppl = evaluate_loss_batched(model, tokenizer, texts, max_length=max_length, eval_batch_size=eval_batch_size)
    rank_basis_sources = {str(row.get("rank_basis_source")) for row in allocation_rows if row.get("rank_basis_source")}
    if len(rank_basis_sources) > 1:
        raise ValueError(f"mixed rank basis sources in one allocation are unsupported: {sorted(rank_basis_sources)}")
    rank_basis_source = next(iter(rank_basis_sources), "weight_svd")
    with patched_layerwise_kv_edits(
        model,
        info,
        allocation_rows,
        edit_target=edit_target,
        rank_basis_source=rank_basis_source,
        output_healing=output_healing,
    ):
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


def _texts_for_group(payloads: list[dict], *, model_key: str | None, prefer_heldout: bool) -> list[str]:
    for payload in payloads:
        entry = payload.get("model_registry_entry", {})
        if model_key is None or entry.get("id") or entry.get("name"):
            if prefer_heldout:
                heldout = payload.get("heldout_texts")
                if heldout:
                    return list(heldout)
            texts = payload.get("texts")
            if texts:
                return list(texts)
    return list(DEFAULT_TEXTS)


def _calibration_texts_for_group(payloads: list[dict], *, model_key: str | None) -> list[str]:
    for payload in payloads:
        entry = payload.get("model_registry_entry", {})
        if model_key is None or entry.get("id") or entry.get("name"):
            texts = payload.get("texts")
            if texts:
                return list(texts)
    return list(DEFAULT_TEXTS)


def _rank_basis_source_from_rows(rows: list[dict]) -> str:
    sources = {str(row.get("rank_basis_source")) for row in rows if row.get("rank_basis_source")}
    if not sources:
        return "weight_svd"
    if len(sources) > 1:
        raise ValueError(f"mixed rank basis sources in scan rows: {sorted(sources)}")
    return sources.pop()


def _edit_healing_key(row: dict) -> tuple:
    heads = row.get("head_indices")
    if heads is None:
        heads = []
    elif not isinstance(heads, (list, tuple)):
        heads = [heads]
    return (
        int(row.get("layer", -1)),
        str(row.get("edit_mode", "reuse")),
        str(row.get("edit_target", "kv")),
        None if row.get("rank") is None else int(row.get("rank")),
        str(row.get("rank_basis_source") or "weight_svd"),
        None if row.get("quant_bits") is None else int(row.get("quant_bits")),
        int(row.get("factor", 1) or 1),
        tuple(sorted({int(head) for head in heads})),
    )


def _unique_healing_edits(policy_rows: list[dict]) -> list[dict]:
    """Return unique concrete edits used by all policy allocations."""

    unique: dict[tuple, dict] = {}
    for row in policy_rows:
        for edit in row.get("allocation_rows", []):
            unique.setdefault(_edit_healing_key(edit), dict(edit))
    return list(unique.values())


def run_kv_capacity_policy(
    *,
    scan_jsons: list[str],
    target_savings: str = "0.25,0.4,0.6",
    policies: str = "eac,uniform,random,sn,entropy,svd,covariance,effective_rank,sota_heuristic,sn_greedy,entropy_greedy,svd_greedy,covariance_greedy,effective_rank_greedy,sota_greedy,pyramid,yoco_static",
    endpoint: str = "local_nll_delta",
    seed: int = 42,
    random_seeds: str | None = None,
    evaluate_full: bool = False,
    max_examples: int | None = None,
    max_length: int | None = None,
    pooling: str = "mean",
    dtype: str = "auto",
    device_map: str | None = None,
    eval_batch_size: int | None = None,
    output_healing: str | None = None,
    healing_ridge: float = 1e-4,
    healing_low_rank: int = 64,
) -> dict:
    payloads = load_scan_payloads(scan_jsons)
    rows = rows_from_payloads(payloads)
    targets = parse_float_list(target_savings)
    policy_names = [part.strip() for part in policies.split(",") if part.strip()]
    random_seed_values = parse_int_list(random_seeds) if random_seeds else [int(seed)]
    unknown = [policy for policy in policy_names if policy not in POLICIES]
    if unknown:
        raise ValueError(f"unknown policies: {unknown}")
    policy_rows = []
    group_healing_fits = []
    for (model_key, model_id, dataset, edit_family, edit_target), group_rows in group_scan_rows(rows).items():
        measurement_config = next((payload.get("measurement_config", {}) for payload in payloads if payload.get("rows")), {})
        texts = _texts_for_group(payloads, model_key=model_key, prefer_heldout=evaluate_full)
        if max_examples is not None:
            texts = texts[:max_examples]
        eval_max_length = int(max_length or measurement_config.get("max_length", 128))
        loaded = None
        group_policy_rows = []
        for target in targets:
            for policy in policy_names:
                seeds_for_policy = random_seed_values if policy == "random" else [int(seed)]
                for policy_seed in seeds_for_policy:
                    allocation = allocate_capacity_policy(
                        group_rows,
                        target_saving=target,
                        policy=policy,
                        endpoint=endpoint,
                        seed=policy_seed,
                    )
                    group_policy_rows.append({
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
                        "edited_layers": [item["layer"] for item in allocation["allocation_rows"]],
                        "allocation_rows": allocation["allocation_rows"],
                        "n_layers": allocation["n_layers"],
                    })
        if evaluate_full:
            if model_key not in MODEL_REGISTRY:
                raise ValueError(f"full evaluation requires known model_key, got {model_key!r}")
            if not any(payload.get("heldout_texts") for payload in payloads):
                print("WARNING: no heldout_texts found in scan payload; full policy evaluation will reuse calibration texts")
            model, tokenizer, registry = load_hf_model(model_key, dtype=dtype, device_map=device_map)
            info = infer_model_info(model)
            clean_loss, clean_ppl = evaluate_loss_batched(
                model,
                tokenizer,
                texts,
                max_length=eval_max_length,
                eval_batch_size=eval_batch_size,
            )
            rank_basis_source = _rank_basis_source_from_rows(group_rows)
            if edit_family in {"rank-compress", "rank-convert"} and rank_basis_source in {"activation_pca", "activation_pca_mean"}:
                calibration_texts = _calibration_texts_for_group(payloads, model_key=model_key)
                measurement_config = next((payload.get("measurement_config", {}) for payload in payloads if payload.get("rows")), {})
                fit_activation_low_rank_bases(
                    model,
                    tokenizer,
                    info,
                    calibration_texts,
                    layers=sorted({int(row["layer"]) for row in group_rows}),
                    edit_target=str(edit_target or "kv"),
                    max_length=int(measurement_config.get("max_length", eval_max_length)),
                    eval_batch_size=eval_batch_size,
                )
            if output_healing and output_healing != "none":
                calibration_texts = _calibration_texts_for_group(payloads, model_key=model_key)
                healing_edits = _unique_healing_edits(group_policy_rows)
                healing_fit = fit_output_affine_healing_for_edits(
                    model,
                    tokenizer,
                    info,
                    calibration_texts,
                    healing_edits,
                    edit_target=str(edit_target or "kv"),
                    max_length=int(measurement_config.get("max_length", eval_max_length)),
                    eval_batch_size=eval_batch_size,
                    rank_basis_source=rank_basis_source,
                    source=output_healing,
                    ridge=float(healing_ridge),
                    low_rank_residual_rank=int(healing_low_rank),
                )
                group_healing_fits.append({
                    "model_key": model_key,
                    "model_id": model_id,
                    "dataset": dataset,
                    "edit_family": edit_family,
                    "edit_target": edit_target,
                    "n_unique_edits": len(healing_edits),
                    "fit": healing_fit,
                })
            loaded = (model, tokenizer, registry, info, clean_loss, clean_ppl)
        for row in group_policy_rows:
            if evaluate_full:
                model, tokenizer, registry, info, clean_loss, clean_ppl = loaded
                measured = evaluate_full_policy(
                    model_key=model_key,
                    texts=texts,
                    allocation_rows=row["allocation_rows"],
                    edit_target=str(edit_target or "kv"),
                    max_length=eval_max_length,
                    pooling=pooling,
                        dtype=dtype,
                        device_map=device_map,
                        model=model,
                    tokenizer=tokenizer,
                    info=info,
                    registry=registry,
                    clean_loss=clean_loss,
                    clean_ppl=clean_ppl,
                    eval_batch_size=eval_batch_size,
                    output_healing=output_healing,
                )
                row.update(measured)
                if output_healing and output_healing != "none":
                    row["output_healing"] = output_healing
                    row["healing_ridge"] = float(healing_ridge)
                    row["healing_low_rank"] = int(healing_low_rank)
            policy_rows.append(row)
        if loaded is not None and torch.cuda.is_available():
            del loaded
            torch.cuda.empty_cache()
    summary = summarize_policy_rows(policy_rows)
    return {
        "experiment": "KV_capacity_policy",
        "mode": "hf_measured_full" if evaluate_full else "offline_from_scan",
        "note": "EAC is the primary allocation policy; SN appears only as a baseline policy if present in scan rows.",
        "source_scan_jsons": scan_jsons,
        "policy_rows": policy_rows,
        "output_healing": output_healing or "none",
        "healing_ridge": float(healing_ridge),
        "healing_low_rank": int(healing_low_rank),
        "group_healing_fits": group_healing_fits,
        "summary": summary,
    }


def summarize_policy_rows(policy_rows: list[dict], *, saving_tolerance: float = 0.03) -> dict:
    if not policy_rows:
        return {"n_policy_rows": 0, "evaluated_full_model": False}
    evaluated = all(row.get("full_edit_nll_delta") is not None for row in policy_rows)
    endpoint = "full_edit_nll_delta" if evaluated else "predicted_local_nll_delta_sum"
    wins = 0
    fair_groups = 0
    groups = defaultdict(list)
    for row in policy_rows:
        key = (row.get("model_id"), row.get("dataset"), row.get("edit_family"), row.get("target_saving_fraction"))
        groups[key].append(row)
    for rows in groups.values():
        eac = [row for row in rows if row.get("allocation_policy") == "eac"]
        if not eac:
            continue
        by_policy = defaultdict(list)
        for row in rows:
            by_policy[row.get("allocation_policy")].append(row)
        eac_value = float(np.nanmean([float(row.get(endpoint, np.nan)) for row in by_policy["eac"]]))
        eac_saving = float(np.nanmean([float(row.get("achieved_saving_fraction", np.nan)) for row in by_policy["eac"]]))
        baseline_values = []
        for policy, policy_rows_for_group in by_policy.items():
            if policy == "eac":
                continue
            achieved = float(np.nanmean([float(row.get("achieved_saving_fraction", np.nan)) for row in policy_rows_for_group]))
            if not np.isfinite(achieved) or abs(achieved - eac_saving) > saving_tolerance:
                continue
            values = [float(row.get(endpoint, np.nan)) for row in policy_rows_for_group]
            baseline_values.append(float(np.nanmean(values)))
        if baseline_values:
            fair_groups += 1
        best = min(baseline_values, default=np.inf)
        wins += int(bool(baseline_values) and eac_value <= best + 1e-12)
    values = [float(row.get(endpoint, np.nan)) for row in policy_rows]
    return {
        "n_policy_rows": len(policy_rows),
        "evaluated_full_model": evaluated,
        "primary_endpoint": endpoint,
        "eac_group_wins": int(wins),
        "n_comparison_groups": int(len(groups)),
        "fair_saving_groups": int(fair_groups),
        "saving_tolerance": float(saving_tolerance),
        "mean_endpoint": float(np.nanmean(values)) if values else float("nan"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scan-json", action="append", required=True, help="Scan JSON path; may be repeated")
    parser.add_argument("--target-savings", default="0.25,0.4,0.6")
    parser.add_argument("--policies", default="eac,uniform,random,sn,entropy,svd,covariance,effective_rank,sota_heuristic,sn_greedy,entropy_greedy,svd_greedy,covariance_greedy,effective_rank_greedy,sota_greedy,pyramid,yoco_static")
    parser.add_argument("--endpoint", choices=["local_nll_delta", "local_kl"], default="local_nll_delta")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--random-seeds", default=None, help="Comma-separated seeds for random policy replication; defaults to --seed")
    parser.add_argument("--evaluate-full", action="store_true")
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--pooling", choices=["mean", "last"], default="mean")
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--device-map", choices=["auto", "cuda", "none", "cpu"], default=None, help="HF device placement strategy for full-policy evaluation")
    parser.add_argument("--eval-batch-size", type=int, default=None, help="Batch size for full-policy loss evaluation")
    parser.add_argument("--output-healing", choices=["none", "diagonal_affine", "low_rank_residual"], default="none", help="Optional calibration-fitted post-edit output healing for full-policy evaluation")
    parser.add_argument("--healing-ridge", type=float, default=1e-4, help="Ridge term for diagonal affine output healing")
    parser.add_argument("--healing-low-rank", type=int, default=64, help="Projection rank for low_rank_residual output healing")
    parser.add_argument("--output", default=os.path.join(RESULT_DIR, "kv_capacity_policy.json"))
    args = parser.parse_args()
    result = run_kv_capacity_policy(
        scan_jsons=args.scan_json,
        target_savings=args.target_savings,
        policies=args.policies,
        endpoint=args.endpoint,
        seed=args.seed,
        random_seeds=args.random_seeds,
        evaluate_full=args.evaluate_full,
        max_examples=args.max_examples,
        max_length=args.max_length,
        pooling=args.pooling,
        dtype=args.dtype,
        device_map=args.device_map,
        eval_batch_size=args.eval_batch_size,
        output_healing=None if args.output_healing == "none" else args.output_healing,
        healing_ridge=args.healing_ridge,
        healing_low_rank=args.healing_low_rank,
    )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({"output": args.output, **result["summary"]}, indent=2))


if __name__ == "__main__":
    main()
