#!/usr/bin/env python3
"""NIAH decode endpoints for EAC layer-wise KV-capacity policies.

This evaluates existing EAC scan rows on a harder endpoint than calibration-set
NLL: apply the selected full policy during autoregressive candidate scoring on a
synthetic needle-in-a-haystack task. It supports layer-wise edit families such
as rank-convert, rank-compress, head-share, depth-reuse, and precision-quant.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

try:
    from eac.edits import fit_activation_low_rank_bases, patched_layerwise_kv_edits
    from eac.measure import MODEL_REGISTRY, infer_model_info, load_hf_model
    from eac.capacity import POLICIES, allocate_capacity_policy, parse_float_list
    from eac.policy import load_scan_payloads, rows_from_payloads
    from experiments.capacity.eval_niah_hf import (
        _emit_progress,
        answer_nll,
        candidate_margin,
        candidate_margin_decode,
        make_niah_examples,
    )
except ImportError:  # pragma: no cover
    from e4_hf_architecture_decision import fit_activation_low_rank_bases, patched_layerwise_kv_edits
    from hf_sn_measure import MODEL_REGISTRY, infer_model_info, load_hf_model
    from kv_capacity import POLICIES, allocate_capacity_policy, parse_float_list
    from kv_capacity_policy import load_scan_payloads, rows_from_payloads
    from kv_niah_eval_hf import (
        _emit_progress,
        answer_nll,
        candidate_margin,
        candidate_margin_decode,
        make_niah_examples,
    )


RESULT_DIR = os.environ.get("RESULT_DIR", "./results")


def _parse_policy_names(spec: str) -> list[str]:
    policies = [part.strip() for part in spec.split(",") if part.strip()]
    if not policies:
        raise ValueError("at least one policy is required")
    unknown = [policy for policy in policies if policy not in POLICIES]
    if unknown:
        raise ValueError(f"unknown policies: {unknown}")
    return policies


def _parse_int_list(spec: str | None, *, default: int) -> list[int]:
    if spec is None or not spec.strip():
        return [int(default)]
    values = sorted({int(part.strip()) for part in spec.split(",") if part.strip()})
    if not values:
        raise ValueError("at least one seed is required")
    return values


def _scan_model_key(rows: list[dict], requested: str | None) -> str:
    model_key = requested or rows[0].get("model_key")
    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"known model_key is required, got {model_key!r}")
    scan_model_keys = {str(row.get("model_key")) for row in rows if row.get("model_key") is not None}
    if scan_model_keys and scan_model_keys != {str(model_key)}:
        raise ValueError(f"scan rows are for model_key(s) {sorted(scan_model_keys)}, but --model is {model_key!r}")
    return str(model_key)


def _group_scan_rows(rows: list[dict]) -> dict[tuple, list[dict]]:
    grouped: dict[tuple, list[dict]] = {}
    for row in rows:
        key = (
            row.get("model_key"),
            row.get("model_id"),
            row.get("dataset"),
            row.get("edit_family"),
            row.get("edit_target", "kv"),
        )
        grouped.setdefault(key, []).append(dict(row))
    return grouped


def _rank_basis_source_from_rows(rows: list[dict]) -> str:
    sources = {str(row.get("rank_basis_source")) for row in rows if row.get("rank_basis_source")}
    if not sources:
        return "weight_svd"
    if len(sources) > 1:
        raise ValueError(f"mixed rank basis sources in scan rows: {sorted(sources)}")
    return sources.pop()


def _calibration_texts(payloads: list[dict]) -> list[str]:
    for payload in payloads:
        texts = payload.get("texts")
        if texts:
            return list(texts)
    return []


def _measurement_max_length(payloads: list[dict], default: int) -> int:
    for payload in payloads:
        config = payload.get("measurement_config") or {}
        if config.get("max_length") is not None:
            return int(config["max_length"])
    return int(default)


@torch.no_grad()
def _evaluate_endpoint(
    model,
    tokenizer,
    examples: list[dict],
    *,
    endpoint_mode: str,
    max_length: int,
    candidate_normalization: str,
    eval_batch_size: int | None,
    allocation_rows: list[dict] | None,
    info,
    edit_target: str,
    progress: bool,
    progress_label: str,
) -> dict:
    if endpoint_mode == "answer_nll":
        patch_context = patched_layerwise_kv_edits(model, info, allocation_rows or [], edit_target=edit_target) if allocation_rows else None
        if patch_context is None:
            return answer_nll(model, tokenizer, examples, max_length=max_length, eval_batch_size=eval_batch_size)
        with patch_context:
            return answer_nll(model, tokenizer, examples, max_length=max_length, eval_batch_size=eval_batch_size)
    if endpoint_mode in {"key_margin", "letter_margin"}:
        patch_context = patched_layerwise_kv_edits(model, info, allocation_rows or [], edit_target=edit_target) if allocation_rows else None
        if patch_context is None:
            return candidate_margin(
                model,
                tokenizer,
                examples,
                max_length=max_length,
                eval_batch_size=eval_batch_size,
                endpoint_mode=endpoint_mode,
                candidate_normalization=candidate_normalization,
            )
        with patch_context:
            return candidate_margin(
                model,
                tokenizer,
                examples,
                max_length=max_length,
                eval_batch_size=eval_batch_size,
                endpoint_mode=endpoint_mode,
                candidate_normalization=candidate_normalization,
            )
    if endpoint_mode in {"key_margin_decode", "letter_margin_decode"}:
        return candidate_margin_decode(
            model,
            tokenizer,
            examples,
            max_length=max_length,
            endpoint_mode=endpoint_mode,
            candidate_normalization=candidate_normalization,
            allocation_rows=allocation_rows,
            info=info,
            edit_target=edit_target,
            progress=progress,
            progress_label=progress_label,
        )
    raise ValueError(f"unknown endpoint_mode: {endpoint_mode}")


def _endpoint_delta(clean: dict, measured: dict, *, endpoint_mode: str) -> tuple[float, dict]:
    if endpoint_mode == "answer_nll":
        delta = float(measured["answer_nll"] - clean["answer_nll"])
        return delta, {
            "answer_nll": float(measured["answer_nll"]),
            "clean_answer_nll": float(clean["answer_nll"]),
            "answer_nll_delta": delta,
            "answer_tokens": int(measured.get("answer_tokens", 0)),
        }
    delta = float(clean["margin"] - measured["margin"])
    return delta, {
        "margin": float(measured["margin"]),
        "clean_margin": float(clean["margin"]),
        "margin_delta": delta,
        "accuracy": float(measured.get("accuracy", float("nan"))),
        "clean_accuracy": float(clean.get("accuracy", float("nan"))),
    }


def summarize_capacity_niah_policy_rows(policy_rows: list[dict]) -> dict:
    groups: dict[float, list[dict]] = {}
    for row in policy_rows:
        groups.setdefault(float(row["target_saving_fraction"]), []).append(row)
    wins = 0
    gains = []
    eac_policy_stats: dict[str, dict[str, list[float] | int]] = {}
    best_eac_wins = 0
    best_eac_gains = []
    for rows in groups.values():
        eac_policies = sorted({str(row["allocation_policy"]) for row in rows if str(row["allocation_policy"]).startswith("eac")})
        baseline_values = []
        for policy in sorted({row["allocation_policy"] for row in rows if not str(row["allocation_policy"]).startswith("eac")}):
            values = [float(row["endpoint_delta"]) for row in rows if row["allocation_policy"] == policy]
            if values:
                baseline_values.append(float(np.mean(values)))
        best_baseline = min(baseline_values, default=float("inf"))
        eac_values = [float(row["endpoint_delta"]) for row in rows if row["allocation_policy"] == "eac"]
        if not eac_values:
            pass
        else:
            eac_value = float(np.mean(eac_values))
            if np.isfinite(best_baseline):
                wins += int(eac_value <= best_baseline + 1e-12)
                gains.append(float((best_baseline - eac_value) / (abs(best_baseline) + 1e-12)))
        eac_group_values = []
        for policy in eac_policies:
            values = [float(row["endpoint_delta"]) for row in rows if row["allocation_policy"] == policy]
            if not values:
                continue
            policy_value = float(np.mean(values))
            stats = eac_policy_stats.setdefault(policy, {"wins": 0, "gains": [], "endpoint_values": []})
            stats["endpoint_values"].append(policy_value)
            if np.isfinite(best_baseline):
                stats["wins"] = int(stats["wins"]) + int(policy_value <= best_baseline + 1e-12)
                stats["gains"].append(float((best_baseline - policy_value) / (abs(best_baseline) + 1e-12)))
            eac_group_values.append(policy_value)
        if eac_group_values and np.isfinite(best_baseline):
            best_eac_value = min(eac_group_values)
            best_eac_wins += int(best_eac_value <= best_baseline + 1e-12)
            best_eac_gains.append(float((best_baseline - best_eac_value) / (abs(best_baseline) + 1e-12)))
    eac_policy_summaries = {}
    for policy, stats in sorted(eac_policy_stats.items()):
        policy_gains = [float(value) for value in stats["gains"]]
        endpoint_values = [float(value) for value in stats["endpoint_values"]]
        eac_policy_summaries[policy] = {
            "group_wins": int(stats["wins"]),
            "mean_endpoint_delta": float(np.mean(endpoint_values)) if endpoint_values else float("nan"),
            "mean_relative_gain_vs_best_baseline": float(np.mean(policy_gains)) if policy_gains else float("nan"),
        }
    return {
        "n_policy_rows": int(len(policy_rows)),
        "n_comparison_groups": int(len(groups)),
        "eac_group_wins": int(wins),
        "mean_endpoint_delta": float(np.mean([float(row["endpoint_delta"]) for row in policy_rows])) if policy_rows else float("nan"),
        "mean_relative_gain_vs_best_baseline": float(np.mean(gains)) if gains else float("nan"),
        "best_eac_group_wins": int(best_eac_wins),
        "mean_best_eac_relative_gain_vs_best_baseline": float(np.mean(best_eac_gains)) if best_eac_gains else float("nan"),
        "eac_policy_summaries": eac_policy_summaries,
    }


def run_kv_capacity_niah_policy_eval(
    *,
    scan_jsons: list[str],
    model_key: str | None = None,
    target_savings: str = "0.25,0.4,0.6",
    policies: str = "eac,uniform,random,entropy,svd,covariance,effective_rank,sota_heuristic,pyramid,yoco_static",
    endpoint: str = "local_kl",
    seed: int = 42,
    random_seeds: str | None = "1,2,3",
    n_examples: int = 16,
    context_tokens: int = 1024,
    n_distractors: int = 6,
    needle_position: float = 0.35,
    key_digits: int = 6,
    max_length: int = 1536,
    endpoint_mode: str = "letter_margin_decode",
    candidate_normalization: str = "sum",
    dtype: str = "auto",
    device_map: str | None = None,
    eval_batch_size: int | None = None,
    progress: bool = False,
) -> dict:
    payloads = load_scan_payloads(scan_jsons)
    rows = rows_from_payloads(payloads)
    if not rows:
        raise ValueError("scan rows are required")
    model_key = _scan_model_key(rows, model_key)
    policy_names = _parse_policy_names(policies)
    targets = parse_float_list(target_savings)
    random_seed_values = _parse_int_list(random_seeds, default=seed)
    groups = _group_scan_rows(rows)
    if len(groups) != 1:
        raise ValueError(f"one scan group is required for NIAH evaluation, got {len(groups)} groups")
    (scan_model_key, model_id, dataset, edit_family, edit_target), group_rows = next(iter(groups.items()))
    if str(scan_model_key) != model_key:
        raise ValueError(f"scan rows are for {scan_model_key!r}, but model is {model_key!r}")
    edit_target = str(edit_target or "kv")
    examples = make_niah_examples(
        n_examples=n_examples,
        context_tokens=context_tokens,
        seed=seed,
        n_distractors=n_distractors,
        needle_position=needle_position,
        key_digits=key_digits,
    )
    _emit_progress(progress, "capacity_niah_examples_ready", n_examples=len(examples), context_tokens=context_tokens)
    model, tokenizer, registry = load_hf_model(model_key, dtype=dtype, device_map=device_map)
    info = infer_model_info(model)
    rank_basis_source = _rank_basis_source_from_rows(group_rows)
    if edit_family in {"rank-compress", "rank-convert"} and rank_basis_source in {"activation_pca", "activation_pca_mean"}:
        calibration_texts = _calibration_texts(payloads)
        if not calibration_texts:
            raise ValueError("activation-PCA rank evaluation requires calibration texts in the scan payload")
        _emit_progress(progress, "capacity_niah_rank_basis_fit_start", n_texts=len(calibration_texts), source=rank_basis_source)
        fit_activation_low_rank_bases(
            model,
            tokenizer,
            info,
            calibration_texts,
            layers=sorted({int(row["layer"]) for row in group_rows}),
            edit_target=edit_target,
            max_length=_measurement_max_length(payloads, max_length),
            eval_batch_size=eval_batch_size,
        )
        _emit_progress(progress, "capacity_niah_rank_basis_fit_done", source=rank_basis_source)
    _emit_progress(progress, "capacity_niah_model_loaded", model_key=model_key, n_layers=getattr(info, "n_layers", None))
    clean = _evaluate_endpoint(
        model,
        tokenizer,
        examples,
        endpoint_mode=endpoint_mode,
        max_length=max_length,
        candidate_normalization=candidate_normalization,
        eval_batch_size=eval_batch_size,
        allocation_rows=None,
        info=info,
        edit_target=edit_target,
        progress=progress,
        progress_label="capacity_niah_clean_decode",
    )
    _emit_progress(progress, "capacity_niah_clean_done", endpoint_mode=endpoint_mode)
    policy_rows = []
    for target in targets:
        for policy in policy_names:
            seeds = random_seed_values if policy == "random" else [int(seed)]
            for policy_seed in seeds:
                _emit_progress(progress, "capacity_niah_policy_start", target=target, policy=policy, policy_seed=policy_seed)
                allocation = allocate_capacity_policy(
                    group_rows,
                    target_saving=target,
                    policy=policy,
                    endpoint=endpoint,
                    seed=policy_seed,
                )
                measured = _evaluate_endpoint(
                    model,
                    tokenizer,
                    examples,
                    endpoint_mode=endpoint_mode,
                    max_length=max_length,
                    candidate_normalization=candidate_normalization,
                    eval_batch_size=eval_batch_size,
                    allocation_rows=allocation["allocation_rows"],
                    info=info,
                    edit_target=edit_target,
                    progress=progress,
                    progress_label=f"capacity_niah_policy_{policy}_{policy_seed}_{target}",
                )
                endpoint_delta, row_extra = _endpoint_delta(clean, measured, endpoint_mode=endpoint_mode)
                policy_rows.append({
                    "model_key": model_key,
                    "model_id": model_id or registry["id"],
                    "dataset": "niah_synthetic",
                    "source_scan_dataset": dataset,
                    "edit_family": edit_family,
                    "edit_target": edit_target,
                    "allocation_policy": policy,
                    "allocation_endpoint": endpoint,
                    "evaluation_endpoint": endpoint_mode,
                    "policy_seed": int(policy_seed),
                    "target_saving_fraction": allocation["target_saving_fraction"],
                    "achieved_saving_fraction": allocation["achieved_saving_fraction"],
                    "target_saved_kv_bytes": allocation["target_saved_kv_bytes"],
                    "achieved_saved_kv_bytes": allocation["achieved_saved_kv_bytes"],
                    "predicted_local_endpoint_sum": allocation["predicted_local_endpoint_sum"],
                    "predicted_local_kl_sum": allocation["predicted_local_kl_sum"],
                    "predicted_local_nll_delta_sum": allocation["predicted_local_nll_delta_sum"],
                    "endpoint_delta": endpoint_delta,
                    "full_edit_nll_delta": endpoint_delta,
                    "edited_layers": [int(item["layer"]) for item in allocation["allocation_rows"]],
                    "allocation_rows": allocation["allocation_rows"],
                    **row_extra,
                })
                _emit_progress(
                    progress,
                    "capacity_niah_policy_done",
                    target=target,
                    policy=policy,
                    policy_seed=policy_seed,
                    achieved_saving=float(allocation["achieved_saving_fraction"]),
                    endpoint_delta=float(endpoint_delta),
                )
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    return {
        "experiment": "KV_capacity_niah_policy_eval",
        "mode": f"synthetic_passkey_{endpoint_mode}",
        "note": "Synthetic needle retrieval endpoint for layer-wise KV-capacity policies; lower endpoint_delta is better. This is a decode-time stress endpoint, not a serving-kernel implementation.",
        "source_scan_jsons": scan_jsons,
        "model_registry_entry": registry,
        "model_info": info.__dict__,
        "measurement_config": {
            "target_savings": target_savings,
            "policies": policies,
            "endpoint": endpoint,
            "seed": int(seed),
            "random_seeds": random_seed_values,
            "n_examples": int(n_examples),
            "context_tokens": int(context_tokens),
            "n_distractors": int(n_distractors),
            "needle_position": float(needle_position),
            "key_digits": int(key_digits),
            "max_length": int(max_length),
            "endpoint_mode": endpoint_mode,
            "candidate_normalization": candidate_normalization,
            "dtype": dtype,
            "device_map": device_map,
            "eval_batch_size": None if eval_batch_size is None else int(eval_batch_size),
            "rank_basis_source": rank_basis_source,
        },
        "examples": examples,
        "clean": clean,
        "policy_rows": policy_rows,
        "summary": summarize_capacity_niah_policy_rows(policy_rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scan-json", action="append", required=True)
    parser.add_argument("--model", default=None, choices=sorted(MODEL_REGISTRY))
    parser.add_argument("--target-savings", default="0.25,0.4,0.6")
    parser.add_argument("--policies", default="eac,uniform,random,entropy,svd,covariance,effective_rank,sota_heuristic,pyramid,yoco_static")
    parser.add_argument("--endpoint", choices=["local_nll_delta", "local_kl"], default="local_kl")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--random-seeds", default="1,2,3")
    parser.add_argument("--n-examples", type=int, default=16)
    parser.add_argument("--context-tokens", type=int, default=1024)
    parser.add_argument("--n-distractors", type=int, default=6)
    parser.add_argument("--needle-position", type=float, default=0.35)
    parser.add_argument("--key-digits", type=int, default=6)
    parser.add_argument("--max-length", type=int, default=1536)
    parser.add_argument("--endpoint-mode", choices=["answer_nll", "key_margin", "letter_margin", "key_margin_decode", "letter_margin_decode"], default="letter_margin_decode")
    parser.add_argument("--candidate-normalization", choices=["sum", "mean"], default="sum")
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--device-map", choices=["auto", "cuda", "none", "cpu"], default=None)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--progress", action="store_true")
    parser.add_argument("--output", default=os.path.join(RESULT_DIR, "kv_capacity_niah_policy_eval.json"))
    args = parser.parse_args()
    result = run_kv_capacity_niah_policy_eval(
        scan_jsons=args.scan_json,
        model_key=args.model,
        target_savings=args.target_savings,
        policies=args.policies,
        endpoint=args.endpoint,
        seed=args.seed,
        random_seeds=args.random_seeds,
        n_examples=args.n_examples,
        context_tokens=args.context_tokens,
        n_distractors=args.n_distractors,
        needle_position=args.needle_position,
        key_digits=args.key_digits,
        max_length=args.max_length,
        endpoint_mode=args.endpoint_mode,
        candidate_normalization=args.candidate_normalization,
        dtype=args.dtype,
        device_map=args.device_map,
        eval_batch_size=args.eval_batch_size,
        progress=args.progress,
    )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({"output": args.output, **result["summary"]}, indent=2))


if __name__ == "__main__":
    main()
