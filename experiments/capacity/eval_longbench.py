#!/usr/bin/env python3
"""LongBench endpoints for layer-wise EAC KV-capacity policies."""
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
    from experiments.capacity.eval_niah import (
        _calibration_texts,
        _group_scan_rows,
        _measurement_max_length,
        _parse_int_list,
        _parse_policy_names,
        _rank_basis_source_from_rows,
        _scan_model_key,
        summarize_capacity_niah_policy_rows,
    )
    from eac.policy import load_scan_payloads, rows_from_payloads
    from experiments.capacity.eval_longbench_hf import _emit_progress, longbench_answer_nll, longbench_candidate_margin_decode
    from eac.longbench import load_longbench_examples
except ImportError:  # pragma: no cover
    from e4_hf_architecture_decision import fit_activation_low_rank_bases, patched_layerwise_kv_edits
    from hf_sn_measure import MODEL_REGISTRY, infer_model_info, load_hf_model
    from kv_capacity import POLICIES, allocate_capacity_policy, parse_float_list
    from kv_capacity_niah_eval_hf import (
        _calibration_texts,
        _group_scan_rows,
        _measurement_max_length,
        _parse_int_list,
        _parse_policy_names,
        _rank_basis_source_from_rows,
        _scan_model_key,
        summarize_capacity_niah_policy_rows,
    )
    from kv_capacity_policy import load_scan_payloads, rows_from_payloads
    from kv_longbench_eval_hf import _emit_progress, longbench_answer_nll, longbench_candidate_margin_decode
    from longbench_utils import load_longbench_examples


RESULT_DIR = os.environ.get("RESULT_DIR", "./results")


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
    n_decoys: int,
    seed: int,
    progress: bool,
    progress_label: str,
) -> dict:
    if endpoint_mode == "answer_nll":
        patch_context = patched_layerwise_kv_edits(model, info, allocation_rows or [], edit_target=edit_target) if allocation_rows else None
        if patch_context is None:
            return longbench_answer_nll(model, tokenizer, examples, max_length=max_length, eval_batch_size=eval_batch_size)
        with patch_context:
            return longbench_answer_nll(model, tokenizer, examples, max_length=max_length, eval_batch_size=eval_batch_size)
    if endpoint_mode == "candidate_margin_decode":
        return longbench_candidate_margin_decode(
            model,
            tokenizer,
            examples,
            max_length=max_length,
            allocation_rows=allocation_rows,
            info=info,
            edit_target=edit_target,
            n_decoys=n_decoys,
            seed=seed,
            candidate_normalization=candidate_normalization,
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


def summarize_capacity_longbench_policy_rows(policy_rows: list[dict]) -> dict:
    return summarize_capacity_niah_policy_rows(policy_rows)


def run_kv_capacity_longbench_policy_eval(
    *,
    scan_jsons: list[str],
    model_key: str | None = None,
    task: str = "qasper",
    split: str = "test",
    hf_name: str = "THUDM/LongBench",
    data_file: str | None = None,
    target_savings: str = "0.25,0.4,0.6",
    policies: str = "eac,uniform,random,entropy,svd,covariance,effective_rank,sota_heuristic,pyramid,yoco_static",
    endpoint: str = "local_kl",
    seed: int = 42,
    random_seeds: str | None = "1,2,3",
    max_examples: int = 16,
    skip_examples: int = 0,
    max_length: int = 4096,
    n_decoys: int = 3,
    min_context_chars: int = 0,
    endpoint_mode: str = "candidate_margin_decode",
    candidate_normalization: str = "mean",
    dtype: str = "auto",
    device_map: str | None = None,
    eval_batch_size: int | None = None,
    progress: bool = False,
) -> dict:
    if endpoint_mode not in {"answer_nll", "candidate_margin_decode"}:
        raise ValueError(f"unknown endpoint_mode: {endpoint_mode}")
    payloads = load_scan_payloads(scan_jsons)
    rows = rows_from_payloads(payloads)
    if not rows:
        raise ValueError("scan rows are required")
    model_key = _scan_model_key(rows, model_key)
    policy_names = _parse_policy_names(policies)
    unknown = [policy for policy in policy_names if policy not in POLICIES]
    if unknown:
        raise ValueError(f"unknown policies: {unknown}")
    targets = parse_float_list(target_savings)
    random_seed_values = _parse_int_list(random_seeds, default=seed)
    groups = _group_scan_rows(rows)
    if len(groups) != 1:
        raise ValueError(f"one scan group is required for LongBench evaluation, got {len(groups)} groups")
    (scan_model_key, model_id, dataset, edit_family, edit_target), group_rows = next(iter(groups.items()))
    if str(scan_model_key) != model_key:
        raise ValueError(f"scan rows are for {scan_model_key!r}, but model is {model_key!r}")
    edit_target = str(edit_target or "kv")
    _emit_progress(progress, "capacity_longbench_load_examples_start", task=task, split=split, data_file=data_file)
    examples = load_longbench_examples(
        task=task,
        split=split,
        hf_name=hf_name,
        data_file=data_file,
        max_examples=max_examples,
        skip_examples=skip_examples,
        min_context_chars=min_context_chars,
    )
    _emit_progress(progress, "capacity_longbench_load_examples_done", n_examples=len(examples))
    model, tokenizer, registry = load_hf_model(model_key, dtype=dtype, device_map=device_map)
    info = infer_model_info(model)
    rank_basis_source = _rank_basis_source_from_rows(group_rows)
    if edit_family in {"rank-compress", "rank-convert"} and rank_basis_source in {"activation_pca", "activation_pca_mean"}:
        calibration_texts = _calibration_texts(payloads)
        if not calibration_texts:
            raise ValueError("activation-PCA rank evaluation requires calibration texts in the scan payload")
        _emit_progress(progress, "capacity_longbench_rank_basis_fit_start", n_texts=len(calibration_texts), source=rank_basis_source)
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
        _emit_progress(progress, "capacity_longbench_rank_basis_fit_done", source=rank_basis_source)
    _emit_progress(progress, "capacity_longbench_model_loaded", model_key=model_key, n_layers=getattr(info, "n_layers", None))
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
        n_decoys=n_decoys,
        seed=seed,
        progress=progress,
        progress_label="capacity_longbench_clean_decode",
    )
    _emit_progress(progress, "capacity_longbench_clean_done", endpoint_mode=endpoint_mode)
    policy_rows = []
    for target in targets:
        for policy in policy_names:
            seeds = random_seed_values if policy == "random" else [int(seed)]
            for policy_seed in seeds:
                _emit_progress(progress, "capacity_longbench_policy_start", target=target, policy=policy, policy_seed=policy_seed)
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
                    n_decoys=n_decoys,
                    seed=seed,
                    progress=progress,
                    progress_label=f"capacity_longbench_policy_{policy}_{policy_seed}_{target}",
                )
                endpoint_delta, row_extra = _endpoint_delta(clean, measured, endpoint_mode=endpoint_mode)
                policy_rows.append({
                    "model_key": model_key,
                    "model_id": model_id or registry["id"],
                    "dataset": f"longbench_{task}",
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
                    "capacity_longbench_policy_done",
                    target=target,
                    policy=policy,
                    policy_seed=policy_seed,
                    achieved_saving=float(allocation["achieved_saving_fraction"]),
                    endpoint_delta=float(endpoint_delta),
                )
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    return {
        "experiment": "KV_capacity_longbench_policy_eval",
        "mode": f"longbench_{task}_{endpoint_mode}",
        "note": "Real LongBench endpoint for layer-wise KV-capacity policies; lower endpoint_delta is better. This is a quality endpoint, not a serving-kernel implementation.",
        "source_scan_jsons": scan_jsons,
        "model_registry_entry": registry,
        "model_info": info.__dict__,
        "measurement_config": {
            "task": task,
            "split": split,
            "hf_name": hf_name,
            "data_file": data_file,
            "target_savings": target_savings,
            "policies": policies,
            "endpoint": endpoint,
            "seed": int(seed),
            "random_seeds": random_seed_values,
            "max_examples": int(max_examples),
            "skip_examples": int(skip_examples),
            "max_length": int(max_length),
            "n_decoys": int(n_decoys),
            "min_context_chars": int(min_context_chars),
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
        "summary": summarize_capacity_longbench_policy_rows(policy_rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scan-json", action="append", required=True)
    parser.add_argument("--model", default=None, choices=sorted(MODEL_REGISTRY))
    parser.add_argument("--task", default="qasper")
    parser.add_argument("--split", default="test")
    parser.add_argument("--hf-name", default="THUDM/LongBench")
    parser.add_argument("--data-file", default=None)
    parser.add_argument("--target-savings", default="0.25,0.4,0.6")
    parser.add_argument("--policies", default="eac,uniform,random,entropy,svd,covariance,effective_rank,sota_heuristic,pyramid,yoco_static")
    parser.add_argument("--endpoint", choices=["local_nll_delta", "local_kl"], default="local_kl")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--random-seeds", default="1,2,3")
    parser.add_argument("--max-examples", type=int, default=16)
    parser.add_argument("--skip-examples", type=int, default=0)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--n-decoys", type=int, default=3)
    parser.add_argument("--min-context-chars", type=int, default=0)
    parser.add_argument("--endpoint-mode", choices=["answer_nll", "candidate_margin_decode"], default="candidate_margin_decode")
    parser.add_argument("--candidate-normalization", choices=["sum", "mean"], default="mean")
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--device-map", choices=["auto", "cuda", "none", "cpu"], default=None)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--progress", action="store_true")
    parser.add_argument("--output", default=os.path.join(RESULT_DIR, "kv_capacity_longbench_policy_eval.json"))
    args = parser.parse_args()
    result = run_kv_capacity_longbench_policy_eval(
        scan_jsons=args.scan_json,
        model_key=args.model,
        task=args.task,
        split=args.split,
        hf_name=args.hf_name,
        data_file=args.data_file,
        target_savings=args.target_savings,
        policies=args.policies,
        endpoint=args.endpoint,
        seed=args.seed,
        random_seeds=args.random_seeds,
        max_examples=args.max_examples,
        skip_examples=args.skip_examples,
        max_length=args.max_length,
        n_decoys=args.n_decoys,
        min_context_chars=args.min_context_chars,
        endpoint_mode=args.endpoint_mode,
        candidate_normalization=args.candidate_normalization,
        dtype=args.dtype,
        device_map=args.device_map,
        eval_batch_size=args.eval_batch_size,
        progress=args.progress,
    )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps({"output": args.output, **result["summary"]}, indent=2))


if __name__ == "__main__":
    main()
