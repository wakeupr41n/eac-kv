#!/usr/bin/env python3
"""LongBench-style endpoints for head-wise KV-capacity policies."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

try:
    from eac.edits import patched_layerwise_kv_edits
    from eac.measure import MODEL_REGISTRY, infer_model_info, load_hf_model
    from experiments.capacity.head_policy import HEAD_POLICIES, allocate_head_capacity_policy, load_scan_payloads, rows_from_payloads
    from experiments.capacity.eval_longbench_hf import (
        _emit_progress,
        _endpoint_delta,
        longbench_answer_nll,
        longbench_candidate_margin_decode,
        summarize,
    )
    from eac.longbench import load_longbench_examples
except ImportError:  # pragma: no cover
    from e4_hf_architecture_decision import patched_layerwise_kv_edits
    from hf_sn_measure import MODEL_REGISTRY, infer_model_info, load_hf_model
    from kv_head_capacity_policy import HEAD_POLICIES, allocate_head_capacity_policy, load_scan_payloads, rows_from_payloads
    from kv_longbench_eval_hf import (
        _emit_progress,
        _endpoint_delta,
        longbench_answer_nll,
        longbench_candidate_margin_decode,
        summarize,
    )
    from longbench_utils import load_longbench_examples


RESULT_DIR = os.environ.get("RESULT_DIR", "./results")


def _parse_float_list(spec: str) -> list[float]:
    values = [float(part.strip()) for part in spec.split(",") if part.strip()]
    if not values:
        raise ValueError("at least one target saving is required")
    return values


def _parse_int_list(spec: str | None, *, default: int) -> list[int]:
    if spec is None or not spec.strip():
        return [int(default)]
    values = [int(part.strip()) for part in spec.split(",") if part.strip()]
    if not values:
        raise ValueError("at least one seed is required")
    return sorted(set(values))


def _scan_model_key(rows: list[dict], requested: str | None) -> str:
    model_key = requested or rows[0].get("model_key")
    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"known model_key is required, got {model_key!r}")
    scan_model_keys = {str(row.get("model_key")) for row in rows if row.get("model_key") is not None}
    if scan_model_keys and scan_model_keys != {str(model_key)}:
        raise ValueError(f"scan rows are for model_key(s) {sorted(scan_model_keys)}, but --model is {model_key!r}")
    return str(model_key)


def run_kv_head_longbench_policy_eval(
    *,
    scan_jsons: list[str],
    model_key: str | None = None,
    task: str = "qasper",
    split: str = "test",
    hf_name: str = "THUDM/LongBench",
    data_file: str | None = None,
    target_savings: str = "0.25,0.4,0.6",
    policies: str = "eac,uniform,random,sn,entropy,attention_mass,head_norm,pyramid,tangram_static",
    endpoint: str = "local_kl",
    endpoint_mode: str = "candidate_margin_decode",
    seed: int = 42,
    random_seeds: str | None = "1,2,3",
    max_examples: int = 16,
    skip_examples: int = 0,
    max_length: int = 4096,
    n_decoys: int = 3,
    min_context_chars: int = 0,
    candidate_normalization: str = "mean",
    dtype: str = "auto",
    eval_batch_size: int | None = None,
    progress: bool = False,
) -> dict:
    payloads = load_scan_payloads(scan_jsons)
    rows = rows_from_payloads(payloads)
    if not rows:
        raise ValueError("scan rows are required")
    model_key = _scan_model_key(rows, model_key)
    policy_names = [part.strip() for part in policies.split(",") if part.strip()]
    unknown = [policy for policy in policy_names if policy not in HEAD_POLICIES]
    if unknown:
        raise ValueError(f"unknown policies: {unknown}")
    targets = _parse_float_list(target_savings)
    random_seed_values = _parse_int_list(random_seeds, default=seed)

    _emit_progress(progress, "head_longbench_load_examples_start", task=task, split=split, data_file=data_file)
    examples = load_longbench_examples(
        task=task,
        split=split,
        hf_name=hf_name,
        data_file=data_file,
        max_examples=max_examples,
        skip_examples=skip_examples,
        min_context_chars=min_context_chars,
    )
    _emit_progress(progress, "head_longbench_load_examples_done", n_examples=len(examples))

    model, tokenizer, registry = load_hf_model(model_key, dtype=dtype)
    info = infer_model_info(model)
    edit_target = str(rows[0].get("edit_target", "kv"))
    _emit_progress(progress, "head_longbench_model_loaded", model_key=model_key, n_layers=getattr(info, "n_layers", None))

    if endpoint_mode == "answer_nll":
        _emit_progress(progress, "head_longbench_clean_start", endpoint_mode=endpoint_mode)
        clean = longbench_answer_nll(model, tokenizer, examples, max_length=max_length, eval_batch_size=eval_batch_size)
    elif endpoint_mode == "candidate_margin_decode":
        _emit_progress(progress, "head_longbench_clean_start", endpoint_mode=endpoint_mode)
        clean = longbench_candidate_margin_decode(
            model,
            tokenizer,
            examples,
            max_length=max_length,
            allocation_rows=None,
            info=info,
            edit_target=edit_target,
            n_decoys=n_decoys,
            seed=seed,
            candidate_normalization=candidate_normalization,
            progress=progress,
            progress_label="head_longbench_clean_decode",
        )
    else:
        raise ValueError(f"unknown endpoint_mode: {endpoint_mode}")
    _emit_progress(progress, "head_longbench_clean_done", endpoint_mode=endpoint_mode)

    policy_rows = []
    for target in targets:
        for policy in policy_names:
            seeds = random_seed_values if policy == "random" else [int(seed)]
            for policy_seed in seeds:
                _emit_progress(progress, "head_longbench_policy_start", target=target, policy=policy, policy_seed=policy_seed)
                allocation = allocate_head_capacity_policy(rows, target_saving=target, policy=policy, endpoint=endpoint, seed=policy_seed)
                if endpoint_mode == "answer_nll":
                    with patched_layerwise_kv_edits(model, info, allocation["allocation_rows"], edit_target=edit_target):
                        measured = longbench_answer_nll(
                            model,
                            tokenizer,
                            examples,
                            max_length=max_length,
                            eval_batch_size=eval_batch_size,
                        )
                else:
                    measured = longbench_candidate_margin_decode(
                        model,
                        tokenizer,
                        examples,
                        max_length=max_length,
                        allocation_rows=allocation["allocation_rows"],
                        info=info,
                        edit_target=edit_target,
                        n_decoys=n_decoys,
                        seed=seed,
                        candidate_normalization=candidate_normalization,
                        progress=progress,
                        progress_label=f"head_longbench_policy_{policy}_{policy_seed}_{target}",
                    )
                endpoint_delta, row_extra = _endpoint_delta(clean, measured, endpoint_mode=endpoint_mode)
                policy_rows.append({
                    "model_key": model_key,
                    "model_id": registry["id"],
                    "dataset": f"longbench_{task}",
                    "edit_family": rows[0].get("edit_family", "head-drop"),
                    "edit_target": edit_target,
                    "allocation_policy": policy,
                    "allocation_endpoint": endpoint,
                    "evaluation_endpoint": endpoint_mode,
                    "policy_seed": int(policy_seed),
                    "target_saving_fraction": allocation["target_saving_fraction"],
                    "achieved_saving_fraction": allocation["achieved_saving_fraction"],
                    "endpoint_delta": endpoint_delta,
                    "full_edit_nll_delta": endpoint_delta,
                    "edited_heads": [(int(item["layer"]), int(item["kv_head"])) for item in allocation["allocation_rows"]],
                    "allocation_rows": allocation["allocation_rows"],
                    **row_extra,
                })
                _emit_progress(
                    progress,
                    "head_longbench_policy_done",
                    target=target,
                    policy=policy,
                    policy_seed=policy_seed,
                    achieved_saving=float(allocation["achieved_saving_fraction"]),
                    endpoint_delta=float(endpoint_delta),
                )
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    return {
        "experiment": "KV_head_longbench_policy_eval",
        "mode": f"longbench_{task}_{endpoint_mode}",
        "note": "LongBench-style endpoint for head-wise KV head-drop policies; lower endpoint_delta is better. This is not a token-eviction or serving-kernel reproduction.",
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
            "endpoint_mode": endpoint_mode,
            "seed": int(seed),
            "random_seeds": random_seed_values,
            "max_examples": int(max_examples),
            "skip_examples": int(skip_examples),
            "max_length": int(max_length),
            "n_decoys": int(n_decoys),
            "min_context_chars": int(min_context_chars),
            "candidate_normalization": candidate_normalization,
            "dtype": dtype,
            "eval_batch_size": None if eval_batch_size is None else int(eval_batch_size),
        },
        "examples": examples,
        "clean": clean,
        "policy_rows": policy_rows,
        "summary": summarize(policy_rows),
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
    parser.add_argument("--policies", default="eac,uniform,random,sn,entropy,attention_mass,head_norm,pyramid,tangram_static")
    parser.add_argument("--endpoint", choices=["local_nll_delta", "local_kl"], default="local_kl")
    parser.add_argument("--endpoint-mode", choices=["answer_nll", "candidate_margin_decode"], default="candidate_margin_decode")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--random-seeds", default="1,2,3")
    parser.add_argument("--max-examples", type=int, default=16)
    parser.add_argument("--skip-examples", type=int, default=0)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--n-decoys", type=int, default=3)
    parser.add_argument("--min-context-chars", type=int, default=0)
    parser.add_argument("--candidate-normalization", choices=["sum", "mean"], default="mean")
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--progress", action="store_true")
    parser.add_argument("--output", default=os.path.join(RESULT_DIR, "kv_head_longbench_policy_eval.json"))
    args = parser.parse_args()
    result = run_kv_head_longbench_policy_eval(
        scan_jsons=args.scan_json,
        model_key=args.model,
        task=args.task,
        split=args.split,
        hf_name=args.hf_name,
        data_file=args.data_file,
        target_savings=args.target_savings,
        policies=args.policies,
        endpoint=args.endpoint,
        endpoint_mode=args.endpoint_mode,
        seed=args.seed,
        random_seeds=args.random_seeds,
        max_examples=args.max_examples,
        skip_examples=args.skip_examples,
        max_length=args.max_length,
        n_decoys=args.n_decoys,
        min_context_chars=args.min_context_chars,
        candidate_normalization=args.candidate_normalization,
        dtype=args.dtype,
        eval_batch_size=args.eval_batch_size,
        progress=args.progress,
    )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({"output": args.output, **result["summary"]}, indent=2))


if __name__ == "__main__":
    main()
