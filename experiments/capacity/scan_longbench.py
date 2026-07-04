#!/usr/bin/env python3
"""Endpoint-aligned layer-wise EAC scan on real LongBench tasks.

This is the LongBench counterpart of ``kv_capacity_niah_scan_hf.py``.  Each row
applies one local layer-wise KV edit, measures the endpoint damage on a
calibration split, and optionally records a heldout one-edit damage estimate.
The output schema is intentionally compatible with ``allocate_capacity_policy``
and ``kv_capacity_longbench_eval_hf.py``.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

try:
    from eac.edits import fit_activation_low_rank_bases, patched_policy_layers
    from eac.measure import MODEL_REGISTRY, infer_model_info, load_hf_model, parse_layer_spec
    from eac.capacity import compute_layer_need, unique_edit_configs
    from eac.scan import (
        _append_jsonl,
        _load_completed_partial_rows,
        _planned_resume_key,
        _progress,
        base_kv_bytes_for_inputs,
        dtype_bytes,
        evaluate_model_reps_batched,
        layer_baseline_scores,
        model_device_counts,
    )
    from experiments.capacity.eval_longbench_hf import longbench_answer_nll, longbench_candidate_margin_decode
    from eac.longbench import load_longbench_examples, longbench_texts
except ImportError:  # pragma: no cover
    from e4_hf_architecture_decision import fit_activation_low_rank_bases, patched_policy_layers
    from hf_sn_measure import MODEL_REGISTRY, infer_model_info, load_hf_model, parse_layer_spec
    from kv_capacity import compute_layer_need, unique_edit_configs
    from kv_capacity_scan_hf import (
        _append_jsonl,
        _load_completed_partial_rows,
        _planned_resume_key,
        _progress,
        base_kv_bytes_for_inputs,
        dtype_bytes,
        evaluate_model_reps_batched,
        layer_baseline_scores,
        model_device_counts,
    )
    from kv_longbench_eval_hf import longbench_answer_nll, longbench_candidate_margin_decode
    from longbench_utils import load_longbench_examples, longbench_texts


RESULT_DIR = os.environ.get("RESULT_DIR", "./results")


def _split_examples(examples: list[dict], *, max_examples: int, heldout_examples: int) -> tuple[list[dict], list[dict]]:
    if max_examples <= 0:
        raise ValueError("max_examples must be positive")
    if heldout_examples < 0:
        raise ValueError("heldout_examples must be non-negative")
    calibration = list(examples)[: int(max_examples)]
    heldout = list(examples)[int(max_examples): int(max_examples) + int(heldout_examples)]
    if heldout_examples and len(heldout) < int(heldout_examples):
        raise ValueError(f"requested {heldout_examples} heldout LongBench examples, got {len(heldout)}")
    return calibration, heldout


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


def _endpoint_damage(clean: dict, measured: dict, *, endpoint_mode: str) -> tuple[float, dict]:
    delta, extra = _endpoint_delta(clean, measured, endpoint_mode=endpoint_mode)
    return max(0.0, float(delta)), extra


@torch.no_grad()
def _measure_endpoint(
    model,
    tokenizer,
    examples: list[dict],
    *,
    endpoint_mode: str,
    max_length: int,
    eval_batch_size: int | None,
    n_decoys: int,
    seed: int,
    candidate_normalization: str,
    info,
    edit_target: str,
    progress: bool,
    progress_label: str,
) -> dict:
    if endpoint_mode == "answer_nll":
        return longbench_answer_nll(model, tokenizer, examples, max_length=max_length, eval_batch_size=eval_batch_size)
    if endpoint_mode == "candidate_margin_decode":
        return longbench_candidate_margin_decode(
            model,
            tokenizer,
            examples,
            max_length=max_length,
            allocation_rows=None,
            info=info,
            edit_target=edit_target,
            n_decoys=n_decoys,
            seed=seed,
            candidate_pool=None,
            candidate_normalization=candidate_normalization,
            progress=progress,
            progress_label=progress_label,
        )
    raise ValueError(f"unknown LongBench endpoint_mode: {endpoint_mode}")


def run_kv_capacity_longbench_scan_hf(
    *,
    model_key: str,
    edit_family: str,
    budgets: str,
    layers: str = "all",
    task: str = "qasper",
    split: str = "test",
    hf_name: str = "THUDM/LongBench",
    data_file: str | None = None,
    dataset: str | None = None,
    edit_target: str = "kv",
    max_examples: int = 8,
    heldout_examples: int = 0,
    skip_examples: int = 0,
    max_length: int = 4096,
    n_decoys: int = 3,
    min_context_chars: int = 0,
    endpoint_mode: str = "candidate_margin_decode",
    candidate_normalization: str = "mean",
    dtype: str = "auto",
    device_map: str | None = None,
    rank_basis_source: str = "weight_svd",
    eval_batch_size: int | None = None,
    compute_rep_baselines: bool = False,
    include_svd_baseline: bool = False,
    seed: int = 42,
    progress: bool = False,
    partial_rows_jsonl: str | None = None,
) -> dict:
    if endpoint_mode not in {"answer_nll", "candidate_margin_decode"}:
        raise ValueError(f"unsupported endpoint_mode for LongBench scan: {endpoint_mode}")
    dataset = dataset or f"longbench_{task}"
    needed = int(max_examples) + int(heldout_examples)
    _progress(
        progress,
        "longbench_capacity_scan_start",
        model_key=model_key,
        edit_family=edit_family,
        budgets=budgets,
        layers=layers,
        task=task,
        max_examples=int(max_examples),
        heldout_examples=int(heldout_examples),
        endpoint_mode=endpoint_mode,
    )
    all_examples = load_longbench_examples(
        task=task,
        split=split,
        hf_name=hf_name,
        data_file=data_file,
        max_examples=needed,
        skip_examples=skip_examples,
        min_context_chars=min_context_chars,
    )
    examples, heldout = _split_examples(all_examples, max_examples=max_examples, heldout_examples=heldout_examples)
    calibration_texts = longbench_texts(examples)
    _progress(progress, "longbench_examples_loaded", n_calibration=len(examples), n_heldout=len(heldout), data_file=data_file)

    model, tokenizer, registry = load_hf_model(model_key, dtype=dtype, device_map=device_map)
    info = infer_model_info(model)
    selected_layers = parse_layer_spec(layers, n_layers=info.n_layers)
    configs = unique_edit_configs(edit_family, budgets, n_kv_heads=info.n_kv_heads, head_dim=info.head_dim)
    device_counts = model_device_counts(model)
    _progress(
        progress,
        "longbench_capacity_model_loaded",
        model_id=registry["id"],
        n_layers=info.n_layers,
        n_heads=info.n_heads,
        n_kv_heads=info.n_kv_heads,
        n_selected_layers=len(selected_layers),
        n_configs=len(configs),
        device_counts=device_counts,
    )

    if edit_family in {"rank-compress", "rank-convert"} and rank_basis_source in {"activation_pca", "activation_pca_mean"}:
        fit_activation_low_rank_bases(
            model,
            tokenizer,
            info,
            calibration_texts,
            layers=selected_layers,
            edit_target=edit_target,
            max_length=max_length,
            eval_batch_size=eval_batch_size,
            progress_callback=(lambda event, **fields: _progress(progress, event, **fields)),
        )

    clean = _measure_endpoint(
        model,
        tokenizer,
        examples,
        endpoint_mode=endpoint_mode,
        max_length=max_length,
        eval_batch_size=eval_batch_size,
        n_decoys=n_decoys,
        seed=seed,
        candidate_normalization=candidate_normalization,
        info=info,
        edit_target=edit_target,
        progress=progress,
        progress_label="longbench_capacity_clean",
    )
    heldout_clean = None
    if heldout:
        if endpoint_mode == "candidate_margin_decode":
            heldout_clean = longbench_candidate_margin_decode(
                model,
                tokenizer,
                heldout,
                max_length=max_length,
                allocation_rows=None,
                info=info,
                edit_target=edit_target,
                n_decoys=n_decoys,
                seed=seed + 10000,
                candidate_pool=examples + heldout,
                candidate_normalization=candidate_normalization,
                progress=progress,
                progress_label="longbench_capacity_heldout_clean",
            )
        else:
            heldout_clean = _measure_endpoint(
                model,
                tokenizer,
                heldout,
                endpoint_mode=endpoint_mode,
                max_length=max_length,
                eval_batch_size=eval_batch_size,
                n_decoys=n_decoys,
                seed=seed + 10000,
                candidate_normalization=candidate_normalization,
                info=info,
                edit_target=edit_target,
                progress=progress,
                progress_label="longbench_capacity_heldout_clean",
            )

    if compute_rep_baselines:
        clean_reps, _, _ = evaluate_model_reps_batched(
            model,
            tokenizer,
            calibration_texts,
            max_length=max_length,
            pooling="mean",
            eval_batch_size=eval_batch_size,
            n_layers=info.n_layers,
        )
    else:
        clean_reps = np.zeros((len(examples), info.n_layers, 1), dtype=np.float32)

    base_kv_bytes = base_kv_bytes_for_inputs(
        n_examples=len(examples),
        max_length=max_length,
        n_kv_heads=info.n_kv_heads,
        head_dim=info.head_dim,
        bytes_per_value=dtype_bytes(model),
    )
    completed = _load_completed_partial_rows(partial_rows_jsonl)
    rows = list(completed.values())
    total_edits = sum(
        1
        for layer in selected_layers
        for config in configs
        if not (edit_family == "depth-reuse" and int(layer) == 0) and config.saved_fraction > 1e-12
    )
    edit_index = 0
    for layer_index, layer in enumerate(selected_layers, start=1):
        _progress(progress, "longbench_capacity_layer_start", layer=int(layer), layer_index=layer_index)
        if edit_family == "depth-reuse" and int(layer) == 0:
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
                output_healing="none",
            )
            if resume_key in completed:
                _progress(progress, "longbench_capacity_edit_skip_completed", edit_index=edit_index, total_edits=total_edits, layer=int(layer))
                continue
            started = time.time()
            _progress(
                progress,
                "longbench_capacity_edit_start",
                edit_index=edit_index,
                total_edits=total_edits,
                layer=int(layer),
                saved_fraction=float(config.saved_fraction),
                rank=config.rank,
                quant_bits=config.quant_bits,
                edit_mode=config.edit_mode,
            )
            with patched_policy_layers(
                model,
                info,
                [int(layer)],
                factor=config.factor,
                edit_mode=config.edit_mode,
                edit_target=edit_target,
                rank=config.rank,
                quant_bits=config.quant_bits,
                rank_basis_source=rank_basis_source,
                output_healing=None,
            ):
                measured = _measure_endpoint(
                    model,
                    tokenizer,
                    examples,
                    endpoint_mode=endpoint_mode,
                    max_length=max_length,
                    eval_batch_size=eval_batch_size,
                    n_decoys=n_decoys,
                    seed=seed,
                    candidate_normalization=candidate_normalization,
                    info=info,
                    edit_target=edit_target,
                    progress=progress,
                    progress_label=f"longbench_capacity_l{layer}_b{config.actual_budget:.4f}",
                )
                heldout_measured = None
                if heldout:
                    if endpoint_mode == "candidate_margin_decode":
                        heldout_measured = longbench_candidate_margin_decode(
                            model,
                            tokenizer,
                            heldout,
                            max_length=max_length,
                            allocation_rows=None,
                            info=info,
                            edit_target=edit_target,
                            n_decoys=n_decoys,
                            seed=seed + 10000,
                            candidate_pool=examples + heldout,
                            candidate_normalization=candidate_normalization,
                            progress=progress,
                            progress_label=f"longbench_capacity_heldout_l{layer}_b{config.actual_budget:.4f}",
                        )
                    else:
                        heldout_measured = _measure_endpoint(
                            model,
                            tokenizer,
                            heldout,
                            endpoint_mode=endpoint_mode,
                            max_length=max_length,
                            eval_batch_size=eval_batch_size,
                            n_decoys=n_decoys,
                            seed=seed + 10000,
                            candidate_normalization=candidate_normalization,
                            info=info,
                            edit_target=edit_target,
                            progress=progress,
                            progress_label=f"longbench_capacity_heldout_l{layer}_b{config.actual_budget:.4f}",
                        )
            local_damage, row_extra = _endpoint_damage(clean, measured, endpoint_mode=endpoint_mode)
            heldout_damage = None
            heldout_delta = None
            if heldout_clean is not None and heldout_measured is not None:
                heldout_damage, heldout_extra = _endpoint_damage(heldout_clean, heldout_measured, endpoint_mode=endpoint_mode)
                heldout_delta = heldout_extra.get("answer_nll_delta", heldout_extra.get("margin_delta"))
            heldout_nll_delta = heldout_delta if endpoint_mode == "answer_nll" else None
            heldout_margin_delta = heldout_delta if endpoint_mode == "candidate_margin_decode" else None
            baselines = layer_baseline_scores(
                model,
                info,
                clean_reps,
                layer=int(layer),
                rank=config.rank,
                sn_by_layer={},
                include_svd_baseline=include_svd_baseline,
            )
            row = {
                "metric_name": f"eac_{edit_family.replace('-', '_')}_longbench",
                "edit_family": edit_family,
                "model_key": model_key,
                "model_id": registry["id"],
                "model": registry["name"],
                "dataset": dataset,
                "longbench_task": task,
                "layer": int(layer),
                "head_or_group": "layer",
                "budget": config.requested_budget,
                "actual_budget": config.actual_budget,
                "saved_fraction": config.saved_fraction,
                "base_kv_bytes": base_kv_bytes,
                "saved_kv_bytes": float(base_kv_bytes * config.saved_fraction),
                "local_kl": float(local_damage),
                "local_nll_delta": float(local_damage),
                "heldout_kl": None if heldout_damage is None else float(heldout_damage),
                "full_edit_nll_delta": None if heldout_damage is None else float(heldout_damage),
                "allocation_policy": None,
                "edit_mode": config.edit_mode,
                "edit_target": edit_target,
                "factor": config.factor,
                "rank": config.rank,
                "quant_bits": config.quant_bits,
                "rank_basis_source": rank_basis_source if config.edit_mode in {"low_rank", "rank_convert"} else None,
                "output_healing": "none",
                "clean_loss": None,
                "edited_loss": None,
                "clean_ppl": None,
                "edited_ppl": None,
                "n_layers": info.n_layers,
                "n_heads": info.n_heads,
                "n_kv_heads": info.n_kv_heads,
                "head_dim": info.head_dim,
                "max_length": int(max_length),
                "n_examples": len(examples),
                "evaluation_endpoint": endpoint_mode,
                "heldout_endpoint_delta": heldout_delta,
                "heldout_nll_delta": heldout_nll_delta,
                "heldout_margin_delta": heldout_margin_delta,
                **row_extra,
                **baselines,
            }
            rows.append(row)
            _append_jsonl(partial_rows_jsonl, row)
            _progress(
                progress,
                "longbench_capacity_row_done",
                edit_index=edit_index,
                total_edits=total_edits,
                layer=int(layer),
                local_damage=float(local_damage),
                heldout_damage=heldout_damage,
                seconds=round(time.time() - started, 3),
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        _progress(progress, "longbench_capacity_layer_done", layer=int(layer), layer_index=layer_index, n_rows=len(rows))
    needs = compute_layer_need(rows)
    summary = {
        "n_rows": len(rows),
        "n_layers": len(selected_layers),
        "n_budget_points": len(configs),
        "mean_local_damage": float(np.mean([row["local_nll_delta"] for row in rows])) if rows else float("nan"),
        "mean_heldout_damage": float(np.mean([row["full_edit_nll_delta"] for row in rows if row["full_edit_nll_delta"] is not None])) if any(row["full_edit_nll_delta"] is not None for row in rows) else None,
    }
    if endpoint_mode == "candidate_margin_decode":
        summary.update({
            "clean_margin": float(clean.get("margin", float("nan"))),
            "clean_accuracy": float(clean.get("accuracy", float("nan"))),
            "heldout_clean_margin": None if heldout_clean is None else float(heldout_clean.get("margin", float("nan"))),
            "heldout_clean_accuracy": None if heldout_clean is None else float(heldout_clean.get("accuracy", float("nan"))),
        })
    if endpoint_mode == "answer_nll":
        summary.update({
            "clean_answer_nll": float(clean.get("answer_nll", float("nan"))),
            "heldout_clean_answer_nll": None if heldout_clean is None else float(heldout_clean.get("answer_nll", float("nan"))),
        })
    return {
        "experiment": "KV_capacity_longbench_scan_hf",
        "mode": f"longbench_{task}_{endpoint_mode}_scan",
        "note": "Endpoint-aligned EAC scan on real LongBench rows: one row applies one layer-wise KV edit and measures endpoint damage. Lower local_kl/local_nll_delta is safer.",
        "model_registry_entry": registry,
        "model_info": info.__dict__,
        "measurement_config": {
            "edit_family": edit_family,
            "budgets": budgets,
            "dataset": dataset,
            "task": task,
            "split": split,
            "hf_name": hf_name,
            "data_file": data_file,
            "edit_target": edit_target,
            "max_examples": int(max_examples),
            "heldout_examples": int(len(heldout)),
            "skip_examples": int(skip_examples),
            "max_length": int(max_length),
            "n_decoys": int(n_decoys),
            "min_context_chars": int(min_context_chars),
            "endpoint_mode": endpoint_mode,
            "candidate_normalization": candidate_normalization,
            "dtype": dtype,
            "device_map": device_map or os.environ.get("KV_CAPACITY_DEVICE_MAP") or "auto",
            "model_device_counts": device_counts,
            "rank_basis_source": rank_basis_source,
            "eval_batch_size": None if eval_batch_size is None else int(eval_batch_size),
            "compute_rep_baselines": bool(compute_rep_baselines),
            "include_svd_baseline": bool(include_svd_baseline),
            "seed": int(seed),
            "partial_rows_jsonl": partial_rows_jsonl,
            "primary_metric": "LongBench endpoint degradation under one-layer edit",
        },
        "layers": selected_layers,
        "texts": calibration_texts,
        "examples": examples,
        "heldout_examples": heldout,
        "clean": clean,
        "heldout_clean": heldout_clean,
        "rows": rows,
        "layer_needs": needs,
        "summary": summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen05", choices=sorted(MODEL_REGISTRY))
    parser.add_argument("--edit-family", choices=["head-share", "rank-compress", "rank-convert", "depth-reuse", "precision-quant"], default="rank-convert")
    parser.add_argument("--budgets", default="1.0,0.75,0.5,0.25")
    parser.add_argument("--layers", default="all")
    parser.add_argument("--task", default="qasper")
    parser.add_argument("--split", default="test")
    parser.add_argument("--hf-name", default="THUDM/LongBench")
    parser.add_argument("--data-file", default=None)
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--edit-target", choices=["k", "v", "kv"], default="kv")
    parser.add_argument("--max-examples", type=int, default=8)
    parser.add_argument("--heldout-examples", type=int, default=0)
    parser.add_argument("--skip-examples", type=int, default=0)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--n-decoys", type=int, default=3)
    parser.add_argument("--min-context-chars", type=int, default=0)
    parser.add_argument("--endpoint-mode", choices=["answer_nll", "candidate_margin_decode"], default="candidate_margin_decode")
    parser.add_argument("--candidate-normalization", choices=["sum", "mean"], default="mean")
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--device-map", choices=["auto", "cuda", "none", "cpu"], default=None)
    parser.add_argument("--rank-basis-source", choices=["weight_svd", "activation_pca", "activation_pca_mean"], default="weight_svd")
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--compute-rep-baselines", action="store_true")
    parser.add_argument("--include-svd-baseline", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--progress", action="store_true")
    parser.add_argument("--partial-rows-jsonl", default=None)
    parser.add_argument("--output", default=os.path.join(RESULT_DIR, "kv_capacity_longbench_scan_hf.json"))
    args = parser.parse_args()
    result = run_kv_capacity_longbench_scan_hf(
        model_key=args.model,
        edit_family=args.edit_family,
        budgets=args.budgets,
        layers=args.layers,
        task=args.task,
        split=args.split,
        hf_name=args.hf_name,
        data_file=args.data_file,
        dataset=args.dataset,
        edit_target=args.edit_target,
        max_examples=args.max_examples,
        heldout_examples=args.heldout_examples,
        skip_examples=args.skip_examples,
        max_length=args.max_length,
        n_decoys=args.n_decoys,
        min_context_chars=args.min_context_chars,
        endpoint_mode=args.endpoint_mode,
        candidate_normalization=args.candidate_normalization,
        dtype=args.dtype,
        device_map=args.device_map,
        rank_basis_source=args.rank_basis_source,
        eval_batch_size=args.eval_batch_size,
        compute_rep_baselines=args.compute_rep_baselines,
        include_svd_baseline=args.include_svd_baseline,
        seed=args.seed,
        progress=args.progress,
        partial_rows_jsonl=args.partial_rows_jsonl,
    )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps({"output": args.output, **result["summary"]}, indent=2))


if __name__ == "__main__":
    main()
