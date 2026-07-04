#!/usr/bin/env python3
"""Endpoint-aligned EAC scan on synthetic NIAH prompts.

Unlike ``kv_capacity_scan_hf.py``, which calibrates local damage with next-token
NLL/KL on text corpora, this scanner measures each one-layer edit directly on a
needle-in-a-haystack retrieval margin.  Its output intentionally follows the
same layer-wise EAC row schema so ``kv_capacity_niah_eval_hf.py`` can consume it
as a drop-in scan JSON for heldout NIAH policy evaluation.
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
        _progress,
        _scan_resume_key,
        base_kv_bytes_for_inputs,
        dtype_bytes,
        layer_baseline_scores,
        model_device_counts,
    )
    from experiments.capacity.eval_niah_hf import candidate_margin, candidate_margin_decode, make_niah_examples
except ImportError:  # pragma: no cover
    from e4_hf_architecture_decision import fit_activation_low_rank_bases, patched_policy_layers
    from hf_sn_measure import MODEL_REGISTRY, infer_model_info, load_hf_model, parse_layer_spec
    from kv_capacity import compute_layer_need, unique_edit_configs
    from kv_capacity_scan_hf import (
        _append_jsonl,
        _progress,
        _scan_resume_key,
        base_kv_bytes_for_inputs,
        dtype_bytes,
        layer_baseline_scores,
        model_device_counts,
    )
    from kv_niah_eval_hf import candidate_margin, candidate_margin_decode, make_niah_examples


RESULT_DIR = os.environ.get("RESULT_DIR", "./results")


def _load_completed_partial_rows(path: str | None) -> dict[tuple, dict]:
    if not path:
        return {}
    partial_path = Path(path)
    if not partial_path.exists():
        return {}
    completed: dict[tuple, dict] = {}
    with partial_path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            edit_mode = str(row.get("edit_mode", "reuse"))
            key = _scan_resume_key(
                model_key=str(row.get("model_key")),
                dataset=str(row.get("dataset")),
                edit_family=str(row.get("edit_family")),
                max_length=int(row.get("max_length", 0)),
                layer=int(row.get("layer", 0)),
                edit_mode=edit_mode,
                edit_target=str(row.get("edit_target", "kv")),
                factor=int(row.get("factor", 1) or 1),
                rank=row.get("rank"),
                quant_bits=row.get("quant_bits"),
                budget=float(row.get("budget", 1.0)),
                actual_budget=float(row.get("actual_budget", 1.0)),
                saved_fraction=float(row.get("saved_fraction", 0.0)),
                rank_basis_source=row.get("rank_basis_source"),
                output_healing=row.get("output_healing") or "none",
            )
            completed[key] = row
    return completed


def _endpoint_damage(clean: dict, measured: dict) -> tuple[float, dict]:
    delta = float(clean["margin"] - measured["margin"])
    damage = max(0.0, delta)
    return damage, {
        "margin": float(measured["margin"]),
        "clean_margin": float(clean["margin"]),
        "margin_delta": delta,
        "accuracy": float(measured.get("accuracy", float("nan"))),
        "clean_accuracy": float(clean.get("accuracy", float("nan"))),
    }


@torch.no_grad()
def _measure_margin(
    model,
    tokenizer,
    examples: list[dict],
    *,
    max_length: int,
    endpoint_mode: str,
    candidate_normalization: str,
    eval_batch_size: int | None,
    progress: bool,
    progress_label: str,
) -> dict:
    if endpoint_mode in {"key_margin_decode", "letter_margin_decode"}:
        return candidate_margin_decode(
            model,
            tokenizer,
            examples,
            max_length=max_length,
            endpoint_mode=endpoint_mode,
            candidate_normalization=candidate_normalization,
            allocation_rows=None,
            info=None,
            edit_target="kv",
            progress=progress,
            progress_label=progress_label,
        )
    return candidate_margin(
        model,
        tokenizer,
        examples,
        max_length=max_length,
        eval_batch_size=eval_batch_size,
        endpoint_mode=endpoint_mode,
        candidate_normalization=candidate_normalization,
    )


def run_kv_capacity_niah_scan_hf(
    *,
    model_key: str,
    edit_family: str,
    budgets: str,
    layers: str = "all",
    dataset: str = "niah_calibration",
    edit_target: str = "kv",
    max_examples: int = 8,
    heldout_examples: int = 0,
    context_tokens: int = 2048,
    n_distractors: int = 6,
    needle_position: float = 0.35,
    key_digits: int = 6,
    max_length: int = 2560,
    endpoint_mode: str = "letter_margin_decode",
    candidate_normalization: str = "sum",
    dtype: str = "auto",
    device_map: str | None = None,
    rank_basis_source: str = "weight_svd",
    eval_batch_size: int | None = None,
    progress: bool = False,
    partial_rows_jsonl: str | None = None,
) -> dict:
    if endpoint_mode not in {"key_margin", "letter_margin", "key_margin_decode", "letter_margin_decode"}:
        raise ValueError(f"unsupported endpoint_mode for NIAH scan: {endpoint_mode}")
    needed = int(max_examples) + int(heldout_examples)
    all_examples = make_niah_examples(
        n_examples=needed,
        context_tokens=context_tokens,
        seed=13,
        n_distractors=n_distractors,
        needle_position=needle_position,
        key_digits=key_digits,
    )
    examples = all_examples[: int(max_examples)]
    heldout = all_examples[int(max_examples):]
    calibration_texts = [str(example.get("choice_prompt") or example.get("prompt")) for example in examples]
    _progress(
        progress,
        "niah_capacity_scan_start",
        model_key=model_key,
        edit_family=edit_family,
        budgets=budgets,
        layers=layers,
        n_calibration=len(examples),
        n_heldout=len(heldout),
        endpoint_mode=endpoint_mode,
    )
    model, tokenizer, registry = load_hf_model(model_key, dtype=dtype, device_map=device_map)
    info = infer_model_info(model)
    selected_layers = parse_layer_spec(layers, n_layers=info.n_layers)
    configs = unique_edit_configs(edit_family, budgets, n_kv_heads=info.n_kv_heads, head_dim=info.head_dim)
    device_counts = model_device_counts(model)
    _progress(
        progress,
        "niah_capacity_model_loaded",
        model_id=registry["id"],
        n_layers=info.n_layers,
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

    clean = _measure_margin(
        model,
        tokenizer,
        examples,
        max_length=max_length,
        endpoint_mode=endpoint_mode,
        candidate_normalization=candidate_normalization,
        eval_batch_size=eval_batch_size,
        progress=progress,
        progress_label="niah_capacity_clean",
    )
    heldout_clean = None
    if heldout:
        heldout_clean = _measure_margin(
            model,
            tokenizer,
            heldout,
            max_length=max_length,
            endpoint_mode=endpoint_mode,
            candidate_normalization=candidate_normalization,
            eval_batch_size=eval_batch_size,
            progress=progress,
            progress_label="niah_capacity_heldout_clean",
        )
    base_kv_bytes = base_kv_bytes_for_inputs(
        n_examples=len(examples),
        max_length=max_length,
        n_kv_heads=info.n_kv_heads,
        head_dim=info.head_dim,
        bytes_per_value=dtype_bytes(model),
    )
    clean_reps = np.zeros((len(examples), info.n_layers, 1), dtype=np.float32)
    completed = _load_completed_partial_rows(partial_rows_jsonl)
    rows = list(completed.values())
    total_edits = sum(1 for layer in selected_layers for config in configs if not (edit_family == "depth-reuse" and int(layer) == 0) and config.saved_fraction > 1e-12)
    edit_index = 0
    for layer_index, layer in enumerate(selected_layers, start=1):
        _progress(progress, "niah_capacity_layer_start", layer=int(layer), layer_index=layer_index)
        if edit_family == "depth-reuse" and int(layer) == 0:
            continue
        for config in configs:
            if config.saved_fraction <= 1e-12:
                continue
            edit_index += 1
            resume_key = _scan_resume_key(
                model_key=model_key,
                dataset=dataset,
                edit_family=edit_family,
                max_length=max_length,
                layer=int(layer),
                edit_mode=config.edit_mode,
                edit_target=edit_target,
                factor=config.factor,
                rank=config.rank,
                quant_bits=config.quant_bits,
                budget=config.requested_budget,
                actual_budget=config.actual_budget,
                saved_fraction=config.saved_fraction,
                rank_basis_source=rank_basis_source,
                output_healing="none",
            )
            if resume_key in completed:
                _progress(progress, "niah_capacity_edit_skip_completed", edit_index=edit_index, total_edits=total_edits, layer=int(layer))
                continue
            started = time.time()
            _progress(
                progress,
                "niah_capacity_edit_start",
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
                measured = _measure_margin(
                    model,
                    tokenizer,
                    examples,
                    max_length=max_length,
                    endpoint_mode=endpoint_mode,
                    candidate_normalization=candidate_normalization,
                    eval_batch_size=eval_batch_size,
                    progress=progress,
                    progress_label=f"niah_capacity_l{layer}_b{config.actual_budget:.4f}",
                )
                heldout_measured = None
                if heldout:
                    heldout_measured = _measure_margin(
                        model,
                        tokenizer,
                        heldout,
                        max_length=max_length,
                        endpoint_mode=endpoint_mode,
                        candidate_normalization=candidate_normalization,
                        eval_batch_size=eval_batch_size,
                        progress=progress,
                        progress_label=f"niah_capacity_heldout_l{layer}_b{config.actual_budget:.4f}",
                    )
            local_damage, row_extra = _endpoint_damage(clean, measured)
            heldout_damage = None
            heldout_margin_delta = None
            if heldout_clean is not None and heldout_measured is not None:
                heldout_damage, heldout_extra = _endpoint_damage(heldout_clean, heldout_measured)
                heldout_margin_delta = heldout_extra["margin_delta"]
            baselines = layer_baseline_scores(
                model,
                info,
                clean_reps,
                layer=int(layer),
                rank=config.rank,
                sn_by_layer={},
                include_svd_baseline=False,
            )
            row = {
                "metric_name": f"eac_{edit_family.replace('-', '_')}_niah",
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
                "heldout_margin_delta": heldout_margin_delta,
                **row_extra,
                **baselines,
            }
            rows.append(row)
            _append_jsonl(partial_rows_jsonl, row)
            _progress(
                progress,
                "niah_capacity_row_done",
                edit_index=edit_index,
                total_edits=total_edits,
                layer=int(layer),
                local_damage=float(local_damage),
                heldout_damage=heldout_damage,
                seconds=round(time.time() - started, 3),
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        _progress(progress, "niah_capacity_layer_done", layer=int(layer), layer_index=layer_index, n_rows=len(rows))
    needs = compute_layer_need(rows)
    return {
        "experiment": "KV_capacity_niah_scan_hf",
        "mode": f"synthetic_passkey_{endpoint_mode}_scan",
        "note": "Endpoint-aligned EAC scan: one row applies one layer-wise KV edit and measures synthetic NIAH margin damage. Lower local_kl/local_nll_delta is safer.",
        "model_registry_entry": registry,
        "model_info": info.__dict__,
        "measurement_config": {
            "edit_family": edit_family,
            "budgets": budgets,
            "dataset": dataset,
            "edit_target": edit_target,
            "max_examples": int(max_examples),
            "heldout_examples": int(len(heldout)),
            "context_tokens": int(context_tokens),
            "n_distractors": int(n_distractors),
            "needle_position": float(needle_position),
            "key_digits": int(key_digits),
            "max_length": int(max_length),
            "endpoint_mode": endpoint_mode,
            "candidate_normalization": candidate_normalization,
            "dtype": dtype,
            "device_map": device_map or os.environ.get("KV_CAPACITY_DEVICE_MAP") or "auto",
            "model_device_counts": device_counts,
            "rank_basis_source": rank_basis_source,
            "eval_batch_size": None if eval_batch_size is None else int(eval_batch_size),
            "partial_rows_jsonl": partial_rows_jsonl,
            "primary_metric": "NIAH margin degradation under one-layer edit",
        },
        "layers": selected_layers,
        "texts": calibration_texts,
        "examples": examples,
        "heldout_examples": heldout,
        "clean": clean,
        "heldout_clean": heldout_clean,
        "rows": rows,
        "layer_needs": needs,
        "summary": {
            "n_rows": len(rows),
            "n_layers": len(selected_layers),
            "n_budget_points": len(configs),
            "clean_margin": float(clean.get("margin", float("nan"))),
            "clean_accuracy": float(clean.get("accuracy", float("nan"))),
            "mean_local_damage": float(np.mean([row["local_nll_delta"] for row in rows])) if rows else float("nan"),
            "mean_heldout_damage": float(np.mean([row["full_edit_nll_delta"] for row in rows if row["full_edit_nll_delta"] is not None])) if any(row["full_edit_nll_delta"] is not None for row in rows) else None,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen05", choices=sorted(MODEL_REGISTRY))
    parser.add_argument("--edit-family", choices=["head-share", "rank-compress", "rank-convert", "depth-reuse", "precision-quant"], default="rank-convert")
    parser.add_argument("--budgets", default="1.0,0.75,0.5,0.25")
    parser.add_argument("--layers", default="all")
    parser.add_argument("--dataset", default="niah_calibration")
    parser.add_argument("--edit-target", choices=["k", "v", "kv"], default="kv")
    parser.add_argument("--max-examples", type=int, default=8)
    parser.add_argument("--heldout-examples", type=int, default=0)
    parser.add_argument("--context-tokens", type=int, default=2048)
    parser.add_argument("--n-distractors", type=int, default=6)
    parser.add_argument("--needle-position", type=float, default=0.35)
    parser.add_argument("--key-digits", type=int, default=6)
    parser.add_argument("--max-length", type=int, default=2560)
    parser.add_argument("--endpoint-mode", choices=["key_margin", "letter_margin", "key_margin_decode", "letter_margin_decode"], default="letter_margin_decode")
    parser.add_argument("--candidate-normalization", choices=["sum", "mean"], default="sum")
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--device-map", choices=["auto", "cuda", "none", "cpu"], default=None)
    parser.add_argument("--rank-basis-source", choices=["weight_svd", "activation_pca", "activation_pca_mean"], default="weight_svd")
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--progress", action="store_true")
    parser.add_argument("--partial-rows-jsonl", default=None)
    parser.add_argument("--output", default=os.path.join(RESULT_DIR, "kv_capacity_niah_scan_hf.json"))
    args = parser.parse_args()
    result = run_kv_capacity_niah_scan_hf(
        model_key=args.model,
        edit_family=args.edit_family,
        budgets=args.budgets,
        layers=args.layers,
        dataset=args.dataset,
        edit_target=args.edit_target,
        max_examples=args.max_examples,
        heldout_examples=args.heldout_examples,
        context_tokens=args.context_tokens,
        n_distractors=args.n_distractors,
        needle_position=args.needle_position,
        key_digits=args.key_digits,
        max_length=args.max_length,
        endpoint_mode=args.endpoint_mode,
        candidate_normalization=args.candidate_normalization,
        dtype=args.dtype,
        device_map=args.device_map,
        rank_basis_source=args.rank_basis_source,
        eval_batch_size=args.eval_batch_size,
        progress=args.progress,
        partial_rows_jsonl=args.partial_rows_jsonl,
    )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps({"output": args.output, **result["summary"]}, indent=2))


if __name__ == "__main__":
    main()
