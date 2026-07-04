#!/usr/bin/env python3
"""Per-head token-budget EAC scan for HuggingFace causal LMs.

This endpoint is closer to AdaKV/ReasonAlloc-style cache compression than whole
head dropping: every row keeps a fixed fraction of visible KV tokens for one KV
head, with sink-token protection and a recent-token window.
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
    from eac.edits import patched_layerwise_kv_edits
    from eac.measure import DEFAULT_TEXTS, MODEL_REGISTRY, infer_model_info, load_hf_model, parse_layer_spec
    from eac.capacity import parse_float_list
    from eac.scan import (
        base_kv_bytes_for_inputs,
        build_clean_logit_batches,
        dtype_bytes,
        evaluate_against_clean_batches,
        iter_text_batches,
        _append_jsonl,
        load_sn_scores,
        load_texts_from_file,
        _progress,
        split_calibration_heldout_texts,
    )
    from experiments.capacity.head_scan import head_weight_scores, measure_head_attention_scores, parse_head_spec
except ImportError:  # pragma: no cover
    from e4_hf_architecture_decision import patched_layerwise_kv_edits
    from hf_sn_measure import DEFAULT_TEXTS, MODEL_REGISTRY, infer_model_info, load_hf_model, parse_layer_spec
    from kv_capacity import parse_float_list
    from kv_capacity_scan_hf import (
        base_kv_bytes_for_inputs,
        build_clean_logit_batches,
        dtype_bytes,
        evaluate_against_clean_batches,
        iter_text_batches,
        _append_jsonl,
        load_sn_scores,
        load_texts_from_file,
        _progress,
        split_calibration_heldout_texts,
    )
    from kv_head_capacity_scan_hf import head_weight_scores, measure_head_attention_scores, parse_head_spec


RESULT_DIR = os.environ.get("RESULT_DIR", "./results")


def run_kv_token_budget_scan_hf(
    *,
    model_key: str,
    budgets: str = "0.75,0.5,0.25",
    layers: str = "all",
    heads: str = "all",
    dataset: str = "prompt_smoke",
    text_file: str | None = None,
    text_column: str = "text",
    min_text_chars: int = 1,
    sn_json: str | None = None,
    edit_target: str = "kv",
    max_examples: int = 8,
    heldout_examples: int = 0,
    max_length: int = 128,
    dtype: str = "auto",
    eval_batch_size: int | None = None,
    sink_tokens: int = 1,
    token_budget_selector: str = "recent",
    include_attention_baselines: bool = True,
    progress: bool = False,
    partial_rows_jsonl: str | None = None,
) -> dict:
    _progress(
        progress,
        "token_budget_scan_start",
        model_key=model_key,
        budgets=budgets,
        layers=layers,
        heads=heads,
        dataset=dataset,
        max_examples=int(max_examples),
        heldout_examples=int(heldout_examples),
        max_length=int(max_length),
        token_budget_selector=token_budget_selector,
        include_attention_baselines=bool(include_attention_baselines),
        partial_rows_jsonl=partial_rows_jsonl,
    )
    if token_budget_selector not in {"recent", "attention_topk"}:
        raise ValueError("token_budget_selector must be 'recent' or 'attention_topk'")
    retained_budgets = [value for value in parse_float_list(budgets) if value < 1.0 - 1e-12]
    if not retained_budgets:
        raise ValueError("at least one retained budget below 1.0 is required")
    needed = max_examples + heldout_examples
    if text_file:
        all_texts = load_texts_from_file(
            text_file,
            text_column=text_column,
            max_texts=needed if needed > 0 else None,
            min_chars=min_text_chars,
        )
    else:
        all_texts = list(DEFAULT_TEXTS)
    texts, heldout_texts = split_calibration_heldout_texts(
        all_texts,
        max_examples=max_examples,
        heldout_examples=heldout_examples,
    )
    _progress(progress, "texts_loaded", n_calibration=len(texts), n_heldout=len(heldout_texts), text_file=text_file)
    _progress(progress, "model_load_start", model_key=model_key, dtype=dtype)
    model, tokenizer, registry = load_hf_model(model_key, dtype=dtype)
    info = infer_model_info(model)
    selected_layers = parse_layer_spec(layers, n_layers=info.n_layers)
    selected_heads = parse_head_spec(heads, n_kv_heads=info.n_kv_heads)
    _progress(
        progress,
        "model_load_done",
        model_id=registry["id"],
        n_layers=info.n_layers,
        n_heads=info.n_heads,
        n_kv_heads=info.n_kv_heads,
        n_selected_layers=len(selected_layers),
        n_selected_heads=len(selected_heads),
    )
    _progress(progress, "clean_logits_start", split="calibration")
    clean_batches, clean_loss = build_clean_logit_batches(
        model,
        tokenizer,
        texts,
        max_length=max_length,
        eval_batch_size=eval_batch_size,
    )
    clean_ppl = float(np.exp(clean_loss))
    heldout_clean_batches = None
    heldout_clean_loss = None
    if heldout_texts:
        _progress(progress, "clean_logits_start", split="heldout")
        heldout_clean_batches, heldout_clean_loss = build_clean_logit_batches(
            model,
            tokenizer,
            heldout_texts,
            max_length=max_length,
            eval_batch_size=eval_batch_size,
        )
    _progress(progress, "clean_logits_done", clean_loss=float(clean_loss), heldout_clean_loss=heldout_clean_loss)
    layer_base_bytes = base_kv_bytes_for_inputs(
        n_examples=len(texts),
        max_length=max_length,
        n_kv_heads=info.n_kv_heads,
        head_dim=info.head_dim,
        bytes_per_value=dtype_bytes(model),
    )
    unit_kv_bytes = float(layer_base_bytes / max(info.n_kv_heads, 1))
    sn_by_layer = load_sn_scores(sn_json)
    attention_scores = {}
    if include_attention_baselines:
        _progress(progress, "attention_scores_start")
        attention_scores = measure_head_attention_scores(
            model,
            tokenizer,
            texts,
            max_length=max_length,
            eval_batch_size=eval_batch_size,
            n_layers=info.n_layers,
            n_heads=info.n_heads,
            n_kv_heads=info.n_kv_heads,
        )
        _progress(progress, "attention_scores_done", n_scores=len(attention_scores))
    rows = []
    total_edits = len(selected_layers) * len(selected_heads) * len(retained_budgets)
    edit_index = 0
    for layer_index, layer in enumerate(selected_layers, start=1):
        _progress(progress, "layer_start", layer=int(layer), layer_index=layer_index, n_layers=len(selected_layers))
        for head_index, head in enumerate(selected_heads, start=1):
            baseline_scores = {
                **head_weight_scores(model, info, layer=layer, head=head),
                **attention_scores.get((int(layer), int(head)), {}),
            }
            for retained in retained_budgets:
                edit_index += 1
                started_at = time.time()
                _progress(
                    progress,
                    "token_budget_edit_start",
                    edit_index=edit_index,
                    total_edits=total_edits,
                    layer=int(layer),
                    layer_index=layer_index,
                    head=int(head),
                    head_index=head_index,
                    n_heads=len(selected_heads),
                    retained_fraction=float(retained),
                )
                saved_fraction = float((1.0 - retained) / max(info.n_kv_heads, 1))
                saved_bytes = float(unit_kv_bytes * (1.0 - retained))
                edit_row = {
                    "layer": int(layer),
                    "head_or_group": f"kv_head_{int(head)}",
                    "head_indices": [int(head)],
                    "edit_mode": "token_budget",
                    "retained_fraction": float(retained),
                    "actual_budget": float(retained),
                    "budget": float(retained),
                    "factor": 1,
                    "rank": None,
                    "saved_fraction": saved_fraction,
                    "saved_kv_bytes": saved_bytes,
                    "token_budget_sink_tokens": int(sink_tokens),
                    "token_budget_selector": token_budget_selector,
                }
                with patched_layerwise_kv_edits(model, info, [edit_row], edit_target=edit_target):
                    edited_loss, local_kl = evaluate_against_clean_batches(model, clean_batches)
                    if heldout_texts and heldout_clean_batches is not None:
                        heldout_edited_loss, heldout_kl = evaluate_against_clean_batches(model, heldout_clean_batches)
                    else:
                        heldout_edited_loss = None
                        heldout_kl = None
                heldout_nll_delta = None
                if heldout_clean_loss is not None and heldout_edited_loss is not None:
                    heldout_nll_delta = float(heldout_edited_loss - heldout_clean_loss)
                rows.append({
                    "metric_name": "eac_token_budget",
                    "edit_family": "token-budget",
                    "model_key": model_key,
                    "model_id": registry["id"],
                    "model": registry["name"],
                    "dataset": dataset,
                    "layer": int(layer),
                    "head_or_group": f"kv_head_{int(head)}",
                    "kv_head": int(head),
                    "head_indices": [int(head)],
                    "budget": float(retained),
                    "actual_budget": float(retained),
                    "retained_fraction": float(retained),
                    "saved_fraction": saved_fraction,
                    "base_kv_bytes": layer_base_bytes,
                    "unit_kv_bytes": unit_kv_bytes,
                    "saved_kv_bytes": saved_bytes,
                    "local_kl": float(local_kl),
                    "local_nll_delta": float(edited_loss - clean_loss),
                    "heldout_kl": heldout_kl,
                    "full_edit_nll_delta": heldout_nll_delta,
                    "allocation_policy": None,
                    "edit_mode": "token_budget",
                    "edit_target": edit_target,
                    "token_budget_sink_tokens": int(sink_tokens),
                    "token_budget_selector": token_budget_selector,
                    "factor": 1,
                    "rank": None,
                    "sn_sym": float(sn_by_layer.get(layer, np.nan)),
                    "clean_loss": clean_loss,
                    "edited_loss": float(edited_loss),
                    "clean_ppl": clean_ppl,
                    "edited_ppl": float(np.exp(edited_loss)),
                    "n_layers": info.n_layers,
                    "n_heads": info.n_heads,
                    "n_kv_heads": info.n_kv_heads,
                    "head_dim": info.head_dim,
                    "max_length": int(max_length),
                    "n_examples": len(texts),
                    **baseline_scores,
                })
                _append_jsonl(partial_rows_jsonl, rows[-1])
                _progress(
                    progress,
                    "token_budget_row_done",
                    edit_index=edit_index,
                    total_edits=total_edits,
                    layer=int(layer),
                    head=int(head),
                    retained_fraction=float(retained),
                    n_rows=len(rows),
                    local_kl=float(local_kl),
                    local_nll_delta=float(edited_loss - clean_loss),
                    full_edit_nll_delta=heldout_nll_delta,
                    seconds=round(time.time() - started_at, 3),
                )
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        _progress(progress, "layer_done", layer=int(layer), layer_index=layer_index, n_rows=len(rows))
    _progress(progress, "token_budget_scan_done", n_rows=len(rows), n_layers=len(selected_layers), total_edits=total_edits)
    return {
        "experiment": "KV_token_budget_scan_hf",
        "mode": "hf_measured_head_token_budget",
        "note": "Per-head token-budget EAC scan with sink-token protection and recent-token retention.",
        "model_registry_entry": registry,
        "model_info": info.__dict__,
        "measurement_config": {
            "edit_family": "token-budget",
            "budgets": budgets,
            "dataset": dataset,
            "edit_target": edit_target,
            "layers": layers,
            "heads": heads,
            "max_examples": int(max_examples),
            "heldout_examples": int(len(heldout_texts)),
            "max_length": int(max_length),
            "dtype": dtype,
            "sn_json": sn_json,
            "text_file": text_file,
            "text_column": text_column,
            "min_text_chars": int(min_text_chars),
            "sink_tokens": int(sink_tokens),
            "token_budget_selector": token_budget_selector,
            "include_attention_baselines": bool(include_attention_baselines),
            "eval_batch_size": None if eval_batch_size is None else int(eval_batch_size),
            "partial_rows_jsonl": partial_rows_jsonl,
            "primary_metric": "per-head token-budget local KL/NLL curve",
        },
        "layers": selected_layers,
        "heads": selected_heads,
        "texts": texts,
        "heldout_texts": heldout_texts,
        "rows": rows,
        "summary": {
            "n_rows": len(rows),
            "n_layers": len(selected_layers),
            "n_kv_heads": len(selected_heads),
            "n_budget_points": len(retained_budgets),
            "clean_loss": clean_loss,
            "clean_ppl": clean_ppl,
            "mean_local_nll_delta": float(np.mean([row["local_nll_delta"] for row in rows])) if rows else float("nan"),
            "mean_local_kl": float(np.mean([row["local_kl"] for row in rows])) if rows else float("nan"),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen05", choices=sorted(MODEL_REGISTRY))
    parser.add_argument("--budgets", default="0.75,0.5,0.25")
    parser.add_argument("--layers", default="all")
    parser.add_argument("--heads", default="all")
    parser.add_argument("--dataset", default="prompt_smoke")
    parser.add_argument("--text-file", default=None)
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--min-text-chars", type=int, default=1)
    parser.add_argument("--sn-json", default=None)
    parser.add_argument("--edit-target", choices=["k", "v", "kv"], default="kv")
    parser.add_argument("--max-examples", type=int, default=8)
    parser.add_argument("--heldout-examples", type=int, default=0)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--sink-tokens", type=int, default=1)
    parser.add_argument("--token-budget-selector", choices=["recent", "attention_topk"], default="recent")
    parser.add_argument("--no-attention-baselines", action="store_true")
    parser.add_argument("--progress", action="store_true", help="Emit JSON progress events to stderr for long token-budget scans")
    parser.add_argument("--partial-rows-jsonl", default=None, help="Append each completed token-budget row to this JSONL file")
    parser.add_argument("--output", default=os.path.join(RESULT_DIR, "kv_token_budget_scan_hf.json"))
    args = parser.parse_args()
    result = run_kv_token_budget_scan_hf(
        model_key=args.model,
        budgets=args.budgets,
        layers=args.layers,
        heads=args.heads,
        dataset=args.dataset,
        text_file=args.text_file,
        text_column=args.text_column,
        min_text_chars=args.min_text_chars,
        sn_json=args.sn_json,
        edit_target=args.edit_target,
        max_examples=args.max_examples,
        heldout_examples=args.heldout_examples,
        max_length=args.max_length,
        dtype=args.dtype,
        eval_batch_size=args.eval_batch_size,
        sink_tokens=args.sink_tokens,
        token_budget_selector=args.token_budget_selector,
        include_attention_baselines=not args.no_attention_baselines,
        progress=args.progress,
        partial_rows_jsonl=args.partial_rows_jsonl,
    )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({"output": args.output, **result["summary"]}, indent=2))


if __name__ == "__main__":
    main()
