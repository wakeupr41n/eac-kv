#!/usr/bin/env python3
"""Head-wise EAC scan for KV-capacity diagnostics on HuggingFace LMs.

This is the SOTA-adjacent endpoint for head-aware KV cache work: each row drops
one KV head in one layer, then measures the edit-aligned local loss/KL.  Policy
code can combine rows into non-uniform head budgets and evaluate the full model.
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
    from eac.measure import DEFAULT_TEXTS, MODEL_REGISTRY, get_attention_module, infer_model_info, load_hf_model, parse_layer_spec
    from eac.scan import (
        base_kv_bytes_for_inputs,
        build_clean_logit_batches,
        dtype_bytes,
        evaluate_against_clean_batches,
        evaluate_loss_batched,
        iter_text_batches,
        _append_jsonl,
        load_sn_scores,
        load_texts_from_file,
        _progress,
        split_calibration_heldout_texts,
    )
except ImportError:  # pragma: no cover
    from e4_hf_architecture_decision import patched_layerwise_kv_edits
    from hf_sn_measure import DEFAULT_TEXTS, MODEL_REGISTRY, get_attention_module, infer_model_info, load_hf_model, parse_layer_spec
    from kv_capacity_scan_hf import (
        base_kv_bytes_for_inputs,
        build_clean_logit_batches,
        dtype_bytes,
        evaluate_against_clean_batches,
        evaluate_loss_batched,
        iter_text_batches,
        _append_jsonl,
        load_sn_scores,
        load_texts_from_file,
        _progress,
        split_calibration_heldout_texts,
    )


RESULT_DIR = os.environ.get("RESULT_DIR", "./results")


def parse_head_spec(spec: str, *, n_kv_heads: int) -> list[int]:
    if spec == "all":
        return list(range(n_kv_heads))
    heads = [int(part.strip()) for part in spec.split(",") if part.strip()]
    bad = [head for head in heads if head < 0 or head >= n_kv_heads]
    if bad:
        raise ValueError(f"KV head ids out of range for {n_kv_heads} heads: {bad}")
    return sorted(set(heads))


def _normalized_entropy(probs: torch.Tensor, query_mask: torch.Tensor) -> tuple[float, float]:
    probs = probs.detach().float().clamp_min(0.0)
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    support = (probs > 1e-12).sum(dim=-1).float()
    entropy = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1)
    normalized = entropy / support.clamp_min(2.0).log()
    valid = query_mask[:, None, :].expand(normalized.shape).bool() & (support > 1.0)
    if int(valid.sum().detach().cpu()) == 0:
        return 0.0, 0.0
    entropy_value = float(normalized[valid].mean().detach().cpu())
    mass_value = float(probs.max(dim=-1).values[valid].mean().detach().cpu())
    return entropy_value, mass_value


@torch.no_grad()
def measure_head_attention_scores(
    model,
    tokenizer,
    texts: list[str],
    *,
    max_length: int,
    eval_batch_size: int | None,
    n_layers: int,
    n_heads: int,
    n_kv_heads: int,
) -> dict[tuple[int, int], dict[str, float]]:
    """Measure attention entropy and average attention mass for each KV head."""

    if n_heads % n_kv_heads != 0:
        raise ValueError(f"n_heads={n_heads} must be divisible by n_kv_heads={n_kv_heads}")
    group_size = n_heads // n_kv_heads
    entropy_totals = np.zeros((n_layers, n_kv_heads), dtype=np.float64)
    mass_totals = np.zeros((n_layers, n_kv_heads), dtype=np.float64)
    weights = np.zeros((n_layers, n_kv_heads), dtype=np.float64)
    model.eval()
    for batch_texts in iter_text_batches(texts, eval_batch_size):
        inputs = tokenizer(batch_texts, return_tensors="pt", truncation=True, max_length=max_length, padding=True)
        inputs = {key: value.to(model.device) for key, value in inputs.items()}
        outputs = model(**inputs, output_attentions=True, use_cache=False)
        attentions = outputs.attentions
        if attentions is None:
            raise RuntimeError("model did not return attentions; ensure attn_implementation='eager'")
        query_mask = inputs["attention_mask"][:, : attentions[0].shape[-2]].to(model.device).bool()
        token_weight = float(query_mask.sum().detach().cpu())
        for layer, attention in enumerate(attentions[:n_layers]):
            for kv_head in range(n_kv_heads):
                start = kv_head * group_size
                end = start + group_size
                entropy, mass = _normalized_entropy(attention[:, start:end], query_mask)
                entropy_totals[layer, kv_head] += entropy * token_weight
                mass_totals[layer, kv_head] += mass * token_weight
                weights[layer, kv_head] += token_weight
        del outputs, inputs, attentions
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    scores: dict[tuple[int, int], dict[str, float]] = {}
    for layer in range(n_layers):
        for head in range(n_kv_heads):
            denom = max(weights[layer, head], 1.0)
            entropy = float(entropy_totals[layer, head] / denom)
            mass = float(mass_totals[layer, head] / denom)
            scores[(layer, head)] = {
                "attention_entropy": entropy,
                "attention_mass": mass,
                "sota_heuristic_score": entropy,
            }
    return scores


def head_weight_scores(model, info, *, layer: int, head: int) -> dict[str, float]:
    attn = get_attention_module(model, info, layer)
    start = int(head) * info.head_dim
    end = start + info.head_dim
    if hasattr(attn, "k_proj") and hasattr(attn, "v_proj"):
        k_slice = attn.k_proj.weight.detach().float()[start:end]
        v_slice = attn.v_proj.weight.detach().float()[start:end]
    elif hasattr(attn, "query_key_value"):
        qkv = attn.query_key_value.weight.detach().float().view(info.n_heads, 3 * info.head_dim, -1)
        head_qkv = qkv[int(head)]
        k_slice = head_qkv[info.head_dim: 2 * info.head_dim]
        v_slice = head_qkv[2 * info.head_dim: 3 * info.head_dim]
    else:
        raise ValueError(f"unsupported attention projection layout for head norms: {attn.__class__.__name__}")
    return {
        "head_norm": float((k_slice.norm() + v_slice.norm()).detach().cpu() / 2.0),
        "k_head_norm": float(k_slice.norm().detach().cpu()),
        "v_head_norm": float(v_slice.norm().detach().cpu()),
    }


def run_kv_head_capacity_scan_hf(
    *,
    model_key: str,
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
    include_attention_baselines: bool = True,
    progress: bool = False,
    partial_rows_jsonl: str | None = None,
) -> dict:
    _progress(
        progress,
        "head_scan_start",
        model_key=model_key,
        layers=layers,
        heads=heads,
        dataset=dataset,
        max_examples=int(max_examples),
        heldout_examples=int(heldout_examples),
        max_length=int(max_length),
        include_attention_baselines=bool(include_attention_baselines),
        partial_rows_jsonl=partial_rows_jsonl,
    )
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
    total_edits = len(selected_layers) * len(selected_heads)
    edit_index = 0
    for layer_index, layer in enumerate(selected_layers, start=1):
        _progress(progress, "layer_start", layer=int(layer), layer_index=layer_index, n_layers=len(selected_layers))
        for head_index, head in enumerate(selected_heads, start=1):
            edit_index += 1
            started_at = time.time()
            _progress(
                progress,
                "head_edit_start",
                edit_index=edit_index,
                total_edits=total_edits,
                layer=int(layer),
                layer_index=layer_index,
                head=int(head),
                head_index=head_index,
                n_heads=len(selected_heads),
            )
            edit_row = {
                "layer": int(layer),
                "head_or_group": f"kv_head_{int(head)}",
                "head_indices": [int(head)],
                "edit_mode": "drop_heads",
                "factor": 1,
                "rank": None,
                "saved_fraction": float(1.0 / max(info.n_kv_heads, 1)),
                "saved_kv_bytes": unit_kv_bytes,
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
            baseline_scores = {
                **head_weight_scores(model, info, layer=layer, head=head),
                **attention_scores.get((int(layer), int(head)), {}),
            }
            rows.append({
                "metric_name": "eac_head_drop",
                "edit_family": "head-drop",
                "model_key": model_key,
                "model_id": registry["id"],
                "model": registry["name"],
                "dataset": dataset,
                "layer": int(layer),
                "head_or_group": f"kv_head_{int(head)}",
                "kv_head": int(head),
                "head_indices": [int(head)],
                "budget": float(1.0 - 1.0 / max(info.n_kv_heads, 1)),
                "actual_budget": float(1.0 - 1.0 / max(info.n_kv_heads, 1)),
                "saved_fraction": float(1.0 / max(info.n_kv_heads, 1)),
                "base_kv_bytes": layer_base_bytes,
                "unit_kv_bytes": unit_kv_bytes,
                "saved_kv_bytes": unit_kv_bytes,
                "local_kl": float(local_kl),
                "local_nll_delta": float(edited_loss - clean_loss),
                "heldout_kl": heldout_kl,
                "full_edit_nll_delta": heldout_nll_delta,
                "allocation_policy": None,
                "edit_mode": "drop_heads",
                "edit_target": edit_target,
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
                "head_row_done",
                edit_index=edit_index,
                total_edits=total_edits,
                layer=int(layer),
                head=int(head),
                n_rows=len(rows),
                local_kl=float(local_kl),
                local_nll_delta=float(edited_loss - clean_loss),
                full_edit_nll_delta=heldout_nll_delta,
                seconds=round(time.time() - started_at, 3),
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        _progress(progress, "layer_done", layer=int(layer), layer_index=layer_index, n_rows=len(rows))
    _progress(progress, "head_scan_done", n_rows=len(rows), n_layers=len(selected_layers), n_heads=len(selected_heads))
    return {
        "experiment": "KV_head_capacity_scan_hf",
        "mode": "hf_measured_headwise",
        "note": "Head-wise EAC scan: one row drops one KV head in one layer. This targets head-aware KV cache/resource allocation baselines.",
        "model_registry_entry": registry,
        "model_info": info.__dict__,
        "measurement_config": {
            "edit_family": "head-drop",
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
            "include_attention_baselines": bool(include_attention_baselines),
            "eval_batch_size": None if eval_batch_size is None else int(eval_batch_size),
            "partial_rows_jsonl": partial_rows_jsonl,
            "primary_metric": "head-wise EAC local KL/NLL under one-KV-head drop",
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
            "clean_loss": clean_loss,
            "clean_ppl": clean_ppl,
            "mean_local_nll_delta": float(np.mean([row["local_nll_delta"] for row in rows])) if rows else float("nan"),
            "mean_local_kl": float(np.mean([row["local_kl"] for row in rows])) if rows else float("nan"),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen05", choices=sorted(MODEL_REGISTRY))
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
    parser.add_argument("--no-attention-baselines", action="store_true")
    parser.add_argument("--progress", action="store_true", help="Emit JSON progress events to stderr for long head-wise scans")
    parser.add_argument("--partial-rows-jsonl", default=None, help="Append each completed head-scan row to this JSONL file")
    parser.add_argument("--output", default=os.path.join(RESULT_DIR, "kv_head_capacity_scan_hf.json"))
    args = parser.parse_args()
    result = run_kv_head_capacity_scan_hf(
        model_key=args.model,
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
