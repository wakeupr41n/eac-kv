#!/usr/bin/env python3
"""Add measured attention-budget heuristic scores to existing EAC scans.

This post-processing step is meant to make the ``sota_heuristic`` baseline more
honest than the cheap activation-rank proxy used during fast scans.  It runs the
model once on the calibration texts, measures normalized attention entropy per
layer, and writes a scan-compatible JSON whose rows can be fed directly into
``kv_capacity_policy.py`` and ``analyze_kv_capacity.py``.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

try:
    from eac.measure import infer_model_info, load_hf_model
    from eac.scan import iter_text_batches
except ImportError:  # pragma: no cover
    from hf_sn_measure import infer_model_info, load_hf_model
    from kv_capacity_scan_hf import iter_text_batches


RESULT_DIR = os.environ.get("RESULT_DIR", "./results")


def normalized_attention_entropy(attention: torch.Tensor, attention_mask: torch.Tensor) -> tuple[float, float]:
    """Return normalized entropy and concentration for one layer.

    ``attention`` is expected to have shape ``[batch, heads, query, key]``.  The
    score is normalized by each query's effective attention support, so a layer
    that spreads mass over many retained tokens receives a higher risk score.
    """

    if attention.ndim != 4:
        raise ValueError(f"expected [batch, heads, query, key] attention, got shape {tuple(attention.shape)}")
    probs = attention.detach().float().clamp_min(0.0)
    key_len = probs.shape[-1]
    query_len = probs.shape[-2]
    mask = attention_mask[:, :key_len].to(device=probs.device).bool()
    key_mask = mask[:, None, None, :]
    query_mask = attention_mask[:, :query_len].to(device=probs.device).bool()[:, None, :]
    probs = probs.masked_fill(~key_mask, 0.0)
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    support = (probs > 1e-12).sum(dim=-1).float()
    entropy = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1)
    normalized = entropy / support.clamp_min(2.0).log()
    valid = query_mask.expand(normalized.shape).bool() & (support > 1.0)
    if int(valid.sum().detach().cpu()) == 0:
        return 0.0, 1.0
    entropy_value = float(normalized[valid].mean().detach().cpu())
    concentration = float(1.0 - entropy_value)
    return entropy_value, concentration


@torch.no_grad()
def measure_attention_scores(
    model,
    tokenizer,
    texts: list[str],
    *,
    max_length: int,
    eval_batch_size: int | None,
    n_layers: int,
) -> list[dict[str, float]]:
    """Measure per-layer normalized attention entropy on calibration texts."""

    totals = np.zeros(n_layers, dtype=np.float64)
    concentrations = np.zeros(n_layers, dtype=np.float64)
    weights = np.zeros(n_layers, dtype=np.float64)
    model.eval()
    for batch_texts in iter_text_batches(texts, eval_batch_size):
        inputs = tokenizer(batch_texts, return_tensors="pt", truncation=True, max_length=max_length, padding=True)
        inputs = {key: value.to(model.device) for key, value in inputs.items()}
        outputs = model(**inputs, output_attentions=True, use_cache=False)
        attentions = outputs.attentions
        if attentions is None:
            raise RuntimeError("model did not return attentions; ensure attn_implementation='eager'")
        token_weight = float(inputs["attention_mask"].sum().detach().cpu())
        for layer, attention in enumerate(attentions[:n_layers]):
            entropy, concentration = normalized_attention_entropy(attention, inputs["attention_mask"])
            totals[layer] += entropy * token_weight
            concentrations[layer] += concentration * token_weight
            weights[layer] += token_weight
        del outputs, inputs, attentions
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    scores = []
    for layer in range(n_layers):
        denom = max(weights[layer], 1.0)
        entropy = float(totals[layer] / denom)
        concentration = float(concentrations[layer] / denom)
        scores.append({
            "layer": int(layer),
            "attention_entropy_measured": entropy,
            "attention_concentration_measured": concentration,
            "sota_heuristic_score": entropy,
        })
    return scores


def enrich_scan_payload(payload: dict[str, Any], scores: list[dict[str, float]]) -> dict[str, Any]:
    """Return a scan payload with measured attention heuristic fields added."""

    by_layer = {int(row["layer"]): row for row in scores}
    enriched = dict(payload)
    enriched["rows"] = []
    for row in payload.get("rows", []):
        updated = dict(row)
        score = by_layer.get(int(updated.get("layer", -1)))
        if score:
            updated["attention_entropy"] = score["attention_entropy_measured"]
            updated["attention_entropy_measured"] = score["attention_entropy_measured"]
            updated["attention_concentration_measured"] = score["attention_concentration_measured"]
            updated["sota_heuristic_score"] = score["sota_heuristic_score"]
        enriched["rows"].append(updated)
    enriched.setdefault("postprocess", {})
    enriched["postprocess"]["attention_budget_heuristic"] = {
        "description": "Measured normalized attention entropy; lower entropy is treated as safer for KV budget removal.",
        "score_fields": ["attention_entropy", "attention_entropy_measured", "attention_concentration_measured", "sota_heuristic_score"],
        "n_layers": len(scores),
    }
    return enriched


def run_attention_baseline(
    *,
    scan_json: str,
    output: str,
    model_key: str | None = None,
    max_examples: int | None = None,
    max_length: int | None = None,
    dtype: str = "auto",
    eval_batch_size: int | None = None,
) -> dict:
    with open(scan_json) as f:
        payload = json.load(f)
    registry = payload.get("model_registry_entry", {})
    inferred_key = next((row.get("model_key") for row in payload.get("rows", []) if row.get("model_key")), None)
    model_key = model_key or inferred_key
    if not model_key:
        raise ValueError("--model is required when scan rows do not include model_key")
    texts = list(payload.get("texts") or [])
    if max_examples is not None:
        texts = texts[:max_examples]
    if not texts:
        raise ValueError("scan JSON does not contain calibration texts")
    measurement = payload.get("measurement_config", {})
    max_length = int(max_length or measurement.get("max_length", 128))
    eval_batch_size = eval_batch_size if eval_batch_size is not None else measurement.get("eval_batch_size")
    model, tokenizer, loaded_registry = load_hf_model(model_key, dtype=dtype)
    info = infer_model_info(model)
    scores = measure_attention_scores(
        model,
        tokenizer,
        texts,
        max_length=max_length,
        eval_batch_size=eval_batch_size,
        n_layers=info.n_layers,
    )
    enriched = enrich_scan_payload(payload, scores)
    enriched["model_registry_entry"] = registry or loaded_registry
    enriched.setdefault("measurement_config", {})
    enriched["measurement_config"]["attention_baseline_max_examples"] = len(texts)
    enriched["measurement_config"]["attention_baseline_max_length"] = max_length
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as f:
        json.dump(enriched, f, indent=2)
    return {
        "output": output,
        "model_key": model_key,
        "n_rows": len(enriched.get("rows", [])),
        "n_layers": len(scores),
        "mean_attention_entropy": float(np.mean([row["attention_entropy_measured"] for row in scores])) if scores else float("nan"),
        "mean_attention_concentration": float(np.mean([row["attention_concentration_measured"] for row in scores])) if scores else float("nan"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scan-json", required=True)
    parser.add_argument("--output", default=os.path.join(RESULT_DIR, "kv_capacity_scan_attention_baseline.json"))
    parser.add_argument("--model", default=None)
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--eval-batch-size", type=int, default=None)
    args = parser.parse_args()
    result = run_attention_baseline(
        scan_json=args.scan_json,
        output=args.output,
        model_key=args.model,
        max_examples=args.max_examples,
        max_length=args.max_length,
        dtype=args.dtype,
        eval_batch_size=args.eval_batch_size,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
