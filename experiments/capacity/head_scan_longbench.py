#!/usr/bin/env python3
"""Endpoint-aligned LongBench scan for head-wise KV capacity policies."""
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
    from eac.measure import MODEL_REGISTRY, infer_model_info, load_hf_model, parse_layer_spec
    from eac.scan import _append_jsonl, _progress, dtype_bytes
    from experiments.capacity.head_scan import head_weight_scores, parse_head_spec
    from experiments.capacity.eval_longbench_hf import _endpoint_delta, longbench_candidate_margin_decode
    from eac.longbench import load_longbench_examples
except ImportError:  # pragma: no cover
    from e4_hf_architecture_decision import patched_layerwise_kv_edits
    from hf_sn_measure import MODEL_REGISTRY, infer_model_info, load_hf_model, parse_layer_spec
    from kv_capacity_scan_hf import _append_jsonl, _progress, dtype_bytes
    from kv_head_capacity_scan_hf import head_weight_scores, parse_head_spec
    from kv_longbench_eval_hf import _endpoint_delta, longbench_candidate_margin_decode
    from longbench_utils import load_longbench_examples


RESULT_DIR = os.environ.get("RESULT_DIR", "./results")


def _load_partial_rows(path: str | None, *, model_key: str, dataset_name: str, task: str) -> list[dict]:
    if not path:
        return []
    partial_path = Path(path)
    if not partial_path.exists():
        return []
    rows: list[dict] = []
    with partial_path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("model_key") != model_key:
                continue
            if row.get("dataset") != dataset_name or row.get("task") != task:
                continue
            if row.get("layer") is None or row.get("kv_head") is None:
                continue
            rows.append(row)
    return rows


def run_kv_head_longbench_scan_hf(
    *,
    model_key: str,
    task: str = "qasper",
    split: str = "test",
    hf_name: str = "THUDM/LongBench",
    data_file: str | None = None,
    dataset: str | None = None,
    layers: str = "all",
    heads: str = "all",
    edit_target: str = "kv",
    max_examples: int = 8,
    skip_examples: int = 0,
    max_length: int = 4096,
    n_decoys: int = 2,
    min_context_chars: int = 0,
    candidate_normalization: str = "mean",
    dtype: str = "auto",
    progress: bool = False,
    partial_rows_jsonl: str | None = None,
    resume_partial: bool = False,
) -> dict:
    """Measure one-head-drop damage directly on a LongBench endpoint.

    The output intentionally mirrors `kv_head_capacity_scan_hf.py` so the
    existing head-capacity allocator can consume these rows unchanged.
    """

    dataset_name = dataset or f"longbench_{task}_{max_examples}ex_skip{skip_examples}"
    _progress(
        progress,
        "head_longbench_scan_start",
        model_key=model_key,
        task=task,
        layers=layers,
        heads=heads,
        max_examples=int(max_examples),
        skip_examples=int(skip_examples),
        max_length=int(max_length),
    )
    examples = load_longbench_examples(
        task=task,
        split=split,
        hf_name=hf_name,
        data_file=data_file,
        max_examples=max_examples,
        skip_examples=skip_examples,
        min_context_chars=min_context_chars,
    )
    _progress(progress, "head_longbench_examples_loaded", n_examples=len(examples))

    model, tokenizer, registry = load_hf_model(model_key, dtype=dtype)
    info = infer_model_info(model)
    selected_layers = parse_layer_spec(layers, n_layers=info.n_layers)
    selected_heads = parse_head_spec(heads, n_kv_heads=info.n_kv_heads)
    resumed_rows = _load_partial_rows(
        partial_rows_jsonl,
        model_key=model_key,
        dataset_name=dataset_name,
        task=task,
    ) if resume_partial else []
    completed = {(int(row["layer"]), int(row["kv_head"])) for row in resumed_rows}
    _progress(
        progress,
        "head_longbench_model_loaded",
        model_id=registry["id"],
        n_layers=info.n_layers,
        n_heads=info.n_heads,
        n_kv_heads=info.n_kv_heads,
        n_selected_layers=len(selected_layers),
        n_selected_heads=len(selected_heads),
        n_resumed_rows=len(resumed_rows),
    )

    clean = longbench_candidate_margin_decode(
        model,
        tokenizer,
        examples,
        max_length=max_length,
        allocation_rows=None,
        info=info,
        edit_target=edit_target,
        n_decoys=n_decoys,
        seed=42,
        candidate_normalization=candidate_normalization,
        progress=progress,
        progress_label="head_longbench_scan_clean",
    )

    layer_base_bytes = float(len(examples) * max_length * info.n_kv_heads * info.head_dim * dtype_bytes(model) * 2)
    unit_kv_bytes = float(layer_base_bytes / max(info.n_kv_heads, 1))
    rows = list(resumed_rows)
    total_edits = len(selected_layers) * len(selected_heads)
    edit_index = 0
    for layer_index, layer in enumerate(selected_layers, start=1):
        _progress(progress, "head_longbench_layer_start", layer=int(layer), layer_index=layer_index)
        for head_index, head in enumerate(selected_heads, start=1):
            edit_index += 1
            if (int(layer), int(head)) in completed:
                _progress(
                    progress,
                    "head_longbench_row_skipped_resumed",
                    edit_index=edit_index,
                    total_edits=total_edits,
                    layer=int(layer),
                    head=int(head),
                )
                continue
            started_at = time.time()
            edit_row = {
                "layer": int(layer),
                "head_or_group": f"kv_head_{int(head)}",
                "kv_head": int(head),
                "head_indices": [int(head)],
                "edit_mode": "drop_heads",
                "factor": 1,
                "rank": None,
                "saved_fraction": float(1.0 / max(info.n_kv_heads, 1)),
                "saved_kv_bytes": unit_kv_bytes,
            }
            _progress(
                progress,
                "head_longbench_edit_start",
                edit_index=edit_index,
                total_edits=total_edits,
                layer=int(layer),
                head=int(head),
            )
            with patched_layerwise_kv_edits(model, info, [edit_row], edit_target=edit_target):
                measured = longbench_candidate_margin_decode(
                    model,
                    tokenizer,
                    examples,
                    max_length=max_length,
                    allocation_rows=None,
                    info=info,
                    edit_target=edit_target,
                    n_decoys=n_decoys,
                    seed=42,
                    candidate_normalization=candidate_normalization,
                    progress=progress,
                    progress_label=f"head_longbench_scan_l{layer}_h{head}",
                )
            endpoint_delta, row_extra = _endpoint_delta(clean, measured, endpoint_mode="candidate_margin_decode")
            damage = max(0.0, float(endpoint_delta))
            baseline_scores = head_weight_scores(model, info, layer=int(layer), head=int(head))
            row = {
                "metric_name": "eac_head_drop_longbench",
                "edit_family": "head-drop",
                "model_key": model_key,
                "model_id": registry["id"],
                "model": registry["name"],
                "dataset": dataset_name,
                "task": task,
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
                "local_kl": damage,
                "local_nll_delta": damage,
                "heldout_kl": None,
                "full_edit_nll_delta": float(endpoint_delta),
                "allocation_policy": None,
                "edit_mode": "drop_heads",
                "edit_target": edit_target,
                "factor": 1,
                "rank": None,
                "sn_sym": float("nan"),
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
                "evaluation_endpoint": "candidate_margin_decode",
                **row_extra,
                **baseline_scores,
            }
            rows.append(row)
            _append_jsonl(partial_rows_jsonl, row)
            _progress(
                progress,
                "head_longbench_row_done",
                edit_index=edit_index,
                total_edits=total_edits,
                layer=int(layer),
                head=int(head),
                endpoint_delta=float(endpoint_delta),
                seconds=round(time.time() - started_at, 3),
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return {
        "experiment": "KV_head_longbench_scan_hf",
        "mode": f"longbench_{task}_candidate_margin_headwise_scan",
        "note": "Endpoint-aligned head-wise scan: one row drops one KV head and measures candidate-margin damage on LongBench examples. This is not a token-eviction reproduction.",
        "model_registry_entry": registry,
        "model_info": info.__dict__,
        "measurement_config": {
            "edit_family": "head-drop",
            "dataset": dataset_name,
            "task": task,
            "split": split,
            "hf_name": hf_name,
            "data_file": data_file,
            "edit_target": edit_target,
            "layers": layers,
            "heads": heads,
            "max_examples": int(max_examples),
            "skip_examples": int(skip_examples),
            "max_length": int(max_length),
            "n_decoys": int(n_decoys),
            "min_context_chars": int(min_context_chars),
            "candidate_normalization": candidate_normalization,
            "dtype": dtype,
            "partial_rows_jsonl": partial_rows_jsonl,
            "resume_partial": bool(resume_partial),
            "primary_metric": "candidate-margin damage under one-KV-head drop",
        },
        "layers": selected_layers,
        "heads": selected_heads,
        "examples": examples,
        "clean": clean,
        "rows": rows,
        "summary": {
            "n_rows": len(rows),
            "n_layers": len(selected_layers),
            "n_kv_heads": len(selected_heads),
            "clean_margin": clean.get("margin"),
            "clean_accuracy": clean.get("accuracy"),
            "mean_local_margin_delta": float(np.mean([row["full_edit_nll_delta"] for row in rows])) if rows else float("nan"),
            "mean_clipped_damage": float(np.mean([row["local_kl"] for row in rows])) if rows else float("nan"),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen25_14b_inst", choices=sorted(MODEL_REGISTRY))
    parser.add_argument("--task", default="qasper")
    parser.add_argument("--split", default="test")
    parser.add_argument("--hf-name", default="THUDM/LongBench")
    parser.add_argument("--data-file", default=None)
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--layers", default="all")
    parser.add_argument("--heads", default="all")
    parser.add_argument("--edit-target", choices=["k", "v", "kv"], default="kv")
    parser.add_argument("--max-examples", type=int, default=8)
    parser.add_argument("--skip-examples", type=int, default=0)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--n-decoys", type=int, default=2)
    parser.add_argument("--min-context-chars", type=int, default=0)
    parser.add_argument("--candidate-normalization", choices=["sum", "mean"], default="mean")
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--progress", action="store_true")
    parser.add_argument("--partial-rows-jsonl", default=None)
    parser.add_argument("--resume-partial", action="store_true")
    parser.add_argument("--output", default=os.path.join(RESULT_DIR, "kv_head_longbench_scan_hf.json"))
    args = parser.parse_args()
    result = run_kv_head_longbench_scan_hf(
        model_key=args.model,
        task=args.task,
        split=args.split,
        hf_name=args.hf_name,
        data_file=args.data_file,
        dataset=args.dataset,
        layers=args.layers,
        heads=args.heads,
        edit_target=args.edit_target,
        max_examples=args.max_examples,
        skip_examples=args.skip_examples,
        max_length=args.max_length,
        n_decoys=args.n_decoys,
        min_context_chars=args.min_context_chars,
        candidate_normalization=args.candidate_normalization,
        dtype=args.dtype,
        progress=args.progress,
        partial_rows_jsonl=args.partial_rows_jsonl,
        resume_partial=args.resume_partial,
    )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({"output": args.output, **result["summary"]}, indent=2))


if __name__ == "__main__":
    main()
