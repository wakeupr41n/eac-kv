#!/usr/bin/env python3
"""E3: production-model diagnosis schema for functional KV sharing.

Quick mode is an offline simulator that exercises the analysis contract. The
real production path should replace simulated rows with measured per-layer
SN-diff, baselines, and intervention degradation for cached HF checkpoints.
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Iterable

import numpy as np

try:
    from eac.metrics import bootstrap_spearman_ci
    from eac.measure import measure_model
except ImportError:  # pragma: no cover
    from sn_metrics import bootstrap_spearman_ci
    from hf_sn_measure import measure_model


RESULT_DIR = os.environ.get("RESULT_DIR", "./results")


MODEL_REGISTRY = [
    {"key": "gpt2", "name": "GPT-2-124M", "attn_type": "mha", "layers": 12, "d_model": 768, "gqa_ratio": 1},
    {"key": "pythia160", "name": "Pythia-160M", "attn_type": "mha", "layers": 12, "d_model": 768, "gqa_ratio": 1},
    {"key": "qwen05", "name": "Qwen2.5-0.5B", "attn_type": "gqa", "layers": 24, "d_model": 896, "gqa_ratio": 7},
    {"key": "qwen17", "name": "Qwen3-1.7B", "attn_type": "gqa", "layers": 28, "d_model": 2048, "gqa_ratio": 2},
    {"key": "smollm3", "name": "SmolLM3-3B", "attn_type": "gqa", "layers": 36, "d_model": 2048, "gqa_ratio": 4},
    {"key": "qwen8b", "name": "Qwen3-8B", "attn_type": "gqa", "layers": 36, "d_model": 4096, "gqa_ratio": 4},
]


DATASETS = ["wikitext2", "c4", "pg19", "reasoning"]


def _simulate_model_rows(model: dict, *, seed: int, datasets: list[str]) -> list[dict]:
    rng = np.random.default_rng(seed + model["layers"] * 43 + model["d_model"] * 47)
    rows = []
    is_gqa = model["attn_type"] == "gqa"
    scale = np.log10(model["d_model"]) - 2.7
    share_base = 0.0 if not is_gqa else np.log2(model["gqa_ratio"] + 1.0) * (0.7 + scale)
    for dataset in datasets:
        dataset_shift = {"wikitext2": 0.00, "c4": 0.05, "pg19": 0.12, "reasoning": 0.18}[dataset]
        for layer in range(model["layers"]):
            depth = layer / max(model["layers"] - 1, 1)
            sn = max(0.0, share_base * (0.30 + 0.90 * depth) + dataset_shift + 0.08 * rng.normal())
            if not is_gqa:
                sn = max(0.0, 0.05 + 0.05 * (1.0 - depth) + 0.04 * rng.normal())
            cka = 0.88 - 0.08 * depth + 0.03 * rng.normal()
            gcs = 0.62 + 0.05 * (1.0 - depth) + 0.06 * rng.normal()
            kv_sensitivity = 0.15 + 0.08 * sn + 0.03 * rng.normal()
            degradation = max(0.0, 0.015 + 0.28 * sn + 0.04 * rng.normal())
            rows.append({
                "model_key": model["key"],
                "model": model["name"],
                "attn_type": model["attn_type"],
                "dataset": dataset,
                "layer": layer,
                "n_layers": model["layers"],
                "d_model": model["d_model"],
                "gqa_ratio": model["gqa_ratio"],
                "seed": seed,
                "sn_diff": float(sn),
                "kv_sensitivity": float(kv_sensitivity),
                "centered_cka": float(cka),
                "gcs": float(gcs),
                "intervention_degradation": float(degradation),
            })
    return rows


def run_production_diagnosis(*, quick: bool = False, seeds: Iterable[int] | None = None) -> dict:
    seeds = list(seeds if seeds is not None else ([42] if quick else [42, 123]))
    datasets = DATASETS[:2] if quick else DATASETS
    models = MODEL_REGISTRY if not quick else MODEL_REGISTRY[:5]

    rows = []
    for model in models:
        for seed in seeds:
            rows.extend(_simulate_model_rows(model, seed=seed, datasets=datasets))

    gqa_rows = [r for r in rows if r["attn_type"] == "gqa"]
    corr_rows = gqa_rows if len(gqa_rows) >= 3 else rows
    sn_corr = bootstrap_spearman_ci(
        [r["sn_diff"] for r in corr_rows],
        [r["intervention_degradation"] for r in corr_rows],
        n_boot=500 if not quick else 200,
        seed=29,
    )
    cka_corr = bootstrap_spearman_ci(
        [r["centered_cka"] for r in corr_rows],
        [r["intervention_degradation"] for r in corr_rows],
        n_boot=500 if not quick else 200,
        seed=30,
    )
    gcs_corr = bootstrap_spearman_ci(
        [r["gcs"] for r in corr_rows],
        [r["intervention_degradation"] for r in corr_rows],
        n_boot=500 if not quick else 200,
        seed=31,
    )
    return {
        "experiment": "E3_production_diagnosis",
        "mode": "quick_simulated" if quick else "offline_schema_simulated",
        "note": "Rows are simulated unless a future --measure-hf path is added; do not cite simulated values as empirical production results.",
        "model_registry": models,
        "datasets": datasets,
        "rows": rows,
        "summary": {
            "n_rows": len(rows),
            "n_mha_controls": len({r["model"] for r in rows if r["attn_type"] == "mha"}),
            "n_gqa_models": len({r["model"] for r in rows if r["attn_type"] == "gqa"}),
            "sn_degradation_spearman": sn_corr.to_dict(),
            "cka_degradation_spearman": cka_corr.to_dict(),
            "gcs_degradation_spearman": gcs_corr.to_dict(),
            "sn_beats_cka_and_gcs": bool(abs(sn_corr.rho) > abs(cka_corr.rho) and abs(sn_corr.rho) > abs(gcs_corr.rho)),
            "success": bool(sn_corr.rho >= 0.5),
        },
    }


def run_hf_measured_production_diagnosis(
    *,
    model_keys: Iterable[str],
    layers: str,
    sigma: float,
    seeds: Iterable[int],
    max_examples: int,
    max_length: int,
    pooling: str,
    dtype: str,
) -> dict:
    measured = []
    rows = []
    for model_key in model_keys:
        result = measure_model(
            model_key,
            layers=layers,
            sigma=sigma,
            seeds=seeds,
            max_examples=max_examples,
            max_length=max_length,
            pooling=pooling,
            dtype=dtype,
        )
        measured.append({
            "model_key": model_key,
            "model_info": result["model_info"],
            "summary": result["summary"],
        })
        rows.extend(result["rows"])

    gqa_rows = [r for r in rows if r["attn_type"] == "gqa"]
    corr_rows = gqa_rows if len(gqa_rows) >= 3 else rows
    summary = {
        "n_rows": len(rows),
        "n_mha_controls": len({r["model"] for r in rows if r["attn_type"] == "mha"}),
        "n_gqa_models": len({r["model"] for r in rows if r["attn_type"] == "gqa"}),
        "sn_degradation_spearman": None,
        "cka_degradation_spearman": None,
        "gcs_degradation_spearman": None,
        "sn_beats_cka_and_gcs": False,
        "success": False,
    }
    if len(corr_rows) >= 3:
        sn_corr = bootstrap_spearman_ci(
            [r["sn_diff"] for r in corr_rows],
            [r["intervention_degradation"] for r in corr_rows],
            n_boot=200,
            seed=29,
        )
        cka_corr = bootstrap_spearman_ci(
            [r["centered_cka"] for r in corr_rows],
            [r["intervention_degradation"] for r in corr_rows],
            n_boot=200,
            seed=30,
        )
        gcs_corr = bootstrap_spearman_ci(
            [r["gcs"] for r in corr_rows],
            [r["intervention_degradation"] for r in corr_rows],
            n_boot=200,
            seed=31,
        )
        summary.update({
            "sn_degradation_spearman": sn_corr.to_dict(),
            "cka_degradation_spearman": cka_corr.to_dict(),
            "gcs_degradation_spearman": gcs_corr.to_dict(),
            "sn_beats_cka_and_gcs": bool(abs(sn_corr.rho) > abs(cka_corr.rho) and abs(sn_corr.rho) > abs(gcs_corr.rho)),
            "success": bool(sn_corr.rho >= 0.5),
        })
    return {
        "experiment": "E3_production_diagnosis",
        "mode": "hf_measured",
        "note": "Measured HF rows using energy-matched signed SN-diff. Current intervention_degradation is virtual break-KV-noise loss delta; real E4 architecture edits must be run separately.",
        "measurement_config": {
            "model_keys": list(model_keys),
            "layers": layers,
            "sigma": sigma,
            "seeds": list(seeds),
            "max_examples": max_examples,
            "max_length": max_length,
            "pooling": pooling,
            "dtype": dtype,
        },
        "measured_models": measured,
        "rows": rows,
        "summary": summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--measure-hf", action="store_true", help="Run real HF model measurements instead of the offline simulator")
    parser.add_argument("--models", default="qwen05", help="Comma-separated model keys for --measure-hf")
    parser.add_argument("--layers", default="all", help="all or comma-separated layer ids for --measure-hf")
    parser.add_argument("--sigma", type=float, default=0.01)
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--max-examples", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--pooling", choices=["mean", "last"], default="mean")
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--output", default=os.path.join(RESULT_DIR, "e3_production_diagnosis.json"))
    args = parser.parse_args()
    if args.measure_hf:
        result = run_hf_measured_production_diagnosis(
            model_keys=[part.strip() for part in args.models.split(",") if part.strip()],
            layers=args.layers,
            sigma=args.sigma,
            seeds=[int(part.strip()) for part in args.seeds.split(",") if part.strip()],
            max_examples=args.max_examples,
            max_length=args.max_length,
            pooling=args.pooling,
            dtype=args.dtype,
        )
    else:
        result = run_production_diagnosis(quick=args.quick)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
