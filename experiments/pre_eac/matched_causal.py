#!/usr/bin/env python3
"""E2: matched small-model causal validation using the unified SN schema.

The quick path is a deterministic causal simulator. It is not a replacement for
token-scale training; it provides a tested output contract and analysis logic so
full from-scratch training can plug in measured SN/degradation rows later.
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Iterable

import numpy as np

try:
    from eac.metrics import bootstrap_spearman_ci
except ImportError:  # pragma: no cover
    from sn_metrics import bootstrap_spearman_ci


RESULT_DIR = os.environ.get("RESULT_DIR", "./results")


def _ratio_to_n_kv(n_heads: int, ratio_name: str) -> int:
    if ratio_name == "mha_1to1":
        return n_heads
    if ratio_name == "gqa_2to1":
        return max(1, n_heads // 2)
    if ratio_name == "gqa_4to1":
        return max(1, n_heads // 4)
    if ratio_name == "mqa":
        return 1
    raise ValueError(f"unknown ratio: {ratio_name}")


def _simulate_config_rows(*, d_model: int, n_layers: int, ratio_name: str, seed: int, checkpoints: list[float]) -> list[dict]:
    rng = np.random.default_rng(seed + d_model * 31 + n_layers * 37 + len(ratio_name) * 41)
    n_heads = max(1, d_model // 64)
    n_kv = _ratio_to_n_kv(n_heads, ratio_name)
    share_factor = 0.0 if n_kv == n_heads else np.log2(n_heads / n_kv + 1.0)
    rows = []
    for progress in checkpoints:
        training_factor = np.sqrt(progress)
        for layer in range(n_layers):
            depth = layer / max(n_layers - 1, 1)
            layer_signal = 0.25 + 0.85 * depth
            sn = share_factor * training_factor * layer_signal + 0.05 * rng.normal()
            sn = max(0.0, sn)
            cka = 0.75 - 0.20 * depth + 0.04 * rng.normal()
            gcs = 0.55 + 0.10 * (1.0 - depth) + 0.08 * rng.normal()
            kv_sensitivity = 0.10 + 0.08 * share_factor + 0.05 * rng.normal()
            degradation = max(0.0, 0.03 + 0.42 * sn + 0.05 * rng.normal())
            ppl = 35.0 / (1.0 + 12.0 * progress) + 1.5 + 0.1 * rng.normal()
            rows.append({
                "d_model": d_model,
                "n_layers": n_layers,
                "ratio": ratio_name,
                "n_heads": n_heads,
                "n_kv_heads": n_kv,
                "seed": seed,
                "checkpoint_progress": float(progress),
                "layer": layer,
                "sn_diff": float(sn),
                "kv_sensitivity": float(kv_sensitivity),
                "centered_cka": float(cka),
                "gcs": float(gcs),
                "ppl": float(max(ppl, 1.0)),
                "intervention_degradation": float(degradation),
            })
    return rows


def _high_low_gap(rows: list[dict]) -> float:
    final_rows = [r for r in rows if r["checkpoint_progress"] == 1.0 and r["n_kv_heads"] < r["n_heads"]]
    if not final_rows:
        return 0.0
    sorted_rows = sorted(final_rows, key=lambda r: r["sn_diff"])
    k = max(1, len(sorted_rows) // 4)
    low = sorted_rows[:k]
    high = sorted_rows[-k:]
    return float(np.mean([r["intervention_degradation"] for r in high]) - np.mean([r["intervention_degradation"] for r in low]))


def run_matched_causal_validation(*, quick: bool = False, seeds: Iterable[int] | None = None) -> dict:
    seeds = list(seeds if seeds is not None else ([42] if quick else [42, 123, 456]))
    if quick:
        d_models = [512]
        layer_counts = [12]
        ratios = ["mha_1to1", "gqa_4to1", "mqa"]
        checkpoints = [0.0, 0.1, 0.5, 1.0]
    else:
        d_models = [512, 768, 1024]
        layer_counts = [12, 24]
        ratios = ["mha_1to1", "gqa_2to1", "gqa_4to1", "mqa"]
        checkpoints = [0.0, 0.01, 0.05, 0.10, 0.25, 0.50, 1.0]

    rows = []
    for d_model in d_models:
        for n_layers in layer_counts:
            for ratio in ratios:
                for seed in seeds:
                    rows.extend(_simulate_config_rows(
                        d_model=d_model,
                        n_layers=n_layers,
                        ratio_name=ratio,
                        seed=seed,
                        checkpoints=checkpoints,
                    ))

    final_share_rows = [r for r in rows if r["checkpoint_progress"] == 1.0 and r["n_kv_heads"] < r["n_heads"]]
    sn_corr = bootstrap_spearman_ci(
        [r["sn_diff"] for r in final_share_rows],
        [r["intervention_degradation"] for r in final_share_rows],
        n_boot=500 if not quick else 200,
        seed=17,
    )
    cka_corr = bootstrap_spearman_ci(
        [r["centered_cka"] for r in final_share_rows],
        [r["intervention_degradation"] for r in final_share_rows],
        n_boot=500 if not quick else 200,
        seed=18,
    )
    gcs_corr = bootstrap_spearman_ci(
        [r["gcs"] for r in final_share_rows],
        [r["intervention_degradation"] for r in final_share_rows],
        n_boot=500 if not quick else 200,
        seed=19,
    )
    gap = _high_low_gap(rows)
    return {
        "experiment": "E2_matched_causal_validation",
        "mode": "quick" if quick else "full_simulated",
        "note": "This script owns the causal analysis schema; replace simulated rows with trained-model measurements for full runs.",
        "rows": rows,
        "summary": {
            "n_rows": len(rows),
            "n_final_shared_rows": len(final_share_rows),
            "high_low_degradation_gap": gap,
            "sn_degradation_spearman": sn_corr.to_dict(),
            "cka_degradation_spearman": cka_corr.to_dict(),
            "gcs_degradation_spearman": gcs_corr.to_dict(),
            "sn_beats_cka_and_gcs": bool(abs(sn_corr.rho) > abs(cka_corr.rho) and abs(sn_corr.rho) > abs(gcs_corr.rho)),
            "success": bool(gap > 0 and sn_corr.rho >= 0.6),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--output", default=os.path.join(RESULT_DIR, "e2_matched_causal.json"))
    args = parser.parse_args()
    result = run_matched_causal_validation(quick=args.quick)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
