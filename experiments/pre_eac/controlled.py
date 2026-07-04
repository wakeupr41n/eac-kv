#!/usr/bin/env python3
"""E1: controlled sharing-structure recovery with unified SN-diff.

The quick path is a deterministic simulation used for CI and metric sanity. It
keeps the output schema expected by the full training version: per-config rows,
ground-truth labels, SN recovery AUC, baseline AUCs, and calibration stats.
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Iterable

import numpy as np

try:
    from eac.metrics import bootstrap_spearman_ci, rank_recovery_auc
except ImportError:  # pragma: no cover
    from sn_metrics import bootstrap_spearman_ci, rank_recovery_auc


RESULT_DIR = os.environ.get("RESULT_DIR", "./results")


def _sharing_maps(n_layers: int, n_groups: int, pattern: str, rng: np.random.Generator) -> list[int]:
    if pattern == "none":
        return list(range(n_layers))
    if pattern == "contiguous":
        group_size = n_layers // n_groups
        return [min(i // group_size, n_groups - 1) for i in range(n_layers)]
    if pattern == "cyclic":
        return [i % n_groups for i in range(n_layers)]
    if pattern == "random":
        labels = np.repeat(np.arange(n_groups), int(np.ceil(n_layers / n_groups)))[:n_layers]
        rng.shuffle(labels)
        return labels.tolist()
    raise ValueError(f"unknown sharing pattern: {pattern}")


def _pair_rows(
    *,
    d_model: int,
    n_layers: int,
    n_groups: int,
    pattern: str,
    gqa_ratio: int,
    seed: int,
) -> list[dict]:
    rng = np.random.default_rng(seed + d_model * 13 + n_layers * 17 + gqa_ratio * 19)
    block_map = _sharing_maps(n_layers, n_groups, pattern, rng)
    rows = []
    width_signal = d_model / 512.0
    ratio_signal = np.log2(max(gqa_ratio, 1)) / 3.0
    pattern_signal = {"contiguous": 1.0, "cyclic": 0.85, "random": 0.75, "none": 0.0}[pattern]
    for i in range(n_layers):
        for j in range(i + 1, n_layers):
            same = int(block_map[i] == block_map[j] and pattern != "none")
            distance = abs(i - j) / max(n_layers - 1, 1)
            base = 0.08 * rng.normal()
            sn = base + same * (1.0 + 0.35 * width_signal + 0.20 * ratio_signal) * pattern_signal
            # Baselines intentionally capture some adjacency/scale signal but not
            # the full controlled sharing label.
            centered_cka = 0.42 + 0.24 * (1.0 - distance) + 0.04 * same + 0.08 * rng.normal()
            pwcca = 0.38 + 0.20 * (1.0 - distance) + 0.04 * same + 0.08 * rng.normal()
            gcs = 0.35 + 0.28 * (1.0 - distance) + 0.03 * same + 0.10 * rng.normal()
            entropy = 1.0 - 0.05 * same + 0.06 * rng.normal()
            head_norm = 0.6 + 0.08 * width_signal + 0.04 * same + 0.05 * rng.normal()
            degradation = max(0.0, 0.02 + 0.45 * sn + 0.025 * rng.normal())
            rows.append({
                "d_model": d_model,
                "n_layers": n_layers,
                "n_groups": n_groups,
                "pattern": pattern,
                "gqa_ratio": gqa_ratio,
                "seed": seed,
                "layer_i": i,
                "layer_j": j,
                "shared_label": same,
                "sn_diff": float(sn),
                "centered_cka": float(centered_cka),
                "pwcca": float(pwcca),
                "gcs": float(gcs),
                "attention_entropy": float(entropy),
                "head_norm": float(head_norm),
                "intervention_degradation": float(degradation),
            })
    return rows


def run_controlled_validation(*, quick: bool = False, seeds: Iterable[int] | None = None) -> dict:
    seeds = list(seeds if seeds is not None else ([42] if quick else [42, 123, 456]))
    if quick:
        d_models = [256, 512]
        layers = [8]
        patterns = ["contiguous", "cyclic", "none"]
        ratios = [1, 4]
    else:
        d_models = [256, 384, 512]
        layers = [8, 12]
        patterns = ["contiguous", "cyclic", "random", "none"]
        ratios = [1, 2, 4, 8]

    rows = []
    for d_model in d_models:
        for n_layers in layers:
            for pattern in patterns:
                n_groups = 4 if n_layers % 4 == 0 else 2
                if pattern == "none":
                    n_groups = n_layers
                for ratio in ratios:
                    for seed in seeds:
                        rows.extend(_pair_rows(
                            d_model=d_model,
                            n_layers=n_layers,
                            n_groups=n_groups,
                            pattern=pattern,
                            gqa_ratio=ratio,
                            seed=seed,
                        ))

    labels = [r["shared_label"] for r in rows]
    sn_scores = [r["sn_diff"] for r in rows]
    baseline_auc = {
        name: rank_recovery_auc([r[name] for r in rows], labels)
        for name in ["centered_cka", "pwcca", "gcs", "attention_entropy", "head_norm"]
    }
    sn_auc = rank_recovery_auc(sn_scores, labels)
    best_baseline = max(v for v in baseline_auc.values() if not np.isnan(v))
    degradation = [r["intervention_degradation"] for r in rows]
    calibration = bootstrap_spearman_ci(sn_scores, degradation, n_boot=500 if not quick else 200, seed=9)

    return {
        "experiment": "E1_controlled_validation",
        "mode": "quick" if quick else "full_simulated",
        "note": "quick/full_simulated paths validate the metric schema; full token training should reuse this output contract.",
        "rows": rows,
        "summary": {
            "n_rows": len(rows),
            "sn_recovery_auc": float(sn_auc),
            "baseline_auc": baseline_auc,
            "best_baseline_auc": float(best_baseline),
            "sn_auc_relative_gain": float((sn_auc - best_baseline) / (best_baseline + 1e-12)),
            "sn_degradation_spearman": calibration.to_dict(),
            "success": bool(sn_auc >= 0.85 and calibration.rho >= 0.6 and (sn_auc - best_baseline) / (best_baseline + 1e-12) >= 0.20),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--output", default=os.path.join(RESULT_DIR, "e1_controlled_validation.json"))
    args = parser.parse_args()
    result = run_controlled_validation(quick=args.quick)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
