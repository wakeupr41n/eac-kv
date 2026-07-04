#!/usr/bin/env python3
"""E6: preregistered robustness/statistics summary for redesigned experiments."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


RESULT_DIR = os.environ.get("RESULT_DIR", "./results")


EXPECTED_FILES = {
    "e0": "e0_metric_sanity.json",
    "e1": "e1_controlled_validation.json",
    "e2": "e2_matched_causal.json",
    "e3": "e3_production_diagnosis.json",
    "e4": "e4_architecture_decision.json",
}


def _load_if_exists(result_dir: str, filename: str) -> dict | None:
    path = Path(result_dir) / filename
    if not path.exists():
        return None
    with path.open() as f:
        return json.load(f)


def build_robustness_report(*, result_dir: str = RESULT_DIR) -> dict:
    loaded = {key: _load_if_exists(result_dir, fname) for key, fname in EXPECTED_FILES.items()}
    gates = {
        "e0_null_controls_pass": False,
        "e1_auc_pass": False,
        "e2_predictive_pass": False,
        "e3_predictive_pass": False,
        "e4_decision_pass": False,
    }
    stats = {}

    e0 = loaded["e0"]
    if e0:
        nulls = e0.get("null_controls", {})
        gates["e0_null_controls_pass"] = all(v.get("sn_abs_mean", 1.0) < 0.10 for v in nulls.values())
        stats["e0_sn_alpha_spearman"] = e0.get("sn_alpha_bootstrap", e0.get("sn_alpha_spearman"))

    e1 = loaded["e1"]
    if e1:
        summary = e1.get("summary", {})
        gates["e1_auc_pass"] = bool(summary.get("sn_recovery_auc", 0.0) >= 0.85 and summary.get("sn_auc_relative_gain", 0.0) >= 0.20)
        stats["e1_sn_recovery_auc"] = summary.get("sn_recovery_auc")
        stats["e1_sn_degradation_spearman"] = summary.get("sn_degradation_spearman")

    e2 = loaded["e2"]
    if e2:
        summary = e2.get("summary", {})
        gates["e2_predictive_pass"] = bool(summary.get("sn_degradation_spearman", {}).get("rho", 0.0) >= 0.6)
        stats["e2_sn_degradation_spearman"] = summary.get("sn_degradation_spearman")
        stats["e2_high_low_gap"] = summary.get("high_low_degradation_gap")

    e3 = loaded["e3"]
    if e3:
        summary = e3.get("summary", {})
        gates["e3_predictive_pass"] = bool(summary.get("sn_degradation_spearman", {}).get("rho", 0.0) >= 0.5)
        stats["e3_sn_degradation_spearman"] = summary.get("sn_degradation_spearman")

    e4 = loaded["e4"]
    if e4:
        summary = e4.get("summary", {})
        gates["e4_decision_pass"] = bool(summary.get("success", False))
        stats["e4_policy_summary"] = summary

    return {
        "experiment": "E6_robustness_stats",
        "result_dir": result_dir,
        "loaded": {key: value is not None for key, value in loaded.items()},
        "primary_metric": "signed energy-matched SN-diff",
        "primary_endpoint": "intervention-induced degradation",
        "primary_statistic": "Spearman correlation with bootstrap CI",
        "robustness_grid": {
            "sigma": [0.005, 0.01, 0.02, 0.05],
            "perturbation_targets": ["K-only", "V-only", "K+V"],
            "sequence_lengths": [128, 512, 2048],
            "pooling": ["mean", "last-token", "task-token"],
        },
        "acceptance_gates": gates,
        "all_loaded_gates_pass": bool(all(gates.values())),
        "statistics": stats,
        "warning": "If inputs are quick/simulated outputs, this report validates implementation gates only, not empirical claims.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", default=RESULT_DIR)
    parser.add_argument("--output", default=os.path.join(RESULT_DIR, "e6_robustness_stats.json"))
    args = parser.parse_args()
    report = build_robustness_report(result_dir=args.result_dir)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({"output": args.output, "gates": report["acceptance_gates"]}, indent=2))


if __name__ == "__main__":
    main()
