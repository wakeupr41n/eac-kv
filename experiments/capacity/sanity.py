#!/usr/bin/env python3
"""CPU-only sanity checks for Edit-Aligned Capacity Curves.

This experiment validates the EAC protocol on synthetic data with known layer
capacity needs. It is not production-model evidence; it only catches protocol
bugs before GPU time is spent.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

try:
    from experiments.analysis.kv_capacity import analyze_policy_gain
    from eac.capacity import allocate_capacity_policy, compute_layer_need, parse_float_list
    from eac.metrics import bootstrap_spearman_ci
except ImportError:  # pragma: no cover
    from analyze_kv_capacity import analyze_policy_gain
    from kv_capacity import allocate_capacity_policy, compute_layer_need, parse_float_list
    from sn_metrics import bootstrap_spearman_ci


RESULT_DIR = os.environ.get("RESULT_DIR", "./results")
POLICIES = "eac,uniform,random,sn,entropy,svd,covariance,sota_heuristic"


def _spearman_or_none(x: list[float], y: list[float], *, seed: int) -> dict | None:
    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return None
    return bootstrap_spearman_ci(x, y, n_boot=500, seed=seed).to_dict()


def make_truth(*, n_layers: int, seed: int) -> np.ndarray:
    """Create non-monotonic ground-truth KV capacity needs."""

    rng = np.random.default_rng(seed)
    depth = np.linspace(0.2, 1.0, n_layers)
    bumps = 0.45 * np.sin(np.linspace(0.0, 2.5 * np.pi, n_layers)) ** 2
    noise = rng.normal(0.0, 0.035, size=n_layers)
    truth = 0.03 + depth + bumps + noise
    return np.clip(truth, 0.02, None)


def _baseline_scores(true_need: float, layer: int, n_layers: int, rng: np.random.Generator) -> dict:
    """Generate baselines with mixed quality, including intentionally bad SN."""

    reversed_depth = 1.0 - layer / max(n_layers - 1, 1)
    return {
        "sn_sym": float(reversed_depth + rng.normal(0.0, 0.04)),
        "attention_entropy": float(0.45 * true_need + rng.normal(0.0, 0.18)),
        "svd_error": float(0.65 * true_need + rng.normal(0.0, 0.12)),
        "activation_covariance": float(0.70 * true_need + rng.normal(0.0, 0.10)),
        "activation_effective_rank": float(0.60 * true_need + rng.normal(0.0, 0.12)),
        "sota_heuristic_score": float(0.50 * true_need + rng.normal(0.0, 0.15)),
        "head_norm": float(rng.normal(1.0, 0.05)),
    }


def synthetic_degradation(true_need: float, saved_fraction: float, *, noise: float, rng: np.random.Generator) -> float:
    base = true_need * (saved_fraction ** 1.35)
    jitter = rng.normal(0.0, noise)
    return float(max(0.0, base + jitter))


def make_synthetic_scan_rows(
    *,
    n_layers: int = 16,
    budgets: str = "1.0,0.75,0.5,0.25",
    seed: int = 13,
) -> tuple[list[dict], list[dict]]:
    """Return scan rows and per-layer truth records."""

    rng = np.random.default_rng(seed)
    truth = make_truth(n_layers=n_layers, seed=seed)
    rows = []
    budget_values = parse_float_list(budgets)
    for layer, true_need in enumerate(truth):
        baselines = _baseline_scores(float(true_need), layer, n_layers, rng)
        for budget in budget_values:
            saved_fraction = 1.0 - budget
            if saved_fraction <= 1e-12:
                continue
            local = synthetic_degradation(float(true_need), saved_fraction, noise=0.004, rng=rng)
            heldout = synthetic_degradation(float(true_need), saved_fraction, noise=0.006, rng=rng)
            rows.append({
                "metric_name": "eac_head_share",
                "edit_family": "head-share",
                "model_key": "synthetic_cpu",
                "model_id": "synthetic/eac-capacity",
                "model": "Synthetic EAC Capacity",
                "dataset": "synthetic_capacity",
                "layer": int(layer),
                "head_or_group": "layer",
                "budget": float(budget),
                "actual_budget": float(budget),
                "saved_fraction": float(saved_fraction),
                "base_kv_bytes": 1024.0,
                "saved_kv_bytes": float(1024.0 * saved_fraction),
                "local_kl": float(local * 0.65),
                "local_nll_delta": local,
                "full_edit_nll_delta": heldout,
                "allocation_policy": None,
                "edit_mode": "reuse",
                "edit_target": "kv",
                "factor": max(1, int(round(1.0 / max(budget, 1e-12)))),
                "rank": None,
                "true_kv_need": float(true_need),
                **baselines,
            })
    truth_rows = [
        {"layer": int(layer), "true_kv_need": float(value)}
        for layer, value in enumerate(truth)
    ]
    return rows, truth_rows


def _policy_true_degradation(allocation_rows: list[dict], truth_by_layer: dict[int, float]) -> float:
    additive = 0.0
    compressed_layers = []
    for row in allocation_rows:
        layer = int(row["layer"])
        saved = float(row.get("saved_fraction", 0.0))
        additive += truth_by_layer[layer] * (saved ** 1.35)
        compressed_layers.append(layer)
    # Mild interaction stress: adjacent compressed layers cost a little more.
    adjacent_pairs = sum(1 for layer in compressed_layers if layer + 1 in compressed_layers)
    return float(additive * (1.0 + 0.03 * adjacent_pairs))


def build_policy_rows(
    scan_rows: list[dict],
    truth_rows: list[dict],
    *,
    target_savings: str,
    policies: str = POLICIES,
    seed: int = 42,
) -> list[dict]:
    truth_by_layer = {int(row["layer"]): float(row["true_kv_need"]) for row in truth_rows}
    rows = []
    for target in parse_float_list(target_savings):
        for policy in [part.strip() for part in policies.split(",") if part.strip()]:
            allocation = allocate_capacity_policy(scan_rows, target_saving=target, policy=policy, seed=seed)
            full_delta = _policy_true_degradation(allocation["allocation_rows"], truth_by_layer)
            rows.append({
                "model_key": "synthetic_cpu",
                "model_id": "synthetic/eac-capacity",
                "dataset": "synthetic_capacity",
                "edit_family": "head-share",
                "edit_target": "kv",
                "allocation_policy": policy,
                "target_saving_fraction": allocation["target_saving_fraction"],
                "achieved_saving_fraction": allocation["achieved_saving_fraction"],
                "target_saved_kv_bytes": allocation["target_saved_kv_bytes"],
                "achieved_saved_kv_bytes": allocation["achieved_saved_kv_bytes"],
                "predicted_local_nll_delta_sum": allocation["predicted_local_nll_delta_sum"],
                "full_edit_nll_delta": full_delta,
                "full_edit_ppl_delta": None,
                "edited_layers": [item["layer"] for item in allocation["allocation_rows"]],
                "allocation_rows": allocation["allocation_rows"],
                "n_layers": allocation["n_layers"],
            })
    return rows


def shuffled_null(layer_needs: list[dict], truth_rows: list[dict], *, seed: int, n_perm: int = 200) -> dict:
    truth = [row["true_kv_need"] for row in sorted(truth_rows, key=lambda item: item["layer"])]
    need = [row["kv_need_auc"] for row in sorted(layer_needs, key=lambda item: item["layer"])]
    rng = np.random.default_rng(seed)
    rhos = []
    for _ in range(n_perm):
        permuted = rng.permutation(need)
        stat = _spearman_or_none(list(permuted), truth, seed=int(rng.integers(0, 1_000_000)))
        if stat is not None and np.isfinite(stat["rho"]):
            rhos.append(float(stat["rho"]))
    return {
        "n_perm": int(len(rhos)),
        "rho_mean": float(np.mean(rhos)) if rhos else float("nan"),
        "rho_abs_mean": float(np.mean(np.abs(rhos))) if rhos else float("nan"),
        "rho_p95_abs": float(np.quantile(np.abs(rhos), 0.95)) if rhos else float("nan"),
    }


def run_kv_capacity_sanity(
    *,
    n_layers: int = 16,
    budgets: str = "1.0,0.75,0.5,0.25",
    target_savings: str = "0.25,0.4,0.6",
    seed: int = 13,
) -> dict:
    scan_rows, truth_rows = make_synthetic_scan_rows(n_layers=n_layers, budgets=budgets, seed=seed)
    layer_needs = compute_layer_need(scan_rows)
    policy_rows = build_policy_rows(scan_rows, truth_rows, target_savings=target_savings, seed=seed)
    truth_by_layer = {row["layer"]: row["true_kv_need"] for row in truth_rows}
    needs_by_layer = {row["layer"]: row["kv_need_auc"] for row in layer_needs}
    sn_by_layer = {
        layer: float(np.mean([row["sn_sym"] for row in scan_rows if row["layer"] == layer]))
        for layer in truth_by_layer
    }
    eac_truth = _spearman_or_none(
        [needs_by_layer[layer] for layer in sorted(truth_by_layer)],
        [truth_by_layer[layer] for layer in sorted(truth_by_layer)],
        seed=seed + 101,
    )
    sn_truth = _spearman_or_none(
        [sn_by_layer[layer] for layer in sorted(truth_by_layer)],
        [truth_by_layer[layer] for layer in sorted(truth_by_layer)],
        seed=seed + 102,
    )
    single_edit = _spearman_or_none(
        [row["local_nll_delta"] for row in scan_rows],
        [row["full_edit_nll_delta"] for row in scan_rows],
        seed=seed + 103,
    )
    policy_gain = analyze_policy_gain(policy_rows)
    null = shuffled_null(layer_needs, truth_rows, seed=seed + 104)
    success = bool(
        eac_truth and eac_truth["rho"] >= 0.9
        and single_edit and single_edit["rho"] >= 0.9
        and sn_truth and sn_truth["rho"] < 0.5
        and "fair_saving_groups" in policy_gain["summary"]
    )
    return {
        "experiment": "KV_capacity_sanity",
        "mode": "cpu_synthetic",
        "note": "CPU protocol sanity only: this validates EAC accounting under known synthetic truth and does not prove pretrained-model behavior.",
        "measurement_config": {
            "n_layers": int(n_layers),
            "budgets": budgets,
            "target_savings": target_savings,
            "seed": int(seed),
            "policies": POLICIES,
        },
        "truth_rows": truth_rows,
        "rows": scan_rows,
        "layer_needs": layer_needs,
        "policy_rows": policy_rows,
        "null_controls": {"shuffled_layer_need": null},
        "summary": {
            "eac_true_need_spearman": eac_truth,
            "sn_sym_true_need_spearman": sn_truth,
            "single_edit_prediction_spearman": single_edit,
            "policy_gain_summary": policy_gain["summary"],
            "success": success,
        },
        "acceptance_gates": {
            "eac_recovers_synthetic_truth": bool(eac_truth and eac_truth["rho"] >= 0.9),
            "single_edit_endpoint_predictive": bool(single_edit and single_edit["rho"] >= 0.9),
            "sn_sym_misaligned_control_fails": bool(sn_truth and sn_truth["rho"] < 0.5),
            "policy_saving_fairness_reported": bool("fair_saving_groups" in policy_gain["summary"]),
            "overall_cpu_sanity": success,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-layers", type=int, default=16)
    parser.add_argument("--budgets", default="1.0,0.75,0.5,0.25")
    parser.add_argument("--target-savings", default="0.25,0.4,0.6")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--output", default=os.path.join(RESULT_DIR, "kv_capacity_sanity.json"))
    args = parser.parse_args()
    result = run_kv_capacity_sanity(
        n_layers=args.n_layers,
        budgets=args.budgets,
        target_savings=args.target_savings,
        seed=args.seed,
    )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({"output": args.output, **result["summary"]}, indent=2))


if __name__ == "__main__":
    main()
