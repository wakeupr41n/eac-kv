#!/usr/bin/env python3
"""Analyze EAC prediction and policy-gain results."""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

try:
    from eac.metrics import bootstrap_spearman_ci
except ImportError:  # pragma: no cover
    from sn_metrics import bootstrap_spearman_ci


RESULT_DIR = os.environ.get("RESULT_DIR", "./results")
SINGLE_EDIT_CALIBRATION_FIELDS = ("local_nll_delta", "local_kl")
BASELINE_FIELDS = [
    "sn_sym",
    "attention_entropy",
    "head_norm",
    "svd_error",
    "activation_covariance",
    "activation_effective_rank",
    "sota_heuristic_score",
]


def load_jsons(paths: list[str]) -> list[dict]:
    payloads = []
    for path in paths:
        with open(path) as f:
            payloads.append(json.load(f))
    return payloads


def collect_rows(payloads: list[dict], key: str) -> list[dict]:
    rows = []
    for payload in payloads:
        for row in payload.get(key, []):
            rows.append(dict(row))
    return rows


def infer_allocation_endpoints(policy_payloads: list[dict]) -> dict:
    """Infer which local endpoint produced allocation rows.

    New policy JSONs store this explicitly. Older files predate that field, so
    we infer only enough to keep historical analyses honest.
    """

    explicit = set()
    inferred = set()
    for payload in policy_payloads:
        for row in payload.get("policy_rows", []):
            endpoint = row.get("allocation_endpoint")
            if endpoint:
                explicit.add(str(endpoint))
        if explicit:
            continue
        source_paths = [str(path).lower() for path in payload.get("source_scan_jsons", [])]
        source_paths.extend(str(path).lower() for path in payload.get("source_policy_jsons", []))
        if any("localkl" in path or "local_kl" in path for path in source_paths):
            inferred.add("local_kl")
        else:
            inferred.add("local_nll_delta")
    endpoints = sorted(explicit or inferred)
    source = "explicit_policy_rows" if explicit else "inferred_legacy_payload"
    return {"endpoints": endpoints, "source": source}


def _finite_pairs(rows: list[dict], x_field: str, y_field: str) -> tuple[list[float], list[float]]:
    xs, ys = [], []
    for row in rows:
        if row.get(x_field) is None or row.get(y_field) is None:
            continue
        try:
            x = float(row[x_field])
            y = float(row[y_field])
        except (TypeError, ValueError):
            continue
        if np.isfinite(x) and np.isfinite(y):
            xs.append(x)
            ys.append(y)
    return xs, ys


def _spearman_or_none(rows: list[dict], x_field: str, y_field: str, *, seed: int) -> dict | None:
    xs, ys = _finite_pairs(rows, x_field, y_field)
    if len(xs) < 3 or len(set(xs)) < 2 or len(set(ys)) < 2:
        return None
    return bootstrap_spearman_ci(xs, ys, n_boot=500, seed=seed).to_dict()


def _passes_rho_gate(stat: dict | None, *, min_rho: float = 0.5) -> bool:
    return bool(stat and stat.get("rho", float("nan")) >= min_rho and stat.get("ci_low", float("nan")) > 0.0)


def analyze_single_edit_prediction(scan_rows: list[dict]) -> dict:
    """Correlate local EAC/baselines with heldout single-edit degradation."""

    rows = [row for row in scan_rows if row.get("full_edit_nll_delta") is not None]
    grouped = defaultdict(list)
    for row in rows:
        key = (row.get("model_id"), row.get("dataset"), row.get("edit_family"))
        grouped[key].append(row)
    group_stats = []
    for idx, (key, group_rows) in enumerate(sorted(grouped.items())):
        model_id, dataset, edit_family = key
        metric_stats = {
            "local_nll_delta": _spearman_or_none(group_rows, "local_nll_delta", "full_edit_nll_delta", seed=100 + idx),
            "local_kl": _spearman_or_none(group_rows, "local_kl", "full_edit_nll_delta", seed=200 + idx),
        }
        for field in BASELINE_FIELDS:
            metric_stats[field] = _spearman_or_none(group_rows, field, "full_edit_nll_delta", seed=300 + idx)
        group_stats.append({
            "model_id": model_id,
            "dataset": dataset,
            "edit_family": edit_family,
            "n_rows": len(group_rows),
            "metric_correlations": metric_stats,
        })
    pooled = {
        "local_nll_delta": _spearman_or_none(rows, "local_nll_delta", "full_edit_nll_delta", seed=501),
        "local_kl": _spearman_or_none(rows, "local_kl", "full_edit_nll_delta", seed=502),
    }
    for field in BASELINE_FIELDS:
        pooled[field] = _spearman_or_none(rows, field, "full_edit_nll_delta", seed=600)
    return {
        "n_rows_with_full_endpoint": len(rows),
        "group_stats": group_stats,
        "pooled_correlations": pooled,
    }


def analyze_policy_gain(policy_rows: list[dict], *, saving_tolerance: float = 0.03) -> dict:
    """Compare EAC allocation against equal-budget baselines."""

    if not policy_rows:
        return {"n_policy_rows": 0, "comparison_groups": [], "summary": {}}
    endpoint = "full_edit_nll_delta" if all(row.get("full_edit_nll_delta") is not None for row in policy_rows) else "predicted_local_nll_delta_sum"
    grouped = defaultdict(list)
    for row in policy_rows:
        key = (row.get("model_id"), row.get("dataset"), row.get("edit_family"), float(row.get("target_saving_fraction", 0.0)))
        grouped[key].append(row)
    comparison_groups = []
    eac_wins = 0
    fair_groups = 0
    relative_gains = []
    informative_wins = 0
    informative_fair_groups = 0
    informative_relative_gains = []
    for key, rows in sorted(grouped.items()):
        policy_summaries = _summarize_policy_group(rows, endpoint=endpoint)
        eac = policy_summaries.get("eac")
        if eac is None:
            continue
        eac_value = float(eac["endpoint_mean"])
        target = float(eac["target_saving_fraction"])
        eac_achieved = float(eac["achieved_saving_mean"])
        baselines = [summary for policy, summary in policy_summaries.items() if policy != "eac"]
        raw_best_baseline = min((float(summary["endpoint_mean"]) for summary in baselines), default=np.inf)
        raw_best_policy = None
        if baselines:
            raw_best_policy = min(baselines, key=lambda summary: float(summary["endpoint_mean"])).get("allocation_policy")
        raw_win = bool(eac_value <= raw_best_baseline + 1e-12)
        comparable_baselines = []
        excluded_baselines = []
        for summary in baselines:
            achieved_saving = float(summary["achieved_saving_mean"])
            comparable = (
                np.isfinite(achieved_saving)
                and abs(achieved_saving - eac_achieved) <= saving_tolerance
            )
            if comparable:
                comparable_baselines.append(summary)
            else:
                excluded_baselines.append(summary.get("allocation_policy"))
        achieved = [eac_achieved] + [float(summary["achieved_saving_mean"]) for summary in comparable_baselines]
        achieved = [value for value in achieved if np.isfinite(value)]
        saving_gap = float(max(achieved) - min(achieved)) if len(achieved) >= 2 else float("nan")
        eac_target_gap = float(abs(eac_achieved - target)) if np.isfinite(eac_achieved) else float("inf")
        target_gap = float(max((abs(value - target) for value in achieved), default=np.inf))
        has_comparable_baseline = bool(comparable_baselines)
        fair_saving = bool(has_comparable_baseline and np.isfinite(saving_gap) and saving_gap <= saving_tolerance)
        target_met = bool(has_comparable_baseline and np.isfinite(target_gap) and target_gap <= saving_tolerance)
        best_baseline = min((float(summary["endpoint_mean"]) for summary in comparable_baselines), default=np.inf)
        best_policy = None
        if comparable_baselines:
            best_policy = min(comparable_baselines, key=lambda summary: float(summary["endpoint_mean"])).get("allocation_policy")
        win = bool(has_comparable_baseline and fair_saving and target_met and eac_value <= best_baseline + 1e-12)
        gain = float((best_baseline - eac_value) / (abs(best_baseline) + 1e-12)) if np.isfinite(best_baseline) else float("nan")
        informative = bool(has_comparable_baseline and np.isfinite(gain) and abs(gain) > 1e-12)
        if np.isfinite(gain):
            relative_gains.append(gain)
            if informative:
                informative_relative_gains.append(gain)
        eac_wins += int(win)
        fair_groups += int(fair_saving)
        informative_wins += int(informative and win)
        informative_fair_groups += int(informative and fair_saving)
        model_id, dataset, edit_family, target = key
        comparison_groups.append({
            "model_id": model_id,
            "dataset": dataset,
            "edit_family": edit_family,
            "target_saving_fraction": target,
            "endpoint": endpoint,
            "eac_value": eac_value,
            "best_baseline_value": best_baseline,
            "best_baseline_policy": best_policy,
            "raw_best_baseline_value": raw_best_baseline,
            "raw_best_baseline_policy": raw_best_policy,
            "raw_eac_beats_best_baseline": raw_win,
            "n_comparable_baselines": int(len(comparable_baselines)),
            "excluded_baseline_policies": excluded_baselines,
            "policy_summaries": list(policy_summaries.values()),
            "eac_beats_best_baseline": win,
            "saving_gap": saving_gap,
            "target_saving_gap": target_gap,
            "eac_target_saving_gap": eac_target_gap,
            "saving_tolerance": float(saving_tolerance),
            "fair_saving_comparison": fair_saving,
            "target_saving_met": target_met,
            "relative_gain_vs_best_baseline": gain,
            "informative_policy_comparison": informative,
        })
    informative_groups = [group for group in comparison_groups if group["informative_policy_comparison"]]
    return {
        "n_policy_rows": len(policy_rows),
        "endpoint": endpoint,
        "comparison_groups": comparison_groups,
        "summary": {
            "n_comparison_groups": len(comparison_groups),
            "fair_saving_groups": int(fair_groups),
            "informative_comparison_groups": int(len(informative_groups)),
            "informative_fair_saving_groups": int(informative_fair_groups),
            "saving_tolerance": float(saving_tolerance),
            "eac_wins": int(eac_wins),
            "informative_eac_wins": int(informative_wins),
            "eac_win_rate": float(eac_wins / max(len(comparison_groups), 1)),
            "informative_eac_win_rate": float(informative_wins / max(len(informative_groups), 1)),
            "mean_relative_gain_vs_best_baseline": float(np.nanmean(relative_gains)) if relative_gains else float("nan"),
            "informative_mean_relative_gain_vs_best_baseline": float(np.nanmean(informative_relative_gains)) if informative_relative_gains else float("nan"),
            "oral_policy_gate": bool(
                informative_groups
                and informative_fair_groups == len(informative_groups)
                and informative_wins == len(informative_groups)
                and all(group["target_saving_met"] for group in informative_groups)
                and informative_relative_gains
                and np.nanmean(informative_relative_gains) >= 0.20
            ),
        },
    }


def _summarize_policy_group(rows: list[dict], *, endpoint: str) -> dict[str, dict]:
    by_policy = defaultdict(list)
    for row in rows:
        by_policy[str(row.get("allocation_policy"))].append(row)
    summaries = {}
    for policy, policy_rows in by_policy.items():
        endpoint_values = [float(row.get(endpoint, np.nan)) for row in policy_rows]
        achieved_values = [float(row.get("achieved_saving_fraction", np.nan)) for row in policy_rows]
        target_values = [float(row.get("target_saving_fraction", np.nan)) for row in policy_rows]
        seeds = [row.get("policy_seed") for row in policy_rows if row.get("policy_seed") is not None]
        summaries[policy] = {
            "allocation_policy": policy,
            "endpoint_mean": float(np.nanmean(endpoint_values)),
            "endpoint_std": float(np.nanstd(endpoint_values)) if len(endpoint_values) > 1 else 0.0,
            "achieved_saving_mean": float(np.nanmean(achieved_values)),
            "achieved_saving_std": float(np.nanstd(achieved_values)) if len(achieved_values) > 1 else 0.0,
            "target_saving_fraction": float(np.nanmean(target_values)),
            "n_replicates": int(len(policy_rows)),
            "policy_seeds": seeds,
        }
    return summaries


def run_analysis(*, scan_jsons: list[str], policy_jsons: list[str]) -> dict:
    scan_payloads = load_jsons(scan_jsons)
    policy_payloads = load_jsons(policy_jsons)
    payloads = scan_payloads + policy_payloads
    scan_rows = collect_rows(scan_payloads, "rows")
    policy_rows = collect_rows(policy_payloads, "policy_rows")
    allocation_endpoint_info = infer_allocation_endpoints(policy_payloads)
    single_edit = analyze_single_edit_prediction(scan_rows)
    policy_gain = analyze_policy_gain(policy_rows)
    pooled = single_edit["pooled_correlations"]
    single_edit_gates = {
        field: _passes_rho_gate(pooled.get(field))
        for field in SINGLE_EDIT_CALIBRATION_FIELDS
    }
    single_edit_gate = any(single_edit_gates.values())
    policy_gate = bool(policy_gain.get("summary", {}).get("oral_policy_gate", False))
    return {
        "experiment": "KV_capacity_analysis",
        "source_scan_jsons": scan_jsons,
        "source_policy_jsons": policy_jsons,
        "single_edit_prediction": single_edit,
        "policy_gain": policy_gain,
        "acceptance_gates": {
            "allocation_endpoints": allocation_endpoint_info["endpoints"],
            "allocation_endpoint_source": allocation_endpoint_info["source"],
            "single_edit_calibration_fields": list(SINGLE_EDIT_CALIBRATION_FIELDS),
            "single_edit_local_nll_delta_rho_ge_0_5_ci_gt_0": single_edit_gates["local_nll_delta"],
            "single_edit_local_kl_rho_ge_0_5_ci_gt_0": single_edit_gates["local_kl"],
            "single_edit_any_eac_signal_rho_ge_0_5_ci_gt_0": single_edit_gate,
            "eac_policy_beats_baselines_by_20pct": policy_gate,
            "oral_ready_minimum": bool(single_edit_gate and policy_gate),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scan-json", action="append", default=[])
    parser.add_argument("--policy-json", action="append", default=[])
    parser.add_argument("--output", default=os.path.join(RESULT_DIR, "kv_capacity_analysis.json"))
    args = parser.parse_args()
    result = run_analysis(scan_jsons=args.scan_json, policy_jsons=args.policy_json)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({"output": args.output, "acceptance_gates": result["acceptance_gates"]}, indent=2))


if __name__ == "__main__":
    main()
