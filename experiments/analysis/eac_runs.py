#!/usr/bin/env python3
"""Summarize EAC analysis JSON files into a compact evidence table."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _corr(data: dict, name: str) -> dict | None:
    return data.get("single_edit_prediction", {}).get("pooled_correlations", {}).get(name)


def _round(value, digits: int = 4):
    if value is None:
        return None
    try:
        return round(float(value), digits)
    except (TypeError, ValueError):
        return None


def _analysis_meta(data: dict) -> dict:
    groups = data.get("policy_gain", {}).get("comparison_groups", [])
    first = next((group for group in groups if group), {})
    endpoints = data.get("acceptance_gates", {}).get("allocation_endpoints") or []
    return {
        "model_id": first.get("model_id"),
        "dataset": first.get("dataset"),
        "edit_family": first.get("edit_family"),
        "target_saving_fraction": first.get("target_saving_fraction"),
        "policy_endpoint": endpoints[0] if len(endpoints) == 1 else endpoints,
    }


def summarize_analysis(path: str) -> dict | None:
    data = json.load(open(path))
    if "single_edit_prediction" not in data or "policy_gain" not in data:
        return None
    local_nll = _corr(data, "local_nll_delta")
    local_kl = _corr(data, "local_kl")
    policy = data.get("policy_gain", {}).get("summary", {})
    informative_groups = []
    for group in data.get("policy_gain", {}).get("comparison_groups", []):
        gain = float(group.get("relative_gain_vs_best_baseline", 0.0))
        # A group with zero gain usually means every policy makes the same edit,
        # so it should not be counted as architecture-decision evidence.
        if abs(gain) > 1e-12:
            informative_groups.append(group)
    informative_gain = (
        sum(float(group["relative_gain_vs_best_baseline"]) for group in informative_groups) / len(informative_groups)
        if informative_groups else None
    )
    meta = _analysis_meta(data)
    return {
        "path": path,
        **meta,
        "local_nll_rho": None if local_nll is None else _round(local_nll.get("rho")),
        "local_nll_ci_low": None if local_nll is None else _round(local_nll.get("ci_low")),
        "local_kl_rho": None if local_kl is None else _round(local_kl.get("rho")),
        "local_kl_ci_low": None if local_kl is None else _round(local_kl.get("ci_low")),
        "single_n": None if local_nll is None else local_nll.get("n"),
        "policy_win_rate": policy.get("eac_win_rate"),
        "policy_mean_gain": policy.get("mean_relative_gain_vs_best_baseline"),
        "informative_policy_groups": len(informative_groups),
        "informative_mean_gain": _round(informative_gain),
        "policy_oral_gate": policy.get("oral_policy_gate"),
        "oral_ready_minimum": data.get("acceptance_gates", {}).get("oral_ready_minimum"),
    }


def markdown_table(rows: list[dict]) -> str:
    headers = [
        "model",
        "dataset",
        "edit",
        "target",
        "alloc",
        "nll_rho",
        "nll_ci",
        "kl_rho",
        "kl_ci",
        "gain",
        "gate",
    ]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        values = [
            row.get("model_id"),
            row.get("dataset"),
            row.get("edit_family"),
            row.get("target_saving_fraction"),
            row.get("policy_endpoint"),
            row.get("local_nll_rho"),
            row.get("local_nll_ci_low"),
            row.get("local_kl_rho"),
            row.get("local_kl_ci_low"),
            row.get("informative_mean_gain"),
            row.get("oral_ready_minimum"),
        ]
        lines.append("| " + " | ".join("" if value is None else str(value) for value in values) + " |")
    return "\n".join(lines)


def filter_rows(
    rows: list[dict],
    *,
    require_gate: bool = False,
    prefer_explicit_endpoint: bool = False,
    min_single_n: int | None = None,
) -> list[dict]:
    filtered = []
    for row in rows:
        if require_gate and row.get("oral_ready_minimum") is not True:
            continue
        if prefer_explicit_endpoint and not row.get("policy_endpoint"):
            continue
        if min_single_n is not None and (row.get("single_n") or 0) < min_single_n:
            continue
        filtered.append(row)
    return filtered


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("analysis_json", nargs="+")
    parser.add_argument("--output", default=None)
    parser.add_argument("--markdown-output", default=None)
    parser.add_argument("--require-gate", action="store_true")
    parser.add_argument("--prefer-explicit-endpoint", action="store_true")
    parser.add_argument("--min-single-n", type=int, default=None)
    args = parser.parse_args()
    rows = [row for path in args.analysis_json if (row := summarize_analysis(path)) is not None]
    rows = filter_rows(
        rows,
        require_gate=args.require_gate,
        prefer_explicit_endpoint=args.prefer_explicit_endpoint,
        min_single_n=args.min_single_n,
    )
    payload = {"experiment": "EAC_summary", "rows": rows}
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(payload, f, indent=2)
    if args.markdown_output:
        Path(args.markdown_output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.markdown_output).write_text(markdown_table(rows) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
