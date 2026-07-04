#!/usr/bin/env python3
"""Validate redesigned SharedNoise result files before/after GPU runs."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


LEGACY_EXPECTED = {
    "e0_metric_sanity.json": {"experiment": "E0_metric_sanity", "required": ["alpha_results", "null_controls"]},
    "e1_controlled_validation.json": {"experiment": "E1_controlled_validation", "required": ["rows", "summary"]},
    "e2_matched_causal.json": {"experiment": "E2_matched_causal_validation", "required": ["rows", "summary"]},
    "e3_production_diagnosis.json": {"experiment": "E3_production_diagnosis", "required": ["rows", "summary"]},
    "e4_architecture_decision.json": {"experiment": "E4_architecture_decision", "required": ["policy_rows", "summary"]},
    "e5_related_methods.json": {"experiment": "E5_related_methods", "required": ["method_families"]},
    "e6_robustness_stats.json": {"experiment": "E6_robustness_stats", "required": ["acceptance_gates", "statistics"]},
}

EAC_EXPECTED = {
    "kv_capacity_sanity.json": {"experiment": "KV_capacity_sanity", "required": ["rows", "layer_needs", "policy_rows", "summary", "acceptance_gates"]},
    "kv_capacity_scan_hf.json": {"experiment": "KV_capacity_scan_hf", "required": ["rows", "layer_needs", "summary"]},
    "kv_capacity_policy.json": {"experiment": "KV_capacity_policy", "required": ["policy_rows", "summary"]},
    "kv_capacity_analysis.json": {"experiment": "KV_capacity_analysis", "required": ["single_edit_prediction", "policy_gain", "acceptance_gates"]},
}

EAC_CPU_EXPECTED = {
    "kv_capacity_sanity.json": EAC_EXPECTED["kv_capacity_sanity.json"],
}

EXPECTED = {**LEGACY_EXPECTED, **EAC_EXPECTED}


def _validate_one(path: Path, spec: dict[str, Any]) -> list[str]:
    errors = []
    try:
        with path.open() as f:
            payload = json.load(f)
    except Exception as exc:  # noqa: BLE001 - report JSON failures plainly
        return [f"{path.name}: cannot read JSON: {exc}"]
    if payload.get("experiment") != spec["experiment"]:
        errors.append(f"{path.name}: experiment={payload.get('experiment')!r}, expected {spec['experiment']!r}")
    for field in spec["required"]:
        if field not in payload:
            errors.append(f"{path.name}: missing required field {field!r}")
    return errors


def _expected_for_track(track: str) -> dict[str, dict[str, Any]]:
    if track == "legacy":
        return LEGACY_EXPECTED
    if track == "eac_cpu":
        return EAC_CPU_EXPECTED
    if track == "eac":
        return EAC_EXPECTED
    if track == "full":
        return EXPECTED
    raise ValueError(f"unknown schema track: {track}")


def validate_result_dir(result_dir: str, *, track: str = "full") -> dict:
    root = Path(result_dir)
    missing = []
    schema_errors = []
    expected = _expected_for_track(track)
    for filename, spec in expected.items():
        path = root / filename
        if not path.exists():
            missing.append(filename)
            continue
        schema_errors.extend(_validate_one(path, spec))
    return {
        "ok": not missing and not schema_errors,
        "result_dir": str(root),
        "track": track,
        "missing_files": missing,
        "schema_errors": schema_errors,
        "expected_files": sorted(expected),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", default=os.environ.get("RESULT_DIR", "./results/redesign"))
    parser.add_argument("--track", choices=["legacy", "eac_cpu", "eac", "full"], default="full")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()
    report = validate_result_dir(args.result_dir, track=args.track)
    if args.json_out:
        os.makedirs(os.path.dirname(args.json_out) or ".", exist_ok=True)
        with open(args.json_out, "w") as f:
            json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
