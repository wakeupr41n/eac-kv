#!/usr/bin/env python3
"""E4: SN-guided architecture decision analysis.

Consumes E3-style per-layer rows and compares three equal-budget edit policies:
protect-high, damage-high, and random. The quick path can use simulated E3 rows;
real use should feed measured E3 JSON rows.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import numpy as np

try:
    from experiments.pre_eac.production import run_production_diagnosis
except ImportError:  # pragma: no cover
    from e3_production_diagnosis import run_production_diagnosis


RESULT_DIR = os.environ.get("RESULT_DIR", "./results")


def _group_rows(rows: list[dict]) -> dict[tuple[str, str, int], list[dict]]:
    groups: dict[tuple[str, str, int], list[dict]] = defaultdict(list)
    for row in rows:
        if row.get("attn_type") != "gqa":
            continue
        groups[(row["model"], row["dataset"], row["seed"])].append(row)
    return groups


def _policy_degradation(rows: list[dict], *, policy: str, rng: np.random.Generator) -> float:
    sorted_rows = sorted(rows, key=lambda r: r["sn_diff"])
    k = max(1, len(sorted_rows) // 4)
    low = sorted_rows[:k]
    high = sorted_rows[-k:]
    if policy == "protect_high":
        edited = low
    elif policy == "damage_high":
        edited = high
    elif policy == "random":
        edited = list(rng.choice(sorted_rows, size=k, replace=False))
    else:
        raise ValueError(f"unknown policy: {policy}")
    return float(np.mean([r["intervention_degradation"] for r in edited]))


def run_architecture_decision(*, e3_rows: list[dict] | None = None, quick: bool = False, seed: int = 42) -> dict:
    rows = e3_rows if e3_rows is not None else run_production_diagnosis(quick=quick, seeds=[seed])["rows"]
    rng = np.random.default_rng(seed)
    policy_rows = []
    for key, group in _group_rows(rows).items():
        if len(group) < 4:
            continue
        model, dataset, group_seed = key
        for policy in ["protect_high", "damage_high", "random"]:
            policy_rows.append({
                "model": model,
                "dataset": dataset,
                "seed": group_seed,
                "policy": policy,
                "mean_degradation": _policy_degradation(group, policy=policy, rng=rng),
                "edited_fraction": 0.25,
                "kv_saving_proxy": 0.25,
            })
    by_policy = defaultdict(list)
    for row in policy_rows:
        by_policy[row["policy"]].append(row["mean_degradation"])
    protect = float(np.mean(by_policy["protect_high"]))
    damage = float(np.mean(by_policy["damage_high"]))
    random = float(np.mean(by_policy["random"]))
    return {
        "experiment": "E4_architecture_decision",
        "mode": "quick" if quick else "analysis",
        "note": "Equal-budget policy analysis; empirical validity depends on measured E3 intervention rows.",
        "policy_rows": policy_rows,
        "summary": {
            "n_policy_rows": len(policy_rows),
            "protect_high_mean_degradation": protect,
            "damage_high_mean_degradation": damage,
            "random_mean_degradation": random,
            "protect_vs_random_delta": float(random - protect),
            "damage_vs_random_delta": float(damage - random),
            "success": bool(protect < random < damage),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--input", default=None, help="Optional E3 JSON file with measured rows")
    parser.add_argument("--output", default=os.path.join(RESULT_DIR, "e4_architecture_decision.json"))
    args = parser.parse_args()
    if args.input:
        with open(args.input) as f:
            e3_rows = json.load(f)["rows"]
    else:
        e3_rows = None
    result = run_architecture_decision(e3_rows=e3_rows, quick=args.quick)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
