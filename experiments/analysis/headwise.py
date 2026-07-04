#!/usr/bin/env python3
"""Build a compact, reproducible table for head-wise EAC policy runs."""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


ENDPOINT_FULL = "full_edit_nll_delta"
ENDPOINT_OFFLINE = "predicted_local_endpoint_sum"
ATTENTION_BASELINES = {"sn", "entropy", "attention_mass"}


def _load_json(path: str | Path) -> dict[str, Any]:
    with open(path) as f:
        return json.load(f)


def _finite(value: Any, default: float = float("nan")) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return default
    return numeric if math.isfinite(numeric) else default


def _mean(values: list[float]) -> float:
    clean = [value for value in values if math.isfinite(value)]
    return float(np.mean(clean)) if clean else float("nan")


def _std(values: list[float]) -> float:
    clean = [value for value in values if math.isfinite(value)]
    return float(np.std(clean)) if len(clean) > 1 else 0.0


def _round(value: Any, digits: int = 4) -> float | None:
    numeric = _finite(value)
    return round(numeric, digits) if math.isfinite(numeric) else None


def _first_allocation_row(policy_row: dict[str, Any]) -> dict[str, Any]:
    rows = policy_row.get("allocation_rows") or []
    return rows[0] if rows else {}


def _infer_endpoint(policy_rows: list[dict[str, Any]]) -> str:
    if policy_rows and all(row.get(ENDPOINT_FULL) is not None for row in policy_rows):
        return ENDPOINT_FULL
    return ENDPOINT_OFFLINE


def _extract_cal_held(paths: list[str]) -> tuple[int | None, int | None]:
    for path in paths:
        match = re.search(r"(\d+)cal_(\d+)held", path)
        if match:
            return int(match.group(1)), int(match.group(2))
    for path in paths:
        match = re.search(r"(\d+)held", path)
        if match:
            return None, int(match.group(1))
    return None, None


def _infer_attention_type(row: dict[str, Any]) -> str | None:
    alloc = _first_allocation_row(row)
    n_heads = alloc.get("n_heads") or row.get("n_heads")
    n_kv_heads = alloc.get("n_kv_heads") or row.get("n_kv_heads")
    if n_heads is not None and n_kv_heads is not None:
        n_heads = int(n_heads)
        n_kv_heads = int(n_kv_heads)
        if n_heads == n_kv_heads:
            return "MHA"
        if n_kv_heads == 1:
            return "MQA"
        return f"GQA {n_heads}:{n_kv_heads}"
    model_id = str(row.get("model_id") or row.get("model") or "").lower()
    if "pythia" in model_id or "gpt" in model_id:
        return "MHA"
    if "qwen" in model_id or "smollm" in model_id:
        return "GQA"
    return None


def _summarize_policy(policy: str, rows: list[dict[str, Any]], endpoint: str) -> dict[str, Any]:
    endpoints = [_finite(row.get(endpoint)) for row in rows]
    achieved = [_finite(row.get("achieved_saving_fraction")) for row in rows]
    seeds = [row.get("policy_seed") for row in rows if row.get("policy_seed") is not None]
    return {
        "allocation_policy": policy,
        "endpoint_mean": _mean(endpoints),
        "endpoint_std": _std(endpoints),
        "achieved_saving_mean": _mean(achieved),
        "achieved_saving_std": _std(achieved),
        "n_replicates": len(rows),
        "policy_seeds": seeds,
    }


def _group_policy_rows(policy_rows: list[dict[str, Any]]) -> dict[tuple[Any, ...], list[dict[str, Any]]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in policy_rows:
        key = (
            row.get("model_id"),
            row.get("dataset"),
            row.get("edit_family"),
            float(row.get("target_saving_fraction", 0.0)),
        )
        grouped[key].append(row)
    return dict(grouped)


def summarize_policy_payload(
    payload: dict[str, Any],
    *,
    source_path: str,
    saving_tolerance: float = 0.03,
) -> list[dict[str, Any]]:
    """Summarize one policy JSON into one row per target saving."""

    policy_rows = [dict(row) for row in payload.get("policy_rows", [])]
    if not policy_rows:
        return []
    endpoint = _infer_endpoint(policy_rows)
    source_paths = [source_path] + [str(path) for path in payload.get("source_scan_jsons", [])]
    calibration_examples, heldout_examples = _extract_cal_held(source_paths)
    table_rows = []
    for key, rows in sorted(_group_policy_rows(policy_rows).items()):
        model_id, dataset, edit_family, target_saving = key
        by_policy: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            by_policy[str(row.get("allocation_policy"))].append(row)
        if "eac" not in by_policy:
            continue
        summaries = {
            policy: _summarize_policy(policy, policy_rows_for_group, endpoint)
            for policy, policy_rows_for_group in sorted(by_policy.items())
        }
        eac = summaries["eac"]
        eac_delta = float(eac["endpoint_mean"])
        eac_saving = float(eac["achieved_saving_mean"])
        comparable = []
        excluded = []
        for policy, summary in summaries.items():
            if policy == "eac":
                continue
            achieved = float(summary["achieved_saving_mean"])
            if math.isfinite(achieved) and abs(achieved - eac_saving) <= saving_tolerance:
                comparable.append(summary)
            else:
                excluded.append(policy)
        best = min(comparable, key=lambda item: float(item["endpoint_mean"])) if comparable else None
        best_delta = float(best["endpoint_mean"]) if best else float("nan")
        best_policy = str(best["allocation_policy"]) if best else None
        gain = (best_delta - eac_delta) / (abs(best_delta) + 1e-12) if math.isfinite(best_delta) else float("nan")
        first_row = rows[0]
        first_alloc = _first_allocation_row(first_row)
        policy_names = sorted(policy for policy in summaries if policy != "eac")
        table_rows.append({
            "source_policy_json": source_path,
            "source_scan_jsons": payload.get("source_scan_jsons", []),
            "model": first_row.get("model") or first_alloc.get("model") or model_id,
            "model_id": model_id,
            "model_key": first_row.get("model_key"),
            "attention_type": _infer_attention_type(first_row),
            "dataset": dataset,
            "edit_family": edit_family,
            "allocation_endpoint": first_row.get("allocation_endpoint"),
            "primary_endpoint": endpoint,
            "seq_len": first_alloc.get("max_length") or first_row.get("max_length"),
            "calibration_examples": calibration_examples,
            "heldout_examples": heldout_examples,
            "scan_examples": first_alloc.get("n_examples"),
            "target_saving": target_saving,
            "eac_achieved_saving": eac_saving,
            "eac_delta": eac_delta,
            "best_baseline": best_policy,
            "best_baseline_delta": best_delta,
            "relative_gain": gain,
            "eac_wins_group": bool(best is not None and eac_delta <= best_delta + 1e-12),
            "baselines_compared": [summary["allocation_policy"] for summary in comparable],
            "all_baselines_present": policy_names,
            "excluded_baselines": excluded,
            "has_attention_baselines": bool(ATTENTION_BASELINES.intersection(policy_names)),
            "policy_summaries": list(summaries.values()),
        })
    return table_rows


def build_summary(
    policy_jsons: list[str],
    *,
    saving_tolerance: float = 0.03,
) -> dict[str, Any]:
    rows = []
    for path in policy_jsons:
        rows.extend(summarize_policy_payload(_load_json(path), source_path=path, saving_tolerance=saving_tolerance))
    rows = sorted(rows, key=lambda row: (str(row.get("model")), int(row.get("seq_len") or 0), float(row.get("target_saving") or 0.0)))
    gains = [float(row["relative_gain"]) for row in rows if math.isfinite(float(row.get("relative_gain", float("nan"))))]
    wins = [row for row in rows if row.get("eac_wins_group")]
    by_model_seq = []
    grouped: dict[tuple[Any, Any], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row.get("model"), row.get("seq_len"))].append(row)
    for (model, seq_len), group_rows in sorted(grouped.items(), key=lambda item: (str(item[0][0]), int(item[0][1] or 0))):
        group_gains = [float(row["relative_gain"]) for row in group_rows if math.isfinite(float(row["relative_gain"]))]
        by_model_seq.append({
            "model": model,
            "seq_len": seq_len,
            "n_groups": len(group_rows),
            "eac_wins": sum(1 for row in group_rows if row.get("eac_wins_group")),
            "mean_relative_gain": _mean(group_gains),
            "min_relative_gain": min(group_gains) if group_gains else float("nan"),
            "max_relative_gain": max(group_gains) if group_gains else float("nan"),
        })
    return {
        "experiment": "headwise_eac_main_table",
        "note": "Random baselines are averaged over seeds before selecting the best non-EAC baseline.",
        "saving_tolerance": float(saving_tolerance),
        "source_policy_jsons": policy_jsons,
        "aggregate": {
            "n_groups": len(rows),
            "eac_wins": len(wins),
            "eac_win_rate": len(wins) / max(len(rows), 1),
            "mean_relative_gain": _mean(gains),
            "min_relative_gain": min(gains) if gains else float("nan"),
            "max_relative_gain": max(gains) if gains else float("nan"),
            "models": sorted({str(row.get("model")) for row in rows}),
            "seq_lens": sorted({int(row.get("seq_len")) for row in rows if row.get("seq_len") is not None}),
            "by_model_seq": by_model_seq,
        },
        "rows": rows,
    }


def _fmt_float(value: Any, digits: int = 3) -> str:
    numeric = _finite(value)
    if not math.isfinite(numeric):
        return ""
    return f"{numeric:.{digits}f}"


def _fmt_pct(value: Any) -> str:
    numeric = _finite(value)
    if not math.isfinite(numeric):
        return ""
    return f"{100.0 * numeric:.1f}%"


def markdown_table(payload: dict[str, Any]) -> str:
    agg = payload.get("aggregate", {})
    lines = [
        "# Head-wise EAC Main Table",
        "",
        "Endpoint: EAC allocation by `local_kl`; full-policy heldout degradation measured by NLL delta when available.",
        "",
        f"- Groups: {agg.get('n_groups', 0)}",
        f"- EAC wins: {agg.get('eac_wins', 0)}/{agg.get('n_groups', 0)}",
        f"- Mean gain vs best non-EAC baseline: {_fmt_pct(agg.get('mean_relative_gain'))}",
        "- Random baselines are averaged across seeds before best-baseline selection.",
        "",
        "| model | attn | seq | cal/held | target saving | EAC ΔNLL | best baseline | best ΔNLL | gain | baselines |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in payload.get("rows", []):
        cal = row.get("calibration_examples")
        held = row.get("heldout_examples")
        cal_held = f"{cal if cal is not None else ''}/{held if held is not None else ''}"
        baselines = ", ".join(row.get("baselines_compared", []))
        lines.append(
            "| "
            + " | ".join([
                str(row.get("model") or ""),
                str(row.get("attention_type") or ""),
                str(row.get("seq_len") or ""),
                cal_held,
                _fmt_pct(row.get("target_saving")),
                _fmt_float(row.get("eac_delta"), 3),
                str(row.get("best_baseline") or ""),
                _fmt_float(row.get("best_baseline_delta"), 3),
                _fmt_pct(row.get("relative_gain")),
                baselines,
            ])
            + " |"
        )
    lines.extend([
        "",
        "## Aggregate By Model And Sequence Length",
        "",
        "| model | seq | wins | mean gain | min gain | max gain |",
        "| --- | --- | --- | --- | --- | --- |",
    ])
    for row in agg.get("by_model_seq", []):
        lines.append(
            "| "
            + " | ".join([
                str(row.get("model") or ""),
                str(row.get("seq_len") or ""),
                f"{row.get('eac_wins', 0)}/{row.get('n_groups', 0)}",
                _fmt_pct(row.get("mean_relative_gain")),
                _fmt_pct(row.get("min_relative_gain")),
                _fmt_pct(row.get("max_relative_gain")),
            ])
            + " |"
        )
    return "\n".join(lines) + "\n"


def _compact_payload(payload: dict[str, Any]) -> dict[str, Any]:
    compact = dict(payload)
    compact["rows"] = []
    for row in payload.get("rows", []):
        compact_row = dict(row)
        compact_row["policy_summaries"] = [
            {
                **summary,
                "endpoint_mean": _round(summary.get("endpoint_mean"), 6),
                "endpoint_std": _round(summary.get("endpoint_std"), 6),
                "achieved_saving_mean": _round(summary.get("achieved_saving_mean"), 6),
                "achieved_saving_std": _round(summary.get("achieved_saving_std"), 6),
            }
            for summary in compact_row.get("policy_summaries", [])
        ]
        compact["rows"].append(compact_row)
    return compact


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("policy_json", nargs="+")
    parser.add_argument("--output", default=None)
    parser.add_argument("--markdown-output", default=None)
    parser.add_argument("--saving-tolerance", type=float, default=0.03)
    args = parser.parse_args()

    payload = build_summary(args.policy_json, saving_tolerance=args.saving_tolerance)
    compact = _compact_payload(payload)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(compact, f, indent=2)
    if args.markdown_output:
        Path(args.markdown_output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.markdown_output).write_text(markdown_table(payload))
    print(json.dumps({"output": args.output, "markdown_output": args.markdown_output, **compact["aggregate"]}, indent=2))


if __name__ == "__main__":
    main()
