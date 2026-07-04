#!/usr/bin/env python3
"""Build a reproducible table for CARE-style activation-PCA rank EAC runs."""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


ENDPOINT_FULL = "full_edit_nll_delta"
ENDPOINT_OFFLINE = "predicted_local_endpoint_sum"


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
    return sum(clean) / len(clean) if clean else float("nan")


def _std(values: list[float]) -> float:
    clean = [value for value in values if math.isfinite(value)]
    if len(clean) < 2:
        return 0.0
    mu = _mean(clean)
    return math.sqrt(sum((value - mu) ** 2 for value in clean) / len(clean))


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


def _extract_seq_len(paths: list[str]) -> int | None:
    for path in paths:
        match = re.search(r"(?:^|_)(128|512|1024|2048|4096|8192)(?:_|\.json$)", Path(path).name)
        if match:
            return int(match.group(1))
    return None


def _rank_basis_sources(row: dict[str, Any]) -> list[str]:
    sources = {
        str(alloc.get("rank_basis_source"))
        for alloc in row.get("allocation_rows", [])
        if alloc.get("rank_basis_source")
    }
    if row.get("rank_basis_source"):
        sources.add(str(row["rank_basis_source"]))
    return sorted(sources)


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
    """Summarize one rank-compress policy JSON into one row per target saving."""

    policy_rows = [dict(row) for row in payload.get("policy_rows", [])]
    if not policy_rows:
        return []
    endpoint = _infer_endpoint(policy_rows)
    source_paths = [source_path] + [str(path) for path in payload.get("source_scan_jsons", [])]
    calibration_examples, heldout_examples = _extract_cal_held(source_paths)
    seq_len = _extract_seq_len(source_paths)
    table_rows = []
    for key, rows in sorted(_group_policy_rows(policy_rows).items()):
        model_id, dataset, edit_family, target_saving = key
        by_policy: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            by_policy[str(row.get("allocation_policy"))].append(row)
        if "eac" not in by_policy:
            continue
        summaries = {
            policy: _summarize_policy(policy, group_rows, endpoint)
            for policy, group_rows in sorted(by_policy.items())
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
        gain = (best_delta - eac_delta) / (abs(best_delta) + 1e-12) if math.isfinite(best_delta) else float("nan")
        first_row = rows[0]
        first_alloc = _first_allocation_row(first_row)
        table_rows.append({
            "source_policy_json": source_path,
            "source_scan_jsons": payload.get("source_scan_jsons", []),
            "model": first_row.get("model") or model_id,
            "model_id": model_id,
            "model_key": first_row.get("model_key"),
            "dataset": dataset,
            "edit_family": edit_family,
            "rank_basis_sources": _rank_basis_sources(first_row),
            "allocation_endpoint": first_row.get("allocation_endpoint"),
            "primary_endpoint": endpoint,
            "seq_len": first_alloc.get("max_length") or first_row.get("max_length") or seq_len,
            "calibration_examples": calibration_examples,
            "heldout_examples": heldout_examples,
            "scan_examples": first_alloc.get("n_examples"),
            "target_saving": target_saving,
            "eac_achieved_saving": eac_saving,
            "eac_delta": eac_delta,
            "best_baseline": None if best is None else str(best["allocation_policy"]),
            "best_baseline_delta": best_delta,
            "relative_gain": gain,
            "eac_wins_group": bool(best is not None and eac_delta <= best_delta + 1e-12),
            "baselines_compared": [summary["allocation_policy"] for summary in comparable],
            "excluded_baselines": excluded,
            "policy_summaries": list(summaries.values()),
        })
    return table_rows


def _analysis_summary(path: str) -> dict[str, Any] | None:
    data = _load_json(path)
    correlations = data.get("single_edit_prediction", {}).get("pooled_correlations", {})
    if not correlations:
        return None
    return {
        "path": path,
        "allocation_endpoints": data.get("acceptance_gates", {}).get("allocation_endpoints"),
        "oral_ready_minimum": data.get("acceptance_gates", {}).get("oral_ready_minimum"),
        "policy_mean_gain": data.get("policy_gain", {}).get("summary", {}).get("mean_relative_gain_vs_best_baseline"),
        "correlations": {
            name: {
                "rho": _round(stats.get("rho")),
                "ci_low": _round(stats.get("ci_low")),
                "ci_high": _round(stats.get("ci_high")),
                "n": stats.get("n"),
            }
            for name, stats in correlations.items()
            if isinstance(stats, dict)
        },
    }


def build_summary(
    policy_jsons: list[str],
    *,
    analysis_jsons: list[str] | None = None,
    saving_tolerance: float = 0.03,
) -> dict[str, Any]:
    rows = []
    for path in policy_jsons:
        rows.extend(summarize_policy_payload(_load_json(path), source_path=path, saving_tolerance=saving_tolerance))
    rows = sorted(rows, key=lambda row: (str(row.get("model")), int(row.get("seq_len") or 0), float(row.get("target_saving") or 0.0)))
    grouped: dict[tuple[Any, Any, Any, Any], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row.get("model"), row.get("seq_len"), row.get("calibration_examples"), row.get("heldout_examples"))].append(row)
    by_model_seq = []
    for (model, seq_len, calibration_examples, heldout_examples), group_rows in sorted(
        grouped.items(),
        key=lambda item: (str(item[0][0]), int(item[0][1] or 0), int(item[0][2] or -1), int(item[0][3] or -1)),
    ):
        gains = [float(row["relative_gain"]) for row in group_rows if math.isfinite(float(row["relative_gain"]))]
        by_model_seq.append({
            "model": model,
            "seq_len": seq_len,
            "calibration_examples": calibration_examples,
            "heldout_examples": heldout_examples,
            "n_groups": len(group_rows),
            "eac_wins": sum(1 for row in group_rows if row.get("eac_wins_group")),
            "mean_relative_gain": _mean(gains),
            "min_relative_gain": min(gains) if gains else float("nan"),
            "max_relative_gain": max(gains) if gains else float("nan"),
            "targets": [row.get("target_saving") for row in sorted(group_rows, key=lambda item: float(item.get("target_saving") or 0.0))],
            "eac_deltas": [row.get("eac_delta") for row in sorted(group_rows, key=lambda item: float(item.get("target_saving") or 0.0))],
            "best_baseline_deltas": [row.get("best_baseline_delta") for row in sorted(group_rows, key=lambda item: float(item.get("target_saving") or 0.0))],
        })
    gains = [float(row["relative_gain"]) for row in rows if math.isfinite(float(row.get("relative_gain", float("nan"))))]
    analysis_summaries = []
    for path in analysis_jsons or []:
        summary = _analysis_summary(path)
        if summary is not None:
            analysis_summaries.append(summary)
    edit_families = sorted({str(row.get("edit_family")) for row in rows if row.get("edit_family")})
    if edit_families == ["rank-convert"]:
        experiment = "care_proxy_activation_pca_rank_convert_table"
        note = "CARE/YouZhi-style activation-aware rank-convert proxy; random baselines are averaged before selecting the best non-EAC baseline."
    elif edit_families == ["rank-compress"]:
        experiment = "care_proxy_activation_pca_rank_compress_table"
        note = "CARE-style activation-aware rank-compress proxy; random baselines are averaged before selecting the best non-EAC baseline."
    else:
        experiment = "care_proxy_activation_pca_rank_table"
        note = "CARE-style activation-aware rank proxy; random baselines are averaged before selecting the best non-EAC baseline."
    return {
        "experiment": experiment,
        "note": note,
        "saving_tolerance": float(saving_tolerance),
        "edit_families": edit_families,
        "source_policy_jsons": policy_jsons,
        "source_analysis_jsons": analysis_jsons or [],
        "aggregate": {
            "n_groups": len(rows),
            "eac_wins": sum(1 for row in rows if row.get("eac_wins_group")),
            "eac_win_rate": sum(1 for row in rows if row.get("eac_wins_group")) / max(len(rows), 1),
            "mean_relative_gain": _mean(gains),
            "min_relative_gain": min(gains) if gains else float("nan"),
            "max_relative_gain": max(gains) if gains else float("nan"),
            "models": sorted({str(row.get("model")) for row in rows}),
            "seq_lens": sorted({int(row.get("seq_len")) for row in rows if row.get("seq_len") is not None}),
            "by_model_seq": by_model_seq,
        },
        "analysis_summaries": analysis_summaries,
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
    edit_families = payload.get("edit_families") or []
    title = "CARE-Style Activation-PCA Rank Table"
    caveat = "This is a runtime activation-PCA projection proxy, not a trained CARE/MLA conversion."
    if edit_families == ["rank-convert"]:
        title = "CARE/YouZhi-Style Activation-PCA Rank-Convert Table"
        caveat = "This is a fixed activation-PCA conversion-drift proxy, not a trained CARE/MLA conversion or healing fine-tune."
    elif edit_families == ["rank-compress"]:
        title = "CARE-Style Activation-PCA Rank-Compress Table"
    lines = [
        f"# {title}",
        "",
        "Endpoint: EAC allocation by `local_kl`; full-policy heldout degradation measured by NLL delta when available.",
        "",
        f"- Groups: {agg.get('n_groups', 0)}",
        f"- EAC wins: {agg.get('eac_wins', 0)}/{agg.get('n_groups', 0)}",
        f"- Mean gain vs best non-EAC baseline: {_fmt_pct(agg.get('mean_relative_gain'))}",
        f"- {caveat}",
        "",
        "| Model | Seq | Cal/Held | Groups | Wins | Mean gain | EAC deltas @targets | Best baseline deltas @targets |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in agg.get("by_model_seq", []):
        eac_deltas = "/".join(_fmt_float(value, 3) for value in row.get("eac_deltas", []))
        baseline_deltas = "/".join(_fmt_float(value, 3) for value in row.get("best_baseline_deltas", []))
        lines.append(
            "| "
            + " | ".join([
                str(row.get("model") or ""),
                str(row.get("seq_len") or ""),
                f"{row.get('calibration_examples') or ''}/{row.get('heldout_examples') or ''}",
                str(row.get("n_groups") or 0),
                str(row.get("eac_wins") or 0),
                _fmt_pct(row.get("mean_relative_gain")),
                eac_deltas,
                baseline_deltas,
            ])
            + " |"
        )
    if payload.get("analysis_summaries"):
        lines.extend([
            "",
            "## Analysis Summaries",
            "",
            "| source | local_nll rho | local_kl rho | SVD rho | covariance rho | effective-rank rho |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for item in payload["analysis_summaries"]:
            corr = item.get("correlations", {})
            lines.append(
                "| "
                + " | ".join([
                    Path(str(item.get("path"))).name,
                    _fmt_float(corr.get("local_nll_delta", {}).get("rho"), 3),
                    _fmt_float(corr.get("local_kl", {}).get("rho"), 3),
                    _fmt_float(corr.get("svd_error", {}).get("rho"), 3),
                    _fmt_float(corr.get("activation_covariance", {}).get("rho"), 3),
                    _fmt_float(corr.get("activation_effective_rank", {}).get("rho"), 3),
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
    parser.add_argument("--analysis-json", action="append", default=[])
    parser.add_argument("--output", default=None)
    parser.add_argument("--markdown-output", default=None)
    parser.add_argument("--saving-tolerance", type=float, default=0.03)
    args = parser.parse_args()

    payload = build_summary(
        args.policy_json,
        analysis_jsons=args.analysis_json,
        saving_tolerance=args.saving_tolerance,
    )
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
