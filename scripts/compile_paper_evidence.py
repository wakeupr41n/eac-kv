#!/usr/bin/env python3
"""Compile the paper-facing EAC evidence ledger.

This script deliberately consumes existing reproducible summary JSONs rather
than re-running GPU experiments. It emits both a human-auditable ledger and a
small LaTeX macro file so paper headline numbers have a single source of truth.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]

HEADWISE_JSON = ROOT / "results/redesign_gpu/headwise/headwise_eac_main_table_with32.json"
RANK_JSON = ROOT / "results/redesign_gpu/care_proxy/care_proxy_activation_pca_rank_main_table.json"
RANK_POOLED_JSON = ROOT / "results/redesign_gpu/care_proxy/care_proxy_activation_pca_rank_pooled_analysis_4models_seq128_seq512.json"
RANK_CONVERT_JSON = ROOT / "results/redesign_gpu/rank_convert/rank_convert_32held_summary_current.json"
LONGCTX_POLICIES = [
    ROOT / "results/redesign_gpu/rank_convert_longctx/qwen8b_rank_convert_policy_16held_2048_localkl.json",
    ROOT / "results/redesign_gpu/rank_convert_longctx/smollm3_rank_convert_policy_16held_2048_localkl.json",
    ROOT / "results/redesign_gpu/rank_convert_longctx/qwen25_14b_rank_convert_nohealing_policy_16held_2048_localkl.json",
]


def load_json(path: Path) -> dict[str, Any]:
    with path.open() as f:
        return json.load(f)


def pct(value: float, digits: int = 1) -> str:
    return f"{100.0 * value:.{digits}f}"


def fmt_float(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def macro(name: str, value: str) -> str:
    return f"\\newcommand{{\\{name}}}{{{value}}}"


def aggregate_from_table(path: Path) -> dict[str, Any]:
    payload = load_json(path)
    agg = payload["aggregate"]
    return {
        "source": str(path.relative_to(ROOT)),
        "n_groups": int(agg["n_groups"]),
        "eac_wins": int(agg["eac_wins"]),
        "mean_relative_gain": float(agg["mean_relative_gain"]),
        "min_relative_gain": float(agg["min_relative_gain"]),
        "models": agg.get("models", []),
        "seq_lens": agg.get("seq_lens", []),
        "by_model_seq": agg.get("by_model_seq", []),
        "rows": payload.get("rows", []),
    }


def pooled_calibration() -> dict[str, Any]:
    payload = load_json(RANK_POOLED_JSON)
    pooled = payload["single_edit_prediction"]["pooled_correlations"]
    policy = payload["policy_gain"]["summary"]
    def stat(key: str) -> dict[str, Any] | None:
        item = pooled.get(key)
        if not isinstance(item, dict):
            return None
        return {
            "rho": float(item["rho"]),
            "ci_low": float(item["ci_low"]),
            "ci_high": float(item["ci_high"]),
            "n": int(item["n"]),
        }

    return {
        "source": str(RANK_POOLED_JSON.relative_to(ROOT)),
        "n_rows": int(payload["single_edit_prediction"]["n_rows_with_full_endpoint"]),
        "local_nll_delta": stat("local_nll_delta"),
        "local_kl": stat("local_kl"),
        "attention_entropy": stat("attention_entropy"),
        "activation_covariance": stat("activation_covariance"),
        "activation_effective_rank": stat("activation_effective_rank"),
        "head_norm": stat("head_norm"),
        "svd_error": stat("svd_error"),
        "policy_summary": policy,
    }


def rank_convert_summary() -> dict[str, Any]:
    payload = load_json(RANK_CONVERT_JSON)
    agg = payload["aggregate"]
    return {
        "source": str(RANK_CONVERT_JSON.relative_to(ROOT)),
        "n_groups": int(agg["n_groups"]),
        "eac_wins": int(agg["eac_wins"]),
        "mean_relative_gain": float(agg["mean_relative_gain"]),
        "min_relative_gain": float(agg["min_relative_gain"]),
        "note": payload.get("note"),
        "by_model_seq": agg.get("by_model_seq", []),
    }


def long_context_summary() -> dict[str, Any]:
    rows = []
    for path in LONGCTX_POLICIES:
        payload = load_json(path)
        summary = payload.get("summary", {})
        first = (payload.get("policy_rows") or [{}])[0]
        rows.append({
            "source": str(path.relative_to(ROOT)),
            "model_id": first.get("model_id"),
            "dataset": first.get("dataset"),
            "groups": int(summary.get("n_comparison_groups", 0)),
            "eac_wins": int(summary.get("eac_group_wins", 0)),
            "fair_saving_groups": int(summary.get("fair_saving_groups", 0)),
            "primary_endpoint": summary.get("primary_endpoint"),
        })
    total = sum(row["groups"] for row in rows)
    wins = sum(row["eac_wins"] for row in rows)
    return {
        "source_policy_jsons": [row["source"] for row in rows],
        "rows": rows,
        "n_groups": total,
        "eac_wins": wins,
    }


def write_markdown(ledger: dict[str, Any], path: Path) -> None:
    h = ledger["headwise"]
    r = ledger["rank_compress"]
    c = ledger["pooled_calibration"]
    rc = ledger["rank_convert"]
    lc = ledger["long_context_rank_convert"]
    lines = [
        "# Current EAC Paper Evidence Ledger",
        "",
        "This file is generated by `scripts/compile_paper_evidence.py`. It is the current paper-facing source of truth for headline evidence.",
        "",
        "## Headline Aggregates",
        "",
        "| Claim block | Groups | EAC wins | Mean gain | Source |",
        "| --- | ---: | ---: | ---: | --- |",
        f"| Head-wise KV capacity | {h['n_groups']} | {h['eac_wins']} | {pct(h['mean_relative_gain'])}% | `{h['source']}` |",
        f"| Activation-PCA rank compression | {r['n_groups']} | {r['eac_wins']} | {pct(r['mean_relative_gain'])}% | `{r['source']}` |",
        f"| 512-token rank-convert robustness | {rc['n_groups']} | {rc['eac_wins']} | {pct(rc['mean_relative_gain'])}% | `{rc['source']}` |",
        f"| 2048-token strict rank-convert bridge | {lc['n_groups']} | {lc['eac_wins']} | n/a | multiple policy JSONs |",
        "",
        "## Pooled Calibration",
        "",
        f"Source: `{c['source']}`",
        "",
        "| Metric | Spearman rho | CI low | CI high | n |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for key, label in [
        ("local_nll_delta", "Local NLL (EAC)"),
        ("local_kl", "Local KL (EAC)"),
        ("attention_entropy", "Attention entropy"),
        ("activation_covariance", "Activation covariance"),
        ("activation_effective_rank", "Activation effective rank"),
        ("head_norm", "Head norm"),
        ("svd_error", "SVD error"),
    ]:
        stat = c.get(key)
        if stat is None:
            continue
        lines.append(f"| {label} | {fmt_float(stat['rho'], 3)} | {fmt_float(stat['ci_low'], 3)} | {fmt_float(stat['ci_high'], 3)} | {stat['n']} |")
    lines.extend([
        "",
        "## Explicit Caveats",
        "",
        "- Head-wise and rank-compress headline numbers are restricted to the current reproducible main tables; Mistral and other boundary runs are not folded into those aggregates.",
        "- Rank-compress and rank-convert are activation-PCA / conversion-drift proxies, not trained MLA conversion or deployment kernels.",
        "- Dynamic token eviction, precision quantization, and serving-system claims remain out of scope until a faithful SOTA-facing endpoint is added.",
        "- AAAI-26 proceedings scale is public, but this ledger does not claim a verified AAAI oral-paper comparison set.",
        "",
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def write_tex_macros(ledger: dict[str, Any], path: Path) -> None:
    h = ledger["headwise"]
    r = ledger["rank_compress"]
    c = ledger["pooled_calibration"]
    rc = ledger["rank_convert"]
    lc = ledger["long_context_rank_convert"]
    nll = c["local_nll_delta"]
    kl = c["local_kl"]
    entropy = c["attention_entropy"]
    cov = c["activation_covariance"]
    eff = c["activation_effective_rank"]
    head = c["head_norm"]
    svd = c["svd_error"]
    lines = [
        "% Auto-generated by scripts/compile_paper_evidence.py. Do not edit by hand.",
        macro("EACHeadGroups", str(h["n_groups"])),
        macro("EACHeadWins", str(h["eac_wins"])),
        macro("EACHeadGain", pct(h["mean_relative_gain"])),
        macro("EACRankGroups", str(r["n_groups"])),
        macro("EACRankWins", str(r["eac_wins"])),
        macro("EACRankGain", pct(r["mean_relative_gain"])),
        macro("EACRankConvertGroups", str(rc["n_groups"])),
        macro("EACRankConvertWins", str(rc["eac_wins"])),
        macro("EACRankConvertGain", pct(rc["mean_relative_gain"])),
        macro("EACLongCtxGroups", str(lc["n_groups"])),
        macro("EACLongCtxWins", str(lc["eac_wins"])),
        macro("EACCalibN", str(c["n_rows"])),
        macro("EACNLLRho", fmt_float(nll["rho"], 2)),
        macro("EACKLRho", fmt_float(kl["rho"], 2)),
        macro("EACEntropyRho", fmt_float(entropy["rho"], 2)),
        macro("EACCovRho", fmt_float(cov["rho"], 2)),
        macro("EACEffRankRho", fmt_float(eff["rho"], 2)),
        macro("EACHeadNormRho", fmt_float(head["rho"], 2)),
        macro("EACSvdRho", fmt_float(svd["rho"], 2)),
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def check_paper_numbers(ledger: dict[str, Any], paper_path: Path) -> list[str]:
    text = paper_path.read_text() if paper_path.exists() else ""
    stale = ["38/39", "26/27", "2232", "We prove", "EAC establishes"]
    return [item for item in stale if item in text]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-output", default=str(ROOT / "docs/eac_evidence_ledger_current.json"))
    parser.add_argument("--markdown-output", default=str(ROOT / "docs/eac_evidence_ledger_current.md"))
    parser.add_argument("--tex-output", default=str(ROOT / "paper/evidence_numbers.tex"))
    parser.add_argument("--check-paper", default=str(ROOT / "paper/paper.tex"))
    args = parser.parse_args()

    ledger = {
        "experiment": "paper_evidence_ledger",
        "note": "Generated from existing summary JSONs; no GPU experiments are run.",
        "headwise": aggregate_from_table(HEADWISE_JSON),
        "rank_compress": aggregate_from_table(RANK_JSON),
        "pooled_calibration": pooled_calibration(),
        "rank_convert": rank_convert_summary(),
        "long_context_rank_convert": long_context_summary(),
    }

    json_path = Path(args.json_output)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(ledger, indent=2))
    write_markdown(ledger, Path(args.markdown_output))
    write_tex_macros(ledger, Path(args.tex_output))

    stale = check_paper_numbers(ledger, Path(args.check_paper))
    print(json.dumps({
        "json_output": str(Path(args.json_output).relative_to(ROOT)),
        "markdown_output": str(Path(args.markdown_output).relative_to(ROOT)),
        "tex_output": str(Path(args.tex_output).relative_to(ROOT)),
        "headwise": {"wins": ledger["headwise"]["eac_wins"], "groups": ledger["headwise"]["n_groups"]},
        "rank_compress": {"wins": ledger["rank_compress"]["eac_wins"], "groups": ledger["rank_compress"]["n_groups"]},
        "stale_paper_tokens": stale,
    }, indent=2))


if __name__ == "__main__":
    main()
