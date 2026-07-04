#!/usr/bin/env python3
"""Analyze whether SN-derived predictors explain E4 structural degradation."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy import stats

try:
    from eac.metrics import bootstrap_spearman_ci
except ImportError:  # pragma: no cover
    from sn_metrics import bootstrap_spearman_ci


DEFAULT_FEATURES = [
    "sn_diff",
    "kv_sensitivity",
    "delta_break",
    "delta_preserve",
    "layer_frac",
]


def _mean(rows: list[dict], key: str) -> float:
    return float(np.mean([float(row[key]) for row in rows]))


def aggregate_layer_rows(sn_payload: dict, scan_payload: dict, *, model_key: str) -> list[dict]:
    """Join per-seed SN rows with layerwise structural edit degradation."""

    by_layer: dict[int, list[dict]] = {}
    for row in sn_payload["rows"]:
        by_layer.setdefault(int(row["layer"]), []).append(row)
    degradation_by_layer = {
        int(row["layer"]): float(row["mean_degradation"])
        for row in scan_payload["rows"]
    }
    max_layer = max(by_layer) if by_layer else 0
    denom = max(max_layer, 1)
    out = []
    for layer in sorted(set(by_layer) & set(degradation_by_layer)):
        layer_rows = by_layer[layer]
        n_layers = int(layer_rows[0].get("n_layers", max_layer + 1))
        out.append({
            "model_key": model_key,
            "layer": int(layer),
            "n_layers": n_layers,
            "layer_frac": float(layer / max(n_layers - 1, denom, 1)),
            "sn_diff": _mean(layer_rows, "sn_diff"),
            "kv_sensitivity": _mean(layer_rows, "kv_sensitivity"),
            "delta_break": _mean(layer_rows, "delta_break"),
            "delta_preserve": _mean(layer_rows, "delta_preserve"),
            "structural_degradation": degradation_by_layer[layer],
        })
    return out


def predictor_correlations(rows: list[dict], *, predictors: list[str] | None = None) -> dict:
    predictors = list(predictors or DEFAULT_FEATURES)
    y = [row["structural_degradation"] for row in rows]
    summary: dict[str, dict | int] = {"n": len(rows)}
    for predictor in predictors:
        x = [row[predictor] for row in rows]
        if len(rows) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
            summary[predictor] = {"rho": float("nan"), "p": float("nan")}
            continue
        rho, p = stats.spearmanr(x, y)
        summary[predictor] = {"rho": float(rho), "p": float(p)}
    return summary


def _standardize(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = matrix.mean(axis=0, keepdims=True)
    std = matrix.std(axis=0, keepdims=True)
    std[std < 1e-12] = 1.0
    return (matrix - mean) / std, mean, std


def loo_ridge_predictions(rows: list[dict], *, features: list[str], alpha: float = 1.0) -> np.ndarray:
    """Return leave-one-out ridge predictions for a small tabular endpoint."""

    x = np.asarray([[float(row[feature]) for feature in features] for row in rows], dtype=np.float64)
    y = np.asarray([float(row["structural_degradation"]) for row in rows], dtype=np.float64)
    preds = np.zeros(len(rows), dtype=np.float64)
    for holdout in range(len(rows)):
        train = np.arange(len(rows)) != holdout
        x_train_raw = x[train]
        x_train, mean, std = _standardize(x_train_raw)
        x_test = (x[holdout : holdout + 1] - mean) / std
        x_train = np.concatenate([np.ones((x_train.shape[0], 1)), x_train], axis=1)
        x_test = np.concatenate([np.ones((1, 1)), x_test], axis=1)
        penalty = np.eye(x_train.shape[1], dtype=np.float64) * alpha
        penalty[0, 0] = 0.0
        weights = np.linalg.solve(x_train.T @ x_train + penalty, x_train.T @ y[train])
        preds[holdout] = float((x_test @ weights).item())
    return preds


def regression_summary(rows: list[dict], *, features: list[str], alpha: float = 1.0) -> dict:
    preds = loo_ridge_predictions(rows, features=features, alpha=alpha)
    y = np.asarray([row["structural_degradation"] for row in rows], dtype=np.float64)
    rho, p = stats.spearmanr(preds, y) if len(rows) >= 3 else (float("nan"), float("nan"))
    rmse = float(np.sqrt(np.mean((preds - y) ** 2))) if len(rows) else float("nan")
    return {
        "features": features,
        "alpha": float(alpha),
        "loo_spearman": {"rho": float(rho), "p": float(p), "n": len(rows)},
        "loo_rmse": rmse,
    }


def analyze_model_pair(*, model_key: str, sn_json: str, scan_json: str) -> dict:
    with open(sn_json) as f:
        sn_payload = json.load(f)
    with open(scan_json) as f:
        scan_payload = json.load(f)
    rows = aggregate_layer_rows(sn_payload, scan_payload, model_key=model_key)
    corr = predictor_correlations(rows)
    y = [row["structural_degradation"] for row in rows]
    sn_corr_ci = None
    if len(rows) >= 3 and len({row["sn_diff"] for row in rows}) >= 2 and len(set(y)) >= 2:
        sn_corr_ci = bootstrap_spearman_ci(
            [row["sn_diff"] for row in rows],
            y,
            n_boot=500,
            seed=211,
        ).to_dict()
    return {
        "model_key": model_key,
        "sn_json": sn_json,
        "scan_json": scan_json,
        "rows": rows,
        "summary": {
            "n_rows": len(rows),
            "predictor_correlations": corr,
            "sn_bootstrap_spearman": sn_corr_ci,
            "ridge_sn_kv_layer": regression_summary(
                rows,
                features=["sn_diff", "kv_sensitivity", "layer_frac"],
                alpha=1.0,
            ),
            "ridge_kv_layer": regression_summary(
                rows,
                features=["kv_sensitivity", "layer_frac"],
                alpha=1.0,
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", nargs="+", required=True, help="model:sn_json:scan_json")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    reports = []
    for spec in args.pairs:
        model_key, sn_json, scan_json = spec.split(":", 2)
        reports.append(analyze_model_pair(model_key=model_key, sn_json=sn_json, scan_json=scan_json))
    pooled_rows = [row for report in reports for row in report["rows"]]
    result = {
        "experiment": "E4_predictor_analysis",
        "model_reports": reports,
        "pooled_summary": {
            "n_rows": len(pooled_rows),
            "predictor_correlations": predictor_correlations(pooled_rows),
            "ridge_sn_kv_layer": regression_summary(
                pooled_rows,
                features=["sn_diff", "kv_sensitivity", "layer_frac"],
                alpha=1.0,
            ) if pooled_rows else None,
            "ridge_kv_layer": regression_summary(
                pooled_rows,
                features=["kv_sensitivity", "layer_frac"],
                alpha=1.0,
            ) if pooled_rows else None,
        },
    }
    if args.output:
        output = Path(args.output)
        os.makedirs(output.parent or ".", exist_ok=True)
        with output.open("w") as f:
            json.dump(result, f, indent=2)
    print(json.dumps(result["pooled_summary"], indent=2))


if __name__ == "__main__":
    main()
