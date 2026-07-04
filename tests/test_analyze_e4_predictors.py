import numpy as np

from experiments.analysis.e4_predictors import (
    aggregate_layer_rows,
    loo_ridge_predictions,
    predictor_correlations,
)


def _sn_payload():
    rows = []
    for layer in range(8):
        for seed in range(2):
            rows.append({
                "layer": layer,
                "n_layers": 8,
                "sn_diff": float(seed + layer * 0.1),
                "kv_sensitivity": float(1.0 + layer),
                "delta_break": float(0.2 + layer),
                "delta_preserve": float(0.1 + layer),
            })
    return {"rows": rows}


def _scan_payload():
    return {
        "rows": [
            {"layer": layer, "mean_degradation": float(2.0 * layer + 0.5)}
            for layer in range(8)
        ]
    }


def test_aggregate_layer_rows_averages_sn_predictors_and_joins_degradation():
    rows = aggregate_layer_rows(_sn_payload(), _scan_payload(), model_key="toy")

    assert len(rows) == 8
    assert rows[3]["model_key"] == "toy"
    assert rows[3]["sn_diff"] == np.mean([0.3, 1.3])
    assert rows[3]["kv_sensitivity"] == 4.0
    assert rows[3]["layer_frac"] == 3 / 7
    assert rows[3]["structural_degradation"] == 6.5


def test_predictor_correlations_reports_rank_signal_per_feature():
    rows = aggregate_layer_rows(_sn_payload(), _scan_payload(), model_key="toy")

    summary = predictor_correlations(rows)

    assert summary["kv_sensitivity"]["rho"] > 0.99
    assert summary["sn_diff"]["rho"] > 0.99
    assert summary["n"] == 8


def test_loo_ridge_predictions_are_cross_validated_and_ranked():
    rows = aggregate_layer_rows(_sn_payload(), _scan_payload(), model_key="toy")
    preds = loo_ridge_predictions(rows, features=["sn_diff", "kv_sensitivity", "layer_frac"], alpha=1e-3)

    assert len(preds) == 8
    assert np.isfinite(preds).all()
    assert np.corrcoef(preds, [row["structural_degradation"] for row in rows])[0, 1] > 0.95
