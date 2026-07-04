from experiments.pre_eac.controlled import run_controlled_validation
from experiments.pre_eac.matched_causal import run_matched_causal_validation


def test_e1_quick_reports_auc_and_baseline_comparison():
    result = run_controlled_validation(quick=True, seeds=[11, 12])

    assert result["experiment"] == "E1_controlled_validation"
    assert result["summary"]["sn_recovery_auc"] >= 0.85
    assert result["summary"]["sn_auc_relative_gain"] > 0.20
    assert result["summary"]["success"] is True
    assert "centered_cka" in result["summary"]["baseline_auc"]


def test_e1_default_quick_success_gate_matches_run_script():
    result = run_controlled_validation(quick=True)

    assert result["summary"]["success"] is True


def test_e2_quick_reports_predictive_gap_for_interventions():
    result = run_matched_causal_validation(quick=True, seeds=[5, 6])

    assert result["experiment"] == "E2_matched_causal_validation"
    assert result["summary"]["high_low_degradation_gap"] > 0.0
    assert result["summary"]["sn_degradation_spearman"]["rho"] >= 0.6
    assert result["summary"]["sn_beats_cka_and_gcs"] is True
