from experiments.pre_eac.production import run_production_diagnosis
from experiments.pre_eac.architecture import run_architecture_decision


def test_e3_quick_has_required_model_groups_and_predictive_stat():
    result = run_production_diagnosis(quick=True, seeds=[3])

    assert result["experiment"] == "E3_production_diagnosis"
    assert result["summary"]["n_mha_controls"] >= 2
    assert result["summary"]["n_gqa_models"] >= 3
    assert result["summary"]["sn_degradation_spearman"]["rho"] >= 0.5


def test_e4_quick_sn_guided_decision_beats_random():
    e3 = run_production_diagnosis(quick=True, seeds=[3])
    result = run_architecture_decision(e3_rows=e3["rows"], quick=True, seed=9)

    assert result["experiment"] == "E4_architecture_decision"
    assert result["summary"]["protect_high_mean_degradation"] < result["summary"]["random_mean_degradation"]
    assert result["summary"]["damage_high_mean_degradation"] > result["summary"]["random_mean_degradation"]
    assert result["summary"]["success"] is True
