from experiments.capacity.sanity import run_kv_capacity_sanity


def test_kv_capacity_sanity_recovers_truth_and_rejects_misaligned_sn():
    result = run_kv_capacity_sanity(n_layers=12, seed=19)

    assert result["experiment"] == "KV_capacity_sanity"
    assert result["acceptance_gates"]["overall_cpu_sanity"] is True
    assert result["summary"]["eac_true_need_spearman"]["rho"] >= 0.9
    assert result["summary"]["single_edit_prediction_spearman"]["rho"] >= 0.9
    assert result["summary"]["sn_sym_true_need_spearman"]["rho"] < 0.5
    assert "fair_saving_groups" in result["summary"]["policy_gain_summary"]
    assert result["acceptance_gates"]["policy_saving_fairness_reported"] is True
    assert result["null_controls"]["shuffled_layer_need"]["rho_abs_mean"] < 0.5
