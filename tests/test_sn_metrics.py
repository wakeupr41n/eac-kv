import numpy as np
from scipy import stats

from eac.metrics import (
    bootstrap_spearman_ci,
    energy_match,
    sn_diff_from_deltas,
)
from experiments.pre_eac.metric_sanity import run_alpha_sweep


def test_energy_match_preserves_target_frobenius_norm():
    rng = np.random.default_rng(7)
    reference = rng.normal(size=(4, 8))
    candidate = rng.normal(size=(4, 8)) * 17.0

    matched = energy_match(candidate, reference)

    assert np.isclose(np.linalg.norm(matched), np.linalg.norm(reference), rtol=1e-6)

    zero = energy_match(np.zeros((4, 8)), reference)
    assert np.allclose(zero, 0.0)


def test_sn_diff_keeps_signed_value_and_secondary_ratio():
    result = sn_diff_from_deltas(delta_break=0.42, delta_preserve=0.30, sigma=0.05)

    assert np.isclose(result.sn_diff, 2.4)
    assert np.isclose(result.sn_ratio, 1.4)
    assert np.isclose(result.delta_break, 0.42)
    assert np.isclose(result.delta_preserve, 0.30)


def test_bootstrap_spearman_ci_reports_rank_signal():
    x = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    y = np.array([0.01, 0.1, 0.4, 0.7, 0.9])

    observed = bootstrap_spearman_ci(x, y, n_boot=200, seed=3)

    assert observed.rho > 0.9
    assert observed.ci_low <= observed.rho <= observed.ci_high


def test_e0_alpha_sweep_is_monotonic_and_nulls_are_small():
    result = run_alpha_sweep(
        alphas=[0.0, 0.25, 0.5, 0.75, 1.0],
        seeds=[1, 2, 3],
        n_heads=8,
        n_kv_heads=2,
        head_dim=8,
        sigma=0.05,
    )

    alphas = np.array([row["alpha"] for row in result["alpha_results"]])
    sn_values = np.array([row["sn_diff_mean"] for row in result["alpha_results"]])
    rho, _ = stats.spearmanr(alphas, sn_values)

    assert rho >= 0.85
    assert result["null_controls"]["mha_pseudo_grouping"]["sn_abs_mean"] < 0.10
    assert result["null_controls"]["fake_sharing"]["sn_abs_mean"] < 0.10
