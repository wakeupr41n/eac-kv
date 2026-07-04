import json
import zipfile

import pytest

from experiments.analysis.kv_capacity import run_analysis
from experiments.analysis.kv_capacity import analyze_policy_gain
from eac.capacity import (
    allocate_capacity_policy,
    compute_layer_need,
    edit_config_for_budget,
    parse_budget_list_for_edit_family,
    unique_edit_configs,
)
from eac.policy import run_kv_capacity_policy
from eac.policy import summarize_policy_rows as summarize_layer_policy_rows
from eac.policy import _texts_for_group
from experiments.capacity.head_policy import allocate_head_capacity_policy
from eac.scan import split_calibration_heldout_texts
from eac.scan import load_texts_from_file
from eac.scan import _append_jsonl
from eac.scan import _load_completed_partial_rows
from eac.scan import _planned_resume_key
from eac.scan import _scan_healing_edits
from eac.scan import layer_baseline_scores
from eac.scan import weight_svd_error
from experiments.capacity.attn_baseline import enrich_scan_payload
from experiments.capacity.attn_baseline import normalized_attention_entropy
from eac.edits import _combine_layer_edits
from eac.edits import _attention_forward_with_kv_edit
from eac.edits import activation_pca_basis
from eac.edits import drop_kv_heads
from eac.edits import fake_quant_kv_states
from eac.edits import install_low_rank_basis
from eac.edits import install_output_affine_healing
from eac.edits import install_output_low_rank_residual_healing
from eac.edits import patched_layerwise_kv_edits
from eac.edits import project_kv_states_to_basis
from eac.edits import token_budget_attention_topk_mask
from eac.edits import token_budget_keep_mask
from experiments.capacity.token_policy import allocate_token_budget_policy
from experiments.capacity.eval_niah_hf import make_niah_examples
from experiments.capacity.eval_niah_hf import run_kv_niah_policy_eval
from experiments.capacity.eval_niah_hf import _score_candidate_decode
from experiments.capacity.eval_niah_hf import _score_candidates_decode
from experiments.capacity.head_eval_longbench import run_kv_head_longbench_policy_eval
from experiments.capacity.head_scan import head_weight_scores
from experiments.capacity.eval_niah_hf import summarize as summarize_niah_policy_rows
from experiments.capacity.eval_niah import _parse_policy_names as parse_capacity_niah_policy_names
from experiments.capacity.eval_niah import summarize_capacity_niah_policy_rows
from experiments.capacity.eval_longbench import run_kv_capacity_longbench_policy_eval
from experiments.capacity.eval_longbench import summarize_capacity_longbench_policy_rows
from experiments.capacity.eval_longbench_hf import summarize as summarize_longbench_policy_rows
from eac.longbench import candidate_answers
from eac.longbench import load_longbench_examples
from eac.longbench import normalize_longbench_row
from experiments.analysis.headwise import build_summary as build_headwise_summary
from experiments.analysis.care_proxy import build_summary as build_care_proxy_summary

import torch
from types import SimpleNamespace


class _FakeMhaAttention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = torch.nn.Linear(8, 8, bias=False)
        self.k_proj = torch.nn.Linear(8, 8, bias=False)
        self.v_proj = torch.nn.Linear(8, 8, bias=False)
        self.out_proj = torch.nn.Linear(8, 8, bias=False)
        self.scaling = 0.5

    def forward(self, hidden_states, attention_mask=None, output_attentions=False):
        return hidden_states, None if not output_attentions else torch.empty(0)


class _FakeFusedQkvAttention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.query_key_value = torch.nn.Linear(8, 24, bias=False)
        self.dense = torch.nn.Linear(8, 8, bias=False)
        self.scaling = 0.5
        self.use_rope = False

    def forward(self, hidden_states, attention_mask=None, output_attentions=False):
        return hidden_states, None if not output_attentions else torch.empty(0)


class _FakeLayerPastFusedQkvAttention(_FakeFusedQkvAttention):
    def forward(self, hidden_states, attention_mask=None, layer_past=None, output_attentions=False):
        return hidden_states, None if not output_attentions else torch.empty(0)


class _FakeFusedQkvBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = _FakeFusedQkvAttention()


class _FakeFusedQkvModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gpt_neox = SimpleNamespace(layers=[_FakeFusedQkvBlock()])


def test_drop_kv_heads_zeroes_only_selected_heads():
    states = torch.ones(2, 4, 3, 5)

    edited = drop_kv_heads(states, head_indices=[1, 3])

    assert torch.all(edited[:, 0] == 1)
    assert torch.all(edited[:, 1] == 0)
    assert torch.all(edited[:, 2] == 1)
    assert torch.all(edited[:, 3] == 0)
    assert torch.all(states == 1)


def test_kv_edit_forward_supports_no_rope_mha_out_proj():
    attn = _FakeMhaAttention()
    info = SimpleNamespace(n_heads=2, n_kv_heads=2, head_dim=4)
    original = _attention_forward_with_kv_edit(
        attn,
        info,
        factor=1,
        edit_mode="drop_heads",
        edit_target="kv",
        rank=None,
        head_indices=[1],
    )

    hidden = torch.randn(2, 3, 8)
    out, weights, cache = attn(hidden)

    assert out.shape == hidden.shape
    assert weights is None
    assert cache is None
    attn.forward = original


def test_activation_pca_basis_projects_fixed_kv_feature_space():
    matrix = torch.tensor([
        [3.0, 0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
    ])
    basis = activation_pca_basis(matrix, center=False)[:, :1]
    states = torch.zeros(1, 2, 3, 2)
    states[:, 0, :, 0] = torch.tensor([[3.0, 2.0, 1.0]])
    states[:, 1, :, 1] = torch.tensor([[5.0, 5.0, 5.0]])

    projected = project_kv_states_to_basis(states, basis=basis)

    assert projected.shape == states.shape
    assert torch.allclose(projected[:, 0, :, 0], states[:, 0, :, 0], atol=1e-5)
    assert torch.allclose(projected[:, 1, :, 1], torch.zeros_like(projected[:, 1, :, 1]), atol=1e-5)


def test_project_kv_states_to_basis_can_restore_calibration_mean():
    states = torch.zeros(1, 1, 3, 2)
    states[:, 0, :, 0] = torch.tensor([[10.0, 11.0, 12.0]])
    states[:, 0, :, 1] = torch.tensor([[5.0, 5.0, 5.0]])
    basis = torch.tensor([[1.0], [0.0]])
    mean = torch.tensor([10.0, 5.0])

    projected = project_kv_states_to_basis(states, basis=basis, mean=mean)

    assert projected.shape == states.shape
    assert torch.allclose(projected[:, 0, :, 0], states[:, 0, :, 0], atol=1e-5)
    assert torch.allclose(projected[:, 0, :, 1], torch.full_like(projected[:, 0, :, 1], 5.0), atol=1e-5)


def test_low_rank_forward_uses_installed_activation_pca_basis():
    attn = _FakeMhaAttention()
    info = SimpleNamespace(n_heads=2, n_kv_heads=2, head_dim=4)
    install_low_rank_basis(attn, which="k", basis=torch.eye(8), source="activation_pca")
    install_low_rank_basis(attn, which="v", basis=torch.eye(8), source="activation_pca")

    original = _attention_forward_with_kv_edit(
        attn,
        info,
        factor=1,
        edit_mode="low_rank",
        edit_target="kv",
        rank=4,
        rank_basis_source="activation_pca",
    )

    hidden = torch.randn(2, 3, 8)
    out, weights, cache = attn(hidden)

    assert out.shape == hidden.shape
    assert weights is None
    assert cache is None
    attn.forward = original


def test_rank_convert_forward_uses_installed_activation_pca_basis():
    attn = _FakeMhaAttention()
    info = SimpleNamespace(n_heads=2, n_kv_heads=2, head_dim=4)
    install_low_rank_basis(attn, which="k", basis=torch.eye(8), source="activation_pca")
    install_low_rank_basis(attn, which="v", basis=torch.eye(8), source="activation_pca")

    original = _attention_forward_with_kv_edit(
        attn,
        info,
        factor=1,
        edit_mode="rank_convert",
        edit_target="kv",
        rank=4,
        rank_basis_source="activation_pca",
    )

    hidden = torch.randn(2, 3, 8)
    out, weights, cache = attn(hidden)

    assert out.shape == hidden.shape
    assert weights is None
    assert cache is None
    attn.forward = original


def test_rank_convert_forward_uses_mean_restored_activation_pca_basis():
    attn = _FakeMhaAttention()
    info = SimpleNamespace(n_heads=2, n_kv_heads=2, head_dim=4)
    install_low_rank_basis(attn, which="k", basis=torch.eye(8), source="activation_pca_mean", mean=torch.ones(8))
    install_low_rank_basis(attn, which="v", basis=torch.eye(8), source="activation_pca_mean", mean=torch.ones(8))

    original = _attention_forward_with_kv_edit(
        attn,
        info,
        factor=1,
        edit_mode="rank_convert",
        edit_target="kv",
        rank=4,
        rank_basis_source="activation_pca_mean",
    )

    hidden = torch.randn(2, 3, 8)
    out, weights, cache = attn(hidden)

    assert out.shape == hidden.shape
    assert weights is None
    assert cache is None
    attn.forward = original


def test_rank_convert_policy_patch_defaults_missing_basis_source():
    model = _FakeFusedQkvModel()
    info = SimpleNamespace(n_heads=2, n_kv_heads=2, head_dim=4, attn_path="gpt_neox.layers")
    attn = model.gpt_neox.layers[0].attention
    install_low_rank_basis(attn, which="k", basis=torch.eye(8), source="activation_pca")
    install_low_rank_basis(attn, which="v", basis=torch.eye(8), source="activation_pca")

    edits = [{
        "layer": 0,
        "edit_mode": "rank_convert",
        "rank": 4,
        "factor": 1,
        "rank_basis_source": None,
    }]
    with patched_layerwise_kv_edits(model, info, edits, rank_basis_source="activation_pca"):
        out, weights, cache = attn(torch.randn(2, 3, 8))

    assert out.shape == (2, 3, 8)
    assert weights is None
    assert cache is None


def test_output_affine_healing_is_applied_for_matching_edit_key():
    model = _FakeFusedQkvModel()
    info = SimpleNamespace(n_heads=2, n_kv_heads=2, head_dim=4, attn_path="gpt_neox.layers")
    attn = model.gpt_neox.layers[0].attention
    install_output_affine_healing(
        attn,
        scale=torch.zeros(8),
        bias=torch.full((8,), 2.5),
        source="diagonal_affine",
        edit_mode="drop_heads",
        edit_target="kv",
        rank=None,
        rank_basis_source="weight_svd",
        factor=1,
        head_indices=[0],
    )

    edits = [{"layer": 0, "edit_mode": "drop_heads", "head_indices": [0], "factor": 1}]
    with patched_layerwise_kv_edits(model, info, edits, output_healing="diagonal_affine"):
        out, weights, cache = attn(torch.randn(2, 3, 8))

    assert torch.allclose(out, torch.full_like(out, 2.5))
    assert weights is None
    assert cache is None


def test_output_low_rank_residual_healing_is_applied_for_matching_edit_key():
    model = _FakeFusedQkvModel()
    info = SimpleNamespace(n_heads=2, n_kv_heads=2, head_dim=4, attn_path="gpt_neox.layers")
    attn = model.gpt_neox.layers[0].attention
    install_output_low_rank_residual_healing(
        attn,
        projection=torch.zeros(8, 1),
        residual_weight=torch.zeros(1, 8),
        bias=torch.full((8,), 1.75),
        source="low_rank_residual",
        edit_mode="drop_heads",
        edit_target="kv",
        rank=None,
        rank_basis_source="weight_svd",
        factor=1,
        head_indices=[0],
    )

    edits = [{"layer": 0, "edit_mode": "drop_heads", "head_indices": [0], "factor": 1}]
    hidden = torch.randn(2, 3, 8)
    with patched_layerwise_kv_edits(model, info, edits, output_healing="none"):
        unhealed, _, _ = attn(hidden)
    with patched_layerwise_kv_edits(model, info, edits, output_healing="low_rank_residual"):
        healed, weights, cache = attn(hidden)

    assert torch.allclose(healed, unhealed + 1.75, atol=1e-5)
    assert weights is None
    assert cache is None


def test_output_low_rank_residual_healing_ignores_nonmatching_edit_key():
    model = _FakeFusedQkvModel()
    info = SimpleNamespace(n_heads=2, n_kv_heads=2, head_dim=4, attn_path="gpt_neox.layers")
    attn = model.gpt_neox.layers[0].attention
    install_output_low_rank_residual_healing(
        attn,
        projection=torch.zeros(8, 1),
        residual_weight=torch.zeros(1, 8),
        bias=torch.full((8,), 1.75),
        source="low_rank_residual",
        edit_mode="drop_heads",
        edit_target="kv",
        rank=None,
        rank_basis_source="weight_svd",
        factor=1,
        head_indices=[0],
    )

    edits = [{"layer": 0, "edit_mode": "drop_heads", "head_indices": [1], "factor": 1}]
    hidden = torch.randn(2, 3, 8)
    with patched_layerwise_kv_edits(model, info, edits, output_healing="none"):
        unhealed, _, _ = attn(hidden)
    with patched_layerwise_kv_edits(model, info, edits, output_healing="low_rank_residual"):
        healed, _, _ = attn(hidden)

    assert torch.allclose(healed, unhealed, atol=1e-5)


def test_scan_healing_edits_match_rank_configs():
    configs = unique_edit_configs("rank-convert", "1.0,0.5,0.25", n_kv_heads=2, head_dim=4)

    edits = _scan_healing_edits(selected_layers=[0, 2], configs=configs, rank_basis_source="activation_pca")

    assert len(edits) == 4
    assert {edit["layer"] for edit in edits} == {0, 2}
    assert {edit["edit_mode"] for edit in edits} == {"rank_convert"}
    assert {edit["rank_basis_source"] for edit in edits} == {"activation_pca"}
    assert sorted({edit["rank"] for edit in edits}) == [2, 4]


def test_kv_edit_forward_supports_fused_qkv_attention():
    attn = _FakeFusedQkvAttention()
    info = SimpleNamespace(n_heads=2, n_kv_heads=2, head_dim=4)
    original = _attention_forward_with_kv_edit(
        attn,
        info,
        factor=1,
        edit_mode="drop_heads",
        edit_target="kv",
        rank=None,
        head_indices=[0],
    )

    hidden = torch.randn(2, 3, 8)
    out, weights, cache = attn(hidden)

    assert out.shape == hidden.shape
    assert weights is None
    assert cache is None
    attn.forward = original


def test_kv_edit_forward_preserves_gpt_neox_two_tuple_contract():
    attn = _FakeLayerPastFusedQkvAttention()
    info = SimpleNamespace(n_heads=2, n_kv_heads=2, head_dim=4)
    original = _attention_forward_with_kv_edit(
        attn,
        info,
        factor=1,
        edit_mode="drop_heads",
        edit_target="kv",
        rank=None,
        head_indices=[0],
    )

    hidden = torch.randn(2, 3, 8)
    result = attn(hidden)

    assert len(result) == 2
    assert result[0].shape == hidden.shape
    attn.forward = original


def test_head_weight_scores_supports_fused_qkv_attention():
    model = _FakeFusedQkvModel()
    info = SimpleNamespace(n_heads=2, n_kv_heads=2, head_dim=4, attn_path="gpt_neox.layers")

    scores = head_weight_scores(model, info, layer=0, head=1)

    assert scores["head_norm"] > 0
    assert scores["k_head_norm"] > 0
    assert scores["v_head_norm"] > 0


def test_layer_baseline_scores_supports_fused_qkv_attention():
    model = _FakeFusedQkvModel()
    info = SimpleNamespace(n_heads=2, n_kv_heads=2, head_dim=4, attn_path="gpt_neox.layers")
    clean_reps = torch.randn(3, 1, 8).numpy()

    scores = layer_baseline_scores(
        model,
        info,
        clean_reps,
        layer=0,
        rank=4,
        sn_by_layer={},
        include_svd_baseline=True,
    )

    assert scores["head_norm"] > 0
    assert scores["svd_error"] is not None
    assert scores["svd_error"] >= 0


def test_weight_svd_error_supports_fused_qkv_attention():
    attn = _FakeFusedQkvAttention()
    info = SimpleNamespace(n_heads=2, n_kv_heads=2, head_dim=4)

    error = weight_svd_error(attn, rank=2, info=info)

    assert error >= 0


def test_combine_layer_edits_merges_same_layer_head_drops():
    edits = [
        {"layer": 2, "head_or_group": "kv_head_3", "edit_mode": "drop_heads", "saved_kv_bytes": 10.0, "saved_fraction": 0.125},
        {"layer": 2, "head_or_group": "kv_head_1", "edit_mode": "drop_heads", "saved_kv_bytes": 10.0, "saved_fraction": 0.125},
        {"layer": 4, "head_indices": [0], "edit_mode": "drop_heads", "saved_kv_bytes": 10.0, "saved_fraction": 0.125},
    ]

    combined = _combine_layer_edits(edits)

    by_layer = {row["layer"]: row for row in combined}
    assert by_layer[2]["head_indices"] == [1, 3]
    assert by_layer[2]["saved_kv_bytes"] == pytest.approx(20.0)
    assert by_layer[2]["saved_fraction"] == pytest.approx(0.25)
    assert by_layer[4]["head_indices"] == [0]


def test_token_budget_keep_mask_keeps_sink_and_recent_visible_tokens():
    mask = token_budget_keep_mask(
        q_len=4,
        key_len=4,
        n_kv_heads=1,
        head_token_budgets={0: 0.5},
        sink_tokens=1,
        device=torch.device("cpu"),
    )

    assert mask.shape == (1, 1, 4, 4)
    assert mask[0, 0].tolist() == [
        [True, False, False, False],
        [True, True, False, False],
        [True, False, True, False],
        [True, False, False, True],
    ]


def test_token_budget_attention_topk_mask_keeps_sink_and_high_score_tokens():
    scores = torch.tensor([[[[0.0, 0.1, 4.0, 2.0]]]])

    mask = token_budget_attention_topk_mask(
        scores,
        n_kv_heads=1,
        group_size=1,
        head_token_budgets={0: 0.5},
        sink_tokens=1,
    )

    assert mask.tolist() == [[[[True, False, True, False]]]]


def test_combine_layer_edits_merges_token_budgets_by_head():
    edits = [
        {"layer": 1, "head_or_group": "kv_head_0", "edit_mode": "token_budget", "retained_fraction": 0.5, "saved_kv_bytes": 5.0, "saved_fraction": 0.125},
        {"layer": 1, "head_or_group": "kv_head_2", "edit_mode": "token_budget", "retained_fraction": 0.25, "saved_kv_bytes": 7.5, "saved_fraction": 0.1875, "token_budget_selector": "attention_topk"},
    ]

    combined = _combine_layer_edits(edits)

    assert len(combined) == 1
    assert combined[0]["head_token_budgets"] == {0: 0.5, 2: 0.25}
    assert combined[0]["saved_kv_bytes"] == pytest.approx(12.5)
    assert combined[0]["token_budget_selector"] == "attention_topk"


def _scan_rows():
    rows = []
    for layer, base_cost, sn in [(0, 0.01, 10.0), (1, 0.08, 1.0), (2, 0.04, 4.0)]:
        for saved, multiplier in [(0.5, 1.0), (0.75, 2.2)]:
            rows.append({
                "metric_name": "eac_head_share",
                "edit_family": "head-share",
                "model_key": "qwen05",
                "model_id": "fake/model",
                "dataset": "toy",
                "layer": layer,
                "head_or_group": "layer",
                "budget": 1.0 - saved,
                "actual_budget": 1.0 - saved,
                "saved_fraction": saved,
                "base_kv_bytes": 100.0,
                "saved_kv_bytes": 100.0 * saved,
                "local_kl": base_cost * multiplier * 0.5,
                "local_nll_delta": base_cost * multiplier,
                "full_edit_nll_delta": base_cost * multiplier,
                "sn_sym": sn,
                "attention_entropy": base_cost,
                "svd_error": base_cost,
                "activation_covariance": base_cost,
                "sota_heuristic_score": base_cost,
                "head_norm": 1.0,
                "edit_mode": "reuse",
                "factor": 2,
                "rank": None,
            })
    return rows


def test_edit_config_quantizes_budget_by_family():
    head = edit_config_for_budget("head-share", 0.5, n_kv_heads=4, head_dim=8)
    rank = edit_config_for_budget("rank-compress", 0.5, n_kv_heads=4, head_dim=8)
    convert = edit_config_for_budget("rank-convert", 0.5, n_kv_heads=4, head_dim=8)
    depth = edit_config_for_budget("depth-reuse", 0.5, n_kv_heads=4, head_dim=8)
    precision = edit_config_for_budget("precision-quant", 0.5, n_kv_heads=4, head_dim=8)

    assert head.edit_mode == "reuse"
    assert head.factor == 2
    assert head.saved_fraction == pytest.approx(0.5)
    assert rank.edit_mode == "low_rank"
    assert rank.rank == 16
    assert rank.saved_fraction == pytest.approx(0.5)
    assert convert.edit_mode == "rank_convert"
    assert convert.rank == 16
    assert convert.saved_fraction == pytest.approx(0.5)
    assert depth.edit_mode == "prev_layer"
    assert depth.saved_fraction == pytest.approx(1.0)
    assert precision.edit_mode == "fake_quant"
    assert precision.quant_bits == 8
    assert precision.saved_fraction == pytest.approx(0.5)


def test_fake_quant_kv_states_preserves_shape_and_bounds():
    states = torch.tensor([[[[-1.2, -0.2, 0.2, 1.2]]]], dtype=torch.float32)

    edited = fake_quant_kv_states(states, quant_bits=2)
    identity = fake_quant_kv_states(states, quant_bits=16)

    assert edited.shape == states.shape
    assert edited.dtype == states.dtype
    assert identity is states
    assert edited.abs().max().item() <= states.abs().max().item() + 1e-6


def test_unique_edit_configs_deduplicates_unreachable_head_share_budgets():
    configs = unique_edit_configs("head-share", "1.0,0.75,0.5,0.25", n_kv_heads=2, head_dim=8)

    assert [(cfg.factor, cfg.actual_budget) for cfg in configs] == [(1, 1.0), (2, 0.5)]


def test_unique_edit_configs_supports_rank_convert_family():
    configs = unique_edit_configs("rank-convert", "1.0,0.5,0.25", n_kv_heads=2, head_dim=8)

    assert [cfg.edit_mode for cfg in configs] == ["rank_convert", "rank_convert", "rank_convert"]
    assert [cfg.rank for cfg in configs] == [16, 8, 4]
    assert [cfg.actual_budget for cfg in configs] == pytest.approx([1.0, 0.5, 0.25])


def test_depth_reuse_allows_zero_retained_budget_only_for_depth_reuse():
    assert parse_budget_list_for_edit_family("depth-reuse", "1.0,0.0") == [1.0, 0.0]
    with pytest.raises(ValueError, match="head-share"):
        parse_budget_list_for_edit_family("head-share", "1.0,0.0")


def test_compute_layer_need_reports_auc_per_layer():
    needs = compute_layer_need(_scan_rows())

    by_layer = {row["layer"]: row for row in needs}

    assert set(by_layer) == {0, 1, 2}
    assert by_layer[1]["kv_need_auc"] > by_layer[2]["kv_need_auc"] > by_layer[0]["kv_need_auc"]
    assert all(row["metric_name"] == "eac_head_share" for row in needs)


def test_eac_allocation_uses_lowest_marginal_damage_not_sn_rank():
    rows = _scan_rows()

    eac = allocate_capacity_policy(rows, target_saving=1.0 / 3.0, policy="eac", seed=3)
    sn = allocate_capacity_policy(rows, target_saving=1.0 / 3.0, policy="sn", seed=3)

    assert [row["layer"] for row in eac["allocation_rows"]] == [0, 2]
    assert [row["layer"] for row in sn["allocation_rows"]] == [1, 2]
    assert eac["predicted_local_nll_delta_sum"] < sn["predicted_local_nll_delta_sum"]


def test_eac_knapsack_finds_global_budget_combo_when_greedy_overshoots():
    rows = []
    for layer, costs in [(0, {0.5: 0.01, 0.75: 0.025}), (1, {0.5: 0.02, 0.75: 0.20})]:
        for saved, cost in costs.items():
            rows.append({
                "metric_name": "eac_rank_compress",
                "edit_family": "rank-compress",
                "model_key": "qwen05",
                "model_id": "fake/model",
                "dataset": "toy",
                "layer": layer,
                "head_or_group": "layer",
                "budget": 1.0 - saved,
                "actual_budget": 1.0 - saved,
                "saved_fraction": saved,
                "base_kv_bytes": 100.0,
                "saved_kv_bytes": 100.0 * saved,
                "local_kl": cost,
                "local_nll_delta": cost,
                "full_edit_nll_delta": cost,
                "sn_sym": cost,
                "attention_entropy": cost,
                "svd_error": cost,
                "activation_covariance": cost,
                "activation_effective_rank": cost,
                "sota_heuristic_score": cost,
                "edit_mode": "low_rank",
                "factor": 1,
                "rank": 1,
            })

    greedy = allocate_capacity_policy(rows, target_saving=0.75 / 2.0, policy="eac")
    knapsack = allocate_capacity_policy(rows, target_saving=0.75 / 2.0, policy="eac_knapsack")

    assert [row["layer"] for row in greedy["allocation_rows"]] == [0, 1]
    assert greedy["achieved_saving_fraction"] == pytest.approx(0.5)
    assert [row["layer"] for row in knapsack["allocation_rows"]] == [0]
    assert [row["saved_fraction"] for row in knapsack["allocation_rows"]] == pytest.approx([0.75])
    assert knapsack["achieved_saving_fraction"] == pytest.approx(0.375)
    assert knapsack["predicted_local_nll_delta_sum"] < greedy["predicted_local_nll_delta_sum"]


def test_static_sota_adjacent_policies_follow_layer_priors():
    rows = _scan_rows()

    pyramid = allocate_capacity_policy(rows, target_saving=1.0 / 3.0, policy="pyramid", seed=3)
    yoco = allocate_capacity_policy(rows, target_saving=1.0 / 3.0, policy="yoco_static", seed=3)

    assert [row["layer"] for row in pyramid["allocation_rows"]] == [1, 2]
    assert [row["saved_fraction"] for row in pyramid["allocation_rows"]] == pytest.approx([0.5, 0.75])
    assert [row["layer"] for row in yoco["allocation_rows"]] == [1, 2]
    assert pyramid["allocation_policy"] == "pyramid"
    assert yoco["allocation_policy"] == "yoco_static"


def test_proxy_greedy_allocates_budget_incrementally():
    rows = []
    for layer, first_score, second_score in [(0, 0.001, 0.04), (1, 0.015, 0.05), (2, 0.02, 0.06)]:
        for saved, score in [(0.5, first_score), (0.75, second_score)]:
            rows.append({
                "metric_name": "eac_rank_compress",
                "edit_family": "rank-compress",
                "model_key": "qwen05",
                "model_id": "fake/model",
                "dataset": "toy",
                "layer": layer,
                "head_or_group": "layer",
                "budget": 1.0 - saved,
                "actual_budget": 1.0 - saved,
                "saved_fraction": saved,
                "base_kv_bytes": 100.0,
                "saved_kv_bytes": 100.0 * saved,
                "local_kl": 0.0,
                "local_nll_delta": 0.0,
                "full_edit_nll_delta": 0.0,
                "sn_sym": score,
                "attention_entropy": score,
                "svd_error": score,
                "activation_covariance": score,
                "activation_effective_rank": score,
                "sota_heuristic_score": score,
                "edit_mode": "low_rank",
                "factor": 1,
                "rank": 1,
            })

    layer_order = allocate_capacity_policy(rows, target_saving=0.25, policy="sota_heuristic")
    greedy = allocate_capacity_policy(rows, target_saving=0.25, policy="sota_greedy")

    assert [row["layer"] for row in layer_order["allocation_rows"]] == [0]
    assert [row["saved_fraction"] for row in layer_order["allocation_rows"]] == pytest.approx([0.75])
    assert [row["layer"] for row in greedy["allocation_rows"]] == [0, 1]
    assert [row["saved_fraction"] for row in greedy["allocation_rows"]] == pytest.approx([0.5, 0.5])
    assert greedy["allocation_policy"] == "sota_greedy"


def test_effective_rank_policy_is_supported():
    rows = _scan_rows()
    for row in rows:
        row["activation_effective_rank"] = row["activation_covariance"]

    policy = allocate_capacity_policy(rows, target_saving=1.0 / 3.0, policy="effective_rank_greedy")

    assert policy["allocation_policy"] == "effective_rank_greedy"
    assert policy["allocation_rows"]


def test_head_capacity_policy_defaults_to_local_kl_endpoint():
    rows = []
    for head, local_nll, local_kl in [(0, 0.0, 0.3), (1, 1.0, 0.1)]:
        rows.append({
            "metric_name": "eac_head_drop",
            "edit_family": "head-drop",
            "model_key": "qwen05",
            "model_id": "fake/model",
            "dataset": "toy",
            "layer": 0,
            "head_or_group": f"kv_head_{head}",
            "kv_head": head,
            "n_kv_heads": 2,
            "saved_kv_bytes": 10.0,
            "local_nll_delta": local_nll,
            "local_kl": local_kl,
            "edit_mode": "drop_heads",
        })

    policy = allocate_head_capacity_policy(rows, target_saving=0.5, policy="eac")

    assert policy["allocation_endpoint"] == "local_kl"
    assert [(row["layer"], row["kv_head"]) for row in policy["allocation_rows"]] == [(0, 1)]


def test_headwise_summary_averages_random_seeds_before_baseline_selection(tmp_path):
    def row(policy, delta, seed=42):
        return {
            "model_key": "toy",
            "model_id": "toy/model",
            "model": "ToyModel",
            "dataset": "toy_head",
            "edit_family": "head-drop",
            "allocation_endpoint": "local_kl",
            "allocation_policy": policy,
            "policy_seed": seed,
            "target_saving_fraction": 0.25,
            "achieved_saving_fraction": 0.25,
            "full_edit_nll_delta": delta,
            "allocation_rows": [{"max_length": 128, "n_examples": 4, "n_heads": 4, "n_kv_heads": 4}],
        }

    policy_path = tmp_path / "toy_policy_4held.json"
    policy_path.write_text(json.dumps({
        "source_scan_jsons": ["toy_scan_8cal_4held_128.json"],
        "policy_rows": [
            row("eac", 0.4),
            row("uniform", 0.6),
            row("random", 0.1, seed=1),
            row("random", 0.9, seed=2),
        ],
    }))

    summary = build_headwise_summary([str(policy_path)])
    result = summary["rows"][0]

    assert result["best_baseline"] == "random"
    assert result["best_baseline_delta"] == pytest.approx(0.5)
    assert result["relative_gain"] == pytest.approx(0.2)
    assert result["eac_wins_group"] is True


def test_care_proxy_summary_reports_activation_pca_rank_runs(tmp_path):
    def row(policy, delta, seed=42):
        return {
            "model_key": "toy",
            "model_id": "toy/model",
            "model": "ToyRankModel",
            "dataset": "toy_rank",
            "edit_family": "rank-compress",
            "allocation_endpoint": "local_kl",
            "allocation_policy": policy,
            "policy_seed": seed,
            "target_saving_fraction": 0.4,
            "achieved_saving_fraction": 0.4,
            "full_edit_nll_delta": delta,
            "allocation_rows": [{
                "max_length": 512,
                "n_examples": 4,
                "rank_basis_source": "activation_pca",
            }],
        }

    policy_path = tmp_path / "toy_rank_policy_8held_512_localkl.json"
    policy_path.write_text(json.dumps({
        "source_scan_jsons": ["toy_rank_scan_16cal_8held_512.json"],
        "policy_rows": [
            row("eac", 0.2),
            row("uniform", 0.6),
            row("random", 0.1, seed=1),
            row("random", 0.9, seed=2),
        ],
    }))

    summary = build_care_proxy_summary([str(policy_path)])
    result = summary["rows"][0]
    model_seq = summary["aggregate"]["by_model_seq"][0]

    assert result["rank_basis_sources"] == ["activation_pca"]
    assert result["best_baseline"] == "random"
    assert result["best_baseline_delta"] == pytest.approx(0.5)
    assert result["relative_gain"] == pytest.approx(0.6)
    assert result["seq_len"] == 512
    assert result["calibration_examples"] == 16
    assert result["heldout_examples"] == 8
    assert model_seq["eac_wins"] == 1
    assert model_seq["mean_relative_gain"] == pytest.approx(0.6)


def test_token_budget_policy_uses_lowest_kl_marginal_budget():
    rows = []
    for head, costs in [(0, {0.5: 0.4, 0.25: 0.8}), (1, {0.5: 0.05, 0.25: 0.7})]:
        for retained, kl in costs.items():
            rows.append({
                "metric_name": "eac_token_budget",
                "edit_family": "token-budget",
                "model_key": "qwen05",
                "model_id": "fake/model",
                "dataset": "toy",
                "layer": 0,
                "head_or_group": f"kv_head_{head}",
                "kv_head": head,
                "n_kv_heads": 2,
                "unit_kv_bytes": 100.0,
                "saved_kv_bytes": 100.0 * (1.0 - retained),
                "retained_fraction": retained,
                "actual_budget": retained,
                "local_nll_delta": kl,
                "local_kl": kl,
                "edit_mode": "token_budget",
            })

    policy = allocate_token_budget_policy(rows, target_saving=0.25, policy="eac")

    assert policy["allocation_endpoint"] == "local_kl"
    assert [(row["layer"], row["kv_head"], row["retained_fraction"]) for row in policy["allocation_rows"]] == [(0, 1, 0.5)]


def test_make_niah_examples_contains_answer_key():
    examples = make_niah_examples(n_examples=3, context_tokens=64, seed=7, n_distractors=2)

    assert len(examples) == 3
    for example in examples:
        assert example["key"] in example["prompt"]
        assert example["answer"].strip() == example["key"]
        assert "Question: What is the only valid pass key from the TARGET NEEDLE?" in example["prompt"]
        assert all(decoy in example["prompt"] for decoy in example["decoy_keys"])


def test_make_niah_examples_builds_multiple_choice_prompt():
    examples = make_niah_examples(n_examples=4, context_tokens=64, seed=11, n_distractors=3)

    for example in examples:
        labels = [choice["label"] for choice in example["choices"]]
        keys = [choice["key"] for choice in example["choices"]]
        correct = [choice for choice in example["choices"] if choice["is_correct"]]

        assert len(example["choices"]) == 4
        assert labels == ["A", "B", "C", "D"]
        assert len(set(keys)) == len(keys)
        assert len(correct) == 1
        assert correct[0]["key"] == example["key"]
        assert example["correct_label"] == correct[0]["label"]
        assert "Options:" in example["choice_prompt"]
        assert "Answer with only the option letter." in example["choice_prompt"]
        assert all(f"{choice['label']}) {choice['key']}" in example["choice_prompt"] for choice in example["choices"])


def test_make_niah_examples_supports_longer_keys():
    examples = make_niah_examples(n_examples=2, context_tokens=64, seed=5, key_digits=10)

    assert all(len(example["key"]) == 10 for example in examples)
    assert all(example["key_digits"] == 10 for example in examples)


def test_niah_policy_rejects_scan_model_mismatch(tmp_path):
    scan = {
        "rows": [{
            "model_key": "qwen17",
            "edit_family": "token-budget",
            "layer": 24,
            "kv_head": 0,
            "retained_fraction": 0.5,
            "saved_kv_bytes": 1.0,
            "local_kl": 0.1,
            "edit_mode": "token_budget",
        }]
    }
    scan_path = tmp_path / "scan.json"
    scan_path.write_text(json.dumps(scan))

    with pytest.raises(ValueError, match="scan rows are for model_key"):
        run_kv_niah_policy_eval(scan_jsons=[str(scan_path)], model_key="qwen05", n_examples=1)


def test_head_longbench_policy_rejects_scan_model_mismatch(tmp_path):
    scan = {
        "rows": [{
            "model_key": "qwen17",
            "edit_family": "head-drop",
            "layer": 2,
            "kv_head": 0,
            "n_kv_heads": 2,
            "saved_kv_bytes": 1.0,
            "local_kl": 0.1,
            "local_nll_delta": 0.2,
            "edit_mode": "drop_heads",
        }]
    }
    scan_path = tmp_path / "head_scan.json"
    scan_path.write_text(json.dumps(scan))

    with pytest.raises(ValueError, match="scan rows are for model_key"):
        run_kv_head_longbench_policy_eval(scan_jsons=[str(scan_path)], model_key="qwen05", max_examples=1)


def test_niah_summary_uses_endpoint_delta_for_margin_modes():
    rows = [
        {"target_saving_fraction": 0.25, "allocation_policy": "eac", "endpoint_delta": 0.1, "margin_delta": 0.1},
        {"target_saving_fraction": 0.25, "allocation_policy": "uniform", "endpoint_delta": 0.2, "margin_delta": 0.2},
        {"target_saving_fraction": 0.4, "allocation_policy": "eac", "endpoint_delta": 0.3, "margin_delta": 0.3},
        {"target_saving_fraction": 0.4, "allocation_policy": "uniform", "endpoint_delta": 0.25, "margin_delta": 0.25},
    ]

    summary = summarize_niah_policy_rows(rows)

    assert summary["n_comparison_groups"] == 2
    assert summary["eac_group_wins"] == 1
    assert summary["mean_endpoint_delta"] == pytest.approx(0.2125)
    assert summary["mean_margin_delta"] == pytest.approx(0.2125)


def test_longbench_row_normalization_handles_stringified_answers():
    row = {
        "context": "Long document body.",
        "input": "Which option is correct?",
        "answers": '["Paris"]',
        "all_classes": ["London", "Paris", "Rome"],
    }

    example = normalize_longbench_row(row, task="toy")

    assert example["prompt"].endswith("Answer:")
    assert example["answer"] == "Paris"
    assert example["answers"] == ["Paris"]
    assert example["all_classes"] == ["London", "Paris", "Rome"]


def test_longbench_candidate_answers_prefers_classes():
    example = {"answer": "B", "answers": ["B"], "all_classes": ["A", "B", "C"]}

    candidates, correct_index = candidate_answers(example, [example], n_decoys=2, seed=3)

    assert candidates == ["A", "B", "C"]
    assert correct_index == 1


def test_longbench_loader_rejects_placeholder_error_file(tmp_path):
    bad_file = tmp_path / "qasper.jsonl"
    bad_file.write_text("Entry not found")

    with pytest.raises(ValueError, match="too small to be valid"):
        load_longbench_examples(task="qasper", data_file=str(bad_file), max_examples=1)


def test_longbench_loader_reads_task_from_zip(tmp_path):
    zip_path = tmp_path / "data.zip"
    row = {
        "context": "A long document.",
        "input": "What is the answer?",
        "answers": ["forty two"],
    }
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("data/qasper.jsonl", json.dumps(row) + "\n")

    examples = load_longbench_examples(task="qasper", data_file=str(zip_path), max_examples=1)

    assert len(examples) == 1
    assert examples[0]["answer"] == "forty two"
    assert examples[0]["prompt"].startswith("A long document.")


def test_longbench_summary_uses_endpoint_delta_and_random_mean():
    rows = [
        {"target_saving_fraction": 0.25, "allocation_policy": "eac", "endpoint_delta": 0.1},
        {"target_saving_fraction": 0.25, "allocation_policy": "uniform", "endpoint_delta": 0.2},
        {"target_saving_fraction": 0.25, "allocation_policy": "random", "endpoint_delta": 0.3},
        {"target_saving_fraction": 0.25, "allocation_policy": "random", "endpoint_delta": 0.1},
        {"target_saving_fraction": 0.4, "allocation_policy": "eac", "endpoint_delta": 0.3},
        {"target_saving_fraction": 0.4, "allocation_policy": "uniform", "endpoint_delta": 0.25},
    ]

    summary = summarize_longbench_policy_rows(rows)

    assert summary["n_comparison_groups"] == 2
    assert summary["eac_group_wins"] == 1
    assert summary["mean_endpoint_delta"] == pytest.approx(0.20833333333333334)


def test_depth_reuse_allocation_never_selects_adjacent_layers():
    rows = []
    for layer, cost in [(0, 0.0), (1, 0.01), (2, 0.001), (3, 0.02), (4, 0.003)]:
        rows.append({
            "metric_name": "eac_depth_reuse",
            "edit_family": "depth-reuse",
            "model_key": "qwen05",
            "model_id": "fake/model",
            "dataset": "toy",
            "layer": layer,
            "head_or_group": "layer",
            "budget": 0.0 if layer > 0 else 1.0,
            "actual_budget": 0.0 if layer > 0 else 1.0,
            "saved_fraction": 1.0 if layer > 0 else 0.0,
            "base_kv_bytes": 100.0,
            "saved_kv_bytes": 100.0 if layer > 0 else 0.0,
            "local_kl": cost,
            "local_nll_delta": cost,
            "full_edit_nll_delta": cost,
            "sn_sym": cost,
            "attention_entropy": cost,
            "svd_error": cost,
            "activation_covariance": cost,
            "sota_heuristic_score": cost,
            "edit_mode": "prev_layer" if layer > 0 else "clean_only",
            "factor": 1,
            "rank": None,
        })

    policy = allocate_capacity_policy(rows, target_saving=0.4, policy="eac")
    layers = [row["layer"] for row in policy["allocation_rows"]]

    assert layers == [2, 4]
    assert all(abs(a - b) > 1 for a, b in zip(layers, layers[1:]))


def test_yoco_static_depth_reuse_prefers_non_adjacent_upper_layers():
    rows = []
    for layer in range(8):
        rows.append({
            "metric_name": "eac_depth_reuse",
            "edit_family": "depth-reuse",
            "model_key": "qwen05",
            "model_id": "fake/model",
            "dataset": "toy",
            "layer": layer,
            "head_or_group": "layer",
            "budget": 0.0 if layer > 0 else 1.0,
            "actual_budget": 0.0 if layer > 0 else 1.0,
            "saved_fraction": 1.0 if layer > 0 else 0.0,
            "base_kv_bytes": 100.0,
            "saved_kv_bytes": 100.0 if layer > 0 else 0.0,
            "local_kl": 0.01 * (layer + 1),
            "local_nll_delta": 0.01 * (layer + 1),
            "full_edit_nll_delta": 0.01 * (layer + 1),
            "sn_sym": 0.01 * (layer + 1),
            "attention_entropy": 0.01 * (layer + 1),
            "svd_error": 0.01 * (layer + 1),
            "activation_covariance": 0.01 * (layer + 1),
            "sota_heuristic_score": 0.01 * (layer + 1),
            "edit_mode": "prev_layer" if layer > 0 else "clean_only",
            "factor": 1,
            "rank": None,
        })

    policy = allocate_capacity_policy(rows, target_saving=0.25, policy="yoco_static")
    layers = [row["layer"] for row in policy["allocation_rows"]]

    assert layers == [5, 7]
    assert all(abs(a - b) > 1 for a, b in zip(layers, layers[1:]))


def test_policy_cli_logic_builds_offline_policy_rows(tmp_path):
    scan = {
        "experiment": "KV_capacity_scan_hf",
        "model_registry_entry": {"id": "fake/model", "name": "Fake"},
        "measurement_config": {"max_length": 16},
        "texts": ["hello"],
        "rows": _scan_rows(),
    }
    scan_path = tmp_path / "scan.json"
    scan_path.write_text(json.dumps(scan))

    result = run_kv_capacity_policy(
        scan_jsons=[str(scan_path)],
        target_savings="0.3333333333",
        policies="eac,uniform,sn",
        evaluate_full=False,
    )

    assert result["experiment"] == "KV_capacity_policy"
    assert result["summary"]["n_policy_rows"] == 3
    assert result["summary"]["evaluated_full_model"] is False


def test_policy_cli_replicates_random_seeds_without_replicating_deterministic_policies(tmp_path):
    scan = {
        "experiment": "KV_capacity_scan_hf",
        "model_registry_entry": {"id": "fake/model", "name": "Fake"},
        "measurement_config": {"max_length": 16},
        "texts": ["hello"],
        "rows": _scan_rows(),
    }
    scan_path = tmp_path / "scan.json"
    scan_path.write_text(json.dumps(scan))

    result = run_kv_capacity_policy(
        scan_jsons=[str(scan_path)],
        target_savings="0.3333333333",
        policies="eac,random,uniform",
        random_seeds="1,2,3",
        evaluate_full=False,
    )

    by_policy = {}
    for row in result["policy_rows"]:
        by_policy.setdefault(row["allocation_policy"], []).append(row)

    assert len(by_policy["eac"]) == 1
    assert len(by_policy["uniform"]) == 1
    assert [row["policy_seed"] for row in by_policy["random"]] == [1, 2, 3]


def test_layer_policy_summary_excludes_unmatched_saving_baselines():
    rows = [
        {
            "model_id": "m",
            "dataset": "d",
            "edit_family": "rank-compress",
            "target_saving_fraction": 0.4,
            "allocation_policy": "eac",
            "achieved_saving_fraction": 0.4,
            "full_edit_nll_delta": 0.2,
        },
        {
            "model_id": "m",
            "dataset": "d",
            "edit_family": "rank-compress",
            "target_saving_fraction": 0.4,
            "allocation_policy": "svd_greedy",
            "achieved_saving_fraction": 0.0,
            "full_edit_nll_delta": 0.0,
        },
        {
            "model_id": "m",
            "dataset": "d",
            "edit_family": "rank-compress",
            "target_saving_fraction": 0.4,
            "allocation_policy": "uniform",
            "achieved_saving_fraction": 0.4,
            "full_edit_nll_delta": 0.5,
        },
    ]

    summary = summarize_layer_policy_rows(rows, saving_tolerance=0.03)

    assert summary["fair_saving_groups"] == 1
    assert summary["eac_group_wins"] == 1


def test_analysis_reports_prediction_and_policy_gates(tmp_path):
    scan = {"experiment": "KV_capacity_scan_hf", "rows": _scan_rows()}
    scan_path = tmp_path / "scan.json"
    scan_path.write_text(json.dumps(scan))
    policy = run_kv_capacity_policy(
        scan_jsons=[str(scan_path)],
        target_savings="0.3333333333",
        policies="eac,uniform,sn",
        evaluate_full=False,
    )
    policy_path = tmp_path / "policy.json"
    policy_path.write_text(json.dumps(policy))

    result = run_analysis(scan_jsons=[str(scan_path)], policy_jsons=[str(policy_path)])

    assert result["single_edit_prediction"]["n_rows_with_full_endpoint"] == len(_scan_rows())
    assert result["policy_gain"]["comparison_groups"][0]["raw_eac_beats_best_baseline"] is True
    assert result["policy_gain"]["comparison_groups"][0]["eac_beats_best_baseline"] is False
    assert result["policy_gain"]["comparison_groups"][0]["fair_saving_comparison"] is False
    assert result["policy_gain"]["summary"]["eac_wins"] == 0
    assert result["acceptance_gates"]["allocation_endpoints"] == ["local_nll_delta"]
    assert result["acceptance_gates"]["allocation_endpoint_source"] == "explicit_policy_rows"
    assert result["acceptance_gates"]["single_edit_any_eac_signal_rho_ge_0_5_ci_gt_0"] is True
    assert "local_nll_delta" in result["single_edit_prediction"]["pooled_correlations"]
    assert "local_kl" in result["single_edit_prediction"]["pooled_correlations"]


def test_policy_rows_record_kl_allocation_endpoint(tmp_path):
    scan = {
        "experiment": "KV_capacity_scan_hf",
        "model_registry_entry": {"id": "fake/model", "name": "Fake"},
        "measurement_config": {"max_length": 16},
        "texts": ["hello"],
        "rows": _scan_rows(),
    }
    scan_path = tmp_path / "scan.json"
    scan_path.write_text(json.dumps(scan))

    result = run_kv_capacity_policy(
        scan_jsons=[str(scan_path)],
        target_savings="0.3333333333",
        policies="eac",
        endpoint="local_kl",
        evaluate_full=False,
    )
    row = result["policy_rows"][0]

    assert row["allocation_endpoint"] == "local_kl"
    assert row["predicted_local_endpoint_sum"] == row["predicted_local_kl_sum"]
    assert row["predicted_local_nll_delta_sum"] > row["predicted_local_kl_sum"]

    policy_path = tmp_path / "policy.json"
    policy_path.write_text(json.dumps(result))
    analyzed = run_analysis(scan_jsons=[str(scan_path)], policy_jsons=[str(policy_path)])

    assert analyzed["acceptance_gates"]["allocation_endpoints"] == ["local_kl"]


def test_policy_gain_requires_equal_saving_comparison():
    rows = [
        {
            "model_id": "m",
            "dataset": "d",
            "edit_family": "head-share",
            "target_saving_fraction": 0.5,
            "allocation_policy": "eac",
            "achieved_saving_fraction": 0.25,
            "full_edit_nll_delta": 0.01,
        },
        {
            "model_id": "m",
            "dataset": "d",
            "edit_family": "head-share",
            "target_saving_fraction": 0.5,
            "allocation_policy": "uniform",
            "achieved_saving_fraction": 0.5,
            "full_edit_nll_delta": 0.03,
        },
    ]

    result = analyze_policy_gain(rows, saving_tolerance=0.03)
    group = result["comparison_groups"][0]

    assert group["raw_eac_beats_best_baseline"] is True
    assert group["eac_beats_best_baseline"] is False
    assert group["fair_saving_comparison"] is False
    assert result["summary"]["eac_wins"] == 0
    assert result["summary"]["oral_policy_gate"] is False


def test_policy_gain_excludes_baselines_that_do_not_meet_target_saving():
    rows = [
        {
            "model_id": "m",
            "dataset": "d",
            "edit_family": "rank-compress",
            "target_saving_fraction": 0.4,
            "allocation_policy": "eac",
            "achieved_saving_fraction": 0.4,
            "full_edit_nll_delta": 0.4,
        },
        {
            "model_id": "m",
            "dataset": "d",
            "edit_family": "rank-compress",
            "target_saving_fraction": 0.4,
            "allocation_policy": "svd_greedy",
            "achieved_saving_fraction": 0.0,
            "full_edit_nll_delta": 0.0,
        },
        {
            "model_id": "m",
            "dataset": "d",
            "edit_family": "rank-compress",
            "target_saving_fraction": 0.4,
            "allocation_policy": "pyramid",
            "achieved_saving_fraction": 0.4,
            "full_edit_nll_delta": 0.8,
        },
    ]

    result = analyze_policy_gain(rows, saving_tolerance=0.03)
    group = result["comparison_groups"][0]

    assert group["best_baseline_policy"] == "pyramid"
    assert group["eac_beats_best_baseline"] is True
    assert group["excluded_baseline_policies"] == ["svd_greedy"]
    assert result["summary"]["oral_policy_gate"] is True


def test_policy_gain_aggregates_random_replicates_by_mean():
    rows = [
        {
            "model_id": "m",
            "dataset": "d",
            "edit_family": "head-share",
            "target_saving_fraction": 0.5,
            "allocation_policy": "eac",
            "achieved_saving_fraction": 0.5,
            "full_edit_nll_delta": 0.4,
        },
        {
            "model_id": "m",
            "dataset": "d",
            "edit_family": "head-share",
            "target_saving_fraction": 0.5,
            "allocation_policy": "random",
            "policy_seed": 1,
            "achieved_saving_fraction": 0.5,
            "full_edit_nll_delta": 0.1,
        },
        {
            "model_id": "m",
            "dataset": "d",
            "edit_family": "head-share",
            "target_saving_fraction": 0.5,
            "allocation_policy": "random",
            "policy_seed": 2,
            "achieved_saving_fraction": 0.5,
            "full_edit_nll_delta": 0.9,
        },
        {
            "model_id": "m",
            "dataset": "d",
            "edit_family": "head-share",
            "target_saving_fraction": 0.5,
            "allocation_policy": "uniform",
            "achieved_saving_fraction": 0.5,
            "full_edit_nll_delta": 0.6,
        },
    ]

    result = analyze_policy_gain(rows, saving_tolerance=0.03)
    group = result["comparison_groups"][0]
    random_summary = [item for item in group["policy_summaries"] if item["allocation_policy"] == "random"][0]

    assert random_summary["endpoint_mean"] == pytest.approx(0.5)
    assert random_summary["n_replicates"] == 2
    assert group["best_baseline_policy"] == "random"
    assert group["best_baseline_value"] == pytest.approx(0.5)
    assert group["eac_beats_best_baseline"] is True


def test_policy_gain_gate_ignores_degenerate_identical_policy_groups():
    rows = [
        {
            "model_id": "m",
            "dataset": "d",
            "edit_family": "head-share",
            "target_saving_fraction": 0.25,
            "allocation_policy": "eac",
            "achieved_saving_fraction": 0.25,
            "full_edit_nll_delta": 0.4,
        },
        {
            "model_id": "m",
            "dataset": "d",
            "edit_family": "head-share",
            "target_saving_fraction": 0.25,
            "allocation_policy": "uniform",
            "achieved_saving_fraction": 0.25,
            "full_edit_nll_delta": 0.8,
        },
        {
            "model_id": "m",
            "dataset": "d",
            "edit_family": "head-share",
            "target_saving_fraction": 0.5,
            "allocation_policy": "eac",
            "achieved_saving_fraction": 0.5,
            "full_edit_nll_delta": 3.0,
        },
        {
            "model_id": "m",
            "dataset": "d",
            "edit_family": "head-share",
            "target_saving_fraction": 0.5,
            "allocation_policy": "uniform",
            "achieved_saving_fraction": 0.5,
            "full_edit_nll_delta": 3.0,
        },
    ]

    result = analyze_policy_gain(rows, saving_tolerance=0.03)

    assert result["summary"]["n_comparison_groups"] == 2
    assert result["summary"]["informative_comparison_groups"] == 1
    assert result["summary"]["informative_eac_wins"] == 1
    assert result["summary"]["oral_policy_gate"] is True


def test_policy_gain_requires_target_saving_to_be_met():
    rows = [
        {
            "model_id": "m",
            "dataset": "d",
            "edit_family": "head-share",
            "target_saving_fraction": 0.5,
            "allocation_policy": "eac",
            "achieved_saving_fraction": 0.25,
            "full_edit_nll_delta": 0.01,
        },
        {
            "model_id": "m",
            "dataset": "d",
            "edit_family": "head-share",
            "target_saving_fraction": 0.5,
            "allocation_policy": "uniform",
            "achieved_saving_fraction": 0.25,
            "full_edit_nll_delta": 0.03,
        },
    ]

    result = analyze_policy_gain(rows, saving_tolerance=0.03)
    group = result["comparison_groups"][0]

    assert group["fair_saving_comparison"] is True
    assert group["target_saving_met"] is False
    assert group["raw_eac_beats_best_baseline"] is True
    assert group["eac_beats_best_baseline"] is False
    assert result["summary"]["eac_wins"] == 0
    assert result["summary"]["oral_policy_gate"] is False


def test_scan_text_split_never_reuses_calibration_as_heldout():
    calibration, heldout = split_calibration_heldout_texts(
        ["a", "b", "c", "d"],
        max_examples=2,
        heldout_examples=2,
    )

    assert calibration == ["a", "b"]
    assert heldout == ["c", "d"]


def test_scan_text_split_requires_enough_heldout_examples():
    with pytest.raises(ValueError, match="heldout examples"):
        split_calibration_heldout_texts(["a", "b"], max_examples=2, heldout_examples=1)


def test_policy_full_evaluation_prefers_heldout_texts():
    payloads = [{"texts": ["calibration"], "heldout_texts": ["heldout"], "model_registry_entry": {"id": "fake"}}]

    assert _texts_for_group(payloads, model_key="qwen05", prefer_heldout=True) == ["heldout"]
    assert _texts_for_group(payloads, model_key="qwen05", prefer_heldout=False) == ["calibration"]


def test_load_texts_from_txt_and_jsonl(tmp_path):
    txt = tmp_path / "prompts.txt"
    txt.write_text("\nshort\nlong enough\n", encoding="utf-8")
    jsonl = tmp_path / "prompts.jsonl"
    jsonl.write_text('{"prompt":"alpha"}\n{"prompt":"beta"}\n', encoding="utf-8")

    assert load_texts_from_file(str(txt), min_chars=6) == ["long enough"]
    assert load_texts_from_file(str(jsonl), text_column="prompt", max_texts=1) == ["alpha"]


def test_scan_partial_rows_jsonl_appends_completed_rows(tmp_path):
    path = tmp_path / "partial" / "rows.jsonl"

    _append_jsonl(str(path), {"layer": 0, "local_kl": 0.1})
    _append_jsonl(str(path), {"layer": 1, "local_kl": 0.2})

    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert rows == [{"layer": 0, "local_kl": 0.1}, {"layer": 1, "local_kl": 0.2}]


def test_scan_partial_rows_loader_ignores_truncated_line(tmp_path):
    path = tmp_path / "rows.jsonl"
    row = {
        "model_key": "qwen8b",
        "dataset": "c4",
        "edit_family": "rank-convert",
        "max_length": 2048,
        "layer": 0,
        "edit_mode": "rank_convert",
        "edit_target": "kv",
        "factor": 1,
        "rank": 512,
        "quant_bits": None,
        "budget": 0.5,
        "actual_budget": 0.5,
        "saved_fraction": 0.5,
        "rank_basis_source": "activation_pca",
        "output_healing": "none",
        "local_kl": 0.1,
    }
    path.write_text(json.dumps(row) + "\n" + "{truncated", encoding="utf-8")

    completed = _load_completed_partial_rows(str(path))

    assert len(completed) == 1
    assert next(iter(completed.values()))["local_kl"] == pytest.approx(0.1)


def test_scan_resume_key_matches_planned_rank_convert_row(tmp_path):
    path = tmp_path / "rows.jsonl"
    row = {
        "model_key": "qwen8b",
        "dataset": "c4",
        "edit_family": "rank-convert",
        "max_length": 2048,
        "layer": 3,
        "edit_mode": "rank_convert",
        "edit_target": "kv",
        "factor": 1,
        "rank": 256,
        "quant_bits": None,
        "budget": 0.25,
        "actual_budget": 0.25,
        "saved_fraction": 0.75,
        "rank_basis_source": "activation_pca",
        "output_healing": "none",
    }
    _append_jsonl(str(path), row)
    config = SimpleNamespace(
        edit_mode="rank_convert",
        factor=1,
        rank=256,
        quant_bits=None,
        requested_budget=0.25,
        actual_budget=0.25,
        saved_fraction=0.75,
    )

    completed = _load_completed_partial_rows(str(path))
    planned = _planned_resume_key(
        model_key="qwen8b",
        dataset="c4",
        edit_family="rank-convert",
        max_length=2048,
        layer=3,
        edit_target="kv",
        config=config,
        rank_basis_source="activation_pca",
        output_healing=None,
    )

    assert planned in completed


def test_attention_entropy_baseline_scores_concentration():
    focused = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])
    diffuse = torch.tensor([[[[0.5, 0.5], [0.5, 0.5]]]])
    mask = torch.ones(1, 2, dtype=torch.long)

    focused_entropy, focused_concentration = normalized_attention_entropy(focused, mask)
    diffuse_entropy, diffuse_concentration = normalized_attention_entropy(diffuse, mask)

    assert focused_entropy < diffuse_entropy
    assert focused_concentration > diffuse_concentration
    assert diffuse_entropy == pytest.approx(1.0)


def test_attention_baseline_enriches_scan_rows():
    payload = {
        "rows": [
            {"layer": 0, "attention_entropy": 0.9, "sota_heuristic_score": 0.9},
            {"layer": 1, "attention_entropy": 0.8, "sota_heuristic_score": 0.8},
        ]
    }
    scores = [
        {"layer": 0, "attention_entropy_measured": 0.2, "attention_concentration_measured": 0.8, "sota_heuristic_score": 0.2},
        {"layer": 1, "attention_entropy_measured": 0.7, "attention_concentration_measured": 0.3, "sota_heuristic_score": 0.7},
    ]

    enriched = enrich_scan_payload(payload, scores)

    assert enriched["rows"][0]["attention_entropy"] == pytest.approx(0.2)
    assert enriched["rows"][0]["attention_concentration_measured"] == pytest.approx(0.8)
    assert enriched["rows"][1]["sota_heuristic_score"] == pytest.approx(0.7)
    assert "attention_budget_heuristic" in enriched["postprocess"]


def test_capacity_niah_summary_tracks_eac_wins_and_gain():
    rows = [
        {"target_saving_fraction": 0.25, "allocation_policy": "eac", "endpoint_delta": 0.1},
        {"target_saving_fraction": 0.25, "allocation_policy": "uniform", "endpoint_delta": 0.2},
        {"target_saving_fraction": 0.25, "allocation_policy": "random", "endpoint_delta": 0.3},
        {"target_saving_fraction": 0.5, "allocation_policy": "eac", "endpoint_delta": 0.4},
        {"target_saving_fraction": 0.5, "allocation_policy": "uniform", "endpoint_delta": 0.2},
    ]

    summary = summarize_capacity_niah_policy_rows(rows)

    assert summary["n_policy_rows"] == 5
    assert summary["n_comparison_groups"] == 2
    assert summary["eac_group_wins"] == 1
    assert summary["mean_relative_gain_vs_best_baseline"] == pytest.approx(-0.25)


def test_capacity_niah_summary_tracks_eac_family_policies():
    rows = [
        {"target_saving_fraction": 0.25, "allocation_policy": "eac", "endpoint_delta": 0.3},
        {"target_saving_fraction": 0.25, "allocation_policy": "eac_knapsack", "endpoint_delta": 0.1},
        {"target_saving_fraction": 0.25, "allocation_policy": "uniform", "endpoint_delta": 0.2},
        {"target_saving_fraction": 0.5, "allocation_policy": "eac", "endpoint_delta": 0.4},
        {"target_saving_fraction": 0.5, "allocation_policy": "eac_knapsack", "endpoint_delta": 0.35},
        {"target_saving_fraction": 0.5, "allocation_policy": "uniform", "endpoint_delta": 0.3},
    ]

    summary = summarize_capacity_niah_policy_rows(rows)

    assert summary["eac_group_wins"] == 0
    assert summary["best_eac_group_wins"] == 1
    assert summary["eac_policy_summaries"]["eac"]["group_wins"] == 0
    assert summary["eac_policy_summaries"]["eac_knapsack"]["group_wins"] == 1


def test_capacity_niah_rejects_token_budget_only_policy_names():
    with pytest.raises(ValueError, match="unknown policies"):
        parse_capacity_niah_policy_names("eac,attention_mass")


def test_capacity_longbench_policy_rejects_scan_model_mismatch(tmp_path):
    scan = {
        "rows": [{
            "model_key": "qwen17",
            "model_id": "fake/qwen17",
            "dataset": "longbench_qasper",
            "edit_family": "rank-convert",
            "edit_target": "kv",
            "layer": 2,
            "head_or_group": "layer",
            "budget": 0.5,
            "actual_budget": 0.5,
            "saved_fraction": 0.5,
            "saved_kv_bytes": 1.0,
            "base_kv_bytes": 2.0,
            "local_kl": 0.1,
            "local_nll_delta": 0.2,
            "edit_mode": "rank_convert",
            "factor": 1,
            "rank": 4,
            "rank_basis_source": "weight_svd",
        }]
    }
    scan_path = tmp_path / "capacity_longbench_scan.json"
    scan_path.write_text(json.dumps(scan))

    with pytest.raises(ValueError, match="scan rows are for model_key"):
        run_kv_capacity_longbench_policy_eval(scan_jsons=[str(scan_path)], model_key="qwen05", max_examples=1)


def test_capacity_longbench_summary_matches_capacity_policy_summary():
    rows = [
        {"target_saving_fraction": 0.25, "allocation_policy": "eac", "endpoint_delta": 0.1},
        {"target_saving_fraction": 0.25, "allocation_policy": "uniform", "endpoint_delta": 0.2},
        {"target_saving_fraction": 0.25, "allocation_policy": "random", "endpoint_delta": 0.4},
        {"target_saving_fraction": 0.5, "allocation_policy": "eac", "endpoint_delta": 0.3},
        {"target_saving_fraction": 0.5, "allocation_policy": "uniform", "endpoint_delta": 0.25},
    ]

    summary = summarize_capacity_longbench_policy_rows(rows)

    assert summary["n_policy_rows"] == 5
    assert summary["n_comparison_groups"] == 2
    assert summary["eac_group_wins"] == 1
    assert summary["mean_endpoint_delta"] == pytest.approx(0.25)


def test_decode_candidate_scoring_patches_prompt_prefill(monkeypatch):
    events = []

    class FakeTokenizer:
        def __call__(self, text, add_special_tokens=True):
            ids = [1, 2, 3] if "prompt" in text else [4]
            return SimpleNamespace(input_ids=ids)

    class FakeModel(torch.nn.Module):
        @property
        def device(self):
            return torch.device("cpu")

        def forward(self, input_ids, attention_mask=None, position_ids=None, past_key_values=None, use_cache=True):
            events.append(("model_call", bool(events and events[-1][0] == "enter"), past_key_values is None))
            logits = torch.zeros(input_ids.shape[0], input_ids.shape[1], 8)
            logits[..., 4] = 1.0
            return SimpleNamespace(logits=logits, past_key_values=("cache",))

    class FakePatch:
        def __enter__(self):
            events.append(("enter", True, True))

        def __exit__(self, exc_type, exc, tb):
            events.append(("exit", True, True))
            return False

    def fake_patch(model, info, allocation_rows, edit_target="kv"):
        assert allocation_rows == [{"layer": 0}]
        return FakePatch()

    monkeypatch.setattr("experiments.capacity.eval_niah_hf.patched_layerwise_kv_edits", fake_patch)

    score, n_tokens = _score_candidate_decode(
        FakeModel(),
        FakeTokenizer(),
        "prompt",
        " answer",
        max_length=16,
        allocation_rows=[{"layer": 0}],
        info=SimpleNamespace(),
    )

    assert n_tokens == 1
    assert score == pytest.approx(-1.2740087509155273)
    assert events[0][0] == "enter"
    assert events[1] == ("model_call", True, True)


def test_decode_candidate_group_shares_prompt_prefill(monkeypatch):
    events = []

    class FakeTokenizer:
        def __call__(self, text, add_special_tokens=True):
            if "prompt" in text:
                ids = [1, 2, 3]
            elif "good" in text:
                ids = [4]
            else:
                ids = [5]
            return SimpleNamespace(input_ids=ids)

    class FakeModel(torch.nn.Module):
        @property
        def device(self):
            return torch.device("cpu")

        def forward(self, input_ids, attention_mask=None, position_ids=None, past_key_values=None, use_cache=True):
            events.append(("model_call", tuple(input_ids.shape), past_key_values is None))
            logits = torch.zeros(input_ids.shape[0], input_ids.shape[1], 8)
            logits[..., 4] = 2.0
            logits[..., 5] = 0.5
            return SimpleNamespace(logits=logits, past_key_values=(torch.zeros(input_ids.shape[0], 1, 1, 1),))

    class FakePatch:
        def __enter__(self):
            events.append(("enter", (), True))

        def __exit__(self, exc_type, exc, tb):
            events.append(("exit", (), True))
            return False

    monkeypatch.setattr(
        "experiments.capacity.eval_niah_hf.patched_layerwise_kv_edits",
        lambda model, info, allocation_rows, edit_target="kv": FakePatch(),
    )

    scores = _score_candidates_decode(
        FakeModel(),
        FakeTokenizer(),
        "prompt",
        [" good", " bad"],
        max_length=16,
        allocation_rows=[{"layer": 0}],
        info=SimpleNamespace(),
    )

    assert len(scores) == 2
    assert [n_tokens for _, n_tokens in scores] == [1, 1]
    assert scores[0][0] > scores[1][0]
    prefill_calls = [event for event in events if event[0] == "model_call" and event[2]]
    assert prefill_calls == [("model_call", (1, 3), True)]
