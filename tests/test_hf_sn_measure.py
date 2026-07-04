import numpy as np
import pytest
import torch
import torch.nn as nn
from contextlib import contextmanager
from types import SimpleNamespace

try:
    from transformers import LlamaConfig, LlamaForCausalLM
except Exception:  # pragma: no cover - transformers is part of the experiment env
    LlamaConfig = None
    LlamaForCausalLM = None

from eac.measure import (
    _make_virtual_noise_pair,
    combined_energy,
    centered_linear_cka,
    infer_model_info,
    audit_perturbation_identity,
    make_noise_energy_audit,
    masked_lm_labels,
    measure_model,
    parse_layer_spec,
    perturb_attention,
    resolve_model_source,
    scale_pair_to_energy,
    select_layer_hidden_states,
)


def test_scale_pair_to_energy_matches_reference_energy():
    reference_k = torch.ones(2, 3)
    reference_v = torch.full((2, 3), 2.0)
    candidate_k = torch.randn(2, 3, generator=torch.Generator().manual_seed(1))
    candidate_v = torch.randn(2, 3, generator=torch.Generator().manual_seed(2))

    scaled_k, scaled_v = scale_pair_to_energy(
        candidate_k, candidate_v, combined_energy(reference_k, reference_v)
    )

    assert torch.isclose(
        combined_energy(scaled_k, scaled_v),
        combined_energy(reference_k, reference_v),
        rtol=1e-6,
    )


def test_parse_layer_spec_supports_all_and_comma_lists():
    assert parse_layer_spec("all", n_layers=4) == [0, 1, 2, 3]
    assert parse_layer_spec("0,2,3", n_layers=4) == [0, 2, 3]
    assert parse_layer_spec("1", n_layers=4) == [1]


def test_centered_linear_cka_identical_representations_is_one():
    x = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])

    assert np.isclose(centered_linear_cka(x, x), 1.0)


def test_resolve_model_source_prefers_downloaded_data_disk_copy(tmp_path, monkeypatch):
    local_model = tmp_path / "Qwen2.5-0.5B"
    local_model.mkdir()
    (local_model / "config.json").write_text("{}")
    monkeypatch.setenv("HF_MODEL_ROOT", str(tmp_path))

    assert resolve_model_source("qwen05") == str(local_model)


def test_select_layer_hidden_states_ignores_extra_final_projection_state():
    hidden_states = [
        torch.zeros(1, 2, 1024),
        torch.ones(1, 2, 1024),
        torch.full((1, 2, 1024), 2.0),
        torch.full((1, 2, 1024), 2.5),
        torch.full((1, 2, 512), 3.0),
    ]

    selected = select_layer_hidden_states(hidden_states, n_layers=2, hidden_size=1024)

    assert len(selected) == 2
    assert tuple(selected[0].shape) == (1, 2, 1024)
    assert tuple(selected[1].shape) == (1, 2, 1024)


def test_masked_lm_labels_ignores_padding_tokens():
    input_ids = torch.tensor([[10, 11, 0], [12, 0, 0]])
    attention_mask = torch.tensor([[1, 1, 0], [1, 0, 0]])

    labels = masked_lm_labels(input_ids, attention_mask)

    assert labels.tolist() == [[10, 11, -100], [12, -100, -100]]


def test_make_virtual_noise_pair_matches_energy_in_declared_expanded_space():
    k_weight = torch.zeros(4, 3)
    v_weight = torch.zeros(4, 3)

    audit = make_noise_energy_audit(
        k_weight,
        v_weight,
        n_heads=4,
        n_kv_heads=2,
        head_dim=2,
        sigma=0.01,
        seed=123,
    )

    assert audit["energy_space"] == "expanded_query_head_weight_view"
    assert audit["preserve_energy"] == pytest.approx(audit["target_energy"], rel=1e-6)
    assert audit["break_energy"] == pytest.approx(audit["target_energy"], rel=1e-6)
    assert audit["relative_energy_gap"] <= 1e-6


def test_mha_preserve_and_break_noise_are_identical_when_seed_is_paired():
    k_weight = torch.zeros(4, 3)
    v_weight = torch.zeros(4, 3)

    preserve_k, preserve_v = _make_virtual_noise_pair(
        k_weight,
        v_weight,
        n_heads=2,
        n_kv_heads=2,
        head_dim=2,
        sigma=0.01,
        seed=77,
        mode="preserve",
    )
    break_k, break_v = _make_virtual_noise_pair(
        k_weight,
        v_weight,
        n_heads=2,
        n_kv_heads=2,
        head_dim=2,
        sigma=0.01,
        seed=77,
        mode="break",
    )

    assert torch.equal(preserve_k, break_k)
    assert torch.equal(preserve_v, break_v)


def test_measure_model_pairs_preserve_and_break_seeds_for_null_controls(monkeypatch):
    calls = []
    fake_model = SimpleNamespace(
        config=SimpleNamespace(
            num_hidden_layers=1,
            hidden_size=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=1,
            _attn_implementation="eager",
        ),
        model=SimpleNamespace(layers=[SimpleNamespace(self_attn=SimpleNamespace(
            k_proj=nn.Linear(2, 2, bias=False),
            v_proj=nn.Linear(2, 2, bias=False),
        ))]),
    )

    def fake_load_hf_model(model_key, *, dtype="auto"):
        return fake_model, object(), {"name": "Fake-MHA", "id": "fake/mha"}

    def fake_evaluate_model(model, tokenizer, texts, *, max_length, pooling):
        reps = np.ones((len(texts), 1, 2), dtype=np.float32)
        return reps, 1.0, float(np.e)

    @contextmanager
    def fake_perturb_attention(model, info, layer, *, noise_mode, sigma, seed):
        calls.append((noise_mode, seed))
        yield

    monkeypatch.setattr("experiments.hf_sn_measure.load_hf_model", fake_load_hf_model)
    monkeypatch.setattr("experiments.hf_sn_measure.evaluate_model", fake_evaluate_model)
    monkeypatch.setattr("experiments.hf_sn_measure.perturb_attention", fake_perturb_attention)
    monkeypatch.setattr("experiments.hf_sn_measure.make_noise_energy_audit", lambda *args, **kwargs: {
        "energy_space": "original_kv_parameter_space",
        "target_energy": 1.0,
        "preserve_energy": 1.0,
        "break_energy": 1.0,
        "relative_energy_gap": 0.0,
    })

    measure_model("qwen05", layers="0", texts=["x"], max_examples=1, sigma=0.01, seeds=[7])

    assert len(calls) == 2
    assert calls[0][0] == "preserve"
    assert calls[1][0] == "break"
    assert calls[0][1] == calls[1][1]


def test_measure_model_discloses_metric_space_and_degradation_endpoint(monkeypatch):
    fake_model = SimpleNamespace(
        config=SimpleNamespace(
            num_hidden_layers=1,
            hidden_size=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=1,
            _attn_implementation="eager",
        ),
        model=SimpleNamespace(layers=[SimpleNamespace(self_attn=SimpleNamespace(
            k_proj=nn.Linear(2, 2, bias=False),
            v_proj=nn.Linear(2, 2, bias=False),
        ))]),
    )

    def fake_load_hf_model(model_key, *, dtype="auto"):
        return fake_model, object(), {"name": "Fake-GQA", "id": "fake/gqa"}

    def fake_evaluate_model(model, tokenizer, texts, *, max_length, pooling):
        reps = np.ones((len(texts), 1, 2), dtype=np.float32)
        return reps, 1.0, float(np.e)

    @contextmanager
    def fake_perturb_attention(*args, **kwargs):
        yield

    monkeypatch.setattr("experiments.hf_sn_measure.load_hf_model", fake_load_hf_model)
    monkeypatch.setattr("experiments.hf_sn_measure.evaluate_model", fake_evaluate_model)
    monkeypatch.setattr("experiments.hf_sn_measure.perturb_attention", fake_perturb_attention)
    monkeypatch.setattr("experiments.hf_sn_measure.make_noise_energy_audit", lambda *args, **kwargs: {
        "energy_space": "expanded_query_head_weight_view",
        "target_energy": 1.0,
        "preserve_energy": 1.0,
        "break_energy": 1.0,
        "relative_energy_gap": 0.0,
    })

    result = measure_model("qwen05", layers="0", texts=["x"], max_examples=1, sigma=0.01, seeds=[7])
    row = result["rows"][0]

    assert row["metric_space"] == "expanded_query_head_weight_view"
    assert row["energy_matched_space"] == "expanded_query_head_weight_view"
    assert row["parameter_intervention"] == "virtual_unshared_kv_projection"
    assert row["degradation_endpoint"] == "matched_virtual_noise_loss_delta"
    assert result["measurement_config"]["metric_space"] == "expanded_query_head_weight_view"


@pytest.mark.skipif(LlamaConfig is None, reason="transformers Llama classes unavailable")
def test_sigma_zero_gqa_patch_matches_clean_logits_on_tiny_llama():
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    config._attn_implementation = "eager"
    model = LlamaForCausalLM(config).eval()
    info = infer_model_info(model)
    input_ids = torch.tensor([[1, 5, 6, 7, 2]])
    attention_mask = torch.ones_like(input_ids)

    with torch.no_grad():
        clean = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
    for mode in ["preserve", "break"]:
        with perturb_attention(model, info, 0, noise_mode=mode, sigma=0.0, seed=11):
            with torch.no_grad():
                patched = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
        assert torch.allclose(clean, patched, atol=1e-6, rtol=0.0)


@pytest.mark.skipif(LlamaConfig is None, reason="transformers Llama classes unavailable")
def test_audit_perturbation_identity_reports_success_on_tiny_llama():
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    config._attn_implementation = "eager"
    model = LlamaForCausalLM(config).eval()
    info = infer_model_info(model)

    result = audit_perturbation_identity(
        model,
        info,
        input_ids=torch.tensor([[1, 5, 6, 7, 2]]),
        attention_mask=torch.ones(1, 5, dtype=torch.long),
        layers=[0],
        tolerance=1e-6,
    )

    assert result["summary"]["success"] is True
    assert result["summary"]["max_abs_logit_diff"] <= 1e-6
    assert {row["mode"] for row in result["rows"]} == {"preserve", "break"}
