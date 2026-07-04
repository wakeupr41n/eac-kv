import numpy as np
import pytest
import torch

try:
    from transformers import LlamaConfig, LlamaForCausalLM
except Exception:  # pragma: no cover - transformers is part of the experiment env
    LlamaConfig = None
    LlamaForCausalLM = None

from eac.edits import (
    coarsen_kv_states,
    low_rank_kv_states,
    patched_policy_layers,
    project_kv_states_to_basis,
    select_policy_layers,
)
from eac.measure import infer_model_info


def _rows(n_layers=8):
    return [{"layer": layer, "sn_diff": float(layer)} for layer in range(n_layers)]


def test_select_policy_layers_uses_high_low_and_seeded_random():
    rows = _rows(8)

    assert select_policy_layers(rows, policy="protect_high", fraction=0.25, seed=1) == [0, 1]
    assert select_policy_layers(rows, policy="damage_high", fraction=0.25, seed=1) == [6, 7]
    assert select_policy_layers(rows, policy="random", fraction=0.25, seed=1) == select_policy_layers(
        rows, policy="random", fraction=0.25, seed=1
    )


def test_coarsen_kv_states_makes_pairs_share_mean_state():
    states = torch.arange(1 * 4 * 2 * 1, dtype=torch.float32).reshape(1, 4, 2, 1)

    coarsened = coarsen_kv_states(states, factor=2)

    expected_pair0 = states[:, 0:2].mean(dim=1, keepdim=True).expand(-1, 2, -1, -1)
    expected_pair1 = states[:, 2:4].mean(dim=1, keepdim=True).expand(-1, 2, -1, -1)
    assert torch.allclose(coarsened[:, 0:2], expected_pair0)
    assert torch.allclose(coarsened[:, 2:4], expected_pair1)
    assert np.isclose(float(coarsened.shape[1]), 4.0)


def test_coarsen_kv_states_factor_one_is_identity_object():
    states = torch.randn(2, 4, 3, 5, generator=torch.Generator().manual_seed(1))

    coarsened = coarsen_kv_states(states, factor=1)

    assert coarsened is states
    assert torch.equal(coarsened, states)


def test_low_rank_kv_states_preserves_shape_and_reduces_rank():
    states = torch.randn(2, 4, 5, 6, generator=torch.Generator().manual_seed(3))

    compressed = low_rank_kv_states(states, rank=2)

    matrix = compressed.permute(0, 2, 1, 3).reshape(-1, 4 * 6).float()

    assert compressed.shape == states.shape
    assert torch.linalg.matrix_rank(matrix).item() <= 2


def test_low_rank_kv_states_full_rank_is_identity_like():
    states = torch.randn(2, 3, 4, 5, generator=torch.Generator().manual_seed(4))

    full_rank = min(states.shape[0] * states.shape[2], states.shape[1] * states.shape[3])


    compressed = low_rank_kv_states(states, rank=full_rank)

    assert torch.allclose(compressed, states, atol=1e-5, rtol=1e-5)


def test_project_kv_states_to_fixed_basis_reduces_channel_rank():
    states = torch.randn(2, 4, 5, 6, generator=torch.Generator().manual_seed(5))
    features = states.shape[1] * states.shape[3]
    basis, _ = torch.linalg.qr(torch.randn(features, 3, generator=torch.Generator().manual_seed(6)))

    compressed = project_kv_states_to_basis(states, basis=basis)
    matrix = compressed.permute(0, 2, 1, 3).reshape(-1, features).float()

    assert compressed.shape == states.shape
    assert torch.linalg.matrix_rank(matrix).item() <= 3


@pytest.mark.skipif(LlamaConfig is None, reason="transformers Llama classes unavailable")
def test_e4_factor_one_policy_patch_matches_clean_logits_on_tiny_llama():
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
    with patched_policy_layers(model, info, [0], factor=1):
        with torch.no_grad():
            patched = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits

    assert torch.allclose(clean, patched, atol=0.0, rtol=0.0)


@pytest.mark.skipif(LlamaConfig is None, reason="transformers Llama classes unavailable")
def test_prev_layer_depth_reuse_patch_runs_on_tiny_llama():
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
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
    with patched_policy_layers(model, info, [1], factor=1, edit_mode="prev_layer"):
        with torch.no_grad():
            patched = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits

    assert patched.shape == clean.shape
    assert not torch.allclose(clean, patched, atol=1e-7, rtol=1e-7)


@pytest.mark.skipif(LlamaConfig is None, reason="transformers Llama classes unavailable")
def test_prev_layer_depth_reuse_rejects_adjacent_targets():
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    model = LlamaForCausalLM(config).eval()
    info = infer_model_info(model)

    with pytest.raises(ValueError, match="clean sources"):
        with patched_policy_layers(model, info, [1, 2], factor=1, edit_mode="prev_layer"):
            pass
