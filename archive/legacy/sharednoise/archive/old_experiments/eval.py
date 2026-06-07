"""Evaluation metrics for MPLR experiments.

Metrics:
    - Accuracy: exact match / final answer correctness
    - Generation accuracy: greedy decoding accuracy
    - FLOPs: estimated inference FLOPs
    - PRM-F1: Process Reward Model F1 — geometric separability metric from Wang et al.(2025)
    - Particle diversity: cosine similarity between particles (RQ2)
    - Step efficiency: accuracy per FLOP
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Optional
from torch.utils.data import DataLoader


# ---------------------------------------------------------------------------
# Core evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_accuracy(
    model,
    dataset,
    config,
    device: torch.device,
    dtype: torch.dtype,
    num_steps: int = 16,
    max_samples: Optional[int] = None,
) -> dict:
    """Evaluate token-level accuracy (perplexity-based, not generation)."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    total_correct = 0

    def collate(batch):
        max_len = max(item["input_ids"].shape[0] for item in batch)
        input_ids = torch.full((len(batch), max_len), 0, dtype=torch.long)
        labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
        for i, item in enumerate(batch):
            L = item["input_ids"].shape[0]
            input_ids[i, :L] = item["input_ids"]
            labels[i, :L] = item["labels"]
        return {"input_ids": input_ids, "labels": labels}

    loader = DataLoader(dataset, batch_size=config.batch_size // 2, shuffle=False,
                        collate_fn=collate)

    for i, batch in enumerate(loader):
        if max_samples and i * config.batch_size >= max_samples:
            break

        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)

        if input_ids.shape[1] < 4:
            continue

        with torch.autocast(device_type=device.type, dtype=dtype):
            out = model(input_ids, labels=labels, num_steps=num_steps)
            loss = out["loss"]
            logits = out["logits"]

        total_loss += loss.item() * input_ids.shape[1]
        total_tokens += input_ids.shape[1]

        # Token-level accuracy
        preds = logits.argmax(dim=-1)
        mask = labels != -100
        total_correct += (preds[mask] == labels[mask]).sum().item()

    model.train()
    return {
        'loss': total_loss / max(total_tokens, 1),
        'token_accuracy': total_correct / max(total_tokens, 1),
        'perplexity': np.exp(total_loss / max(total_tokens, 1)),
    }


# ---------------------------------------------------------------------------
# FLOP estimation
# ---------------------------------------------------------------------------

def estimate_flops(model, config, seq_len: int, num_steps: int) -> dict:
    """Estimate inference FLOPs for MPLR and baselines.

    Uses standard Transformer FLOP accounting:
        - Attention: 4*d^2*S + 2*d*S^2 per head per layer
        - FFN: 2*d*intermediate*S per layer
        - No backward pass (inference only)
    """
    d = config.n_embd
    S = seq_len
    L_enc = config.n_layer_prelude
    L_core = config.n_layer_core
    L_dec = config.n_layer_coda
    inter = config.intermediate_size

    # Single block FLOPs (approximate)
    attn_flops_per_block = 4 * d * d * S + 2 * d * S * S
    ffn_flops_per_block = 2 * d * inter * S
    block_flops = attn_flops_per_block + ffn_flops_per_block

    # MPLR-specific
    K = config.num_particles

    # Encoder (shared)
    enc_flops = L_enc * block_flops

    # Particle updates (K particles, T steps)
    particle_flops = K * num_steps * L_core * block_flops

    # CrossTalk (K^2 pairwise attention, T steps)
    cross_talk_flops = num_steps * (K * K * attn_flops_per_block)

    # Decoder
    dec_flops = L_dec * block_flops

    total_flops = enc_flops + particle_flops + cross_talk_flops + dec_flops

    return {
        'total_gflops': total_flops / 1e9,
        'encoder_pct': enc_flops / total_flops * 100,
        'particle_pct': particle_flops / total_flops * 100,
        'cross_talk_pct': cross_talk_flops / total_flops * 100,
        'decoder_pct': dec_flops / total_flops * 100,
    }


def estimate_huginn_flops(config, seq_len: int, num_steps: int) -> dict:
    """Estimate FLOPs for single-state Huginn (same encoder/decoder, 1 state)."""
    d = config.n_embd
    S = seq_len
    L_enc = config.n_layer_prelude
    L_core = config.n_layer_core
    L_dec = config.n_layer_coda
    inter = config.intermediate_size

    attn_flops_per_block = 4 * d * d * S + 2 * d * S * S
    ffn_flops_per_block = 2 * d * inter * S
    block_flops = attn_flops_per_block + ffn_flops_per_block

    enc_flops = L_enc * block_flops
    core_flops = num_steps * L_core * block_flops
    dec_flops = L_dec * block_flops
    total = enc_flops + core_flops + dec_flops

    return {
        'total_gflops': total / 1e9,
        'encoder_pct': enc_flops / total * 100,
        'core_pct': core_flops / total * 100,
        'decoder_pct': dec_flops / total * 100,
    }


# ---------------------------------------------------------------------------
# Geometric metrics (from Wang et al. 2025)
# ---------------------------------------------------------------------------

def compute_prm_f1(
    model,
    dataset,
    config,
    device: torch.device,
    dtype: torch.dtype,
    num_steps: int = 16,
    max_samples: int = 200,
) -> dict:
    """Compute PRM-F1: geometric separability of correct vs incorrect latent paths.

    From Wang et al. (2025): "Towards Inference-time Scaling for Continuous
    Space Reasoning." The metric measures whether correct and incorrect
    reasoning trajectories occupy distinguishable regions of latent space.

    Procedure:
    1. Collect final latent states h_T for N samples
    2. Train a linear classifier to predict correct/incorrect from h_T
    3. PRM-F1 = F1 score of this classifier
    Higher = more geometrically structured latent space.
    """
    model.eval()

    def collate(batch):
        max_len = max(item["input_ids"].shape[0] for item in batch)
        input_ids = torch.full((len(batch), max_len), 0, dtype=torch.long)
        labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
        for i, item in enumerate(batch):
            L = item["input_ids"].shape[0]
            input_ids[i, :L] = item["input_ids"]
            labels[i, :L] = item["labels"]
        return {"input_ids": input_ids, "labels": labels}

    loader = DataLoader(dataset, batch_size=config.batch_size // 2, shuffle=False,
                        collate_fn=collate)

    hidden_states = []
    is_correct = []

    for i, batch in enumerate(loader):
        if len(hidden_states) >= max_samples:
            break
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)

        if input_ids.shape[1] < 4:
            continue

        with torch.autocast(device_type=device.type, dtype=dtype):
            out = model(input_ids, labels=labels, num_steps=num_steps)

        # Need to get hidden states — use a modified forward that returns h_T
        # For now, approximate with logits
        logits = out['logits']
        preds = logits.argmax(dim=-1)
        mask = labels != -100
        correct = (preds[mask] == labels[mask]).float().mean(dim=-1)  # [B]
        is_correct.append(correct.cpu())

        # Use the mean-pooled logits as a proxy for hidden state
        h_proxy = logits.mean(dim=1).cpu()  # [B, V]
        hidden_states.append(h_proxy)

    if len(hidden_states) < 10:
        return {'prm_f1': 0.5, 'prm_accuracy': 0.5, 'n_samples': len(hidden_states)}

    # Stack
    X = torch.cat(hidden_states, dim=0).numpy()  # [N, V]
    y = torch.cat(is_correct, dim=0).numpy() > 0.5  # [N]

    # Train/test split
    n_train = int(len(X) * 0.7)
    X_train, X_test = X[:n_train], X[n_train:]
    y_train, y_test = y[:n_train], y[n_train:]

    # Simple linear classifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score, accuracy_score

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    f1 = f1_score(y_test, y_pred, average='binary', zero_division=0)
    acc = accuracy_score(y_test, y_pred)

    model.train()
    return {
        'prm_f1': float(f1),
        'prm_accuracy': float(acc),
        'n_samples': len(X),
        'positive_ratio': float(y.mean()),
    }


# ---------------------------------------------------------------------------
# Particle-specific metrics
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_particle_metrics(
    model,
    dataset,
    config,
    device: torch.device,
    dtype: torch.dtype,
    num_steps: int = 16,
    max_samples: int = 100,
) -> dict:
    """Compute MPLR-specific metrics: particle diversity, quality entropy, etc."""
    from .diversity import pairwise_cosine_similarity

    model.eval()

    def collate(batch):
        max_len = max(item["input_ids"].shape[0] for item in batch)
        input_ids = torch.full((len(batch), max_len), 0, dtype=torch.long)
        labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
        for i, item in enumerate(batch):
            L = item["input_ids"].shape[0]
            input_ids[i, :L] = item["input_ids"]
            labels[i, :L] = item["labels"]
        return {"input_ids": input_ids, "labels": labels}

    loader = DataLoader(dataset, batch_size=config.batch_size // 2, shuffle=False,
                        collate_fn=collate)

    all_cos_sims = []
    all_q_entropies = []

    for i, batch in enumerate(loader):
        if len(all_cos_sims) >= max_samples:
            break
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        if input_ids.shape[1] < 4:
            continue

        with torch.autocast(device_type=device.type, dtype=dtype):
            out = model(input_ids, labels=labels, num_steps=num_steps)

        metrics = out.get('metrics', {})
        if 'particle_cos_sim' in metrics:
            all_cos_sims.append(metrics['particle_cos_sim'])
        if 'quality_entropy' in metrics:
            all_q_entropies.append(metrics['quality_entropy'])

    model.train()
    return {
        'particle_cos_sim_mean': np.mean(all_cos_sims) if all_cos_sims else 0,
        'particle_cos_sim_std': np.std(all_cos_sims) if all_cos_sims else 0,
        'quality_entropy_mean': np.mean(all_q_entropies) if all_q_entropies else 0,
        'n_samples': len(all_cos_sims),
    }


# ---------------------------------------------------------------------------
# Pareto frontier
# ---------------------------------------------------------------------------

def compute_pareto_frontier(
    accuracy_dict: dict[int, float],  # {num_steps: accuracy}
    flops_dict: dict[int, float],     # {num_steps: gflops}
) -> list[tuple[float, float]]:
    """Compute Pareto frontier from (FLOPs, accuracy) pairs."""
    points = sorted(
        [(flops_dict[k], accuracy_dict[k]) for k in accuracy_dict],
        key=lambda x: x[0]
    )
    frontier = []
    max_acc = -1
    for flops, acc in points:
        if acc > max_acc:
            frontier.append((flops, acc))
            max_acc = acc
    return frontier
