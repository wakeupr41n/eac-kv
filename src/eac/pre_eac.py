#!/usr/bin/env python3
"""
SharedNoise: Shared utilities for parameter-level causal diagnosis.

Provides common data loading, model building, and metric computation
used across experiments A1-D2.
"""
from __future__ import annotations

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader, Dataset, TensorDataset

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = os.environ.get("DATA_DIR", "./data")
RESULT_DIR = os.environ.get("RESULT_DIR", "./results")


# ── Data ────────────────────────────────────────────────────
class WikiTextDataset(Dataset):
    """GPT-2 tokenized WikiText-2 from .npy file."""

    def __init__(self, seq_len=128, n_seqs=3000):
        data_path = f"{DATA_DIR}/wikitext_tokens_gpt2.npy"
        data = np.load(data_path)
        n_total = len(data) // seq_len
        n = min(n_seqs, n_total)
        split = int(n * 0.85)
        self.all = data[: n * seq_len].reshape(-1, seq_len)
        self.train_data = self.all[:split]
        self.val_data = self.all[split:]

    def __len__(self):
        return len(self.train_data)

    def __getitem__(self, i):
        x = torch.tensor(self.train_data[i, :-1], dtype=torch.long)
        y = torch.tensor(self.train_data[i, 1:], dtype=torch.long)
        return x, y


# Backward-compatible alias
WikiTextData = WikiTextDataset


def get_dataloaders(seq_len=128, batch_size=16, n_seqs=3000):
    """Return training dataloader and validation tensors."""
    ds = WikiTextDataset(seq_len=seq_len, n_seqs=n_seqs)
    td = torch.tensor(ds.train_data.reshape(-1), dtype=torch.long)
    td = td[: len(td) // seq_len * seq_len].reshape(-1, seq_len)
    vd = torch.tensor(ds.val_data.reshape(-1), dtype=torch.long)
    vd = vd[: len(vd) // seq_len * seq_len].reshape(-1, seq_len)

    dl = DataLoader(
        TensorDataset(td[:, :-1], td[:, 1:]),
        batch_size=batch_size,
        shuffle=True,
    )
    vx = vd[:, :-1].to(DEVICE)
    vy = vd[:, 1:].to(DEVICE)
    return dl, vx, vy


# ── SN Measurement ──────────────────────────────────────────
@torch.no_grad()
def sn_block_perturbation(model, x_eval, sigma=0.05, n_seeds=3):
    """
    SharedNoise: per-block perturbation, per-layer effect.

    For each block g in the model:
      1. Perturb block g's parameters with noise
      2. Measure normalized L2 change at every layer

    Args:
        model: must have .blocks (list of nn.Module) and .get_hidden_states(x)
        x_eval: input batch [B, S]
        sigma: noise standard deviation
        n_seeds: number of noise seeds to average

    Returns:
        effect: [n_blocks, n_layers] matrix of normalized perturbation effects
    """
    n_blocks = len(model.blocks)
    n_layers = model.n_layers if hasattr(model, 'n_layers') else n_blocks

    h_clean = model.get_hidden_states(x_eval)[:, 1:, :]  # [B, nl, D]
    h_norms = torch.norm(h_clean.float(), dim=-1).mean(0) + 1e-8

    # Save all block params
    saved = []
    for g in range(n_blocks):
        saved.append({n: p.data.clone() for n, p in model.blocks[g].named_parameters()})

    effect = np.zeros((n_blocks, n_layers))

    for g in range(n_blocks):
        for si in range(n_seeds):
            gen = torch.Generator(device=DEVICE).manual_seed(42 + g * 1000 + si)
            for p in model.blocks[g].parameters():
                if p.dim() >= 2:
                    p.data.add_(torch.randn_like(p, generator=gen) * sigma)

            h_pert = model.get_hidden_states(x_eval)[:, 1:, :]

            for n, p in model.blocks[g].named_parameters():
                p.data.copy_(saved[g][n])

            for l in range(n_layers):
                diff = torch.norm(
                    (h_pert[:, l, :] - h_clean[:, l, :]).float(), dim=-1
                ).mean()
                effect[g, l] += float((diff / h_norms[l]).cpu())

    effect /= n_seeds

    # Build pairwise SN matrix
    sn_mat = np.zeros((n_layers, n_layers))
    block_map = getattr(model, 'block_map', list(range(n_layers)))

    for i in range(n_layers):
        for j in range(i + 1, n_layers):
            gi, gj = block_map[i], block_map[j]
            if gi == gj:
                sn_mat[i, j] = np.sqrt(max(effect[gi, i] * effect[gi, j], 0))
            else:
                sn_mat[i, j] = np.sqrt(max(effect[gi, j] * effect[gj, i], 0))
            sn_mat[j, i] = sn_mat[i, j]

    return sn_mat, effect


@torch.no_grad()
def compute_cka_pairwise(model, x_eval):
    """Pairwise CKA matrix for all layer pairs."""
    hs = model.get_hidden_states(x_eval)[:, 1:, :]
    hs_n = F.normalize(hs.float(), dim=-1)
    K = hs_n @ hs_n.transpose(1, 2)
    return (K ** 2).mean(0).cpu().numpy()


@torch.no_grad()
def compute_ppl(model, vx, vy, batch_size=16, nb=10):
    """Compute perplexity on validation set."""
    model.eval()
    total, n = 0, 0
    for i in range(0, min(nb * batch_size, len(vx) - batch_size), batch_size):
        x = vx[i : i + batch_size].to(DEVICE)
        y = vy[i : i + batch_size].to(DEVICE)
        logits = model(x)
        total += F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), y.reshape(-1)
        ).item()
        n += 1
    return float(np.exp(total / n)) if n > 0 else float("inf")


# ── Metrics ─────────────────────────────────────────────────
def within_vs_across(mat, block_map):
    """Separation: mean(within-group pairs) - mean(across-group pairs)."""
    nl = len(block_map)
    within_vals, across_vals = [], []
    for i in range(nl):
        for j in range(i + 1, nl):
            if block_map[i] == block_map[j]:
                within_vals.append(mat[i, j])
            else:
                across_vals.append(mat[i, j])

    if not within_vals or not across_vals:
        return 0.0, 0.0, 0.0

    wm = float(np.mean(within_vals))
    am = float(np.mean(across_vals))
    return wm, am, wm - am
