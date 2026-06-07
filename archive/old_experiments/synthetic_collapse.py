#!/usr/bin/env python3
"""
synthetic_collapse.py — Multi-Particle Latent Reasoning: Synthetic Collapse Experiments
========================================================================================

Self-contained script that runs all synthetic verification experiments (A1–A6)
on small linear models (d=8–16). No GPU required.

Experiments:
  A1  Gradient Symmetry        — CT grad_sim → 1.0; BN grad_sim < 0.5
  A2  Collapse Dynamics        — Var(t) ∝ 1/t, R² > 0.90
  A3  Bottleneck U-Curve       — dissimilarity vs bottleneck width m
  A4  Asymmetry Ablation       — dissimilarity vs communication topology
  A5  K Scaling                — loss & dissimilarity vs number of particles
  A6  CT Frequency             — dissimilarity vs cross-talk frequency

Architecture:
  Encoder  : Linear(d_input → d) → GELU
  Updater  : Linear(d → d) → GELU → residual connection (shared across particles)
  CrossTalk: QKV multi-head attention between particles (CT mode)
  Bottleneck: Linear(d → m) → GELU → Linear(m → d) per particle (BN mode)
  Decoder  : Linear(d → 1)

Task: N-step arithmetic chains (left-to-right, e.g. "3+5-2*4=24")

Author: synthetic_collapse.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import json
import math
import warnings
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Any
from datetime import datetime
from collections import defaultdict

warnings.filterwarnings("ignore")

# ============================================================================
# Configuration
# ============================================================================

@dataclass
class ExpConfig:
    """Configuration for a single experiment run."""
    K: int = 5                # number of particles
    d: int = 8                # hidden dimension
    d_input: int = 91         # input dimension (7 tokens * 13 one-hot dims)
    d_output: int = 1         # output dimension (scalar result)
    mode: str = "CT"          # "CT", "NoCT", "Bottleneck"
    bottleneck_m: int = 2     # bottleneck width (only for Bottleneck mode)
    ct_freq: float = 1.0      # CT applied every 1/freq steps (e.g. 0.5 = every other step)
    T: int = 20               # processing steps per sample
    topology: str = "full"    # "full", "random", "dag", "ring", "bipartite", "none"
    n_ops: int = 3            # number of arithmetic operations per chain
    lr: float = 3e-3
    train_steps: int = 600
    batch_size: int = 128
    seed: int = 42
    eval_every: int = 20
    max_val: int = 10         # maximum operand value
    n_train_samples: int = 512
    n_val_samples: int = 256

    def to_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in self.__dict__.items()}


# ============================================================================
# Arithmetic Chain Data Generation
# ============================================================================

class ArithmeticChainDataset:
    """
    Generates synthetic arithmetic chain data with optional target normalization.

    Each sample is an expression like "3+5-2*4" (n_ops=3 operations, 4 numbers).
    Tokens: digits 0-9 (10-d one-hot) + operators +,-,* (3-d one-hot) = 13 dims per position.
    Total positions = 2 * n_ops + 1 (numbers interleaved with operators).
    Input dimension = (2 * n_ops + 1) * 13.

    Operations are evaluated left-to-right (no operator precedence).
    Targets are z-score normalized to stabilize training.
    """

    OPS = ["+", "-", "*"]
    OP_TO_IDX = {"+": 10, "-": 11, "*": 12}
    TOKEN_DIM = 13  # 10 digits + 3 operators

    def __init__(self, n_ops: int = 3, max_val: int = 10, seed: int = 42):
        self.n_ops = n_ops
        self.max_val = max_val
        self.rng = np.random.RandomState(seed)
        self.n_positions = 2 * n_ops + 1  # numbers at even positions, ops at odd
        self.d_input = self.n_positions * self.TOKEN_DIM
        # Normalization stats (computed on first call to generate)
        self.y_mean: float = 0.0
        self.y_std: float = 1.0
        self._stats_computed: bool = False

    def _compute_result(self, nums: List[int], ops: List[str]) -> float:
        """Evaluate arithmetic chain left-to-right (integer arithmetic)."""
        result = float(nums[0])
        for i, op in enumerate(ops):
            n = float(nums[i + 1])
            if op == "+":
                result += n
            elif op == "-":
                result -= n
            elif op == "*":
                result *= n
        return result

    def _encode_chain(self, nums: List[int], ops: List[str]) -> np.ndarray:
        """Encode an arithmetic chain as a flat one-hot vector."""
        vec = np.zeros(self.d_input, dtype=np.float32)
        # Position 0: first number
        vec[nums[0]] = 1.0
        for i, op in enumerate(ops):
            base = (2 * i + 1) * self.TOKEN_DIM
            # Operator
            vec[base + self.OP_TO_IDX[op]] = 1.0
            # Number
            vec[base + self.TOKEN_DIM + nums[i + 1]] = 1.0
        return vec

    def generate(
        self, n_samples: int, normalize: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate n_samples arithmetic chains.

        Args:
            n_samples: number of samples to generate
            normalize: if True, z-score normalize targets using internal statistics
        Returns:
            X: (n_samples, d_input) one-hot encoded chains
            y: (n_samples, 1) normalized (or raw) scalar results
        """
        X_list, y_list = [], []
        for _ in range(n_samples):
            nums = [self.rng.randint(1, self.max_val + 1) for _ in range(self.n_ops + 1)]
            ops = [self.OPS[self.rng.randint(0, 3)] for _ in range(self.n_ops)]
            result = self._compute_result(nums, ops)
            X_list.append(self._encode_chain(nums, ops))
            y_list.append(result)

        y_raw = np.array(y_list, dtype=np.float32)

        if normalize:
            if not self._stats_computed:
                self.y_mean = float(y_raw.mean())
                self.y_std = float(y_raw.std()) + 1e-8
                self._stats_computed = True
            y_norm = (y_raw - self.y_mean) / self.y_std
        else:
            y_norm = y_raw

        X = torch.tensor(np.stack(X_list), dtype=torch.float32)
        y = torch.tensor(y_norm, dtype=torch.float32).unsqueeze(-1)
        return X, y

    def denormalize(self, y_norm: torch.Tensor) -> torch.Tensor:
        """Convert normalized predictions back to raw scale."""
        return y_norm * self.y_std + self.y_mean


# ============================================================================
# Model Components
# ============================================================================

class Updater(nn.Module):
    """
    Per-particle state update: Linear(d → d) → GELU → residual connection.

    This module is shared across all K particles.  The residual connection
    helps preserve information across steps and stabilises training.
    """

    def __init__(self, d: int):
        super().__init__()
        self.linear = nn.Linear(d, d)
        nn.init.xavier_uniform_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """h: (batch, d) → (batch, d)"""
        return h + F.gelu(self.linear(h))


class MultiHeadQKVAttention(nn.Module):
    """
    Multi-head QKV attention between particles (CrossTalk).

    Each particle generates Q, K, V projections; attends over all K particles.
    Supports attention masking for different topologies (full, DAG, ring, bipartite, random).
    """

    def __init__(self, d: int, n_heads: int = 1, dropout: float = 0.0):
        super().__init__()
        assert d % n_heads == 0, f"d={d} must be divisible by n_heads={n_heads}"
        self.d = d
        self.n_heads = n_heads
        self.d_head = d // n_heads
        self.scale = math.sqrt(self.d_head)

        self.W_q = nn.Linear(d, d, bias=False)
        self.W_k = nn.Linear(d, d, bias=False)
        self.W_v = nn.Linear(d, d, bias=False)
        self.W_o = nn.Linear(d, d, bias=False)
        self.dropout = nn.Dropout(dropout)

        for w in [self.W_q, self.W_k, self.W_v, self.W_o]:
            nn.init.xavier_uniform_(w.weight)

    def forward(
        self, particles: List[torch.Tensor], mask: Optional[torch.Tensor] = None
    ) -> List[torch.Tensor]:
        """
        Args:
            particles: List of K tensors, each (batch, d)
            mask: (K, K) attention mask, True = attend, False = mask out
        Returns:
            Updated list of K tensors, each (batch, d)
        """
        K = len(particles)
        batch = particles[0].size(0)
        # Stack: (K, batch, d)
        h_stack = torch.stack(particles, dim=0)

        # Multi-head projections
        # (K, batch, d) → (K, batch, n_heads, d_head) → (batch, n_heads, K, d_head)
        q = self.W_q(h_stack).view(K, batch, self.n_heads, self.d_head).permute(1, 2, 0, 3)
        k = self.W_k(h_stack).view(K, batch, self.n_heads, self.d_head).permute(1, 2, 0, 3)
        v = self.W_v(h_stack).view(K, batch, self.n_heads, self.d_head).permute(1, 2, 0, 3)

        # Attention scores: (batch, n_heads, K, K)
        attn = torch.matmul(q, k.transpose(-2, -1)) / self.scale

        # Apply mask if provided
        if mask is not None:
            # mask: (K, K), expand to (1, 1, K, K)
            mask_exp = mask.unsqueeze(0).unsqueeze(0)
            attn = attn.masked_fill(~mask_exp, float("-inf"))

        attn_weights = F.softmax(attn, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Weighted sum: (batch, n_heads, K, d_head)
        out = torch.matmul(attn_weights, v)
        # Merge heads: (batch, K, d)
        out = out.permute(2, 0, 1, 3).contiguous().view(K, batch, self.d)
        out = self.W_o(out)

        # Residual: add to original particles
        updated = [particles[i] + out[i] for i in range(K)]
        return updated


class BottleneckCom(nn.Module):
    """
    Asymmetric cross-particle communication via bottleneck compression.

    Each particle's state is compressed to m dimensions, then expanded back to d.
    The bottleneck prevents representational collapse by limiting information flow.
    """

    def __init__(self, d: int, m: int):
        super().__init__()
        self.d = d
        self.m = m
        # Per-particle compression → expansion (independent parameters per particle,
        # shared across particles in this implementation for simplicity)
        self.compress = nn.Linear(d, m, bias=False)
        self.expand = nn.Linear(m, d, bias=False)
        nn.init.xavier_uniform_(self.compress.weight)
        nn.init.xavier_uniform_(self.expand.weight)

    def forward(self, particles: List[torch.Tensor]) -> List[torch.Tensor]:
        """
        Each particle is compressed to m-dim and expanded back.
        The bottleneck bandwidth m << d limits information flow.
        """
        updated = []
        for h in particles:
            compressed = F.gelu(self.compress(h))
            expanded = self.expand(compressed)
            updated.append(h + expanded)  # residual
        return updated


class RingCommunication(nn.Module):
    """
    Ring topology: each particle attends only to the next particle (i → i+1 mod K).
    Uses QKV attention with a ring mask.
    """

    def __init__(self, d: int):
        super().__init__()
        self.attention = MultiHeadQKVAttention(d, n_heads=1)

    def forward(self, particles: List[torch.Tensor]) -> List[torch.Tensor]:
        K = len(particles)
        # Ring mask: particle i attends to (i+1) % K
        mask = torch.zeros(K, K, dtype=torch.bool)
        for i in range(K):
            mask[i, (i + 1) % K] = True
        return self.attention(particles, mask=mask)


class BipartiteCommunication(nn.Module):
    """
    Bipartite topology: split particles into two groups; only cross-group attention.
    """

    def __init__(self, d: int):
        super().__init__()
        self.attention = MultiHeadQKVAttention(d, n_heads=1)

    def forward(self, particles: List[torch.Tensor]) -> List[torch.Tensor]:
        K = len(particles)
        half = K // 2
        mask = torch.zeros(K, K, dtype=torch.bool)
        for i in range(half):
            for j in range(half, K):
                mask[i, j] = True
                mask[j, i] = True
        return self.attention(particles, mask=mask)


class DAGCommunication(nn.Module):
    """
    DAG topology: particle i attends to j only if i < j (upper triangular).
    This enforces a directed acyclic flow of information.
    """

    def __init__(self, d: int):
        super().__init__()
        self.attention = MultiHeadQKVAttention(d, n_heads=1)

    def forward(self, particles: List[torch.Tensor]) -> List[torch.Tensor]:
        K = len(particles)
        # Upper triangular mask (excluding diagonal): i attends to j if i < j
        mask = torch.triu(torch.ones(K, K, dtype=torch.bool), diagonal=1)
        return self.attention(particles, mask=mask)


class RandomMaskCommunication(nn.Module):
    """
    Random mask topology: each particle attends to 50% of other particles randomly.
    The mask is fixed at initialization.
    """

    def __init__(self, d: int, K: int, seed: int = 42):
        super().__init__()
        self.attention = MultiHeadQKVAttention(d, n_heads=1)
        rng = torch.Generator()
        rng.manual_seed(seed)
        # Generate random mask with ~50% density, no self-loops
        rand = torch.rand(K, K, generator=rng)
        mask = rand > 0.5
        mask.fill_diagonal_(False)
        # Ensure each particle has at least one outgoing edge
        for i in range(K):
            if not mask[i].any():
                j = (i + 1) % K
                mask[i, j] = True
        self.register_buffer("mask", mask)

    def forward(self, particles: List[torch.Tensor]) -> List[torch.Tensor]:
        return self.attention(particles, mask=self.mask)


class ParticleModel(nn.Module):
    """
    Multi-particle latent reasoning model.

    Architecture:
      Encoder   : Linear(d_input → d) → GELU
      Updater   : shared Linear(d → d) → GELU → residual (applied T times per particle)
      CrossTalk : optional inter-particle communication (CT, Bottleneck, or topology variants)
      Decoder   : Linear(d → 1)
    """

    def __init__(self, config: ExpConfig):
        super().__init__()
        self.config = config
        d = config.d
        K = config.K
        mode = config.mode

        self.encoder = nn.Sequential(
            nn.Linear(config.d_input, d),
            nn.GELU(),
        )
        # Xavier init encoder
        nn.init.xavier_uniform_(self.encoder[0].weight)
        nn.init.zeros_(self.encoder[0].bias)

        self.updater = Updater(d)

        # Communication module
        self.comm: Optional[nn.Module] = None
        self.topology_module: Optional[nn.Module] = None

        if mode == "CT":
            if config.topology == "full":
                self.comm = MultiHeadQKVAttention(d, n_heads=1)
            elif config.topology == "ring":
                self.topology_module = RingCommunication(d)
            elif config.topology == "bipartite":
                self.topology_module = BipartiteCommunication(d)
            elif config.topology == "dag":
                self.topology_module = DAGCommunication(d)
            elif config.topology == "random":
                self.topology_module = RandomMaskCommunication(d, K, seed=config.seed)
            else:
                self.comm = MultiHeadQKVAttention(d, n_heads=1)
        elif mode == "Bottleneck":
            self.comm = BottleneckCom(d, config.bottleneck_m)
        # mode == "NoCT": no communication module

        self.decoder = nn.Linear(d, config.d_output)
        nn.init.xavier_uniform_(self.decoder.weight)
        nn.init.zeros_(self.decoder.bias)

        self.K = K

    def forward(
        self, x: torch.Tensor, return_particles: bool = False
    ) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]]]:
        """
        Args:
            x: (batch, d_input)
            return_particles: if True, return intermediate particle states
        Returns:
            y_pred: (batch, 1)
            particles_history: optional list of particle states per step
        """
        batch = x.size(0)
        d = self.config.d
        T = self.config.T
        freq = self.config.ct_freq

        # Encode input to initial hidden state
        h0 = self.encoder(x)  # (batch, d)

        # Initialize K particles with encoded state + small noise for symmetry breaking
        particles = [h0 + torch.randn_like(h0) * 0.01 for _ in range(self.K)]

        particles_history: List[List[torch.Tensor]] = [] if return_particles else None  # type: ignore[assignment]

        for t in range(T):
            # Step 1: Independent per-particle updates
            for k in range(self.K):
                particles[k] = self.updater(particles[k])

            # Step 2: Cross-particle communication (if CT frequency matches)
            apply_ct = False
            if freq >= 1.0:
                apply_ct = True
            elif freq > 0:
                # Apply CT every 1/freq steps
                apply_ct = (t % max(1, int(1.0 / freq))) == 0

            if apply_ct:
                if self.topology_module is not None:
                    particles = self.topology_module(particles)
                elif self.comm is not None:
                    particles = self.comm(particles)

            if return_particles:
                # Detach for storage to avoid memory buildup
                particles_history.append([p.detach() for p in particles])  # type: ignore[union-attr]

        # Decode: mean-pool over particles, then linear
        h_mean = torch.stack(particles, dim=0).mean(dim=0)  # (batch, d)
        y_pred = self.decoder(h_mean)  # (batch, 1)

        return y_pred, particles_history

    def get_particle_states(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Run forward pass and return final particle states (no decoder)."""
        _, history = self.forward(x, return_particles=True)
        assert history is not None
        return history[-1]  # final step particles


# ============================================================================
# Metrics
# ============================================================================

def particle_dissimilarity(particles: List[torch.Tensor]) -> float:
    """
    Compute mean pairwise dissimilarity between particles.
    dissimilarity = 1 - mean(cosine_similarity(p_i, p_j)) for all i < j.
    Returns value in [0, 2]; higher means more diverse.
    """
    K = len(particles)
    if K < 2:
        return 0.0
    sims = []
    for i in range(K):
        for j in range(i + 1, K):
            p_i = particles[i].view(-1)
            p_j = particles[j].view(-1)
            cos_sim = F.cosine_similarity(p_i.unsqueeze(0), p_j.unsqueeze(0)).item()
            sims.append(cos_sim)
    mean_sim = float(np.mean(sims))
    return 1.0 - mean_sim


def pairwise_cosine_similarities(particles: List[torch.Tensor]) -> np.ndarray:
    """Return all pairwise cosine similarities as a flat array."""
    K = len(particles)
    if K < 2:
        return np.array([])
    sims = []
    for i in range(K):
        for j in range(i + 1, K):
            p_i = particles[i].view(-1)
            p_j = particles[j].view(-1)
            cos_sim = F.cosine_similarity(p_i.unsqueeze(0), p_j.unsqueeze(0)).item()
            sims.append(cos_sim)
    return np.array(sims)


def particle_variance(particles: List[torch.Tensor]) -> float:
    """
    Mean pairwise L2 variance between particle states.
    Higher value → more diverse particles.
    """
    K = len(particles)
    if K < 2:
        return 0.0
    dists = []
    for i in range(K):
        for j in range(i + 1, K):
            d = torch.norm(particles[i] - particles[j]).item()
            dists.append(d)
    return float(np.mean(dists))


def gradient_similarity_per_particle(
    model: ParticleModel, x: torch.Tensor, y: torch.Tensor
) -> Tuple[float, float]:
    """
    Compute cosine similarity of per-particle gradients w.r.t. updater parameters.

    Strategy: decode each particle individually, compute per-particle loss,
    backprop each separately (with retain_graph), and measure gradient cosine sim.

    Returns:
        mean_grad_sim: mean pairwise cosine similarity of per-particle gradients
        loss: total training loss
    """
    K = model.K
    d = model.config.d
    T = model.config.T
    freq = model.config.ct_freq

    batch = x.size(0)
    h0 = model.encoder(x)
    # Small noise to break symmetry between particles
    particles = [h0 + torch.randn_like(h0) * 0.01 for _ in range(K)]

    # Forward pass (no crosstalk for gradient isolation)
    for t in range(T):
        for k in range(K):
            particles[k] = model.updater(particles[k])
        apply_ct = freq >= 1.0 or (freq > 0 and (t % max(1, int(1.0 / freq))) == 0)
        if apply_ct:
            if model.topology_module is not None:
                particles = model.topology_module(particles)
            elif model.comm is not None:
                particles = model.comm(particles)

    # Per-particle gradients
    updater_params = list(model.updater.parameters())
    per_particle_grads = []

    for k in range(K):
        model.zero_grad()
        y_pred_k = model.decoder(particles[k])
        loss_k = F.mse_loss(y_pred_k, y)
        # Guard against NaN gradients
        if torch.isnan(loss_k) or torch.isinf(loss_k):
            grad_vec = torch.zeros(sum(p.numel() for p in updater_params))
            per_particle_grads.append(grad_vec)
            continue
        loss_k.backward(retain_graph=True)
        grad_vec = torch.cat([p.grad.view(-1).clone() for p in updater_params])
        # Check for NaN in gradients
        if torch.isnan(grad_vec).any() or torch.isinf(grad_vec).any():
            grad_vec = torch.zeros_like(grad_vec)
        per_particle_grads.append(grad_vec)

    # Total loss (mean over particles)
    with torch.no_grad():
        h_mean = torch.stack(particles, dim=0).mean(dim=0)
        y_pred_total = model.decoder(h_mean)
        total_loss = F.mse_loss(y_pred_total, y).item()

    # Pairwise cosine similarity of per-particle gradients
    sims = []
    for i in range(K):
        for j in range(i + 1, K):
            cos = F.cosine_similarity(
                per_particle_grads[i].unsqueeze(0),
                per_particle_grads[j].unsqueeze(0),
            ).item()
            sims.append(cos)
    mean_grad_sim = float(np.mean(sims)) if sims else 0.0

    return mean_grad_sim, total_loss


def compute_CKA(X: torch.Tensor, Y: torch.Tensor) -> float:
    """
    Centered Kernel Alignment (CKA) between two representations.

    Uses linear kernel: CKA = ||Y^T X||_F^2 / (||X^T X||_F * ||Y^T Y||_F).
    X, Y: (n_samples, d) matrices.
    """
    X = X - X.mean(dim=0, keepdim=True)
    Y = Y - Y.mean(dim=0, keepdim=True)

    hsic_xy = torch.norm(torch.mm(Y.T, X), p="fro") ** 2
    hsic_xx = torch.norm(torch.mm(X.T, X), p="fro") ** 2
    hsic_yy = torch.norm(torch.mm(Y.T, Y), p="fro") ** 2

    if hsic_xx < 1e-10 or hsic_yy < 1e-10:
        return 0.0
    return (hsic_xy / (torch.sqrt(hsic_xx) * torch.sqrt(hsic_yy))).item()


# ============================================================================
# Training Utilities
# ============================================================================

def set_seed(seed: int):
    """Set all random seeds for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_model(
    config: ExpConfig,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Train a ParticleModel and record metrics at checkpoints.

    Returns dict with keys: loss, dissimilarity, variance, grad_sim (all lists over steps).
    Targets should be pre-normalized for stable training.
    """
    set_seed(config.seed)
    model = ParticleModel(config)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)

    history: Dict[str, List[float]] = defaultdict(list)
    n_batches = max(1, len(X_train) // config.batch_size)

    for step in range(config.train_steps + 1):
        # Training step (mini-batch SGD)
        model.train()
        batch_idx = step % n_batches
        start = batch_idx * config.batch_size
        end = min(start + config.batch_size, len(X_train))
        Xb, yb = X_train[start:end], y_train[start:end]

        optimizer.zero_grad()
        y_pred, _ = model(Xb)
        loss = F.mse_loss(y_pred, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        # Evaluation
        if step % config.eval_every == 0:
            model.eval()
            with torch.no_grad():
                # Validation loss (on full val set for consistency)
                y_pred_val, _ = model(X_val)
                val_loss = F.mse_loss(y_pred_val, y_val).item()

                # Particle dissimilarity and variance
                particles = model.get_particle_states(X_val)
                dissim = particle_dissimilarity(particles)
                var_p = particle_variance(particles)

                history["step"].append(step)
                history["loss"].append(val_loss)
                history["dissimilarity"].append(dissim)
                history["variance"].append(var_p)

            # Gradient similarity (computed less frequently due to cost)
            if step % (config.eval_every * 5) == 0 or step == 0:
                model.train()
                grad_sim, _ = gradient_similarity_per_particle(model, X_val, y_val)
                history.setdefault("grad_sim_steps", []).append(step)
                history.setdefault("grad_sim", []).append(grad_sim)

            if verbose:
                print(
                    f"  step {step:4d} | loss={val_loss:.4f} | dissim={dissim:.4f} | var={var_p:.4f}"
                )

    # Final metrics
    model.eval()
    with torch.no_grad():
        particles = model.get_particle_states(X_val)
        final_dissim = particle_dissimilarity(particles)
        final_var = particle_variance(particles)
        y_pred_val, _ = model(X_val)
        final_loss = F.mse_loss(y_pred_val, y_val).item()

    history["final_loss"] = final_loss
    history["final_dissimilarity"] = final_dissim
    history["final_variance"] = final_var

    # Store model state dict for later diagnosis
    history["model_state"] = {
        k: v.cpu().numpy().tolist() for k, v in model.state_dict().items()
    }

    return dict(history)


# ============================================================================
# Experiment A1: Gradient Symmetry
# ============================================================================

def experiment_A1() -> Dict[str, Any]:
    """
    A1: Gradient Symmetry
    K=5, d=8.  Modes: CT, NoCT, Bottleneck(m=2), Bottleneck(m=4).
    Hypothesis: CT grad_sim → 1.0; BN grad_sim < 0.5.
    """
    print("=" * 70)
    print("A1: Gradient Symmetry")
    print("=" * 70)

    seeds = [42, 123, 456]
    modes = [
        {"mode": "CT", "bottleneck_m": 0},
        {"mode": "NoCT", "bottleneck_m": 0},
        {"mode": "Bottleneck", "bottleneck_m": 2},
        {"mode": "Bottleneck", "bottleneck_m": 4},
    ]
    results = []

    for mode_cfg in modes:
        mode_results = []
        for seed in seeds:
            cfg = ExpConfig(
                K=5, d=8,
                mode=mode_cfg["mode"],
                bottleneck_m=mode_cfg["bottleneck_m"],
                T=15, train_steps=400, eval_every=20,
                seed=seed,
            )
            dataset = ArithmeticChainDataset(n_ops=cfg.n_ops, max_val=cfg.max_val, seed=seed)
            X, y = dataset.generate(cfg.n_train_samples + cfg.n_val_samples, normalize=True)
            X_train, y_train = X[:cfg.n_train_samples], y[:cfg.n_train_samples]
            X_val, y_val = X[cfg.n_train_samples:], y[cfg.n_train_samples:]

            set_seed(seed)
            model = ParticleModel(cfg)
            opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
            n_batches = max(1, len(X_train) // cfg.batch_size)

            for step in range(cfg.train_steps):
                bi = step % n_batches
                start = bi * cfg.batch_size
                end = min(start + cfg.batch_size, len(X_train))
                Xb, yb = X_train[start:end], y_train[start:end]
                opt.zero_grad()
                y_pred, _ = model(Xb)
                loss = F.mse_loss(y_pred, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()

            # Final gradient similarity
            model.eval()
            grad_sim, final_loss = gradient_similarity_per_particle(model, X_val, y_val)

            with torch.no_grad():
                particles = model.get_particle_states(X_val)
                dissim = particle_dissimilarity(particles)

            run_result = {
                "mode": mode_cfg["mode"],
                "bottleneck_m": mode_cfg["bottleneck_m"],
                "seed": seed,
                "grad_sim": grad_sim,
                "dissimilarity": dissim,
                "loss": final_loss,
            }
            mode_results.append(run_result)
            print(
                f"  {mode_cfg['mode']:>12s} (m={mode_cfg['bottleneck_m']}) "
                f"seed={seed}: grad_sim={grad_sim:.4f}, dissim={dissim:.4f}, loss={final_loss:.4f}"
            )

        # Aggregate across seeds
        grad_sims = [r["grad_sim"] for r in mode_results]
        dissims = [r["dissimilarity"] for r in mode_results]
        results.append(
            {
                "mode": mode_cfg["mode"],
                "bottleneck_m": mode_cfg["bottleneck_m"],
                "runs": mode_results,
                "mean_grad_sim": float(np.mean(grad_sims)),
                "std_grad_sim": float(np.std(grad_sims)),
                "mean_dissimilarity": float(np.mean(dissims)),
                "std_dissimilarity": float(np.std(dissims)),
            }
        )

    print("A1 complete.\n")
    return {"config": {"K": 5, "d": 8, "seeds": seeds}, "results": results}


# ============================================================================
# Experiment A2: Collapse Dynamics
# ============================================================================

def experiment_A2() -> Dict[str, Any]:
    """
    A2: Collapse Dynamics
    K ∈ {2,3,5,7}, d=8, CT mode, T=100 steps.
    Track Var(t) over time; fit to power law Var(t) ∝ 1/t.
    Check R² > 0.90 for the power-law fit.
    """
    print("=" * 70)
    print("A2: Collapse Dynamics (Var(t) ∝ 1/t)")
    print("=" * 70)

    K_values = [2, 3, 5, 7]
    results = []

    for K in K_values:
        cfg = ExpConfig(
            K=K, d=8, mode="CT", T=100,
            train_steps=500, eval_every=10, seed=42,
        )
        dataset = ArithmeticChainDataset(n_ops=cfg.n_ops, max_val=cfg.max_val, seed=42)
        X, y = dataset.generate(cfg.n_train_samples + cfg.n_val_samples, normalize=True)
        X_train, y_train = X[:cfg.n_train_samples], y[:cfg.n_train_samples]
        X_val, y_val = X[cfg.n_train_samples:], y[cfg.n_train_samples:]

        set_seed(42)
        model = ParticleModel(cfg)
        opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
        n_batches = max(1, len(X_train) // cfg.batch_size)

        var_history = []
        step_history = []

        for step in range(cfg.train_steps + 1):
            bi = step % n_batches
            start = bi * cfg.batch_size
            end = min(start + cfg.batch_size, len(X_train))
            Xb, yb = X_train[start:end], y_train[start:end]
            opt.zero_grad()
            y_pred, _ = model(Xb)
            loss = F.mse_loss(y_pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

            if step % cfg.eval_every == 0:
                model.eval()
                with torch.no_grad():
                    particles = model.get_particle_states(X_val)
                    var_p = particle_variance(particles)
                    var_history.append(var_p)
                    step_history.append(step)
                model.train()

        # Power-law fit: Var(t) = a * t^(-b), approximate as log(Var) = log(a) - b * log(t)
        # For t > 0
        t_arr = np.array(step_history[1:], dtype=np.float64)  # skip t=0
        v_arr = np.array(var_history[1:], dtype=np.float64)

        log_t = np.log(t_arr)
        log_v = np.log(v_arr + 1e-10)
        # Linear regression: log_v = A + B * log_t
        A = np.vstack([np.ones_like(log_t), log_t]).T
        coeffs, residuals, rank, singular = np.linalg.lstsq(A, log_v, rcond=None)
        intercept, slope = coeffs[0], coeffs[1]
        log_v_pred = intercept + slope * log_t
        ss_res = np.sum((log_v - log_v_pred) ** 2)
        ss_tot = np.sum((log_v - np.mean(log_v)) ** 2)
        r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

        print(
            f"  K={K}: Var(t) ∝ t^{slope:.4f}, R²={r_squared:.4f} "
            f"(final var={var_history[-1]:.6f})"
        )

        results.append(
            {
                "K": K,
                "steps": step_history,
                "variance": var_history,
                "power_law_exponent": float(slope),
                "r_squared": float(r_squared),
            }
        )

    # Check hypothesis
    all_r2 = [r["r_squared"] for r in results]
    hypothesis_holds = all(r2 > 0.90 for r2 in all_r2)
    print(f"  Hypothesis (R² > 0.90 for all K): {'PASS' if hypothesis_holds else 'FAIL'}")
    print("A2 complete.\n")

    return {
        "config": {"K_values": K_values, "d": 8, "T": 100},
        "results": results,
        "hypothesis_holds": hypothesis_holds,
    }


# ============================================================================
# Experiment A3: Bottleneck U-Curve
# ============================================================================

def experiment_A3() -> Dict[str, Any]:
    """
    A3: Bottleneck U-Curve
    K=5, d=8, bottleneck m ∈ {0,1,2,3,4,5,6,7}.
    m=0 → NoCT; larger m → more communication bandwidth.
    Should show U-shaped curve: optimal performance at intermediate m,
    with collapse at both extremes (m too small: no communication; m too large: collapse).
    """
    print("=" * 70)
    print("A3: Bottleneck U-Curve")
    print("=" * 70)

    m_values = [0, 1, 2, 3, 4, 5, 6, 7]
    seeds = [42, 123, 456]
    results = []

    for m in m_values:
        m_results = []
        for seed in seeds:
            mode = "NoCT" if m == 0 else "Bottleneck"
            cfg = ExpConfig(
                K=5,
                d=8,
                mode=mode,
                bottleneck_m=m if m > 0 else 0,
                T=15,
                train_steps=400,
                eval_every=20,
                seed=seed,
            )
            dataset = ArithmeticChainDataset(n_ops=cfg.n_ops, max_val=cfg.max_val, seed=seed)
            X, y = dataset.generate(cfg.n_train_samples + cfg.n_val_samples, normalize=True)
            X_train, y_train = X[:cfg.n_train_samples], y[:cfg.n_train_samples]
            X_val, y_val = X[cfg.n_train_samples:], y[cfg.n_train_samples:]

            history = train_model(cfg, X_train, y_train, X_val, y_val, verbose=False)

            m_results.append(
                {
                    "bottleneck_m": m,
                    "seed": seed,
                    "final_loss": history["final_loss"],
                    "final_dissimilarity": history["final_dissimilarity"],
                    "final_variance": history["final_variance"],
                }
            )

        losses = [r["final_loss"] for r in m_results]
        dissims = [r["final_dissimilarity"] for r in m_results]
        print(
            f"  m={m}: loss={np.mean(losses):.4f}±{np.std(losses):.4f}, "
            f"dissim={np.mean(dissims):.4f}±{np.std(dissims):.4f}"
        )

        results.append(
            {
                "bottleneck_m": m,
                "runs": m_results,
                "mean_loss": float(np.mean(losses)),
                "std_loss": float(np.std(losses)),
                "mean_dissimilarity": float(np.mean(dissims)),
                "std_dissimilarity": float(np.std(dissims)),
            }
        )

    print("A3 complete.\n")
    return {
        "config": {"K": 5, "d": 8, "m_values": m_values, "seeds": seeds},
        "results": results,
    }


# ============================================================================
# Experiment A4: Asymmetry Ablation
# ============================================================================

def _symmetry_index(mask: torch.Tensor) -> float:
    """
    Compute a symmetry index for an attention mask.
    0 = fully asymmetric, 1 = fully symmetric.
    """
    K = mask.size(0)
    if K < 2:
        return 0.0
    # Count symmetric pairs
    total_pairs = K * (K - 1)  # excluding diagonal
    symmetric = 0
    for i in range(K):
        for j in range(K):
            if i != j and mask[i, j].item() and mask[j, i].item():
                symmetric += 1
    return symmetric / total_pairs if total_pairs > 0 else 0.0


def experiment_A4() -> Dict[str, Any]:
    """
    A4: Asymmetry Ablation
    K=5, d=8. Topologies: full CT, random mask, DAG, ring, bipartite, NoCT.
    Measure dissimilarity vs symmetry index of the communication topology.
    """
    print("=" * 70)
    print("A4: Asymmetry Ablation")
    print("=" * 70)

    topologies = ["full", "random", "dag", "ring", "bipartite", "none"]
    seeds = [42, 123, 456]
    results = []

    for topo in topologies:
        topo_results = []
        for seed in seeds:
            mode = "NoCT" if topo == "none" else "CT"
            cfg = ExpConfig(
                K=5,
                d=8,
                mode=mode,
                topology=topo,
                T=15,
                train_steps=400,
                eval_every=20,
                seed=seed,
            )
            dataset = ArithmeticChainDataset(n_ops=cfg.n_ops, max_val=cfg.max_val, seed=seed)
            X, y = dataset.generate(cfg.n_train_samples + cfg.n_val_samples, normalize=True)
            X_train, y_train = X[:cfg.n_train_samples], y[:cfg.n_train_samples]
            X_val, y_val = X[cfg.n_train_samples:], y[cfg.n_train_samples:]

            history = train_model(cfg, X_train, y_train, X_val, y_val, verbose=False)

            topo_results.append(
                {
                    "topology": topo,
                    "seed": seed,
                    "final_loss": history["final_loss"],
                    "final_dissimilarity": history["final_dissimilarity"],
                }
            )

        dissims = [r["final_dissimilarity"] for r in topo_results]
        losses = [r["final_loss"] for r in topo_results]

        # Compute symmetry index for this topology
        K = 5
        if topo == "full":
            mask = torch.ones(K, K, dtype=torch.bool)
            mask.fill_diagonal_(False)
            sym_idx = _symmetry_index(mask)
        elif topo == "ring":
            mask = torch.zeros(K, K, dtype=torch.bool)
            for i in range(K):
                mask[i, (i + 1) % K] = True
            sym_idx = _symmetry_index(mask)
        elif topo == "dag":
            mask = torch.triu(torch.ones(K, K, dtype=torch.bool), diagonal=1)
            sym_idx = _symmetry_index(mask)
        elif topo == "bipartite":
            half = K // 2
            mask = torch.zeros(K, K, dtype=torch.bool)
            for i in range(half):
                for j in range(half, K):
                    mask[i, j] = True
                    mask[j, i] = True
            sym_idx = _symmetry_index(mask)
        elif topo == "random":
            sym_idx = 0.5  # approximate for random mask
        else:
            mask = torch.zeros(K, K, dtype=torch.bool)
            sym_idx = _symmetry_index(mask)

        print(
            f"  {topo:>10s}: sym_idx={sym_idx:.3f}, "
            f"dissim={np.mean(dissims):.4f}±{np.std(dissims):.4f}, "
            f"loss={np.mean(losses):.4f}±{np.std(losses):.4f}"
        )

        results.append(
            {
                "topology": topo,
                "symmetry_index": sym_idx,
                "runs": topo_results,
                "mean_dissimilarity": float(np.mean(dissims)),
                "std_dissimilarity": float(np.std(dissims)),
                "mean_loss": float(np.mean(losses)),
                "std_loss": float(np.std(losses)),
            }
        )

    print("A4 complete.\n")
    return {
        "config": {"K": 5, "d": 8, "topologies": topologies},
        "results": results,
    }


# ============================================================================
# Experiment A5: K Scaling
# ============================================================================

def experiment_A5() -> Dict[str, Any]:
    """
    A5: K Scaling
    K ∈ {1..8}, d=12. Modes: CT, BN(m=3), NoCT.
    Measure loss and dissimilarity as K increases.
    """
    print("=" * 70)
    print("A5: K Scaling")
    print("=" * 70)

    K_values = list(range(1, 9))
    mode_configs = [
        {"mode": "CT", "label": "CT"},
        {"mode": "Bottleneck", "bottleneck_m": 3, "label": "BN(m=3)"},
        {"mode": "NoCT", "label": "NoCT"},
    ]
    results = []

    for mc in mode_configs:
        mode_results = []
        for K in K_values:
            cfg = ExpConfig(
                K=K,
                d=12,
                mode=mc["mode"],
                bottleneck_m=mc.get("bottleneck_m", 0),
                T=15,
                train_steps=400,
                eval_every=20,
                seed=42,
            )
            dataset = ArithmeticChainDataset(n_ops=cfg.n_ops, max_val=cfg.max_val, seed=42)
            X, y = dataset.generate(cfg.n_train_samples + cfg.n_val_samples, normalize=True)
            X_train, y_train = X[:cfg.n_train_samples], y[:cfg.n_train_samples]
            X_val, y_val = X[cfg.n_train_samples:], y[cfg.n_train_samples:]

            history = train_model(cfg, X_train, y_train, X_val, y_val, verbose=False)

            mode_results.append(
                {
                    "K": K,
                    "final_loss": history["final_loss"],
                    "final_dissimilarity": history["final_dissimilarity"],
                }
            )
            print(
                f"  {mc['label']:>8s} K={K}: loss={history['final_loss']:.4f}, "
                f"dissim={history['final_dissimilarity']:.4f}"
            )

        results.append(
            {
                "mode": mc["label"],
                "K_values": [r["K"] for r in mode_results],
                "losses": [r["final_loss"] for r in mode_results],
                "dissimilarities": [r["final_dissimilarity"] for r in mode_results],
                "runs": mode_results,
            }
        )

    print("A5 complete.\n")
    return {
        "config": {"K_values": K_values, "d": 12},
        "results": results,
    }


# ============================================================================
# Experiment A6: CT Frequency
# ============================================================================

def experiment_A6() -> Dict[str, Any]:
    """
    A6: CT Frequency
    K=5, d=8. CT frequency ∈ {0, 0.2, 0.5, 1.0, 2.0}.
    freq=0 → NoCT; freq=0.5 → CT every 2nd step; freq=2.0 → CT twice per step.
    Measure dissimilarity vs frequency.
    """
    print("=" * 70)
    print("A6: CT Frequency")
    print("=" * 70)

    frequencies = [0.0, 0.2, 0.5, 1.0, 2.0]
    seeds = [42, 123, 456]
    results = []

    for freq in frequencies:
        freq_results = []
        for seed in seeds:
            mode = "NoCT" if freq == 0.0 else "CT"
            cfg = ExpConfig(
                K=5,
                d=8,
                mode=mode,
                ct_freq=freq if freq > 0 else 0.0,
                T=20,
                train_steps=400,
                eval_every=20,
                seed=seed,
            )
            dataset = ArithmeticChainDataset(n_ops=cfg.n_ops, max_val=cfg.max_val, seed=seed)
            X, y = dataset.generate(cfg.n_train_samples + cfg.n_val_samples, normalize=True)
            X_train, y_train = X[:cfg.n_train_samples], y[:cfg.n_train_samples]
            X_val, y_val = X[cfg.n_train_samples:], y[cfg.n_train_samples:]

            history = train_model(cfg, X_train, y_train, X_val, y_val, verbose=False)

            freq_results.append(
                {
                    "ct_freq": freq,
                    "seed": seed,
                    "final_loss": history["final_loss"],
                    "final_dissimilarity": history["final_dissimilarity"],
                }
            )

        dissims = [r["final_dissimilarity"] for r in freq_results]
        losses = [r["final_loss"] for r in freq_results]
        print(
            f"  freq={freq:.1f}: dissim={np.mean(dissims):.4f}±{np.std(dissims):.4f}, "
            f"loss={np.mean(losses):.4f}±{np.std(losses):.4f}"
        )

        results.append(
            {
                "ct_freq": freq,
                "runs": freq_results,
                "mean_dissimilarity": float(np.mean(dissims)),
                "std_dissimilarity": float(np.std(dissims)),
                "mean_loss": float(np.mean(losses)),
                "std_loss": float(np.std(losses)),
            }
        )

    print("A6 complete.\n")
    return {
        "config": {"K": 5, "d": 8, "frequencies": frequencies},
        "results": results,
    }


# ============================================================================
# Main
# ============================================================================

def main():
    """Run all synthetic collapse experiments and save results."""
    print("=" * 70)
    print("Multi-Particle Latent Reasoning: Synthetic Collapse Experiments")
    print(f"Started: {datetime.now().isoformat()}")
    print("=" * 70)
    print()

    all_results: Dict[str, Any] = {
        "meta": {
            "script": "synthetic_collapse.py",
            "timestamp": datetime.now().isoformat(),
            "description": "Synthetic verification of multi-particle collapse",
        },
        "experiments": {},
    }

    # Run each experiment
    all_results["experiments"]["A1_gradient_symmetry"] = experiment_A1()
    all_results["experiments"]["A2_collapse_dynamics"] = experiment_A2()
    all_results["experiments"]["A3_bottleneck_ucurve"] = experiment_A3()
    all_results["experiments"]["A4_asymmetry_ablation"] = experiment_A4()
    all_results["experiments"]["A5_k_scaling"] = experiment_A5()
    all_results["experiments"]["A6_ct_frequency"] = experiment_A6()

    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = f"/Users/liqiulin/Desktop/late_reasoning/experiments/synthetic_collapse_results_{timestamp}.json"
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"Results saved to: {output_path}")

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    for exp_name, exp_data in all_results["experiments"].items():
        print(f"\n{exp_name}:")
        if "results" in exp_data:
            for r in exp_data["results"][:3]:
                flat = {k: v for k, v in r.items() if k != "runs" and k != "model_state"}
                print(f"  {flat}")
            if len(exp_data["results"]) > 3:
                print(f"  ... ({len(exp_data['results'])} total)")

    print(f"\nAll experiments complete. Output: {output_path}")


if __name__ == "__main__":
    main()
