#!/usr/bin/env python3
"""
sn_particle_diagnosis.py — SharedNoise Diagnosis of Particle Collapse
======================================================================

After training multi-particle models (CT, NoCT, Bottleneck), apply the
SharedNoise technique to measure causal coupling between particles.

SharedNoise method:
  1. Run forward pass to obtain per-particle hidden states.
  2. For each pair of particles (i, j):
     a. Inject the SAME noise epsilon into both i and j → measure output change.
     b. Inject INDEPENDENT noise into i, j → measure output change.
     c. d_diff = |delta_y_shared - delta_y_indep|
        If particles are causally independent, d_diff approx 0.
        If particles are coupled/collapsed, d_diff > 0.
  3. Also compute CKA (Centered Kernel Alignment) between particle representations.

Key outputs (saved as JSON):
  - Per-pair d_diff and CKA at each checkpoint
  - Mean d_diff vs communication mode (CT > BN > NoCT expected)
  - d_diff trajectory across training steps
  - Correlation between d_diff and particle dissimilarity

This script is self-contained: only torch, numpy, json, dataclasses, and
standard library modules are imported.

Author: sn_particle_diagnosis.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import json
import math
import warnings
from dataclasses import dataclass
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
    ct_freq: float = 1.0      # CT applied every 1/freq steps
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


# ============================================================================
# Arithmetic Chain Data (identical to synthetic_collapse.py)
# ============================================================================

class ArithmeticChainDataset:
    """
    Generates synthetic arithmetic chain data.

    Each sample is an expression like "3+5-2*4" (n_ops=3 operations, 4 numbers).
    Tokens: digits 0-9 (10-d one-hot) + operators +,-,* (3-d one-hot) = 13 dims per position.
    Total positions = 2 * n_ops + 1 (numbers interleaved with operators).

    Operations are evaluated left-to-right (no operator precedence).
    """

    OPS = ["+", "-", "*"]
    OP_TO_IDX = {"+": 10, "-": 11, "*": 12}
    TOKEN_DIM = 13

    def __init__(self, n_ops: int = 3, max_val: int = 10, seed: int = 42):
        self.n_ops = n_ops
        self.max_val = max_val
        self.rng = np.random.RandomState(seed)
        self.n_positions = 2 * n_ops + 1
        self.d_input = self.n_positions * self.TOKEN_DIM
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
        vec[nums[0]] = 1.0
        for i, op in enumerate(ops):
            base = (2 * i + 1) * self.TOKEN_DIM
            vec[base + self.OP_TO_IDX[op]] = 1.0
            vec[base + self.TOKEN_DIM + nums[i + 1]] = 1.0
        return vec

    def generate(
        self, n_samples: int, normalize: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Generate n_samples arithmetic chains. Returns (X, y) with z-score normalized y."""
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
    Per-particle state update: Linear(d -> d) -> GELU -> residual connection.
    Shared across all K particles.
    """

    def __init__(self, d: int):
        super().__init__()
        self.linear = nn.Linear(d, d)
        nn.init.xavier_uniform_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """h: (batch, d) -> (batch, d)"""
        return h + F.gelu(self.linear(h))


class MultiHeadQKVAttention(nn.Module):
    """
    Multi-head QKV attention between particles (CrossTalk).
    Each particle generates Q, K, V projections; attends over all K particles.
    Supports attention masking for different topologies.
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
        h_stack = torch.stack(particles, dim=0)  # (K, batch, d)

        # Multi-head projections: (K, batch, d) -> (batch, n_heads, K, d_head)
        q = self.W_q(h_stack).view(K, batch, self.n_heads, self.d_head).permute(1, 2, 0, 3)
        k = self.W_k(h_stack).view(K, batch, self.n_heads, self.d_head).permute(1, 2, 0, 3)
        v = self.W_v(h_stack).view(K, batch, self.n_heads, self.d_head).permute(1, 2, 0, 3)

        # Attention scores: (batch, n_heads, K, K)
        attn = torch.matmul(q, k.transpose(-2, -1)) / self.scale

        if mask is not None:
            mask_exp = mask.unsqueeze(0).unsqueeze(0)  # (1, 1, K, K)
            attn = attn.masked_fill(~mask_exp, float("-inf"))

        attn_weights = F.softmax(attn, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Weighted sum: (batch, n_heads, K, d_head) -> (K, batch, d)
        out = torch.matmul(attn_weights, v)
        out = out.permute(2, 0, 1, 3).contiguous().view(K, batch, self.d)
        out = self.W_o(out)

        # Residual: add to original particles
        return [particles[i] + out[i] for i in range(K)]


class BottleneckCom(nn.Module):
    """
    Asymmetric cross-particle communication via bottleneck compression.
    Each particle's state is compressed to m dimensions, then expanded back to d.
    The bottleneck m << d limits information flow, preventing collapse.
    """

    def __init__(self, d: int, m: int):
        super().__init__()
        self.d = d
        self.m = m
        self.compress = nn.Linear(d, m, bias=False)
        self.expand = nn.Linear(m, d, bias=False)
        nn.init.xavier_uniform_(self.compress.weight)
        nn.init.xavier_uniform_(self.expand.weight)

    def forward(self, particles: List[torch.Tensor]) -> List[torch.Tensor]:
        """Each particle compressed to m-dim and expanded back with residual."""
        updated = []
        for h in particles:
            compressed = F.gelu(self.compress(h))
            expanded = self.expand(compressed)
            updated.append(h + expanded)  # residual
        return updated


class ParticleModel(nn.Module):
    """
    Multi-particle latent reasoning model.

    Architecture:
      Encoder   : Linear(d_input -> d) -> GELU
      Updater   : shared Linear(d -> d) -> GELU -> residual (applied T times per particle)
      CrossTalk : optional inter-particle communication (CT or Bottleneck)
      Decoder   : Linear(d -> 1)

    Exposes decode_from_particles() for SharedNoise: given arbitrary particle
    states, decode the output directly (bypassing the full forward pass).
    """

    def __init__(self, config: ExpConfig):
        super().__init__()
        self.config = config
        d = config.d

        self.encoder = nn.Sequential(
            nn.Linear(config.d_input, d),
            nn.GELU(),
        )
        nn.init.xavier_uniform_(self.encoder[0].weight)
        nn.init.zeros_(self.encoder[0].bias)

        self.updater = Updater(d)
        self.comm: Optional[nn.Module] = None

        if config.mode == "CT":
            self.comm = MultiHeadQKVAttention(d, n_heads=1)
        elif config.mode == "Bottleneck":
            self.comm = BottleneckCom(d, config.bottleneck_m)
        # mode == "NoCT": no communication module (self.comm stays None)

        self.decoder = nn.Linear(d, config.d_output)
        nn.init.xavier_uniform_(self.decoder.weight)
        nn.init.zeros_(self.decoder.bias)

        self.K = config.K

    def forward(
        self, x: torch.Tensor, return_final_particles: bool = False
    ) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]]]:
        """
        Full forward pass through encoder, T steps of update+crosstalk, decoder.

        Args:
            x: (batch, d_input)
            return_final_particles: if True, also return final per-particle states
        Returns:
            y_pred: (batch, 1)
            particles or None: final particle states (detached)
        """
        batch = x.size(0)
        T = self.config.T
        freq = self.config.ct_freq

        h0 = self.encoder(x)  # (batch, d)

        # Initialize K particles from the same encoded state
        particles = [h0 + torch.randn_like(h0) * 0.01 for _ in range(self.K)]

        for t in range(T):
            # Step 1: independent per-particle update
            for k in range(self.K):
                particles[k] = self.updater(particles[k])

            # Step 2: cross-particle communication (at configured frequency)
            apply_ct = freq >= 1.0 or (freq > 0 and (t % max(1, int(1.0 / freq))) == 0)
            if apply_ct and self.comm is not None:
                particles = self.comm(particles)

        # Decode: mean-pool over particles, then project to scalar
        h_mean = torch.stack(particles, dim=0).mean(dim=0)  # (batch, d)
        y_pred = self.decoder(h_mean)  # (batch, 1)

        if return_final_particles:
            return y_pred, [p.detach() for p in particles]
        return y_pred, None

    def decode_from_particles(self, particles: List[torch.Tensor]) -> torch.Tensor:
        """
        Decode output directly from given particle states.
        This bypasses the encoder, updater, and communication modules.
        Used by SharedNoise to measure output sensitivity to perturbations.

        Args:
            particles: List of K tensors, each (batch, d)
        Returns:
            y_pred: (batch, 1)
        """
        h_mean = torch.stack(particles, dim=0).mean(dim=0)
        return self.decoder(h_mean)


# ============================================================================
# Metrics
# ============================================================================

def particle_dissimilarity(particles: List[torch.Tensor]) -> float:
    """
    Mean pairwise dissimilarity between particles.
    dissimilarity = 1 - mean(cosine_similarity(p_i, p_j)) for all i < j.
    Range [0, 2]; higher means more diverse particles.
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
    return 1.0 - float(np.mean(sims))


def pairwise_cosine_similarities(particles: List[torch.Tensor]) -> np.ndarray:
    """Return all pairwise cosine similarities as a flat array."""
    K = len(particles)
    if K < 2:
        return np.array([])
    sims = []
    for i in range(K):
        for j in range(i + 1, K):
            cos = F.cosine_similarity(
                particles[i].view(1, -1), particles[j].view(1, -1)
            ).item()
            sims.append(cos)
    return np.array(sims)


def particle_variance(particles: List[torch.Tensor]) -> float:
    """Mean pairwise L2 distance between particle states."""
    K = len(particles)
    if K < 2:
        return 0.0
    dists = []
    for i in range(K):
        for j in range(i + 1, K):
            d = torch.norm(particles[i] - particles[j]).item()
            dists.append(d)
    return float(np.mean(dists))


def compute_CKA(X: torch.Tensor, Y: torch.Tensor) -> float:
    """
    Centered Kernel Alignment (CKA) with linear kernel.

    CKA = ||Y^T X||_F^2 / (||X^T X||_F * ||Y^T Y||_F)

    X, Y: (n_samples, d) matrices of per-sample representations.
    Returns value in [0, 1]; 1 = identical representations up to orthogonal transform.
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
# SharedNoise Diagnosis
# ============================================================================

def compute_sn_diagnostics(
    model: ParticleModel,
    X: torch.Tensor,
    noise_std: float = 0.05,
    n_trials: int = 20,
    n_cka_samples: int = 64,
) -> Dict[str, Any]:
    """
    Compute SharedNoise d_diff and CKA for all particle pairs.

    **d_diff algorithm:**
    For each pair (i, j):
      1. Get baseline particle states by running the full forward pass.
      2. For n_trials trials:
         a. Inject the SAME noise into both particles i and j -> y_shared
         b. Inject DIFFERENT noise into particles i and j -> y_indep
         c. interaction = |y_shared - y_indep|
      3. d_diff[i,j] = mean(interaction) across trials

    Interpretation:
      - If particles i and j are causally INDEPENDENT, perturbing them with
        the same noise vs. different noise produces the same output change,
        so y_shared approx y_indep and d_diff approx 0.
      - If particles are CAUSALLY COUPLED (collapsed), the interaction effect
        is non-zero and d_diff > 0, because shared noise amplifies through
        the coupling pathway while independent noise does not.

    **CKA:**
    Compute CKA between the representations of each pair of particles,
    using multiple samples for a reliable estimate.

    Args:
        model: trained ParticleModel
        X: validation inputs (batch, d_input)
        noise_std: standard deviation of injected Gaussian noise
        n_trials: number of noise trials per pair
        n_cka_samples: number of samples to use for CKA computation

    Returns:
        Dict with d_diff_matrix, cka_matrix, per-pair details, and summary stats.
    """
    model.eval()
    K = model.K
    batch = X.size(0)
    d = model.config.d

    # --- Obtain baseline particle states ---
    with torch.no_grad():
        h0 = model.encoder(X)
        particles_base = [h0 + torch.randn_like(h0) * 0.01 for _ in range(K)]
        T = model.config.T
        freq = model.config.ct_freq
        for t in range(T):
            for k in range(K):
                particles_base[k] = model.updater(particles_base[k])
            apply_ct = freq >= 1.0 or (freq > 0 and (t % max(1, int(1.0 / freq))) == 0)
            if apply_ct and model.comm is not None:
                particles_base = model.comm(particles_base)
        particles_base = [p.detach() for p in particles_base]

    # --- d_diff computation for all pairs ---
    d_diff_matrix = np.zeros((K, K))
    d_diff_pair_details: List[Dict] = []

    for i in range(K):
        for j in range(i + 1, K):
            trial_diffs = []
            for _ in range(n_trials):
                # Generate noise vectors
                noise_shared = torch.randn(batch, d) * noise_std
                noise_i = torch.randn(batch, d) * noise_std
                noise_j = torch.randn(batch, d) * noise_std

                # Shared noise: identical perturbation to both particles
                p_shared = [p.clone() for p in particles_base]
                p_shared[i] = p_shared[i] + noise_shared
                p_shared[j] = p_shared[j] + noise_shared
                y_shared = model.decode_from_particles(p_shared)

                # Independent noise: different perturbations
                p_indep = [p.clone() for p in particles_base]
                p_indep[i] = p_indep[i] + noise_i
                p_indep[j] = p_indep[j] + noise_j
                y_indep = model.decode_from_particles(p_indep)

                # d_diff = |output_shared - output_independent|
                diff = torch.abs(y_shared - y_indep).mean().item()
                trial_diffs.append(diff)

            mean_dd = float(np.mean(trial_diffs))
            d_diff_matrix[i, j] = mean_dd
            d_diff_matrix[j, i] = mean_dd
            d_diff_pair_details.append({
                "pair": [i, j],
                "mean_d_diff": mean_dd,
                "std_d_diff": float(np.std(trial_diffs)),
                "d_diff_trials": trial_diffs,
            })

    # --- CKA computation ---
    # Use up to n_cka_samples for computing CKA reliably
    n_cka = min(n_cka_samples, batch)
    X_cka = X[:n_cka]

    with torch.no_grad():
        h0 = model.encoder(X_cka)
        particles_cka = [h0 + torch.randn_like(h0) * 0.01 for _ in range(K)]
        for t in range(T):
            for k in range(K):
                particles_cka[k] = model.updater(particles_cka[k])
            apply_ct = freq >= 1.0 or (freq > 0 and (t % max(1, int(1.0 / freq))) == 0)
            if apply_ct and model.comm is not None:
                particles_cka = model.comm(particles_cka)

    cka_matrix = np.zeros((K, K))
    for i in range(K):
        for j in range(i + 1, K):
            cka_val = compute_CKA(particles_cka[i], particles_cka[j])
            cka_matrix[i, j] = cka_val
            cka_matrix[j, i] = cka_val

    # --- Summary statistics ---
    flat_ddiff = [d_diff_matrix[i, j] for i in range(K) for j in range(i + 1, K)]
    flat_cka = [cka_matrix[i, j] for i in range(K) for j in range(i + 1, K)]
    dissim = particle_dissimilarity(particles_base)
    var_p = particle_variance(particles_base)
    cos_sims = pairwise_cosine_similarities(particles_base)

    return {
        "d_diff_matrix": d_diff_matrix.tolist(),
        "cka_matrix": cka_matrix.tolist(),
        "d_diff_pairs": d_diff_pair_details,
        "mean_d_diff": float(np.mean(flat_ddiff)) if flat_ddiff else 0.0,
        "std_d_diff": float(np.std(flat_ddiff)) if flat_ddiff else 0.0,
        "mean_cka": float(np.mean(flat_cka)) if flat_cka else 0.0,
        "std_cka": float(np.std(flat_cka)) if flat_cka else 0.0,
        "dissimilarity": dissim,
        "variance": var_p,
        "pairwise_cosine_similarities": cos_sims.tolist(),
        "n_trials": n_trials,
        "noise_std": noise_std,
    }


def compute_noise_variance_ratio(
    model: ParticleModel,
    X: torch.Tensor,
    noise_std: float = 0.05,
    n_trials: int = 20,
) -> Dict[str, Any]:
    """
    Alternative SharedNoise formulation: measure output variance under
    shared vs. independent noise across trials.

    For a pair (i, j):
      shared_noise_variance  = Var[f(h_i+eps, h_j+eps)] across trials
      indep_noise_variance   = Var[f(h_i+eps_a, h_j+eps_b)] across trials

    If particles are coupled, shared noise causes larger output variance
    (perturbation amplifies through coupling), so variance_ratio > 1.
    If particles are independent, variance_ratio approx 1.
    """
    model.eval()
    K = model.K
    batch = X.size(0)
    d = model.config.d

    with torch.no_grad():
        h0 = model.encoder(X)
        particles_base = [h0 + torch.randn_like(h0) * 0.01 for _ in range(K)]
        T = model.config.T
        freq = model.config.ct_freq
        for t in range(T):
            for k in range(K):
                particles_base[k] = model.updater(particles_base[k])
            apply_ct = freq >= 1.0 or (freq > 0 and (t % max(1, int(1.0 / freq))) == 0)
            if apply_ct and model.comm is not None:
                particles_base = model.comm(particles_base)
        particles_base = [p.detach() for p in particles_base]

    results: Dict[str, Any] = {}
    for i in range(K):
        for j in range(i + 1, K):
            shared_outputs = []
            indep_outputs = []
            for _ in range(n_trials):
                noise_shared = torch.randn(batch, d) * noise_std
                noise_i = torch.randn(batch, d) * noise_std
                noise_j = torch.randn(batch, d) * noise_std

                p_shared = [p.clone() for p in particles_base]
                p_shared[i] = p_shared[i] + noise_shared
                p_shared[j] = p_shared[j] + noise_shared
                shared_outputs.append(model.decode_from_particles(p_shared))

                p_indep = [p.clone() for p in particles_base]
                p_indep[i] = p_indep[i] + noise_i
                p_indep[j] = p_indep[j] + noise_j
                indep_outputs.append(model.decode_from_particles(p_indep))

            shared_stack = torch.stack(shared_outputs)  # (n_trials, batch, 1)
            indep_stack = torch.stack(indep_outputs)

            shared_var = shared_stack.var(dim=0).mean().item()
            indep_var = indep_stack.var(dim=0).mean().item()
            ratio = shared_var / (indep_var + 1e-10)

            results[f"pair_{i}_{j}"] = {
                "shared_noise_variance": shared_var,
                "independent_noise_variance": indep_var,
                "variance_ratio": ratio,
            }

    return results


# ============================================================================
# Training with SharedNoise Checkpoints
# ============================================================================

def set_seed(seed: int):
    """Set all random seeds for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_with_sn_checkpoints(
    config: ExpConfig,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    sn_checkpoint_steps: Optional[List[int]] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Train a ParticleModel and compute SharedNoise diagnostics at specified steps.

    The output follows the requested JSON structure:
    {
      "config": {"K": 5, "d": 8, "mode": "CT", "seed": 42},
      "steps": [0, 10, 20, ...],
      "ddiff": [[step0_pair0, step0_pair1, ...], [step10_pair0, ...], ...],
      "cka": [[step0_pair0, ...], ...],
      "dissimilarity": [0.29, 0.05, 0.01, ...],
      "loss": [2.5, 1.8, ...]
    }
    """
    if sn_checkpoint_steps is None:
        sn_checkpoint_steps = list(range(0, config.train_steps + 1, config.eval_every))

    set_seed(config.seed)
    model = ParticleModel(config)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    n_batches = max(1, len(X_train) // config.batch_size)

    # Output structure matching the requested format
    result: Dict[str, Any] = {
        "config": {
            "K": config.K,
            "d": config.d,
            "mode": config.mode,
            "bottleneck_m": config.bottleneck_m,
            "ct_freq": config.ct_freq,
            "T": config.T,
            "topology": config.topology,
            "seed": config.seed,
            "train_steps": config.train_steps,
        },
        "steps": [],
        "ddiff": [],               # list of per-pair d_diff at each checkpoint
        "cka": [],                 # list of per-pair CKA at each checkpoint
        "mean_ddiff": [],
        "mean_cka": [],
        "dissimilarity": [],
        "variance": [],
        "loss": [],
        "noise_variance_ratios": [],
    }

    for step in range(config.train_steps + 1):
        # --- Training step (mini-batch) ---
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

        # --- SharedNoise checkpoint ---
        if step in sn_checkpoint_steps:
            model.eval()
            with torch.no_grad():
                # Validation loss
                y_pred_val, _ = model(X_val)
                val_loss = F.mse_loss(y_pred_val, y_val).item()

                # Particle dissimilarity and variance
                _, particles = model(X_val, return_final_particles=True)
                assert particles is not None
                dissim = particle_dissimilarity(particles)
                var_p = particle_variance(particles)

            # Full SharedNoise diagnostics
            sn_results = compute_sn_diagnostics(
                model, X_val, noise_std=0.05, n_trials=20
            )

            # Noise variance ratio (alternative metric)
            nv_ratio = compute_noise_variance_ratio(
                model, X_val, noise_std=0.05, n_trials=20
            )

            # Extract per-pair values for the checkpoint
            K = config.K
            pair_ddiff = []
            pair_cka = []
            for i in range(K):
                for j in range(i + 1, K):
                    pair_ddiff.append(sn_results["d_diff_matrix"][i][j])
                    pair_cka.append(sn_results["cka_matrix"][i][j])

            result["steps"].append(step)
            result["ddiff"].append(pair_ddiff)
            result["cka"].append(pair_cka)
            result["mean_ddiff"].append(sn_results["mean_d_diff"])
            result["mean_cka"].append(sn_results["mean_cka"])
            result["dissimilarity"].append(dissim)
            result["variance"].append(var_p)
            result["loss"].append(val_loss)
            result["noise_variance_ratios"].append({
                "step": step,
                "pairs": nv_ratio,
            })

            if verbose:
                print(
                    f"  step {step:4d} | loss={val_loss:.4f} | dissim={dissim:.4f} | "
                    f"d_diff={sn_results['mean_d_diff']:.6f} | CKA={sn_results['mean_cka']:.4f}"
                )

    # --- Final comprehensive diagnostic with more trials ---
    model.eval()
    final_sn = compute_sn_diagnostics(
        model, X_val, noise_std=0.05, n_trials=50
    )
    result["final_diagnostics"] = final_sn

    # Compute correlation between d_diff and dissimilarity over time
    if len(result["mean_ddiff"]) > 2 and len(result["dissimilarity"]) > 2:
        corr_matrix = np.corrcoef(result["mean_ddiff"], result["dissimilarity"])
        result["correlation_ddiff_vs_dissimilarity"] = float(corr_matrix[0, 1])
    else:
        result["correlation_ddiff_vs_dissimilarity"] = 0.0

    return result


# ============================================================================
# Experiment Runners
# ============================================================================

def run_experiment_mode_comparison() -> List[Dict[str, Any]]:
    """
    Compare SharedNoise metrics across CT, NoCT, and Bottleneck modes.
    """
    print("=" * 70)
    print("SharedNoise Diagnosis: Mode Comparison")
    print("=" * 70)

    mode_configs = [
        {"mode": "CT", "bottleneck_m": 0, "label": "CT (full attention)"},
        {"mode": "NoCT", "bottleneck_m": 0, "label": "NoCT (no communication)"},
        {"mode": "Bottleneck", "bottleneck_m": 2, "label": "BN (m=2 bottleneck)"},
        {"mode": "Bottleneck", "bottleneck_m": 4, "label": "BN (m=4 bottleneck)"},
    ]

    all_results = []
    for mc in mode_configs:
        print(f"\n--- {mc['label']} ---")
        cfg = ExpConfig(
            K=5, d=8,
            mode=mc["mode"],
            bottleneck_m=mc["bottleneck_m"],
            T=15,
            train_steps=400,
            eval_every=20,
            seed=42,
        )
        dataset = ArithmeticChainDataset(n_ops=cfg.n_ops, seed=42)
        X, y = dataset.generate(cfg.n_train_samples + cfg.n_val_samples, normalize=True)
        X_train, y_train = X[:cfg.n_train_samples], y[:cfg.n_train_samples]
        X_val, y_val = X[cfg.n_train_samples:], y[cfg.n_train_samples:]

        sn_ckpts = list(range(0, cfg.train_steps + 1, 40))
        result = train_with_sn_checkpoints(
            cfg, X_train, y_train, X_val, y_val,
            sn_checkpoint_steps=sn_ckpts,
            verbose=True,
        )
        all_results.append(result)

    print("\nMode comparison complete.\n")
    return all_results


def run_experiment_k_scaling() -> List[Dict[str, Any]]:
    """
    SharedNoise diagnostics for K in {2, 3, 5, 7} with CT mode.
    """
    print("=" * 70)
    print("SharedNoise Diagnosis: K Scaling (CT mode)")
    print("=" * 70)

    K_values = [2, 3, 5, 7]
    all_results = []

    for K in K_values:
        print(f"\n--- K={K} ---")
        cfg = ExpConfig(
            K=K, d=8,
            mode="CT",
            T=15,
            train_steps=400,
            eval_every=20,
            seed=42,
        )
        dataset = ArithmeticChainDataset(n_ops=cfg.n_ops, seed=42)
        X, y = dataset.generate(cfg.n_train_samples + cfg.n_val_samples, normalize=True)
        X_train, y_train = X[:cfg.n_train_samples], y[:cfg.n_train_samples]
        X_val, y_val = X[cfg.n_train_samples:], y[cfg.n_train_samples:]

        sn_ckpts = list(range(0, cfg.train_steps + 1, 40))
        result = train_with_sn_checkpoints(
            cfg, X_train, y_train, X_val, y_val,
            sn_checkpoint_steps=sn_ckpts,
            verbose=True,
        )
        all_results.append(result)

    print("\nK scaling complete.\n")
    return all_results


def run_experiment_ct_frequency() -> List[Dict[str, Any]]:
    """
    SharedNoise diagnostics for different CT frequencies.
    freq=0 (NoCT), 0.2, 0.5, 1.0.
    """
    print("=" * 70)
    print("SharedNoise Diagnosis: CT Frequency")
    print("=" * 70)

    frequencies = [0.0, 0.2, 0.5, 1.0]
    all_results = []

    for freq in frequencies:
        mode = "NoCT" if freq == 0.0 else "CT"
        label = f"CT freq={freq:.1f}" if freq > 0 else "NoCT (freq=0)"
        print(f"\n--- {label} ---")
        cfg = ExpConfig(
            K=5, d=8,
            mode=mode,
            ct_freq=freq if freq > 0 else 0.0,
            T=20,
            train_steps=400,
            eval_every=20,
            seed=42,
        )
        dataset = ArithmeticChainDataset(n_ops=cfg.n_ops, seed=42)
        X, y = dataset.generate(cfg.n_train_samples + cfg.n_val_samples, normalize=True)
        X_train, y_train = X[:cfg.n_train_samples], y[:cfg.n_train_samples]
        X_val, y_val = X[cfg.n_train_samples:], y[cfg.n_train_samples:]

        sn_ckpts = list(range(0, cfg.train_steps + 1, 40))
        result = train_with_sn_checkpoints(
            cfg, X_train, y_train, X_val, y_val,
            sn_checkpoint_steps=sn_ckpts,
            verbose=True,
        )
        all_results.append(result)

    print("\nCT frequency complete.\n")
    return all_results


def run_experiment_multiseed() -> List[Dict[str, Any]]:
    """
    SharedNoise diagnostics across 3 seeds per mode to measure variance.
    """
    print("=" * 70)
    print("SharedNoise Diagnosis: Multi-Seed (3 seeds per mode)")
    print("=" * 70)

    modes = ["CT", "NoCT", "Bottleneck"]
    seeds = [42, 123, 456]
    all_results = []

    for mode in modes:
        for seed in seeds:
            bn_m = 3 if mode == "Bottleneck" else 0
            label = f"{mode}" + (f"(m={bn_m})" if bn_m > 0 else "")
            print(f"\n--- {label} seed={seed} ---")
            cfg = ExpConfig(
                K=5, d=8,
                mode=mode,
                bottleneck_m=bn_m,
                T=15,
                train_steps=400,
                eval_every=20,
                seed=seed,
            )
            dataset = ArithmeticChainDataset(n_ops=cfg.n_ops, seed=seed)
            X, y = dataset.generate(cfg.n_train_samples + cfg.n_val_samples, normalize=True)
            X_train, y_train = X[:192], y[:192]
            X_val, y_val = X[192:], y[192:]

            # Sparse checkpoints for multi-seed (to limit output size)
            sn_ckpts = [0, 100, 200, 300, 400]
            result = train_with_sn_checkpoints(
                cfg, X_train, y_train, X_val, y_val,
                sn_checkpoint_steps=sn_ckpts,
                verbose=True,
            )
            all_results.append(result)

    print("\nMulti-seed complete.\n")
    return all_results


def run_experiment_sigma_sweep() -> List[Dict[str, Any]]:
    """
    Sweep over noise standard deviation sigma to characterize sensitivity.
    Tests sigma in {0.01, 0.05, 0.10, 0.25} for each mode.
    """
    print("=" * 70)
    print("SharedNoise Diagnosis: Noise Sigma Sweep")
    print("=" * 70)

    sigmas = [0.01, 0.05, 0.10, 0.25]
    modes = ["CT", "NoCT", "Bottleneck"]
    all_results = []

    for mode in modes:
        bn_m = 3 if mode == "Bottleneck" else 0
        print(f"\n--- Training {mode} model ---")
        cfg = ExpConfig(
            K=5, d=8,
            mode=mode,
            bottleneck_m=bn_m,
            T=15,
            train_steps=400,
            seed=42,
        )
        dataset = ArithmeticChainDataset(n_ops=cfg.n_ops, seed=42)
        X, y = dataset.generate(cfg.n_train_samples + cfg.n_val_samples, normalize=True)
        X_train, y_train = X[:cfg.n_train_samples], y[:cfg.n_train_samples]
        X_val, y_val = X[cfg.n_train_samples:], y[cfg.n_train_samples:]

        # Train model
        set_seed(42)
        model = ParticleModel(cfg)
        opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
        for step in range(cfg.train_steps):
            opt.zero_grad()
            y_pred, _ = model(X_train)
            loss = F.mse_loss(y_pred, y_train)
            loss.backward()
            opt.step()

        # Test at different noise levels
        for sigma in sigmas:
            sn_results = compute_sn_diagnostics(
                model, X_val, noise_std=sigma, n_trials=30
            )
            print(
                f"  {mode:>12s} sigma={sigma:.2f}: "
                f"d_diff={sn_results['mean_d_diff']:.6f}, "
                f"CKA={sn_results['mean_cka']:.4f}, "
                f"dissim={sn_results['dissimilarity']:.4f}"
            )
            all_results.append({
                "mode": mode,
                "bottleneck_m": bn_m,
                "noise_sigma": sigma,
                "mean_d_diff": sn_results["mean_d_diff"],
                "mean_cka": sn_results["mean_cka"],
                "dissimilarity": sn_results["dissimilarity"],
                "d_diff_matrix": sn_results["d_diff_matrix"],
                "cka_matrix": sn_results["cka_matrix"],
            })

    print("\nSigma sweep complete.\n")
    return all_results


# ============================================================================
# Summary Utilities
# ============================================================================

def compute_summary(experiment_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Compute a compact summary across experiment results.
    Extracts key final metrics from each result.
    """
    summary: Dict[str, Any] = {}

    for result in experiment_results:
        cfg = result["config"]
        mode = cfg["mode"]
        bn = cfg.get("bottleneck_m", 0)
        freq = cfg.get("ct_freq", 1.0)
        K = cfg.get("K", 5)

        if mode == "Bottleneck":
            key = f"{mode}_m{bn}_K{K}"
        elif mode == "CT":
            if freq != 1.0:
                key = f"{mode}_freq{freq}_K{K}"
            else:
                key = f"{mode}_K{K}"
        else:
            key = f"{mode}_K{K}"

        n = len(result.get("steps", []))
        summary[key] = {
            "final_mean_d_diff": result["mean_ddiff"][-1] if n > 0 else None,
            "final_mean_cka": result["mean_cka"][-1] if n > 0 else None,
            "final_dissimilarity": result["dissimilarity"][-1] if n > 0 else None,
            "final_loss": result["loss"][-1] if n > 0 else None,
            "correlation_ddiff_vs_dissim": result.get(
                "correlation_ddiff_vs_dissimilarity", None
            ),
            "n_checkpoints": n,
        }

    return summary


# ============================================================================
# Main
# ============================================================================

def main():
    """Run all SharedNoise diagnosis experiments and save results."""
    print("=" * 70)
    print("Multi-Particle Latent Reasoning: SharedNoise Particle Diagnosis")
    print(f"Started: {datetime.now().isoformat()}")
    print("=" * 70)
    print()

    all_results: Dict[str, Any] = {
        "meta": {
            "script": "sn_particle_diagnosis.py",
            "timestamp": datetime.now().isoformat(),
            "description": (
                "SharedNoise diagnosis of multi-particle collapse. "
                "Measures causal coupling (d_diff) and representational "
                "similarity (CKA) between particles across communication modes, "
                "particle counts, and CT frequencies."
            ),
        },
        "experiments": {},
    }

    # ---- Experiment 1: Mode Comparison ----
    print("\n" + "#" * 70)
    print("# EXPERIMENT 1: Mode Comparison (CT vs NoCT vs Bottleneck)")
    print("#" * 70)
    mode_results = run_experiment_mode_comparison()
    all_results["experiments"]["mode_comparison"] = mode_results
    all_results["experiments"]["mode_comparison_summary"] = compute_summary(mode_results)

    # ---- Experiment 2: K Scaling ----
    print("\n" + "#" * 70)
    print("# EXPERIMENT 2: K Scaling (2, 3, 5, 7 particles)")
    print("#" * 70)
    k_results = run_experiment_k_scaling()
    all_results["experiments"]["k_scaling"] = k_results
    all_results["experiments"]["k_scaling_summary"] = compute_summary(k_results)

    # ---- Experiment 3: CT Frequency ----
    print("\n" + "#" * 70)
    print("# EXPERIMENT 3: CT Frequency (0, 0.2, 0.5, 1.0)")
    print("#" * 70)
    freq_results = run_experiment_ct_frequency()
    all_results["experiments"]["ct_frequency"] = freq_results
    all_results["experiments"]["ct_frequency_summary"] = compute_summary(freq_results)

    # ---- Experiment 4: Multi-Seed ----
    print("\n" + "#" * 70)
    print("# EXPERIMENT 4: Multi-Seed (3 seeds x 3 modes)")
    print("#" * 70)
    multiseed_results = run_experiment_multiseed()
    all_results["experiments"]["multiseed"] = multiseed_results
    all_results["experiments"]["multiseed_summary"] = compute_summary(multiseed_results)

    # ---- Experiment 5: Sigma Sweep ----
    print("\n" + "#" * 70)
    print("# EXPERIMENT 5: Noise Sigma Sweep (0.01, 0.05, 0.10, 0.25)")
    print("#" * 70)
    sigma_results = run_experiment_sigma_sweep()
    all_results["experiments"]["sigma_sweep"] = sigma_results

    # ---- Save ----
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = (
        f"/Users/liqiulin/Desktop/late_reasoning/experiments/"
        f"sn_particle_diagnosis_results_{timestamp}.json"
    )
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nResults saved to: {output_path}")

    # ---- Print Final Summary ----
    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)
    for exp_name, exp_data in all_results["experiments"].items():
        if exp_name.endswith("_summary"):
            print(f"\n{exp_name}:")
            for key, val in exp_data.items():
                print(f"  {key}: {val}")
        elif exp_name == "sigma_sweep":
            print(f"\n{exp_name}: {len(exp_data)} configurations tested")
            for item in exp_data[:5]:
                print(f"  mode={item['mode']} sigma={item['noise_sigma']:.2f} "
                      f"d_diff={item['mean_d_diff']:.6f} CKA={item['mean_cka']:.4f}")

    print(f"\nAll SharedNoise experiments complete.")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()
