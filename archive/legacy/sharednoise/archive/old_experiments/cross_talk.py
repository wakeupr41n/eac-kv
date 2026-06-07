"""CrossTalk: Cross-particle attention for multi-particle latent reasoning.

This is the core architectural contribution of MPLR. Standard self-attention
operates within a single sequence/particle. CrossTalk operates across particles,
allowing them to share discovered information while maintaining distinct states.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class CrossTalk(nn.Module):
    """Cross-particle attention module.

    Each particle attends to all other particles through multi-head attention.
    This is the key mechanism that prevents particle collapse: particles
    continuously exchange information rather than drifting independently.

    Architecture:
        For each particle i:
            Q_i = h_i @ W_Q   (query: "what info do I need?")
            K_j = h_j @ W_K   (key: "what info do I have?")
            V_j = h_j @ W_V   (value: "here is the info")
            A_{i<-j} = softmax(Q_i @ K_j^T / sqrt(d))
            h_i' = h_i + sum_j A_{i<-j} * V_j
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        dropout: float = 0.0,
        bias: bool = False,
    ):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} must be divisible by num_heads {num_heads}"
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        # QKV projections (shared across particles)
        self.W_Q = nn.Linear(dim, dim, bias=bias)
        self.W_K = nn.Linear(dim, dim, bias=bias)
        self.W_V = nn.Linear(dim, dim, bias=bias)

        # Output projection
        self.W_O = nn.Linear(dim, dim, bias=bias)

        # Post-attention normalization
        self.norm = nn.RMSNorm(dim, eps=1e-5)

        # Optional FFN after attention
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4, bias=bias),
            nn.GELU(),
            nn.Linear(dim * 4, dim, bias=bias),
        )

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        particles: torch.Tensor,  # [B, K, S, d]
        mask: Optional[torch.Tensor] = None,  # [B, K, S] or None
    ) -> torch.Tensor:
        """Cross-particle attention.

        Args:
            particles: [batch, num_particles, seq_len, dim]
            mask: optional attention mask [batch, num_particles, seq_len]

        Returns:
            updated_particles: [batch, num_particles, seq_len, dim]
        """
        B, K, S, d = particles.shape
        assert d == self.dim, f"Expected dim {self.dim}, got {d}"

        # Collapse B and S for parallel computation
        B_int, K_int, S_int, d_int = [int(x) for x in particles.shape]
        BS = B_int * S_int

        # [BS, K, d]
        x = particles.permute(0, 2, 1, 3).reshape(BS, K_int, d_int)

        # Q, K, V projections
        H, HD = int(self.num_heads), int(self.head_dim)
        Q = self.W_Q(x).reshape(BS, K_int, H, HD)  # [BS, K, H, hd]
        K = self.W_K(x).reshape(BS, K_int, H, HD)
        V = self.W_V(x).reshape(BS, K_int, H, HD)

        # Transpose for attention: [B*S, H, K, hd]
        Q = Q.transpose(1, 2)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)

        # Cross-particle attention
        # Each particle (Q) attends to all particles (K, V)
        # [B*S, H, K_q, hd] @ [B*S, H, hd, K_k] -> [B*S, H, K_q, K_k]
        attn_weights = torch.matmul(Q, K.transpose(-2, -1)) * self.scale

        # Causal masking is NOT applied here - particles should see each other
        # symmetrically (no temporal ordering between particles)

        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Weighted sum: [B*S, H, K, K] @ [B*S, H, K, hd] -> [B*S, H, K, hd]
        attn_output = torch.matmul(attn_weights, V)

        # Reshape back
        attn_output = attn_output.transpose(1, 2).reshape(BS, K_int, d_int)

        # Output projection + residual + norm
        x = x + self.W_O(attn_output)
        x = self.norm(x)

        # FFN + residual + norm
        x = x + self.ffn(x)
        x = self.norm(x)

        # Reshape back: [BS, K, d] -> [B, K, S, d]
        x = x.reshape(B_int, S_int, K_int, d_int).permute(0, 2, 1, 3)

        return x

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.W_Q.weight)
        nn.init.xavier_uniform_(self.W_K.weight)
        nn.init.xavier_uniform_(self.W_V.weight)
        nn.init.xavier_uniform_(self.W_O.weight)
        for layer in self.ffn:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
