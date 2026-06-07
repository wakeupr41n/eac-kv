"""QualityNet: Learned particle quality scoring network.

Predicts how likely each particle's state is to lead to the correct answer.
Used for learned aggregation (weighted sum) of particle states.
"""

import torch
import torch.nn as nn
from typing import Optional


class QualityNet(nn.Module):
    """Scores each particle's hidden state for aggregation weighting.

    Takes a particle's hidden state and predicts a scalar quality score.
    Higher score = this particle is more likely to produce the correct answer.

    Architecture: h -> mean_pool(seq) -> MLP -> scalar
    """

    def __init__(
        self,
        dim: int,
        hidden_dim: int = 256,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.dim = dim

        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        particles: torch.Tensor,  # [B, K, S, d]
        mask: Optional[torch.Tensor] = None,  # [B, K, S]
    ) -> torch.Tensor:
        """Score each particle.

        Args:
            particles: [batch, num_particles, seq_len, dim]
            mask: optional [batch, num_particles, seq_len]

        Returns:
            scores: [batch, num_particles] - unnormalized quality scores
        """
        B, K, S, d = particles.shape

        # Mean pool over sequence dimension
        if mask is not None:
            # Masked mean: only average over valid positions
            mask_expanded = mask.unsqueeze(-1).float()  # [B, K, S, 1]
            h = (particles * mask_expanded).sum(dim=2) / (mask_expanded.sum(dim=2) + 1e-8)
        else:
            h = particles.mean(dim=2)  # [B, K, d]

        scores = self.mlp(h).squeeze(-1)  # [B, K]
        return scores

    def reset_parameters(self):
        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)


def aggregate_particles(
    particles: torch.Tensor,  # [B, K, S, d]
    scores: torch.Tensor,  # [B, K]
    temperature: float = 1.0,
) -> torch.Tensor:
    """Aggregate particles via learned quality-weighted averaging.

    Args:
        particles: [batch, num_particles, seq_len, dim]
        scores: [batch, num_particles] - quality scores
        temperature: softmax temperature (lower = more peaked)

    Returns:
        aggregated: [batch, seq_len, dim]
    """
    weights = torch.softmax(scores / temperature, dim=-1)  # [B, K]
    weights = weights.unsqueeze(-1).unsqueeze(-1)  # [B, K, 1, 1]
    aggregated = (particles * weights).sum(dim=1)  # [B, S, d]
    return aggregated
