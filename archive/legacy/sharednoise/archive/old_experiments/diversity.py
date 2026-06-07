"""Diversity regularization for multi-particle latent reasoning.

Prevents particle collapse by maximizing the volume of the parallelepiped
spanned by particle states. This encourages particles to explore different
regions of the latent space.

The log-det regularizer: L_div = -log det(H @ H^T + eps * I)

where H = [h_1, ..., h_K] is the matrix of particle states.
Maximizing the determinant is equivalent to maximizing the volume spanned
by the particles, which encourages them to be linearly independent.
"""

import torch
import torch.nn as nn


def log_det_diversity(
    particles: torch.Tensor,  # [B, K, ...] any trailing dims
    eps: float = 1e-4,
) -> torch.Tensor:
    """Log-determinant diversity loss.

    Computes -log det(H @ H^T + eps * I) where H stacks particle state vectors.
    Lower loss = more diverse particles.

    Args:
        particles: [batch, num_particles, dim]
        eps: regularization for numerical stability

    Returns:
        loss: scalar, mean over batch
    """
    B, K, d = particles.shape

    # Must run entirely in float32 — autocast breaks cholesky/logdet
    with torch.autocast(device_type=particles.device.type, enabled=False):
        particles = particles.float()

        # Center particles (remove mean across particles)
        h_mean = particles.mean(dim=1, keepdim=True)
        h_centered = particles - h_mean  # [B, K, d]

        # Compute gram matrix: [B, K, K]
        gram = torch.bmm(h_centered, h_centered.transpose(1, 2))

        # Add epsilon to diagonal for numerical stability
        gram.diagonal(dim1=-2, dim2=-1).add_(eps)

        # Log determinant (use float32 for stability)
        try:
            L = torch.linalg.cholesky(gram)
            log_det = 2 * torch.sum(torch.log(L.diagonal(dim1=-2, dim2=-1)), dim=-1)
        except RuntimeError:
            log_det = torch.logdet(gram)

        # Negative: we maximize determinant -> minimize -log_det
        return -log_det.mean()


def pairwise_cosine_similarity(
    particles: torch.Tensor,  # [B, K, d]
) -> torch.Tensor:
    """Average pairwise cosine similarity between particles.

    Diagnostic metric (not used as loss). Lower = more diverse.
    Returns scalar in [-1, 1].
    """
    B, K, d = particles.shape

    # Cast to float32 for numerical stability
    particles = particles.float()

    # Normalize
    h_norm = particles / (particles.norm(dim=-1, keepdim=True) + 1e-8)

    # Pairwise similarities: [B, K, K]
    sim = torch.bmm(h_norm, h_norm.transpose(1, 2))

    # Mask out self-similarity
    mask = ~torch.eye(K, dtype=torch.bool, device=particles.device)  # [K, K]
    # Apply mask: only keep off-diagonal entries
    sim = sim * mask.unsqueeze(0)  # zero out diagonal

    # Average over non-self pairs
    return sim.sum() / (B * K * (K - 1))
