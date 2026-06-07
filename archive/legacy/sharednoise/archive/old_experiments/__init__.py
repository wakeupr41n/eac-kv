"""MPLR: Multi-Particle Latent Reasoning.

A novel paradigm for latent reasoning that replaces single-state iteration
with K parallel particles that interact via cross-particle attention.

Reference: research_plan.md v8
"""

from .config import MPLRConfig
from .model import MPLR
from .cross_talk import CrossTalk
from .quality_net import QualityNet, aggregate_particles
from .diversity import log_det_diversity, pairwise_cosine_similarity

__all__ = [
    "MPLRConfig",
    "MPLR",
    "CrossTalk",
    "QualityNet",
    "aggregate_particles",
    "log_det_diversity",
    "pairwise_cosine_similarity",
]
