"""
Metrics module: computes diagnostic metrics for representational collapse.

All metrics are computed from component representations X in [B, K, d]:
  - dissimilarity (dissim): mean pairwise cosine distance (higher = more diverse)
  - drift_alignment (da): mean pairwise cosine similarity of cumulative drifts
  - attention_entropy: entropy of softmax attention between components
  - gram_condition_number: condition number of Gram matrix G = (1/d) X^T X
  - classify_regime: 3-regime classification (Inactive/Collapse/Concentrated)
"""

import torch
import torch.nn.functional as F
import math
from typing import Dict, Tuple


def dissimilarity(x: torch.Tensor) -> float:
    """Mean pairwise cosine dissimilarity.

    dissim(X) = 1 - avg_{i<j} cos(x_i, x_j)

    Higher = more diverse. 0 = fully collapsed. 1 = fully orthogonal.
    Collapse threshold: dissim < 0.05.
    """
    B, K, d = x.shape
    if K <= 1:
        return 1.0

    xn = F.normalize(x.float(), dim=-1)
    sim = xn @ xn.transpose(-2, -1)  # [B, K, K]
    triu = torch.triu(torch.ones(K, K, device=x.device), diagonal=1)
    avg_sim = (sim * triu.unsqueeze(0)).sum(dim=(1, 2)).mean() / (K * (K - 1) / 2)
    return float(1.0 - avg_sim)


def drift_alignment(x: torch.Tensor, x0: torch.Tensor = None) -> float:
    """Mean pairwise cosine similarity of representations.

    da(X) = avg_{i<j} cos(x_i, x_j)

    Higher = more aligned. da > 0.9 predicts collapse within 5-10 steps.
    If x0 is provided, computes da on cumulative drift Delta = x - x0.
    Otherwise uses the representations directly.
    """
    B, K, d = x.shape
    if K <= 1:
        return 0.0

    if x0 is not None:
        delta = x - x0
    else:
        delta = x

    dn = F.normalize(delta.float(), dim=-1)
    sim = dn @ dn.transpose(-2, -1)
    triu = torch.triu(torch.ones(K, K, device=x.device), diagonal=1)
    avg_sim = (sim * triu.unsqueeze(0)).sum(dim=(1, 2)).mean() / (K * (K - 1) / 2)
    return float(avg_sim)


def attention_entropy(x: torch.Tensor, temperature: float = 1.0) -> float:
    """Entropy of softmax attention between components.

    H_attn = -avg_i avg_j a_{ij} log(a_{ij})
    where a_{ij} = softmax(x_i^T x_j / (tau * sqrt(d)))

    High entropy = diverse attention. Low entropy = peaked attention =
    components attend to few others → collapse risk.
    """
    B, K, d = x.shape
    if K <= 1:
        return 0.0

    scale = math.sqrt(d) * temperature
    logits = (x @ x.transpose(-2, -1)) / scale
    attn = F.softmax(logits, dim=-1)
    entropy = -(attn * torch.log(attn + 1e-10)).sum(dim=-1).mean()
    return float(entropy)


def gram_condition_number(x: torch.Tensor) -> float:
    """Condition number of Gram matrix G = (1/d) X^T X.

    High kappa = rank-deficient = vulnerable to rank-1 collapse (mixing regime).
    Low kappa (near 1) = well-conditioned = particles are nearly orthogonal.

    Per Marchenko-Pastur: well-conditioned when d > K^2.
    Rank-deficient when d < K.
    """
    B, K, d = x.shape
    if K <= 1:
        return 1.0

    # Average over batch
    kappas = []
    for b in range(min(x.shape[0], 4)):  # sample up to 4 batches
        x_b = x[b]  # [K, d]
        G = (x_b @ x_b.T) / d  # [K, K]
        try:
            s = torch.linalg.svdvals(G)
            kappa = float(s[0] / max(s[-1], 1e-10))
            kappas.append(kappa)
        except Exception:
            pass

    return float(sum(kappas) / max(len(kappas), 1))


def effective_rank(x: torch.Tensor, threshold: float = 0.99) -> int:
    """Number of singular values needed to explain 'threshold' of variance.

    Low effective rank = collapsed representations.
    """
    B, K, d = x.shape
    if K <= 1:
        return 1

    # Average over batch
    ranks = []
    for b in range(min(x.shape[0], 4)):
        x_b = x[b]
        try:
            _, s, _ = torch.linalg.svd(x_b.float(), full_matrices=False)
            total = s.sum()
            cumulative = torch.cumsum(s, dim=0)
            rank = int((cumulative / total < threshold).sum() + 1)
            ranks.append(rank)
        except Exception:
            ranks.append(K)
    return int(sum(ranks) / max(len(ranks), 1))


def classify_regime(metrics: Dict) -> str:
    """Classify system into 3-regime phase diagram.

    Regimes:
      - Inactive:     β < β_min. No collapse. Baseline diversity.
      - Collapse:     β_min < β < β_max. Drift alignment → collapse.
      - Concentrated: β > β_max. Strong coupling prevents collapse but
                      reduces diversity through uniform averaging.

    Using heuristics from empirical thresholds:
      - dissim < 0.05 → COLLAPSED
      - dissim > 0.2 and da < 0.7 → Inactive
      - dissim < 0.1 or da > 0.9 → Collapse
      - dissim between 0.1-0.2 and da between 0.5-0.8 → Concentrated
    """
    dissim = metrics.get('dissim', 1.0)
    da = metrics.get('da', 0.0)
    kappa = metrics.get('gram_kappa', 1.0)

    if dissim < 0.05:
        return 'Collapse'
    elif dissim > 0.2 and da < 0.7:
        return 'Inactive'
    elif dissim < 0.1 or da > 0.9:
        return 'Collapse'
    elif 0.1 <= dissim <= 0.2 or (0.5 <= da <= 0.8 and kappa > 10):
        return 'Concentrated'
    else:
        return 'Inactive'


def collapse_probability(d: int, K: int, sigma: float = 0.02) -> float:
    """Estimate collapse probability from Marchenko-Pastur theory.

    Two complementary regimes (consistent with Theorem 2):
      - d < K:           Rank-deficient Gram → rank-1 collapse → >95%
      - d > K² log K:    Near-orthogonal init → uniform softmax → >95%
      - K ≤ d ≤ K² log K: "Safe zone" — neither mechanism dominates

    NOTE: d/K² > 1 means d > K², which is the VULNERABLE high-d regime.
    d/K² < 1 and d > K means the "safe zone."
    """
    if d < K:
        return 0.95  # Rank-deficient: collapse via rank-1 Gram matrix
    elif d > K * K * math.log(K):
        return 0.95  # High-d collapse via uniform softmax averaging
    else:
        # Safe zone: interpolate between 5% (best case) and 50% (border)
        safety = max(0, (d - K) / max(K * K * math.log(K) - K, 1))
        return max(0.05, 0.95 - 0.90 * safety)


def d_over_K2_ratio(d: int, K: int) -> str:
    """Interpret d/K² ratio consistently with collapse_probability.

    Returns:
        'SAFE':      d < K² (below threshold, safe zone if d > K)
        'VULNERABLE': d > K² log K (high-d collapse regime)
        'MARGINAL':   K² ≤ d ≤ K² log K (transition zone)
    """
    if d > K * K * math.log(K):
        return 'VULNERABLE'
    elif d < K:
        return 'VULNERABLE'  # low-d rank deficiency
    elif d < K * K:
        return 'SAFE'
    else:
        return 'MARGINAL'


__all__ = [
    'dissimilarity',
    'drift_alignment',
    'attention_entropy',
    'gram_condition_number',
    'effective_rank',
    'classify_regime',
    'collapse_probability',
]
