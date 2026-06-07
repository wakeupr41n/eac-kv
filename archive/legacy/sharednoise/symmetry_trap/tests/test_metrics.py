"""Unit tests for symmetry_trap.metrics."""
import torch
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from symmetry_trap.metrics import (
    dissimilarity, drift_alignment, attention_entropy,
    gram_condition_number, effective_rank, classify_regime,
    collapse_probability, d_over_K2_ratio,
)


def test_dissimilarity_collapsed():
    """Fully collapsed representations → dissim ≈ 0."""
    x = torch.ones(4, 6, 128)  # All identical
    d = dissimilarity(x)
    assert abs(d) < 0.01, f"Collapsed dissim should be ~0, got {d}"


def test_dissimilarity_orthogonal():
    """Orthogonal representations → dissim ≈ 1."""
    x = torch.randn(4, 6, 128)
    # Normalize each vector
    x = x / x.norm(dim=-1, keepdim=True)
    d = dissimilarity(x)
    assert d > 0.8, f"Random dissim should be > 0.8, got {d}"


def test_dissimilarity_K1():
    """K=1 → dissim = 1.0 (no pairs to compare)."""
    x = torch.randn(4, 1, 128)
    d = dissimilarity(x)
    assert d == 1.0


def test_drift_alignment_collapsed():
    """Aligned representations → da ≈ 1."""
    v = torch.randn(4, 1, 128)
    x = v.expand(-1, 6, -1)  # All identical
    da = drift_alignment(x)
    assert da > 0.99, f"Aligned da should be ~1, got {da}"


def test_drift_alignment_orthogonal():
    """Orthogonal representations → da ≈ 0."""
    x = torch.randn(4, 6, 128)
    x = x / x.norm(dim=-1, keepdim=True)
    da = drift_alignment(x)
    assert da < 0.2, f"Orthogonal da should be < 0.2, got {da}"


def test_attention_entropy():
    """High entropy for diverse representations."""
    x = torch.randn(4, 6, 128)
    h = attention_entropy(x)
    assert 0 < h < 3.0, f"Entropy should be positive and finite, got {h}"


def test_gram_condition_number():
    """Gram condition number is >= 1."""
    x = torch.randn(4, 6, 128)
    kappa = gram_condition_number(x)
    assert kappa >= 1.0, f"Condition number should be >= 1, got {kappa}"


def test_effective_rank():
    """Effective rank is between 1 and K."""
    x = torch.randn(4, 6, 128)
    rank = effective_rank(x)
    assert 1 <= rank <= 6, f"Effective rank should be in [1, K], got {rank}"


def test_classify_regime_collapse():
    """dissim < 0.05 → Collapse."""
    m = {'dissim': 0.01, 'da': 0.95, 'gram_kappa': 100}
    assert classify_regime(m) == 'Collapse'


def test_classify_regime_inactive():
    """High dissim, low da → Inactive."""
    m = {'dissim': 0.5, 'da': 0.3, 'gram_kappa': 5}
    assert classify_regime(m) == 'Inactive'


def test_collapse_probability_consistency():
    """collapse_probability and d_over_K2_ratio are consistent."""
    # Low-d vulnerable
    assert collapse_probability(4, 8) > 0.9
    assert d_over_K2_ratio(4, 8) == 'VULNERABLE'

    # Safe zone: d=50, K=8 → d < K²=64, and d > K=8
    p_safe = collapse_probability(50, 8)
    assert p_safe < 0.9
    assert d_over_K2_ratio(50, 8) == 'SAFE'

    # Marginal zone: d=100, K=8 → K²=64 ≤ d ≤ K²logK=133
    assert d_over_K2_ratio(100, 8) == 'MARGINAL'

    # High-d vulnerable
    assert collapse_probability(500, 8) > 0.9
    assert d_over_K2_ratio(500, 8) == 'VULNERABLE'


if __name__ == "__main__":
    test_dissimilarity_collapsed()
    test_dissimilarity_orthogonal()
    test_dissimilarity_K1()
    test_drift_alignment_collapsed()
    test_drift_alignment_orthogonal()
    test_attention_entropy()
    test_gram_condition_number()
    test_effective_rank()
    test_classify_regime_collapse()
    test_classify_regime_inactive()
    test_collapse_probability_consistency()
    print("All 11 tests passed!")
