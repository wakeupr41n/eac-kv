#!/usr/bin/env python3
"""Energy-matched SharedNoise metrics and statistics.

This module is intentionally framework-light. Experiment scripts can call the
same signed SN-diff and bootstrap helpers whether they operate on toy numpy
systems, from-scratch PyTorch models, or HuggingFace checkpoints.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

import numpy as np
from scipy import stats


EPS = 1e-12


@dataclass(frozen=True)
class SNScore:
    """Signed SharedNoise score and secondary perturbation summaries."""

    delta_break: float
    delta_preserve: float
    sigma: float
    sn_diff: float
    sn_ratio: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class BootstrapSpearman:
    """Spearman statistic with percentile bootstrap confidence interval."""

    rho: float
    p: float
    ci_low: float
    ci_high: float
    n: int
    n_boot: int

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def frobenius_norm(x: np.ndarray) -> float:
    """Return the Frobenius norm as a plain float."""

    return float(np.linalg.norm(np.asarray(x, dtype=np.float64).reshape(-1)))


def energy_match(candidate: np.ndarray, reference: np.ndarray, eps: float = EPS) -> np.ndarray:
    """Scale ``candidate`` so its Frobenius norm matches ``reference``.

    If candidate has zero norm, no direction exists to rescale, so zeros are
    returned. This is explicit because silently injecting a new random direction
    would make tests and perturbation accounting non-reproducible.
    """

    candidate = np.asarray(candidate, dtype=np.float64)
    target_norm = frobenius_norm(reference)
    candidate_norm = frobenius_norm(candidate)
    if candidate_norm <= eps:
        return np.zeros_like(candidate, dtype=np.float64)
    return candidate * (target_norm / candidate_norm)


def sn_diff_from_deltas(delta_break: float, delta_preserve: float, sigma: float) -> SNScore:
    """Compute the signed energy-matched SN-diff score.

    Positive values mean the share-breaking perturbation caused a larger effect
    than the share-preserving perturbation. Negative values are retained and
    must not be converted to absolute values by callers.
    """

    if sigma <= 0:
        raise ValueError("sigma must be positive")
    ratio = float(delta_break / (delta_preserve + EPS))
    return SNScore(
        delta_break=float(delta_break),
        delta_preserve=float(delta_preserve),
        sigma=float(sigma),
        sn_diff=float((delta_break - delta_preserve) / sigma),
        sn_ratio=ratio,
    )


def normalized_l2_change(clean: np.ndarray, perturbed: np.ndarray, eps: float = EPS) -> float:
    """Mean normalized L2 change between clean and perturbed representations."""

    clean = np.asarray(clean, dtype=np.float64)
    perturbed = np.asarray(perturbed, dtype=np.float64)
    if clean.shape != perturbed.shape:
        raise ValueError(f"shape mismatch: clean={clean.shape} perturbed={perturbed.shape}")
    diff = np.linalg.norm((perturbed - clean).reshape(clean.shape[0], -1), axis=1)
    denom = np.linalg.norm(clean.reshape(clean.shape[0], -1), axis=1) + eps
    return float(np.mean(diff / denom))


def rank_recovery_auc(scores: Iterable[float], labels: Iterable[int]) -> float:
    """Compute AUC without sklearn for ground-truth sharing recovery."""

    scores_arr = np.asarray(list(scores), dtype=np.float64)
    labels_arr = np.asarray(list(labels), dtype=np.int64)
    pos = scores_arr[labels_arr == 1]
    neg = scores_arr[labels_arr == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    wins = 0.0
    for p in pos:
        wins += float(np.sum(p > neg))
        wins += 0.5 * float(np.sum(p == neg))
    return float(wins / (len(pos) * len(neg)))


def bootstrap_spearman_ci(
    x: Iterable[float],
    y: Iterable[float],
    *,
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> BootstrapSpearman:
    """Spearman rho with percentile bootstrap confidence interval."""

    x_arr = np.asarray(list(x), dtype=np.float64)
    y_arr = np.asarray(list(y), dtype=np.float64)
    if x_arr.shape != y_arr.shape:
        raise ValueError("x and y must have the same length")
    if len(x_arr) < 3:
        raise ValueError("at least 3 observations are required")

    rho, p = stats.spearmanr(x_arr, y_arr)
    rng = np.random.default_rng(seed)
    boot = []
    n = len(x_arr)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(x_arr[idx])) < 2 or len(np.unique(y_arr[idx])) < 2:
            continue
        b_rho, _ = stats.spearmanr(x_arr[idx], y_arr[idx])
        if not np.isnan(b_rho):
            boot.append(float(b_rho))

    alpha = (1.0 - ci) / 2.0
    if boot:
        ci_low, ci_high = np.quantile(boot, [alpha, 1.0 - alpha])
    else:
        ci_low = ci_high = float(rho)
    return BootstrapSpearman(
        rho=float(rho),
        p=float(p),
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        n=int(n),
        n_boot=int(len(boot)),
    )
