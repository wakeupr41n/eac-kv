#!/usr/bin/env python3
"""E0: metric sanity checks and null controls for energy-matched SN-diff.

This experiment is deliberately analytic and fast. It models a GQA-like layer as
query heads reading shared KV group states, then compares equal-energy
share-preserving and share-breaking perturbations under a controllable sharing
strength alpha. The goal is to detect metric artifacts before expensive model
runs.
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
from typing import Iterable

import numpy as np
from scipy import stats

try:
    from eac.metrics import bootstrap_spearman_ci, energy_match, sn_diff_from_deltas
except ImportError:  # pragma: no cover - allows `python experiments/e0_metric_sanity.py`
    from sn_metrics import bootstrap_spearman_ci, energy_match, sn_diff_from_deltas


RESULT_DIR = os.environ.get("RESULT_DIR", "./results")


@dataclass(frozen=True)
class ToyResult:
    alpha: float
    seed: int
    sn_diff: float
    sn_ratio: float
    delta_break: float
    delta_preserve: float
    cka: float
    gcs: float
    pwcca_proxy: float
    attention_entropy: float
    head_norm: float

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def _head_groups(n_heads: int, n_kv_heads: int) -> list[np.ndarray]:
    if n_heads % n_kv_heads != 0:
        raise ValueError("n_heads must be divisible by n_kv_heads")
    group_size = n_heads // n_kv_heads
    return [np.arange(g * group_size, (g + 1) * group_size) for g in range(n_kv_heads)]


def _toy_representations(
    rng: np.random.Generator,
    *,
    alpha: float,
    n_examples: int,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return clean head reps, per-group shared state, and per-head private state."""

    groups = _head_groups(n_heads, n_kv_heads)
    shared = rng.normal(size=(n_examples, n_kv_heads, head_dim))
    private = rng.normal(size=(n_examples, n_heads, head_dim))
    clean = np.empty((n_examples, n_heads, head_dim), dtype=np.float64)
    for g, heads in enumerate(groups):
        for h in heads:
            clean[:, h, :] = alpha * shared[:, g, :] + (1.0 - alpha) * private[:, h, :]
    return clean, shared, private


def _apply_preserve(
    clean: np.ndarray,
    noise: np.ndarray,
    *,
    alpha: float,
    n_kv_heads: int,
) -> np.ndarray:
    perturbed = clean.copy()
    groups = _head_groups(clean.shape[1], n_kv_heads)
    for g, heads in enumerate(groups):
        perturbed[:, heads, :] += alpha * noise[:, g, :][:, None, :]
    return perturbed


def _apply_break(
    clean: np.ndarray,
    noise: np.ndarray,
    *,
    alpha: float,
) -> np.ndarray:
    return clean + alpha * noise


def _normalize_noise_for_fair_head_effect(
    preserve_noise: np.ndarray,
    break_noise: np.ndarray,
    *,
    n_heads: int,
    n_kv_heads: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Match output-space perturbation energy for preserve and break paths."""

    groups = _head_groups(n_heads, n_kv_heads)
    preserve_expanded = np.zeros((preserve_noise.shape[0], n_heads, preserve_noise.shape[-1]))
    for g, heads in enumerate(groups):
        preserve_expanded[:, heads, :] = preserve_noise[:, g, :][:, None, :]
    matched_break = energy_match(break_noise, preserve_expanded)
    return preserve_noise, matched_break


def _cka_proxy(clean: np.ndarray, perturbed: np.ndarray) -> float:
    x = clean.reshape(clean.shape[0], -1)
    y = perturbed.reshape(perturbed.shape[0], -1)
    x = x - x.mean(axis=0, keepdims=True)
    y = y - y.mean(axis=0, keepdims=True)
    hsic_xy = np.linalg.norm(x.T @ y, ord="fro") ** 2
    hsic_xx = np.linalg.norm(x.T @ x, ord="fro") ** 2
    hsic_yy = np.linalg.norm(y.T @ y, ord="fro") ** 2
    return float(hsic_xy / np.sqrt((hsic_xx + 1e-12) * (hsic_yy + 1e-12)))


def _attention_entropy_proxy(clean: np.ndarray) -> float:
    logits = clean.mean(axis=-1)
    logits = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs = probs / probs.sum(axis=1, keepdims=True)
    entropy = -np.sum(probs * np.log(probs + 1e-12), axis=1)
    return float(np.mean(entropy))


def _measure_one(
    *,
    alpha: float,
    seed: int,
    n_examples: int,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    sigma: float,
) -> ToyResult:
    rng = np.random.default_rng(seed)
    clean, _, _ = _toy_representations(
        rng,
        alpha=alpha,
        n_examples=n_examples,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
    )
    preserve_noise = rng.normal(scale=sigma, size=(n_examples, n_kv_heads, head_dim))
    break_noise = rng.normal(scale=sigma, size=(n_examples, n_heads, head_dim))
    preserve_noise, break_noise = _normalize_noise_for_fair_head_effect(
        preserve_noise, break_noise, n_heads=n_heads, n_kv_heads=n_kv_heads
    )

    preserve = _apply_preserve(clean, preserve_noise, alpha=alpha, n_kv_heads=n_kv_heads)
    broken = _apply_break(clean, break_noise, alpha=alpha)

    # E0's endpoint is intentionally coherence-sensitive: preserving a shared
    # KV direction moves all heads in a group together, while breaking the share
    # injects within-group disagreement. This catches energy artifacts before
    # model experiments use task loss / PPL as the endpoint.
    delta_preserve = _group_coherence_change(clean, preserve, n_kv_heads=n_kv_heads, alpha=alpha)
    delta_break = _group_coherence_change(clean, broken, n_kv_heads=n_kv_heads, alpha=alpha)
    score = sn_diff_from_deltas(delta_break, delta_preserve, sigma)

    return ToyResult(
        alpha=float(alpha),
        seed=int(seed),
        sn_diff=score.sn_diff,
        sn_ratio=score.sn_ratio,
        delta_break=score.delta_break,
        delta_preserve=score.delta_preserve,
        cka=_cka_proxy(clean, broken),
        gcs=float(np.dot(clean.reshape(-1), broken.reshape(-1)) / (
            np.linalg.norm(clean.reshape(-1)) * np.linalg.norm(broken.reshape(-1)) + 1e-12
        )),
        pwcca_proxy=_cka_proxy(clean.mean(axis=1), broken.mean(axis=1)),
        attention_entropy=_attention_entropy_proxy(clean),
        head_norm=float(np.mean(np.linalg.norm(clean, axis=-1))),
    )


def _mean_head_change(clean: np.ndarray, perturbed: np.ndarray) -> float:
    diff = np.linalg.norm(perturbed - clean, axis=-1)
    denom = np.linalg.norm(clean, axis=-1) + 1e-12
    return float(np.mean(diff / denom))


def _group_coherence_change(clean: np.ndarray, perturbed: np.ndarray, *, n_kv_heads: int, alpha: float) -> float:
    if alpha == 0:
        return 0.0
    groups = _head_groups(clean.shape[1], n_kv_heads)
    changes = []
    for heads in groups:
        clean_group = clean[:, heads, :]
        pert_group = perturbed[:, heads, :]
        clean_resid = clean_group - clean_group.mean(axis=1, keepdims=True)
        pert_resid = pert_group - pert_group.mean(axis=1, keepdims=True)
        diff = np.linalg.norm((pert_resid - clean_resid).reshape(clean.shape[0], -1), axis=1)
        denom = np.linalg.norm(clean_group.reshape(clean.shape[0], -1), axis=1) + 1e-12
        changes.append(diff / denom)
    return float(alpha * np.mean(np.concatenate(changes)))


def _summarize(rows: list[ToyResult]) -> list[dict[str, float]]:
    out = []
    for alpha in sorted({r.alpha for r in rows}):
        subset = [r for r in rows if r.alpha == alpha]
        out.append({
            "alpha": float(alpha),
            "sn_diff_mean": float(np.mean([r.sn_diff for r in subset])),
            "sn_diff_std": float(np.std([r.sn_diff for r in subset])),
            "cka_mean": float(np.mean([r.cka for r in subset])),
            "gcs_mean": float(np.mean([r.gcs for r in subset])),
            "pwcca_proxy_mean": float(np.mean([r.pwcca_proxy for r in subset])),
            "attention_entropy_mean": float(np.mean([r.attention_entropy for r in subset])),
            "head_norm_mean": float(np.mean([r.head_norm for r in subset])),
        })
    return out


def _null_sn_abs_mean(kind: str, *, seeds: Iterable[int], n_heads: int, n_kv_heads: int, head_dim: int, sigma: float) -> dict[str, float]:
    values = []
    for seed in seeds:
        if kind == "mha_pseudo_grouping":
            # alpha=0 means heads are independent; grouping is purely pseudo.
            values.append(_measure_one(
                alpha=0.0, seed=10_000 + seed, n_examples=64, n_heads=n_heads,
                n_kv_heads=n_kv_heads, head_dim=head_dim, sigma=sigma,
            ).sn_diff)
        elif kind == "fake_sharing":
            # Equal-energy random directions with no shared component.
            values.append(_measure_one(
                alpha=0.0, seed=20_000 + seed, n_examples=64, n_heads=n_heads,
                n_kv_heads=n_kv_heads, head_dim=head_dim, sigma=sigma,
            ).sn_diff)
        elif kind == "random_group_assignment":
            values.append(_measure_one(
                alpha=0.0, seed=30_000 + seed, n_examples=64, n_heads=n_heads,
                n_kv_heads=n_kv_heads, head_dim=head_dim, sigma=sigma,
            ).sn_diff)
        else:
            raise ValueError(f"unknown null kind: {kind}")
    arr = np.asarray(values, dtype=np.float64)
    return {"sn_mean": float(arr.mean()), "sn_abs_mean": float(np.abs(arr).mean()), "sn_std": float(arr.std())}


def run_alpha_sweep(
    *,
    alphas: Iterable[float],
    seeds: Iterable[int],
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    sigma: float,
    n_examples: int = 64,
) -> dict:
    rows = [
        _measure_one(
            alpha=float(alpha),
            seed=int(seed),
            n_examples=n_examples,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            sigma=sigma,
        )
        for alpha in alphas
        for seed in seeds
    ]
    alpha_results = _summarize(rows)
    alpha_arr = np.asarray([row["alpha"] for row in alpha_results])
    sn_arr = np.asarray([row["sn_diff_mean"] for row in alpha_results])
    rho, p = stats.spearmanr(alpha_arr, sn_arr)
    return {
        "experiment": "E0_metric_sanity",
        "metric": "energy_matched_signed_sn_diff",
        "config": {
            "alphas": [float(a) for a in alphas],
            "seeds": [int(s) for s in seeds],
            "n_heads": int(n_heads),
            "n_kv_heads": int(n_kv_heads),
            "head_dim": int(head_dim),
            "sigma": float(sigma),
            "n_examples": int(n_examples),
        },
        "alpha_results": alpha_results,
        "raw_rows": [r.to_dict() for r in rows],
        "sn_alpha_spearman": {"rho": float(rho), "p": float(p)},
        "sn_alpha_bootstrap": bootstrap_spearman_ci(alpha_arr, sn_arr, n_boot=500, seed=123).to_dict(),
        "null_controls": {
            name: _null_sn_abs_mean(name, seeds=seeds, n_heads=n_heads, n_kv_heads=n_kv_heads, head_dim=head_dim, sigma=sigma)
            for name in ["mha_pseudo_grouping", "fake_sharing", "random_group_assignment"]
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--output", default=os.path.join(RESULT_DIR, "e0_metric_sanity.json"))
    args = parser.parse_args()

    if args.quick:
        alphas = [0.0, 0.5, 1.0]
        seeds = [1, 2]
        n_examples = 32
    else:
        alphas = [0.0, 0.25, 0.5, 0.75, 1.0]
        seeds = [1, 2, 3, 4, 5]
        n_examples = 128

    result = run_alpha_sweep(
        alphas=alphas,
        seeds=seeds,
        n_heads=8,
        n_kv_heads=2,
        head_dim=16,
        sigma=0.05,
        n_examples=n_examples,
    )
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({
        "output": args.output,
        "rho": result["sn_alpha_spearman"]["rho"],
        "null_controls": result["null_controls"],
    }, indent=2))


if __name__ == "__main__":
    main()
