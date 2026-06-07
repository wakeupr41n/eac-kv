"""Core metrics: d_diff, CKA (linear/RBF), PWCCA, cosine dissimilarity.

All metrics operate on stacked representations of shape (n_components, n_samples, d_model)
or (n_samples, n_components, d_model) depending on the function.
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Optional, List, Tuple


def cosine_dissimilarity(
    representations: torch.Tensor,
    component_dim: int = 1,
) -> float:
    """Mean pairwise cosine dissimilarity between components.

    Args:
        representations: Tensor of shape (n_samples, n_components, d) or (n_components, n_samples, d)
        component_dim: Which dimension indexes the components (1 for (N, K, d), 0 for (K, N, d))

    Returns:
        Mean (1 - cosine_similarity) across all component pairs, averaged over samples.
    """
    # Ensure shape is (n_samples, n_components, d)
    if component_dim == 0:
        reps = representations.transpose(0, 1)
    else:
        reps = representations

    n_samples, K, d = reps.shape
    reps_norm = F.normalize(reps.float(), dim=-1)  # (N, K, d)

    # Pairwise cosine similarity: (N, K, K)
    sim_matrix = reps_norm @ reps_norm.transpose(-2, -1)

    # Extract upper triangle (excluding diagonal)
    mask = torch.triu(torch.ones(K, K, device=reps.device), diagonal=1)
    n_pairs = K * (K - 1) / 2

    # Mean dissimilarity: average over all pairs and samples
    pair_sims = (sim_matrix * mask.unsqueeze(0)).sum(dim=(1, 2)) / n_pairs
    return float((1.0 - pair_sims).mean().cpu())


def d_diff(
    representations: torch.Tensor,
    sigma: float = 1.0,
    noise_type: str = "gaussian",
    n_bootstrap: int = 0,
    component_dim: int = 1,
) -> dict:
    """Compute d_diff (SharedNoise metric): differential effect of shared vs control noise.

    d_diff = dissim(representations + control_noise) - dissim(representations + shared_noise)

    Shared noise: same noise vector added to all components → tests coupling through shared parameters.
    Control noise: different noise per component → baseline for perturbation magnitude.

    Args:
        representations: (n_samples, n_components, d) or (n_components, n_samples, d)
        sigma: Noise standard deviation (relative to representation norm)
        noise_type: "gaussian", "bernoulli", or "uniform"
        n_bootstrap: If > 0, compute bootstrap CI (n_bootstrap resamples)
        component_dim: Dimension indexing components

    Returns:
        dict with keys: raw_dd, bd_dissim, sd_dissim, cd_dissim, [ci_low, ci_high]
    """
    if component_dim == 0:
        reps = representations.transpose(0, 1)
    else:
        reps = representations

    N, K, d = reps.shape
    device = reps.device
    reps_float = reps.float()

    # Generate noise
    if noise_type == "gaussian":
        shared_noise = torch.randn(1, d, device=device).repeat(K, 1) * sigma
        control_noise = torch.randn(K, d, device=device) * sigma
    elif noise_type == "bernoulli":
        shared_noise = (torch.rand(1, d, device=device) < sigma).float().repeat(K, 1)
        control_noise = (torch.rand(K, d, device=device) < sigma).float()
    elif noise_type == "uniform":
        shared_noise = (torch.rand(1, d, device=device) * 2 - 1).repeat(K, 1) * sigma * np.sqrt(3)
        control_noise = (torch.rand(K, d, device=device) * 2 - 1) * sigma * np.sqrt(3)
    else:
        raise ValueError(f"Unknown noise_type: {noise_type}")

    # Compute dissimilarity for each condition
    bd = cosine_dissimilarity(reps_float, component_dim=1)
    sd = cosine_dissimilarity(reps_float + shared_noise.unsqueeze(0), component_dim=1)
    cd = cosine_dissimilarity(reps_float + control_noise.unsqueeze(0), component_dim=1)

    result = {
        "raw_dd": cd - sd,
        "bd_dissim": bd,
        "sd_dissim": sd,
        "cd_dissim": cd,
    }

    # Bootstrap CI if requested
    if n_bootstrap > 0:
        rng = np.random.default_rng(42)
        dd_samples = []
        for _ in range(n_bootstrap):
            idx = rng.choice(N, size=N, replace=True)
            reps_boot = reps_float[idx]
            sd_boot = cosine_dissimilarity(reps_boot + shared_noise.unsqueeze(0), component_dim=1)
            cd_boot = cosine_dissimilarity(reps_boot + control_noise.unsqueeze(0), component_dim=1)
            dd_samples.append(cd_boot - sd_boot)
        dd_samples = np.array(dd_samples)
        result["ci_low"] = float(np.percentile(dd_samples, 2.5))
        result["ci_high"] = float(np.percentile(dd_samples, 97.5))
        result["std_dd"] = float(np.std(dd_samples, ddof=1))

    return result


def per_layer_d_diff(
    representations: torch.Tensor,
    sigma: float = 1.0,
    noise_type: str = "gaussian",
) -> np.ndarray:
    """Per-component d_diff: for each component, measure how its similarity to others
    changes under shared vs control noise.

    Args:
        representations: (n_samples, n_components, d)

    Returns:
        Array of shape (n_components,) with per-component d_diff values.
    """
    N, K, d = representations.shape
    device = representations.device
    reps_float = representations.float()

    per_comp = np.zeros(K)
    for batch_idx in range(N):
        st = reps_float[batch_idx]  # (K, d)
        sn = torch.randn(1, d, device=device).repeat(K, 1) * sigma
        cn = torch.randn(K, d, device=device) * sigma

        xn_s = F.normalize(st + sn, dim=-1)
        xn_c = F.normalize(st + cn, dim=-1)
        sim_s = xn_s @ xn_s.T
        sim_c = xn_c @ xn_c.T
        eye = torch.eye(K, device=device)

        for k in range(K):
            mask = 1.0 - eye[k]
            per_comp[k] += float(
                ((sim_c[k] - sim_s[k]) * mask).sum() / max(mask.sum(), 1)
            )

    return per_comp / N


def cka_linear(
    X: torch.Tensor,
    Y: torch.Tensor,
) -> float:
    """Linear CKA (Centered Kernel Alignment) using HSIC formulation.

    CKA(X, Y) = HSIC(K, L) / sqrt(HSIC(K, K) * HSIC(L, L))
    where K = X @ X^T (linear kernel), centered.

    Args:
        X: (n_samples, d1)
        Y: (n_samples, d2)

    Returns:
        CKA value in [0, 1].
    """
    X = X.float() - X.float().mean(0, keepdim=True)
    Y = Y.float() - Y.float().mean(0, keepdim=True)

    K = X @ X.T
    L = Y @ Y.T

    n = K.shape[0]
    H = torch.eye(n, device=K.device) - 1.0 / n
    Kc = H @ K @ H
    Lc = H @ L @ H

    hsic_xy = torch.trace(Kc @ Lc)
    hsic_xx = torch.trace(Kc @ Kc)
    hsic_yy = torch.trace(Lc @ Lc)

    denom = (hsic_xx * hsic_yy).sqrt()
    if denom < 1e-12:
        return 0.0
    return float(hsic_xy / denom)


def cka_rbf(
    X: torch.Tensor,
    Y: torch.Tensor,
    sigma: Optional[float] = None,
) -> float:
    """RBF CKA using median heuristic bandwidth.

    Args:
        X: (n_samples, d1)
        Y: (n_samples, d2)
        sigma: RBF bandwidth. If None, uses median heuristic.

    Returns:
        RBF CKA value in [0, 1].
    """
    Xf = X.float(); Yf = Y.float()

    def rbf_kernel(Z: torch.Tensor, bw: float) -> torch.Tensor:
        n = Z.shape[0]
        Z_centered = Z - Z.mean(0, keepdim=True)
        dists_sq = torch.cdist(Z_centered / bw, Z_centered / bw) ** 2
        return torch.exp(-0.5 * dists_sq)

    if sigma is None:
        # Median heuristic
        def median_dist(Z):
            n = min(Z.shape[0], 200)
            idx = torch.randperm(Z.shape[0], device=Z.device)[:n]
            Zs = Z[idx]
            dists = torch.cdist(Zs, Zs)
            triu_idx = torch.triu_indices(n, n, offset=1, device=Z.device)
            return float(torch.median(dists[triu_idx[0], triu_idx[1]]))

        sigma_x = max(median_dist(Xf), 1e-6)
        sigma_y = max(median_dist(Yf), 1e-6)
    else:
        sigma_x = sigma_y = sigma

    K = rbf_kernel(Xf, sigma_x)
    L = rbf_kernel(Yf, sigma_y)

    n = K.shape[0]
    H = torch.eye(n, device=K.device) - 1.0 / n
    Kc = H @ K @ H
    Lc = H @ L @ H

    hsic_xy = torch.trace(Kc @ Lc)
    hsic_xx = torch.trace(Kc @ Kc)
    hsic_yy = torch.trace(Lc @ Lc)

    denom = (hsic_xx * hsic_yy).sqrt()
    if denom < 1e-12:
        return 0.0
    return float(hsic_xy / denom)


def pwcca(X: torch.Tensor, Y: torch.Tensor) -> float:
    """Projection-Weighted CCA (Morcos et al., 2018).

    Args:
        X: (n_samples, d1)
        Y: (n_samples, d2)

    Returns:
        PWCCA value.
    """
    Xf = X.float(); Yf = Y.float()
    n = Xf.shape[0]

    # Center
    Xc = Xf - Xf.mean(0, keepdim=True)
    Yc = Yf - Yf.mean(0, keepdim=True)

    # SVD
    try:
        Ux, Sx, Vx = torch.svd_lowrank(Xc, q=min(n, min(Xc.shape)))
        Uy, Sy, Vy = torch.svd_lowrank(Yc, q=min(n, min(Yc.shape)))
    except:
        return 0.0

    # CCA on reduced space
    min_dim = min(Ux.shape[1], Uy.shape[1])
    Ux_r = Ux[:, :min_dim]; Uy_r = Uy[:, :min_dim]

    # Canonical correlations
    U, S, V = torch.svd(torch.mm(Ux_r.T, Uy_r))
    S = torch.clamp(S, 0, 1)

    # Projection weights (from X side)
    weights = Sx[:min_dim] / (Sx[:min_dim].sum() + 1e-10)

    return float((weights * S).sum().cpu())


def layerwise_cka(
    representations: torch.Tensor,
    kernel: str = "linear",
) -> dict:
    """Compute pairwise CKA between all pairs of layers.

    Args:
        representations: (n_samples, n_layers, d)
        kernel: "linear" or "rbf"

    Returns:
        dict with keys: matrix (nl, nl), mean, std, min, max
    """
    N, nl, d = representations.shape
    matrix = np.zeros((nl, nl))

    cka_fn = cka_linear if kernel == "linear" else cka_rbf
    for i in range(nl):
        for j in range(nl):
            if i == j:
                matrix[i, j] = 1.0
            else:
                matrix[i, j] = cka_fn(representations[:, i, :], representations[:, j, :])

    off_diag = matrix[np.triu_indices(nl, k=1)]
    return {
        "matrix": matrix.tolist(),
        "mean": float(np.mean(off_diag)),
        "std": float(np.std(off_diag)),
        "min": float(np.min(off_diag)),
        "max": float(np.max(off_diag)),
    }
