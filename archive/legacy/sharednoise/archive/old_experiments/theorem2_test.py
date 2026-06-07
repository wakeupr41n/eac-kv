"""
Experiment: Testing Theorem 2 — Marchenko-Pastur Collapse Threshold
====================================================================
PREDICTION (from theory, BEFORE experiment):
Under Gaussian i.i.d. initialization X ∈ ℝ^{d×K}:
  - Gram matrix G = X^T X/d ~ Marchenko-Pastur(λ_ratio = K/d)
  - When d > K² log K: κ(G) → 1, all eigenvalues ~ 1
  - Softmax attention → near-uniform (α_{ij} ≈ 1/K)
  - → Instantaneous mixing collapse at T=1

Counterintuitive: HIGHER dimension ENABLES collapse (by making attention uniform).
Naive expectation: higher dimension → more space → harder to collapse.

THIS is the quantitative prediction we test. Derived from random matrix theory,
not fitted to data. Parameter-free. Falsifiable.

Experiment:
  Sweep K ∈ {2,4,6,8,10,12,16} × d ∈ {8,16,32,64,128,256,512}
  For each (K,d): 50 random init, compute:
    1. κ(G) = λ_max / λ_min (condition number)
    2. attention_uniformity = max_{ij} |α_{ij} - 1/K|
    3. dissim after 1 CT step
  Test: is d > K² log K the phase boundary?
"""
import torch
import torch.nn.functional as F
import numpy as np
import json, os, time

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

# ================================================================
# Single CT step
# ================================================================

def single_ct_step(X, W_q, W_k, W_v, W_o):
    """
    One cross-attention step on particles X ∈ ℝ^{K×d}.
    Returns updated particles and attention weights.
    """
    K, d = X.shape
    scale = d ** -0.5

    q = X @ W_q.T  # [K, d]
    k = X @ W_k.T
    v = X @ W_v.T

    attn_logits = (q @ k.T) * scale  # [K, K]
    attn = F.softmax(attn_logits, dim=-1)  # [K, K]

    comm = attn @ v  # [K, d]
    X_out = X + comm @ W_o.T  # [K, d] @ [d, d] = [K, d]

    return X_out, attn


def measure_metrics(X, W_q, W_k, W_v, W_o):
    """Measure key metrics for a single (K,d) configuration."""
    K, d = X.shape

    # 1. Gram condition number
    G = (X @ X.T) / d  # [K, K]
    eigvals = torch.linalg.eigvalsh(G)  # K eigenvalues
    kappa = (eigvals[-1] / eigvals[0]).item() if eigvals[0] > 1e-10 else float('inf')

    # 2. Attention uniformity
    X_out, attn = single_ct_step(X, W_q, W_k, W_v, W_o)
    max_dev = (attn - 1.0/K).abs().max().item()

    # 3. Post-CT dissimilarity
    X_norm = F.normalize(X_out, dim=-1)
    cos_sim = X_norm @ X_norm.T
    mask = ~torch.eye(K, dtype=torch.bool, device=cos_sim.device)
    dissim = 1.0 - cos_sim[mask].mean().item()

    return {
        'kappa': float(kappa),
        'max_attn_dev': float(max_dev),
        'dissim': float(dissim),
        'eigvals': eigvals.tolist(),
        'attn_mean': attn.mean().item(),
        'attn_std': attn.std().item(),
    }


# ================================================================
# Main sweep
# ================================================================

def main():
    K_values = [2, 4, 6, 8, 10, 12, 16]
    d_values = [8, 16, 32, 64, 128, 256, 512]
    n_seeds = 50  # random initializations per (K,d)

    print(f"{'='*70}")
    print(f"Theorem 2 Test: d > K² log K → mixing collapse")
    print(f"{'='*70}")
    print(f"K values: {K_values}")
    print(f"d values: {d_values}")
    print(f"n_seeds: {n_seeds}")
    print()

    results = {}

    for K in K_values:
        results[K] = {}
        print(f"\nK={K}:")
        print(f"  {'d':>5s} {'κ(G)':>8s} {'attn_dev':>10s} {'dissim':>8s} "
              f"{'collapse%':>10s} {'K²logK':>10s} {'d>thresh?':>10s}")

        for d in d_values:
            if d < K:
                results[K][d] = None
                continue

            metrics_list = []
            n_collapsed = 0

            for seed in range(n_seeds):
                torch.manual_seed(seed * 1000 + K * 100 + d)

                # Gaussian initialization X ∈ ℝ^{K×d}
                X = torch.randn(K, d, device=DEVICE) / np.sqrt(d)

                # Random QKV weights (same as trained model initialization)
                W_q = torch.randn(d, d, device=DEVICE) * 0.02
                W_k = torch.randn(d, d, device=DEVICE) * 0.02
                W_v = torch.randn(d, d, device=DEVICE) * 0.02
                W_o = torch.randn(d, d, device=DEVICE) * 0.02

                m = measure_metrics(X, W_q, W_k, W_v, W_o)
                metrics_list.append(m)
                if m['dissim'] < 0.05:
                    n_collapsed += 1

            # Aggregate
            kappas = [m['kappa'] for m in metrics_list if m['kappa'] != float('inf')]
            avg_kappa = np.mean(kappas) if kappas else float('inf')
            avg_attn_dev = np.mean([m['max_attn_dev'] for m in metrics_list])
            avg_dissim = np.mean([m['dissim'] for m in metrics_list])
            collapse_frac = n_collapsed / n_seeds

            # Theoretical threshold
            K2_logK = K**2 * np.log(K) if K > 1 else 0
            exceeds_threshold = d > K2_logK

            results[K][d] = {
                'avg_kappa': float(avg_kappa),
                'avg_attn_dev': float(avg_attn_dev),
                'avg_dissim': float(avg_dissim),
                'collapse_fraction': float(collapse_frac),
                'K2_logK': float(K2_logK),
                'exceeds_threshold': exceeds_threshold,
            }

            print(f"  {d:5d} {avg_kappa:8.2f} {avg_attn_dev:10.4f} {avg_dissim:8.4f} "
                  f"{collapse_frac:10.2f} {K2_logK:10.1f} {str(exceeds_threshold):>10s}")

    # ================================================================
    # Phase diagram analysis
    # ================================================================
    print(f"\n{'='*70}")
    print(f"PHASE DIAGRAM ANALYSIS")
    print(f"{'='*70}")

    # Build phase matrix: collapse fraction for each (K, d)
    print(f"\nCollapse fraction heatmap:")
    k_d_header = "K\\d"
    print(f"  {k_d_header:>5s}", end='')
    for d in d_values:
        print(f"{d:>8d}", end='')
    print()
    for K in K_values:
        print(f"  {K:5d}", end='')
        for d in d_values:
            if results[K].get(d):
                cf = results[K][d]['collapse_fraction']
                marker = '█' if cf > 0.8 else ('▓' if cf > 0.5 else ('▒' if cf > 0.2 else '░'))
                print(f"  {marker}{cf:5.2f}{marker}", end='')
            else:
                print(f"    N/A  ", end='')
        print()

    # Find phase boundary: for each K, find d where collapse fraction crosses 0.5
    print(f"\nPhase boundary d*(K) — where collapse fraction exceeds 50%:")
    print(f"  {'K':>5s} {'d*(K)':>8s} {'K²':>8s} {'K²logK':>10s}")
    d_star_values = []
    for K in K_values:
        d_star = None
        for d in d_values:
            if results[K].get(d) and results[K][d]['collapse_fraction'] >= 0.5:
                d_star = d
                break
        d_star_str = f"{d_star}" if d_star else "N/A"
        K2 = K**2
        K2_logK = K**2 * np.log(K) if K > 1 else 0
        print(f"  {K:5d} {d_star_str:>8s} {K2:8d} {K2_logK:10.1f}")
        if d_star:
            d_star_values.append((K, d_star, K2, K2_logK))

    # Fit: d* = α * K^β
    if len(d_star_values) >= 4:
        K_arr = np.array([x[0] for x in d_star_values])
        d_arr = np.array([x[1] for x in d_star_values])

        # Fit power law in log space
        log_K, log_d = np.log(K_arr), np.log(d_arr)
        A = np.stack([np.ones_like(log_K), log_K], axis=1)
        coeffs, _, _, _ = np.linalg.lstsq(A, log_d, rcond=None)
        alpha, beta = np.exp(coeffs[0]), coeffs[1]

        d_pred = alpha * K_arr**beta
        ss_res = np.sum((d_arr - d_pred)**2)
        ss_tot = np.sum((d_arr - np.mean(d_arr))**2)
        r2 = 1 - ss_res / ss_tot

        print(f"\nPower law fit: d* = {alpha:.1f} * K^{beta:.2f}")
        print(f"  Prediction: d* = K² (β=2) or d* = K² log K")
        print(f"  Observed:  β = {beta:.2f}")
        print(f"  R² = {r2:.4f}")

        # Test against specific predictions
        for name, beta_pred, get_alpha in [
            ("d* ∝ K² (β=2)", 2.0, lambda: np.sum(d_arr * K_arr**2) / np.sum(K_arr**4)),
            ("d* ∝ K² log K", None, None),  # no free parameter
        ]:
            if beta_pred is not None:
                alpha_h = get_alpha()
                d_h = alpha_h * K_arr**beta_pred
                ss_h = np.sum((d_arr - d_h)**2)
                aic = len(K_arr) * np.log(ss_h / len(K_arr)) + 2 * 2
                print(f"  {name}: RSS={ss_h:.1f}, AIC={aic:.1f}")
            else:
                # K² log K: no free parameters
                d_h = K_arr**2 * np.log(K_arr)
                ss_h = np.sum((d_arr - d_h)**2)
                print(f"  d* = K² log K (no params): RSS={ss_h:.1f}")

        print(f"\n{'='*70}")
        print(f"VERDICT")
        print(f"{'='*70}")
        if abs(beta - 2.0) < 0.3:
            print(f"✓ CONSISTENT with d* ∝ K² (β = {beta:.2f})")
            print(f"  The quadratic scaling of the collapse threshold is confirmed.")
        elif beta > 2.3:
            print(f"▽ STEEPER than K²: β = {beta:.2f}")
            print(f"  Collapse requires even larger d than predicted.")
        else:
            print(f"  β = {beta:.2f}, between K¹ and K²")

    # ================================================================
    # Key diagnostic: attention uniformity vs κ(G)
    # ================================================================
    print(f"\n{'='*70}")
    print(f"MECHANISM CHECK: attention uniformity ↔ Gram conditioning")
    print(f"{'='*70}")
    all_kappas = []
    all_devs = []
    for K in K_values:
        for d in d_values:
            if results[K].get(d):
                all_kappas.append(results[K][d]['avg_kappa'])
                all_devs.append(results[K][d]['avg_attn_dev'])

    all_kappas = np.array(all_kappas)
    all_devs = np.array(all_devs)

    # Correlation
    finite_mask = np.isfinite(all_kappas) & np.isfinite(all_devs)
    corr = np.corrcoef(all_kappas[finite_mask], all_devs[finite_mask])[0, 1]
    print(f"  Correlation κ(G) vs attention_dev: r = {corr:.3f}")
    print(f"  Theory predicts: better conditioning (κ→1) → more uniform attention (dev→0)")
    print(f"  → NEGATIVE correlation expected")

    # Save
    output = {
        'config': {
            'K_values': K_values, 'd_values': d_values, 'n_seeds': n_seeds,
        },
        'results': {
            str(K): {str(d): v for d, v in rd.items() if v}
            for K, rd in results.items()
        },
        'phase_boundary': {
            'd_star': [(int(K), int(d)) for K, d, _, _ in d_star_values],
            'fit_beta': float(beta) if len(d_star_values) >= 4 else None,
            'fit_r2': float(r2) if len(d_star_values) >= 4 else None,
        },
        'kappa_dev_correlation': float(corr),
        'prediction': 'd* ≈ K² (Marchenko-Pastur / Theorem 2)',
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
    }

    os.makedirs("/Users/liqiulin/Desktop/late_reasoning/mplr/results", exist_ok=True)
    outpath = "/Users/liqiulin/Desktop/late_reasoning/mplr/results/theorem2_mixing_collapse.json"
    with open(outpath, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved to {outpath}")

    return output


if __name__ == "__main__":
    main()
