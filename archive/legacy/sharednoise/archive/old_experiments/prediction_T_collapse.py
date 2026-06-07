"""
Prediction P2: Collapse time scaling T_collapse ∝ N / c²
==========================================================
After P1 (c* ∝ 1/N) was rejected—c* actually scales as c* ∝ N^1.4.

The correct mechanism: Under all-to-all symmetric communication with
near-uniform attention (α ≈ 1/N), the shared drift per step is:

    S_step = (c/N) * Σ_j h(p_j)  with  ||S_step|| ≈ c * ||h|| / √N

The SHARED drift DECREASES with N (more particles → broader averaging),
so MORE communication strength is needed to collapse MORE particles.

This yields the quantitative prediction:

    T_collapse ∝ N / c²

where T_collapse is the number of steps until dissim < 0.05.

This is the correct scaling—the opposite of the intuitive "more particles
→ easier collapse" and the opposite of our rejected P1.

We test this by measuring T_collapse across N ∈ {2,4,6,8,10,12} and
c ∈ {0.05, 0.1, 0.2, 0.5, 1.0}, with 5-fold validation for each.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.optimize import curve_fit
import json, os, time

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

# ================================================================
# Minimal Multi-Particle System (same as P1)
# ================================================================

class MinimalParticleSystem(nn.Module):
    def __init__(self, N, d, c=0.1, seed=42):
        super().__init__()
        torch.manual_seed(seed)
        self.N, self.d, self.c = N, d, c
        self.updater = nn.Sequential(
            nn.Linear(d, 4*d), nn.GELU(), nn.Linear(4*d, d),
        )
        self.W_q = nn.Linear(d, d, bias=False)
        self.W_k = nn.Linear(d, d, bias=False)
        self.W_v = nn.Linear(d, d, bias=False)
        self.W_o = nn.Linear(d, d, bias=False)
        self.scale = d ** -0.5

    def forward(self, particles, T=200):
        N, d = particles.shape
        p = particles.clone()
        dissim_history = []

        # Compute initial dissim
        with torch.no_grad():
            pn = F.normalize(p, dim=-1)
            cs = pn @ pn.T
            mask = ~torch.eye(N, dtype=torch.bool, device=cs.device)
            dissim_history.append(1.0 - cs[mask].mean().item())

        for t in range(T):
            p = p + self.updater(p)

            if self.c > 0:
                q = self.W_q(p); k = self.W_k(p); v = self.W_v(p)
                attn = F.softmax((q @ k.T) * self.scale, dim=-1)
                p = p + self.c * self.W_o(attn @ v)

            with torch.no_grad():
                pn = F.normalize(p, dim=-1)
                cs = pn @ pn.T
                mask = ~torch.eye(N, dtype=torch.bool, device=cs.device)
                dissim_history.append(1.0 - cs[mask].mean().item())

                # Early stop if collapsed
                if dissim_history[-1] < 0.05:
                    return dissim_history, t + 1  # collapsed at step t+1

        return dissim_history, T  # didn't collapse within T steps


def measure_collapse_time(N, d, c, T_max=200, n_seeds=5):
    """Measure T_collapse over multiple seeds. Returns mean and list."""
    times = []
    for seed in range(n_seeds):
        model = MinimalParticleSystem(N, d, c=c, seed=seed)
        model = model.to(DEVICE)
        model.eval()
        particles = torch.randn(N, d, device=DEVICE) / np.sqrt(d)
        with torch.no_grad():
            _, t_collapse = model(particles, T=T_max)
        times.append(t_collapse)
    return np.mean(times), times


# ================================================================
# Main Experiment
# ================================================================

def main():
    d = 64
    T_max = 200
    n_seeds = 5

    N_values = [2, 4, 6, 8, 10, 12]
    c_values = [0.05, 0.1, 0.2, 0.5, 1.0]

    print(f"{'='*70}")
    print(f"Prediction P2: T_collapse ∝ N / c²")
    print(f"{'='*70}")
    print(f"d={d}, T_max={T_max}, n_seeds={n_seeds}")
    print()

    # Matrix of collapse times
    results = {}
    header = "N\\c"
    print(f"{header:>6s}", end='')
    for c in c_values:
        print(f"{c:>10.3f}", end='')
    print(f"{'':>10s}")
    print("-" * (6 + 11 * len(c_values)))

    for N in N_values:
        results[N] = {}
        print(f"{N:>6d}", end='')
        for c in c_values:
            t0 = time.time()
            mean_t, all_t = measure_collapse_time(N, d, c, T_max=T_max, n_seeds=n_seeds)
            elapsed = time.time() - t0
            results[N][c] = {'mean': mean_t, 'all': all_t}

            if mean_t >= T_max:
                print(f"{'>200':>10s}", end='')
            else:
                n_collapsed = sum(1 for t in all_t if t < T_max)
                print(f"{mean_t:>8.1f}s", end='')
                if n_collapsed < n_seeds:
                    print(f"({n_collapsed}/{n_seeds})", end='')
                else:
                    print(f"  ", end='')
        print()

    # Fit: T_collapse = α * N^β_N * c^β_c
    print(f"\n{'='*70}")
    print(f"FITTING: T_collapse = α * N^β_N * c^β_c")
    print(f"{'='*70}")

    # Collect data: only points where collapse happened
    X_N, X_c, Y_T = [], [], []
    for N in N_values:
        for c in c_values:
            mean_t = results[N][c]['mean']
            if mean_t < T_max:
                X_N.append(N)
                X_c.append(c)
                Y_T.append(mean_t)

    X_N = np.array(X_N)
    X_c = np.array(X_c)
    Y_T = np.array(Y_T)

    print(f"Data points with collapse: {len(Y_T)}/{len(N_values) * len(c_values)}")

    if len(Y_T) >= 8:
        # Fit in log space
        log_N, log_c, log_T = np.log(X_N), np.log(X_c), np.log(Y_T)

        # Multiple regression: log T = log α + β_N * log N + β_c * log c
        A = np.stack([np.ones_like(log_N), log_N, log_c], axis=1)
        coeffs, residuals, rank, sv = np.linalg.lstsq(A, log_T, rcond=None)
        log_alpha, beta_N, beta_c = coeffs
        alpha = np.exp(log_alpha)

        # R²
        T_pred = alpha * X_N**beta_N * X_c**beta_c
        ss_res = np.sum((Y_T - T_pred)**2)
        ss_tot = np.sum((Y_T - np.mean(Y_T))**2)
        r2 = 1 - ss_res / ss_tot

        print(f"\nFit: T_collapse = {alpha:.3f} * N^{beta_N:.3f} * c^{beta_c:.3f}")
        print(f"  β_N = {beta_N:.3f}  (prediction: +1, i.e., T ∝ N)")
        print(f"  β_c = {beta_c:.3f}  (prediction: -2, i.e., T ∝ 1/c²)")
        print(f"  R² = {r2:.4f}")

        # Per-N fit for c-scaling
        print(f"\nPer-N c-scaling (β_c):")
        for N in N_values:
            N_c_data = [(c, results[N][c]['mean']) for c in c_values
                       if results[N][c]['mean'] < T_max]
            if len(N_c_data) >= 3:
                c_vals = np.array([x[0] for x in N_c_data])
                t_vals = np.array([x[1] for x in N_c_data])
                log_c_vals, log_t_vals = np.log(c_vals), np.log(t_vals)
                A1 = np.stack([np.ones_like(log_c_vals), log_c_vals], axis=1)
                coeffs1, _, _, _ = np.linalg.lstsq(A1, log_t_vals, rcond=None)
                print(f"  N={N:2d}: β_c = {coeffs1[1]:.3f}  (prediction: -2.0)")

        # Per-c fit for N-scaling
        print(f"\nPer-c N-scaling (β_N):")
        for c in c_values:
            c_N_data = [(N, results[N][c]['mean']) for N in N_values
                       if results[N][c]['mean'] < T_max]
            if len(c_N_data) >= 3:
                N_vals = np.array([x[0] for x in c_N_data])
                t_vals = np.array([x[1] for x in c_N_data])
                log_N_vals, log_t_vals = np.log(N_vals), np.log(t_vals)
                A1 = np.stack([np.ones_like(log_N_vals), log_N_vals], axis=1)
                coeffs1, _, _, _ = np.linalg.lstsq(A1, log_t_vals, rcond=None)
                print(f"  c={c:.2f}: β_N = {coeffs1[1]:.3f}  (prediction: +1.0)")

        # Verdict
        print(f"\n{'='*70}")
        print(f"VERDICT")
        print(f"{'='*70}")
        beta_N_ok = abs(beta_N - 1.0) < 0.4
        beta_c_ok = abs(beta_c - (-2.0)) < 0.4
        if beta_N_ok and beta_c_ok:
            print(f"✓ BOTH predictions confirmed:")
            print(f"  T_collapse ∝ N (β_N = {beta_N:.2f})")
            print(f"  T_collapse ∝ 1/c² (β_c = {beta_c:.2f})")
        elif beta_N_ok:
            print(f"△ N-scaling confirmed (β_N = {beta_N:.2f}) but c-scaling off (β_c = {beta_c:.2f})")
        elif beta_c_ok:
            print(f"△ c-scaling confirmed (β_c = {beta_c:.2f}) but N-scaling off (β_N = {beta_N:.2f})")
        else:
            print(f"✗ Both scalings deviate from prediction")
            print(f"  β_N = {beta_N:.2f} vs predicted +1.0")
            print(f"  β_c = {beta_c:.2f} vs predicted -2.0")

    # Save
    output = {
        'config': {'d': d, 'T_max': T_max, 'n_seeds': n_seeds,
                   'N_values': N_values, 'c_values': c_values},
        'results': {str(N): {str(c): v for c, v in rc.items()}
                    for N, rc in results.items()},
        'fit': {'alpha': float(alpha), 'beta_N': float(beta_N),
                'beta_c': float(beta_c), 'r2': float(r2)},
        'prediction': 'T_collapse ∝ N / c²',
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
    }

    os.makedirs("/Users/liqiulin/Desktop/late_reasoning/mplr/results", exist_ok=True)
    outpath = "/Users/liqiulin/Desktop/late_reasoning/mplr/results/prediction_T_collapse.json"
    with open(outpath, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved to {outpath}")

    return output


if __name__ == "__main__":
    main()
