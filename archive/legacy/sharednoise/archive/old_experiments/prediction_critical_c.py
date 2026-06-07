"""
Prediction P*: Critical communication strength c* ∝ 1/N
========================================================
Quantitative prediction from MPLR Symmetry Trap theory:

  c*(N) = c₀ / N

where c* is the minimum all-to-all communication strength that triggers
representational collapse, and N is the number of particles.

Theoretical basis:
- Each particle feels the mean field M = (1/N) Σ_j h(p_j)
- Mean field stability (inverse variance of direction) ∝ N (CLT)
- Effective coupling per particle: g_eff = c
- Total alignment pressure: G = N * c  (N particles × per-particle coupling)
- Collapse when G > G_crit → c* = G_crit / N

Key: this is COUNTERINTUITIVE. Naive expectation is "more particles →
more diversity → harder to collapse," so c* should INCREASE with N.
Our prediction says the opposite: c* DECREASES as 1/N.

Alternatives tested:
  H0: c* independent of N  (β = 0)
  H1: c* ∝ 1/√N          (β = -0.5, e.g. from random walk argument)
  H2: c* ∝ 1/N            (β = -1, our prediction)
  H3: c* ∝ 1/N²           (β = -2, transitive alignment)

Experiment: sweep N ∈ {2,4,6,8,10,12,16} × c ∈ logspace(-2, 0.5, 20)
Measure collapse fraction over random seeds, find c*(N) at 50% threshold.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.optimize import curve_fit
import json, os, time
from collections import defaultdict

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

# ================================================================
# Minimal Multi-Particle System
# ================================================================

class MinimalParticleSystem(nn.Module):
    """
    N particles in d dimensions, shared updater + all-to-all communication.

    Dynamics per step:
        p_k' = p_k + U(p_k)                        [shared updater]
        p_k'' = p_k' + c * Σ_j α_kj * V(p_j')     [communication, strength c]

    where U is a 2-layer MLP (shared across particles) and V is a linear
    transform. α_kj is softmax attention over particles.
    """
    def __init__(self, N, d, c=0.1, seed=42):
        super().__init__()
        torch.manual_seed(seed)
        self.N, self.d, self.c = N, d, c

        # Shared updater: simple 2-layer MLP
        self.updater = nn.Sequential(
            nn.Linear(d, 4*d),
            nn.GELU(),
            nn.Linear(4*d, d),
        )

        # Communication: QKV attention across particles
        self.W_q = nn.Linear(d, d, bias=False)
        self.W_k = nn.Linear(d, d, bias=False)
        self.W_v = nn.Linear(d, d, bias=False)
        self.W_o = nn.Linear(d, d, bias=False)
        self.scale = d ** -0.5

    def forward(self, particles, T=50):
        """
        Args:
            particles: [N, d] initial particle states
            T: number of steps
        Returns:
            trajectory: [T+1, N, d] particle states over time
            metrics: dict with da, dissim over time
        """
        N, d = particles.shape
        p = particles.clone()
        trajectory = [p.clone()]
        metrics = {'da': [], 'dissim': [], 'norm': []}

        for t in range(T):
            # Step 1: Shared updater
            p = p + self.updater(p)  # [N, d]

            # Step 2: All-to-all communication with strength c
            if self.c > 0:
                q = self.W_q(p)  # [N, d]
                k = self.W_k(p)  # [N, d]
                v = self.W_v(p)  # [N, d]

                # Attention: [N, N]
                attn_logits = (q @ k.T) * self.scale  # [N, N]
                attn = F.softmax(attn_logits, dim=-1)  # [N, N]

                # Communication term
                comm = self.c * self.W_o(attn @ v)  # [N, d]
                p = p + comm

            trajectory.append(p.clone())

            # Compute metrics at this step
            with torch.no_grad():
                da = drift_alignment(trajectory)
                dissim = representational_dissimilarity(p)
                norm_avg = p.norm(dim=-1).mean().item()
                metrics['da'].append(da)
                metrics['dissim'].append(dissim)
                metrics['norm'].append(norm_avg)

        return torch.stack(trajectory), metrics


def drift_alignment(trajectory):
    """da = mean pairwise cosine similarity of cumulative drifts."""
    # trajectory: list of [N, d] tensors
    p0 = trajectory[0]
    pT = trajectory[-1]
    drifts = pT - p0  # [N, d]

    # Normalize
    drifts_norm = F.normalize(drifts, dim=-1)  # [N, d]
    cos_sim = drifts_norm @ drifts_norm.T  # [N, N]

    # Mean pairwise (excluding diagonal)
    N = cos_sim.shape[0]
    mask = ~torch.eye(N, dtype=torch.bool, device=cos_sim.device)
    da = cos_sim[mask].mean().item()
    return da


def representational_dissimilarity(particles):
    """dissim = 1 - mean pairwise cosine similarity."""
    p_norm = F.normalize(particles, dim=-1)
    cos_sim = p_norm @ p_norm.T
    N = cos_sim.shape[0]
    mask = ~torch.eye(N, dtype=torch.bool, device=cos_sim.device)
    avg_cos = cos_sim[mask].mean().item()
    return 1.0 - avg_cos


# ================================================================
# Experiment: Sweep N × c
# ================================================================

def run_single(N, d, c, T, seed, n_steps=50):
    """Run one experiment, return whether collapse occurred."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = MinimalParticleSystem(N, d, c=c, seed=seed)
    model = model.to(DEVICE)
    model.eval()

    # Initialize particles from Gaussian
    particles = torch.randn(N, d, device=DEVICE) / np.sqrt(d)

    with torch.no_grad():
        trajectory, metrics = model(particles, T=n_steps)

    # Collapse criterion: final dissim < 0.05
    final_dissim = metrics['dissim'][-1]
    collapsed = final_dissim < 0.05

    # Also track da-based criterion
    final_da = metrics['da'][-1] if metrics['da'] else 0.0

    return {
        'collapsed': collapsed,
        'final_dissim': float(final_dissim),
        'final_da': float(final_da),
        'dissim_trajectory': [float(x) for x in metrics['dissim']],
        'da_trajectory': [float(x) for x in metrics['da']],
    }


def find_critical_c(N, d, T, n_seeds=10):
    """Find c* for a given N by binary search over c values."""
    # Coarse sweep to find collapse region
    c_values = np.logspace(-2.0, 0.5, 25)  # 0.01 to ~3.16

    collapse_fracs = []
    for c in c_values:
        n_collapsed = 0
        for seed in range(n_seeds):
            result = run_single(N, d, float(c), T, seed)
            if result['collapsed']:
                n_collapsed += 1
        collapse_fracs.append(n_collapsed / n_seeds)

    collapse_fracs = np.array(collapse_fracs)

    # Find c where collapse fraction crosses 0.5
    # Linear interpolation between points bracketing 0.5
    above = collapse_fracs >= 0.5
    if not np.any(above):
        # No collapse even at max c
        c_star = float('inf')
        c_star_lo = c_values[-1]
        c_star_hi = float('inf')
    elif np.all(above):
        # All collapse even at min c
        c_star = c_values[0] / 2  # estimate below min
        c_star_lo = 0.0
        c_star_hi = c_values[0]
    else:
        # Find crossing point
        idx = np.where(above)[0][0]  # first index above 0.5
        if idx == 0:
            c_star = c_values[0]
            c_star_lo = c_values[0] / 2
            c_star_hi = c_values[0]
        else:
            # Linear interpolation between idx-1 and idx
            c_lo, f_lo = c_values[idx-1], collapse_fracs[idx-1]
            c_hi, f_hi = c_values[idx], collapse_fracs[idx]
            # Linear interp in log space
            log_c_star = np.log(c_lo) + (np.log(c_hi) - np.log(c_lo)) * (0.5 - f_lo) / (f_hi - f_lo)
            c_star = float(np.exp(log_c_star))
            c_star_lo, c_star_hi = c_lo, c_hi

    return {
        'N': N, 'c_star': c_star,
        'c_values': c_values.tolist(),
        'collapse_fracs': collapse_fracs.tolist(),
        'c_star_lo': c_star_lo,
        'c_star_hi': c_star_hi,
    }


# ================================================================
# Main Experiment
# ================================================================

def main():
    d = 64
    T = 50  # n_steps
    n_seeds = 15  # seeds per (N, c) point

    N_values = [2, 3, 4, 6, 8, 10, 12, 16]

    print(f"{'='*70}")
    print(f"Prediction P*: c* ∝ 1/N")
    print(f"{'='*70}")
    print(f"d={d}, T={T}, n_seeds={n_seeds}")
    print(f"N values: {N_values}")
    print()

    # Phase 1: Find c* for each N
    results = {}
    for N in N_values:
        t0 = time.time()
        print(f"N={N}: sweeping c...", end=' ', flush=True)
        r = find_critical_c(N, d, T, n_seeds=n_seeds)
        results[N] = r
        elapsed = time.time() - t0
        if r['c_star'] == float('inf'):
            print(f"c* > {r['c_star_lo']:.4f} (no collapse observed, {elapsed:.0f}s)")
        else:
            print(f"c* = {r['c_star']:.4f} [{r['c_star_lo']:.4f}, {r['c_star_hi']:.4f}] ({elapsed:.0f}s)")

    # Phase 2: Fit c* = α * N^β
    N_arr = np.array([r['N'] for r in results.values() if r['c_star'] != float('inf')])
    c_arr = np.array([r['c_star'] for r in results.values() if r['c_star'] != float('inf')])

    print(f"\n{'='*70}")
    print(f"FITTING: c* = α * N^β")
    print(f"{'='*70}")
    print(f"N with finite c*: {N_arr.tolist()}")
    print(f"c* values: {c_arr.tolist()}")

    if len(N_arr) >= 4:
        # Fit power law in log space
        def power_law(N, alpha, beta):
            return alpha * N**beta

        popt, pcov = curve_fit(power_law, N_arr, c_arr, p0=[1.0, -1.0],
                              bounds=([1e-6, -5.0], [100.0, 5.0]))
        alpha_fit, beta_fit = popt
        beta_err = np.sqrt(pcov[1, 1]) if pcov.shape[0] > 1 else float('nan')

        # R²
        c_pred = power_law(N_arr, alpha_fit, beta_fit)
        ss_res = np.sum((c_arr - c_pred)**2)
        ss_tot = np.sum((c_arr - np.mean(c_arr))**2)
        r2 = 1 - ss_res / ss_tot

        print(f"\nPower law fit: c* = {alpha_fit:.4f} * N^{beta_fit:.3f}")
        print(f"  β = {beta_fit:.3f} ± {beta_err:.3f}")
        print(f"  R² = {r2:.4f}")

        # Compare against alternative hypotheses
        print(f"\nModel comparison:")
        hypotheses = {
            'H0: c* independent (β=0)': 0.0,
            'H1: c* ∝ 1/√N (β=-0.5)': -0.5,
            'H2: c* ∝ 1/N (β=-1.0) [OURS]': -1.0,
            'H3: c* ∝ 1/N² (β=-2.0)': -2.0,
        }

        for name, beta_h in hypotheses.items():
            c_h = power_law(N_arr, alpha_fit, beta_h)  # refit alpha
            ss_h = np.sum((c_arr - power_law(N_arr,
                         np.sum(c_arr * N_arr**beta_h) / np.sum(N_arr**(2*beta_h)),
                         beta_h))**2)
            # AIC: N * log(RSS/N) + 2k
            aic = len(N_arr) * np.log(ss_h / len(N_arr)) + 2 * 2  # 2 params
            print(f"  {name:40s} RSS={ss_h:.4f} AIC={aic:.1f}")

        # The verdict
        print(f"\n{'='*70}")
        print(f"VERDICT")
        print(f"{'='*70}")
        if beta_fit < -0.75 and beta_fit > -1.25:
            print(f"✓ CONSISTENT with c* ∝ 1/N (β = {beta_fit:.3f} ± {beta_err:.3f})")
        elif beta_fit < -0.25 and beta_fit > -0.75:
            print(f"△ WEAK: β = {beta_fit:.3f}, between 1/√N and 1/N")
        elif beta_fit < -1.25:
            print(f"▽ STRONGER than 1/N: β = {beta_fit:.3f}, closer to 1/N²")
        else:
            print(f"✗ REJECTED: β = {beta_fit:.3f}, c* approximately independent of N")
    else:
        print("Not enough finite c* values to fit power law.")

    # Phase 3: Produce phase diagram data
    print(f"\n{'='*70}")
    print(f"PHASE DIAGRAM: Detailed (N, c) sweep")
    print(f"{'='*70}")

    # Fine sweep for phase diagram
    c_fine = np.logspace(-2.0, 0.5, 30)
    phase_data = {}

    for N in N_values:
        fracs = []
        for c in c_fine:
            n_collapsed = 0
            for seed in range(n_seeds):
                r = run_single(N, d, float(c), T, seed)
                if r['collapsed']:
                    n_collapsed += 1
            fracs.append(n_collapsed / n_seeds)
        phase_data[str(N)] = {
            'c_values': c_fine.tolist(),
            'collapse_fractions': fracs,
        }
        # Print summary
        n_collapse_regime = sum(1 for f in fracs if f > 0.5)
        print(f"  N={N:2d}: collapse in {n_collapse_regime}/{len(c_fine)} c-values")

    # Save results
    output = {
        'config': {'d': d, 'T': T, 'n_seeds': n_seeds, 'N_values': N_values},
        'critical_c': {str(N): r for N, r in results.items()},
        'fit': {
            'alpha': float(alpha_fit) if len(N_arr) >= 4 else None,
            'beta': float(beta_fit) if len(N_arr) >= 4 else None,
            'beta_err': float(beta_err) if len(N_arr) >= 4 else None,
            'r2': float(r2) if len(N_arr) >= 4 else None,
        },
        'phase_diagram': phase_data,
        'prediction': 'c* ∝ 1/N (β = -1)',
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
    }

    os.makedirs("/Users/liqiulin/Desktop/late_reasoning/mplr/results", exist_ok=True)
    outpath = "/Users/liqiulin/Desktop/late_reasoning/mplr/results/prediction_critical_c.json"
    with open(outpath, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved results to {outpath}")

    return output


if __name__ == "__main__":
    main()
