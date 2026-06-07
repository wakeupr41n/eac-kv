"""Phase transition analysis: noise_sigma × d collapse threshold.
Characterizes the boundary between diverse and collapsed states.
Key question: what noise magnitude causes collapse at each dimension?
Usage: python3 phase_transition.py
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def particle_dissim(x):
    B, K = x.shape[0], x.shape[1]
    if K <= 1: return 0.0
    x_n = F.normalize(x.float(), dim=-1)
    sim_mat = x_n @ x_n.transpose(-2, -1)
    triu = torch.triu(torch.ones(K, K, device=x.device), diagonal=1)
    return (1.0 - (sim_mat * triu.unsqueeze(0)).sum(dim=(1,2)).mean() / (K*(K-1)/2)).item()

def drift_alignment(total_drift):
    B, K = total_drift.shape[0], total_drift.shape[1]
    if K <= 1: return 0.0
    drift_n = F.normalize(total_drift.float(), dim=-1)
    sim_mat = drift_n @ drift_n.transpose(-2, -1)
    triu = torch.triu(torch.ones(K, K, device=total_drift.device), diagonal=1)
    return (sim_mat * triu.unsqueeze(0)).sum(dim=(1,2)).mean().item() / (K*(K-1)/2)

def build_updater(d):
    net = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
    for p in net.parameters(): p.requires_grad = False
    return net.to(device)

def run_shared_noise_forward(d, K, T, sigma):
    """Run SharedNoise forward pass and return final metrics."""
    updater = build_updater(d)
    noise = torch.randn(d, device=device) * sigma

    chunk = max(1, d // K)
    p = torch.randn(4, K, d, device=device) * 0.02
    for k in range(K):
        start, end = k * chunk, min((k+1)*chunk, d)
        p[:, k, start:end] = torch.randn(4, end-start, device=device)

    total_drift = torch.zeros_like(p)
    with torch.no_grad():
        for t in range(T):
            p_before = p.clone()
            pu = F.gelu(updater(p))
            p = p + pu + noise.unsqueeze(0).unsqueeze(0)
            total_drift += (p - p_before)

    return drift_alignment(total_drift), particle_dissim(p)

def run_ct_forward(d, K, T):
    """Run CT(QKV) forward pass and return final metrics."""
    updater = build_updater(d)
    Wq = nn.Linear(d, d, bias=False).to(device)
    Wk = nn.Linear(d, d, bias=False).to(device)
    Wv = nn.Linear(d, d, bias=False).to(device)
    Wo = nn.Linear(d, d, bias=False).to(device)
    for m in [Wq, Wk, Wv, Wo]:
        for param in m.parameters(): param.requires_grad = False

    chunk = max(1, d // K)
    p = torch.randn(4, K, d, device=device) * 0.02
    for k in range(K):
        start, end = k * chunk, min((k+1)*chunk, d)
        p[:, k, start:end] = torch.randn(4, end-start, device=device)

    total_drift = torch.zeros_like(p)
    with torch.no_grad():
        for t in range(T):
            p_before = p.clone()
            pu = F.gelu(updater(p))
            p = p + pu
            q, k, v = Wq(p), Wk(p), Wv(p)
            attn = torch.softmax((q @ k.transpose(-2, -1)) / (d**0.5), dim=-1)
            p = Wo(attn @ v)
            total_drift += (p - p_before)

    return drift_alignment(total_drift), particle_dissim(p)

def main():
    print("=" * 72)
    print("  PHASE TRANSITION ANALYSIS")
    print("  Characterizing the collapse boundary in (sigma, d) space")
    print("=" * 72)

    K, T_val = 6, 20

    # --- Phase 1: sigma sweep at multiple d values ---
    print("\n--- Phase 1: SharedNoise, sigma sweep × d ---")
    d_vals = [32, 64, 128, 256, 512, 768]
    sigma_vals = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]

    # Find critical sigma (dissim < 0.05) for each d
    print(f"  {'d':>6s}", end="")
    for s in sigma_vals:
        print(f"  s={s:<5.2f}", end="")
    print("  critical_sigma")
    print("-" * (12 + 14 * len(sigma_vals)))
    for d_val in d_vals:
        torch.manual_seed(42)
        print(f"  {d_val:6d}", end="")
        critical = None
        for s in sigma_vals:
            torch.manual_seed(42)
            da, dissim = run_shared_noise_forward(d_val, K, T_val, s)
            state = "C" if dissim < 0.05 else ("D" if dissim > 0.1 else "I")
            print(f"  {dissim:.3f}[{state}]", end="")
            if dissim < 0.05 and critical is None:
                critical = s
        print(f"  σ_c={critical}" if critical else "  none")

    # --- Phase 2: CT collapse speed vs d ---
    print(f"\n--- Phase 2: CT(QKV) collapse speed (T to collapse) ---")
    print(f"  {'d':>6s} {'T=1':>8s} {'T=2':>8s} {'T=5':>8s} {'T=10':>8s}")
    print("-" * 48)
    for d_val in [32, 64, 128, 256, 512, 768]:
        torch.manual_seed(42)
        results = []
        for T_sweep in [1, 2, 5, 10]:
            da, dissim = run_ct_forward(d_val, K, T_sweep)
            results.append(f"{dissim:.3f}")
        print(f"  {d_val:6d} {results[0]:>8s} {results[1]:>8s} {results[2]:>8s} {results[3]:>8s}")

    # --- Phase 3: Drift alignment vs dissim scatter (all d, all sigma) ---
    print(f"\n--- Phase 3: Drift alignment vs Dissimilarity (all data) ---")
    all_points = []
    for d_val in d_vals:
        for s in sigma_vals:
            torch.manual_seed(42)
            da, dissim = run_shared_noise_forward(d_val, K, T_val, s)
            all_points.append((d_val, s, da, dissim))
    # Also add NoCT and CT points
    for d_val in d_vals:
        torch.manual_seed(42)
        da, dissim = run_ct_forward(d_val, K, T_val)
        all_points.append((d_val, -1, da, dissim))  # sigma=-1 means CT

    da_arr = np.array([p[2] for p in all_points])
    dissim_arr = np.array([p[3] for p in all_points])
    collapsed = dissim_arr < 0.05
    threshold = 0.9
    predicted = da_arr > threshold
    tp = (collapsed & predicted).sum()
    fp = (~collapsed & predicted).sum()
    tn = (~collapsed & ~predicted).sum()
    fn = (collapsed & ~predicted).sum()
    acc = (tp + tn) / len(all_points)
    print(f"  Total points: {len(all_points)}")
    print(f"  drift_align > {threshold} → collapse: accuracy={acc:.2%}")
    print(f"  TP={tp} FP={fp} TN={tn} FN={fn}")

    # --- Phase 4: Sigma/T normalization ---
    print(f"\n--- Phase 4: Sigma × sqrt(T) scaling ---")
    print(f"  Testing if collapse depends on sigma * sqrt(T)...")
    for d_val in [128, 768]:
        for T_sweep in [5, 10, 20, 50]:
            for s in [0.1, 0.5, 1.0, 2.0]:
                torch.manual_seed(42)
                da, dissim = run_shared_noise_forward(d_val, K, T_sweep, s)
                combined = s * np.sqrt(T_sweep)
                state = "C" if dissim < 0.05 else "D"
                if combined < 5.0 or state == "C":
                    print(f"    d={d_val} T={T_sweep:2d} σ={s:.2f} σ√T={combined:.2f}: dissim={dissim:.3f} [{state}]")

    print("\n" + "=" * 72)
    print("  Phase transition analysis complete.")
    print("=" * 72)

if __name__ == "__main__":
    main()
