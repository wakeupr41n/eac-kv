"""Pure forward-pass analysis: test Theorem 1 without any training.
Frozen updater, frozen communication. Measure drift alignment vs dissimilarity.
This is the cleanest causal evidence for the geometric mechanism.

Theorem 1: Symmetric communication → drift alignment → collapse.
Theorem 2: Asymmetric communication → bounded alignment → diversity.

Usage: python3 forward_pass_analysis.py
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float32

def particle_dissim(x):
    B, K = x.shape[0], x.shape[1]
    if K <= 1: return 0.0
    x_n = F.normalize(x.float(), dim=-1)
    sim_mat = x_n @ x_n.transpose(-2, -1)
    triu = torch.triu(torch.ones(K, K, device=x.device), diagonal=1)
    pairs = K * (K - 1) / 2
    return (1.0 - (sim_mat * triu.unsqueeze(0)).sum(dim=(1,2)).mean() / pairs).item()

def drift_alignment(total_drift):
    B, K = total_drift.shape[0], total_drift.shape[1]
    if K <= 1: return 0.0
    drift_n = F.normalize(total_drift.float(), dim=-1)
    sim_mat = drift_n @ drift_n.transpose(-2, -1)
    triu = torch.triu(torch.ones(K, K, device=total_drift.device), diagonal=1)
    pairs = K * (K - 1) / 2
    return (sim_mat * triu.unsqueeze(0)).sum(dim=(1,2)).mean().item() / pairs

# Communication modules (all can be frozen)
class CrossTalk(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.Wq = nn.Linear(d, d, bias=False)
        self.Wk = nn.Linear(d, d, bias=False)
        self.Wv = nn.Linear(d, d, bias=False)
        self.Wo = nn.Linear(d, d, bias=False)
        for p in self.parameters(): p.requires_grad = False
    def forward(self, x):
        B, K, d = x.shape
        q, k, v = self.Wq(x), self.Wk(x), self.Wv(x)
        attn = torch.softmax((q @ k.transpose(-2, -1)) / (d ** 0.5), dim=-1)
        return self.Wo(attn @ v)

class SharedNoise(nn.Module):
    def __init__(self, d, K, sigma):
        super().__init__()
        self.noise = nn.Parameter(torch.randn(d) * sigma, requires_grad=False)
    def forward(self, x):
        return x + self.noise.unsqueeze(0).unsqueeze(0)

class AdditiveNoise(nn.Module):
    def __init__(self, d, K, sigma):
        super().__init__()
        self.noise = nn.Parameter(torch.randn(K, d) * sigma, requires_grad=False)
    def forward(self, x):
        return x + self.noise.unsqueeze(0)

class RingBPC(nn.Module):
    def __init__(self, d, K, bn_dim):
        super().__init__()
        self.compress = nn.Linear(d, bn_dim, bias=False)
        self.expand = nn.Linear(bn_dim, d, bias=False)
        for p in self.parameters(): p.requires_grad = False
    def forward(self, x):
        B, K, d = x.shape
        out = x.clone()
        for k in range(K):
            out[:, k, :] += self.expand(self.compress(x[:, (k - 1) % K, :]))
        return out

class MeanPoolCT(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.linear = nn.Linear(d, d, bias=False)
        for p in self.parameters(): p.requires_grad = False
    def forward(self, x):
        return x + self.linear(x.mean(dim=1, keepdim=True))

def build_updater(d):
    """Frozen 2-layer MLP."""
    net = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
    for p in net.parameters(): p.requires_grad = False
    return net

def run_forward_pass(d, K, T, comm_mode, noise_sigma=1.0, bn_dim=16, B=4):
    """Single forward pass with frozen weights. Returns trajectory of metrics."""
    updater = build_updater(d).to(device)

    if comm_mode == "ct":
        comm = CrossTalk(d).to(device)
    elif comm_mode == "sharednoise":
        comm = SharedNoise(d, K, noise_sigma).to(device)
    elif comm_mode == "addnoise":
        comm = AdditiveNoise(d, K, noise_sigma).to(device)
    elif comm_mode == "ringbpc":
        comm = RingBPC(d, K, bn_dim).to(device)
    elif comm_mode == "meanpool":
        comm = MeanPoolCT(d).to(device)
    else:
        comm = None

    # Initialize particles with different information (split-input)
    chunk = max(1, d // K)
    particles = torch.randn(B, K, d, device=device) * 0.02
    for k in range(K):
        start, end = k * chunk, min((k + 1) * chunk, d)
        particles[:, k, start:end] = torch.randn(B, end - start, device=device)

    p = particles.clone()
    total_drift = torch.zeros_like(p)
    trajectory = []

    for t in range(T):
        p_before = p.clone()
        with torch.no_grad():
            pu = F.gelu(updater(p))
        p = p + pu
        if comm is not None:
            with torch.no_grad():
                p = comm(p)
        total_drift = total_drift + (p - p_before)

        trajectory.append({
            "step": t,
            "drift_align": drift_alignment(total_drift),
            "dissim": particle_dissim(p),
        })

    return trajectory

def main():
    print("=" * 72)
    print("  FORWARD-PASS ONLY ANALYSIS (No Training)")
    print("  Frozen updater + frozen/no communication")
    print("  Tests Theorem 1 & 2 directly")
    print("=" * 72)

    d, K, T_val = 768, 6, 20
    configs = [
        ("NoCT", "none"),
        ("CT(QKV,frozen)", "ct"),
        ("SharedNoise", "sharednoise"),
        ("AddNoise", "addnoise"),
        ("RingBPC", "ringbpc"),
        ("MeanPool", "meanpool"),
    ]

    # --- Experiment 1: Trajectories at d=768 ---
    print(f"\n--- Trajectories (d={d}, K={K}, T={T_val}) ---")
    print(f"  {'T':>4s}", end="")
    for name, _ in configs:
        print(f"  {name:>16s}", end="")
    print()

    all_traj = {}
    for name, mode in configs:
        torch.manual_seed(42)
        traj = run_forward_pass(d, K, T_val, mode)
        all_traj[name] = traj

    for t_idx in [0, 4, 9, 14, 19]:
        print(f"  {t_idx+1:4d}", end="")
        for name, _ in configs:
            m = all_traj[name][t_idx]
            state = "C" if m["dissim"] < 0.05 else ("D" if m["dissim"] > 0.1 else "I")
            print(f"  da={m['drift_align']:.2f} d={m['dissim']:.2f}[{state}]", end="")
        print()

    # --- Experiment 2: Final states summary ---
    print(f"\n--- Final State (T={T_val}) ---")
    print(f"  {'Mode':18s} {'drift_align':>12s} {'dissim':>8s} {'State':>14s}")
    print("-" * 58)
    for name, _ in configs:
        m = all_traj[name][-1]
        state = "COLLAPSED" if m["dissim"] < 0.05 else ("DIVERSE" if m["dissim"] > 0.1 else "INTERMED")
        print(f"  {name:18s} {m['drift_align']:12.4f} {m['dissim']:8.4f} {state:>14s}")

    # --- Experiment 3: Scale analysis ---
    print(f"\n--- Scale Analysis (T={T_val}) ---")
    for d_val in [32, 64, 128, 256, 512, 768]:
        print(f"\n  d={d_val}:")
        for name, mode in configs:
            torch.manual_seed(42)
            traj = run_forward_pass(d_val, K, T_val, mode)
            final = traj[-1]
            state = "C" if final["dissim"] < 0.05 else ("D" if final["dissim"] > 0.1 else "I")
            print(f"    {name:12s}: da={final['drift_align']:.3f} dissim={final['dissim']:.3f} [{state}]")

    # --- Experiment 4: T sweep for SharedNoise ---
    print(f"\n--- SharedNoise: T sweep (d={d}, K={K}) ---")
    print(f"  {'T':>4s} {'drift_align':>12s} {'dissim':>8s}")
    print("-" * 30)
    for T_sweep in [1, 2, 5, 10, 20, 50, 100]:
        torch.manual_seed(42)
        traj = run_forward_pass(d, K, T_sweep, "sharednoise")
        m = traj[-1]
        print(f"  {T_sweep:4d} {m['drift_align']:12.4f} {m['dissim']:8.4f}")

    # --- Experiment 5: Noise sigma sweep ---
    print(f"\n--- SharedNoise: sigma sweep (d={d}, K={K}, T={T_val}) ---")
    print(f"  {'sigma':>6s} {'drift_align':>12s} {'dissim':>8s} {'State':>14s}")
    print("-" * 46)
    for sigma in [0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0]:
        torch.manual_seed(42)
        traj = run_forward_pass(d, K, T_val, "sharednoise", noise_sigma=sigma)
        m = traj[-1]
        state = "COLLAPSED" if m["dissim"] < 0.05 else ("DIVERSE" if m["dissim"] > 0.1 else "INTERMED")
        print(f"  {sigma:6.3f} {m['drift_align']:12.4f} {m['dissim']:8.4f} {state:>14s}")

    print("\n" + "=" * 72)
    print("  Forward-pass analysis complete.")
    print("  Key: drift_align → 1 ⇔ symmetry, dissim → 0 ⇔ collapse")
    print("=" * 72)

if __name__ == "__main__":
    main()
