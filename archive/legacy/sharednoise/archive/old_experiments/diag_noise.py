"""DIAGNOSTIC: Understand why raw_dd ≈ 0 at d=768.
Tests noise level sweep with synthetic and correlated representations.
"""
import torch, torch.nn.functional as F, numpy as np

DEVICE = "cuda"
torch.manual_seed(42)

@torch.no_grad()
def analyze(dm, nl, bs, noise_levels, desc):
    """Core analysis: how does noise_std affect d_diff?"""
    print(f"\n{'='*70}")
    print(f"{desc}: d={dm}, nl={nl}, bs={bs}")
    print(f"{'='*70}")

    st = torch.randn(bs, nl, dm, device=DEVICE)
    msk = torch.triu(torch.ones(nl, nl, device=DEVICE), diagonal=1)
    npairs = nl * (nl - 1) / 2

    def dd(t):
        xn = F.normalize(t.float(), dim=-1)
        sim = xn @ xn.transpose(-2, -1)
        return (1.0 - (sim * msk.unsqueeze(0)).sum(dim=(1,2)) / npairs).cpu().numpy()

    bd = dd(st)
    print(f"Baseline dissim: {bd.mean():.6f}±{bd.std():.6f}")
    print(f"\n{'sigma':>8s} {'||n||':>8s} {'raw_dd':>12s} {'std_dd':>10s} {'d_shared':>10s} {'d_ctrl':>10s}")
    print("-" * 64)

    for sigma in noise_levels:
        sn = torch.randn(1, dm, device=DEVICE).repeat(nl, 1) * sigma
        cn = torch.randn(nl, dm, device=DEVICE) * sigma
        sd = dd(st + sn.unsqueeze(0))
        cd = dd(st + cn.unsqueeze(0))
        diff = cd - sd
        raw_dd = float(np.mean(diff))
        std_dd = float(np.mean(diff) / max(np.std(diff, ddof=1), 1e-10))
        nn = sigma * np.sqrt(dm)
        print(f"{sigma:8.2f} {nn:8.1f} {raw_dd:+12.8f} {std_dd:+10.2f} {sd.mean():.6f} {cd.mean():.6f}")

    # Detailed at sigma=0.5
    sigma = 0.50
    sn = torch.randn(1, dm, device=DEVICE).repeat(nl, 1) * sigma
    cn = torch.randn(nl, dm, device=DEVICE) * sigma
    xn_b = F.normalize(st.float(), dim=-1)
    xn_s = F.normalize((st + sn.unsqueeze(0)).float(), dim=-1)
    xn_c = F.normalize((st + cn.unsqueeze(0)).float(), dim=-1)

    # Angular perturbation
    angles = torch.acos((xn_b * xn_s).sum(-1).clamp(-1, 1)).mean().item() * 180 / np.pi
    print(f"\nAt sigma=0.50: avg angular perturbation = {angles:.1f}°")

    # Per-pair analysis
    sim_s = xn_s[0] @ xn_s[0].T
    sim_c = xn_c[0] @ xn_c[0].T
    upper_s = sim_s[msk == 1]
    upper_c = sim_c[msk == 1]
    ddp = (upper_s - upper_c).cpu().numpy()
    print(f"Per-pair cos_s-cos_c: {np.mean(ddp):.6f}±{np.std(ddp):.6f}")
    print(f"  >0 fraction: {(ddp>0).mean():.3f}")

# Test 1: Pure random
analyze(dm=768, nl=48, bs=8,
        noise_levels=[0.05, 0.10, 0.25, 0.50, 0.75, 1.00],
        desc="TEST 1: Random N(0,1) representations")

# Test 2: Semi-correlated (more realistic)
print(f"\n{'='*70}")
print("TEST 2: Semi-correlated representations")
print(f"{'='*70}")
bs, nl, dm = 8, 48, 768
base = torch.randn(bs, dm, device=DEVICE) * 5.0  # strong common component
st2 = []
for i in range(nl):
    st2.append(base + torch.randn(bs, dm, device=DEVICE) * (0.3 + 0.02*i))
st2 = torch.stack(st2, dim=1)
msk = torch.triu(torch.ones(nl, nl, device=DEVICE), diagonal=1)
npairs = nl * (nl - 1) / 2

def dd2(t):
    xn = F.normalize(t.float(), dim=-1)
    sim = xn @ xn.transpose(-2, -1)
    return (1.0 - (sim * msk.unsqueeze(0)).sum(dim=(1,2)) / npairs).cpu().numpy()

bd2 = dd2(st2)
print(f"Baseline dissim: {bd2.mean():.6f}±{bd2.std():.6f}")
print(f"\n{'sigma':>8s} {'raw_dd':>12s} {'std_dd':>10s}")
print("-" * 34)

for sigma in [0.05, 0.10, 0.25, 0.50, 0.75, 1.00]:
    sn = torch.randn(1, dm, device=DEVICE).repeat(nl, 1) * sigma
    cn = torch.randn(nl, dm, device=DEVICE) * sigma
    sd = dd2(st2 + sn.unsqueeze(0))
    cd = dd2(st2 + cn.unsqueeze(0))
    diff = cd - sd
    raw_dd = float(np.mean(diff))
    std_dd = float(np.mean(diff) / max(np.std(diff, ddof=1), 1e-10))
    print(f"{sigma:8.2f} {raw_dd:+12.8f} {std_dd:+10.2f}")

print("\nDONE. Key question: at what sigma does raw_dd become measurable (>0.001)?")
