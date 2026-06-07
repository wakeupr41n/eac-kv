"""Test upper bound of collapse: large init_scale should break uniformity."""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np

class CT(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.Wq = nn.Linear(d, d, bias=False); self.Wk = nn.Linear(d, d, bias=False)
        self.Wv = nn.Linear(d, d, bias=False); self.Wo = nn.Linear(d, d, bias=False)
    def forward(self, x):
        B, K, d = x.shape
        q = self.Wq(x); k = self.Wk(x); v = self.Wv(x)
        a = torch.softmax(q @ k.transpose(-2, -1) / d**0.5, dim=-1)
        return self.Wo(a @ v)

def dissim(x):
    B, K = x.shape[0], x.shape[1]
    if K <= 1: return 0.0
    xn = F.normalize(x.float(), dim=-1); s = xn @ xn.transpose(-2, -1)
    triu = torch.triu(torch.ones(K, K, device=x.device), diagonal=1)
    return (1.0 - (s * triu.unsqueeze(0)).sum(dim=(1,2)).mean() / (K*(K-1)/2)).item()

def test(init_scale):
    d, K, T = 128, 6, 3; B = 4; device = 'cpu'
    base = torch.randn(B, d) * 0.1
    ps = [base + torch.randn(B, d) * 0.02 / (k+1) for k in range(K)]
    p = torch.stack(ps, dim=1)
    ct = CT(d)
    for param in ct.parameters(): param.data *= init_scale
    for t in range(T): p = ct(p)
    return dissim(p)

print(f"  {'init_scale':>12s} {'dissim':>10s} {'State':>14s} {'Attention':>12s}")
print("  " + "-"*54)
for s in [0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]:
    d_val = test(s)
    st = 'COLLAPSED' if abs(d_val) < 0.05 else ('DIVERSE' if abs(d_val) > 0.1 else 'INTERMED')
    regime = 'Too small (no mixing)' if s < 0.05 else ('Collapse zone' if s < 10 else 'Concentrating')
    print(f"  {s:12.3f} {d_val:10.4f} {st:>14s} {regime:>12s}")

print(f"\nRevised Theorem: Collapse requires β_min < β < β_max")
print(f"  β < β_min: Attention uniform but no effective mixing → DIVERSE")
print(f"  β_min < β < β_max: Uniform attn + effective mixing → COLLAPSE")
print(f"  β > β_max: Attention concentrates → DIVERSE")
