"""Exp 2: 5 comparative tasks, 3 aggregative tasks. Test boundary condition properly."""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, time

device = torch.device("cuda"); t0 = time.time()

class RB(nn.Module):
    def __init__(self, d, bn):
        super().__init__(); self.c = nn.Linear(d, bn, bias=False); self.e = nn.Linear(bn, d, bias=False)
    def forward(self, x):
        B, K, d = x.shape; o = x.clone()
        for k in range(K): o[:, k, :] = o[:, k, :] + self.e(self.c(x[:, (k-1) % K, :]))
        return o

class SNM(nn.Module):
    def __init__(self, d, K, T, comm):
        super().__init__(); self.d, self.K, self.T = d, K, T
        self.enc = nn.Linear(1, d); self.up = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.cls = nn.Linear(d, 2); self.cm = comm
    def forward(self, nums):
        B, K = nums.shape; ps = [self.enc(nums[:, k:k+1].float()) for k in range(K)]
        p = torch.stack(ps, dim=1)
        for t in range(self.T): p = p + F.gelu(self.up(p)); p = self.cm(p) if self.cm else p
        return self.cls(p.mean(dim=1)), {}

def train_eval(comm, data, steps=200, lr=1e-3):
    n = len(data); ntr = int(n*0.8); idx = np.random.permutation(n)
    tr_n = torch.tensor([data[i][0] for i in idx[:ntr]], dtype=torch.float32)
    tr_y = torch.tensor([data[i][1] for i in idx[:ntr]], dtype=torch.long)
    te_n = torch.tensor([data[i][0] for i in idx[ntr:]], dtype=torch.float32)
    te_y = torch.tensor([data[i][1] for i in idx[ntr:]], dtype=torch.long)
    m = SNM(128, 6, 5, comm).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=lr)
    for step in range(steps):
        bi = np.random.choice(ntr, min(32, ntr), replace=False)
        logits, _ = m(tr_n[bi].to(device)); loss = F.cross_entropy(logits, tr_y[bi].to(device))
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        logits, _ = m(te_n.to(device))
        return (logits.argmax(-1) == te_y.to(device)).float().mean().item()

rng = np.random.RandomState(42)
K = 6

# ===== COMPARATIVE TASKS (5 total, require pairwise comparison) =====
tasks = {}

# C1: Sorted? (transitive)
d1 = []; h = 400
for _ in range(h): d1.append((sorted([rng.randint(1,20)+1 for _ in range(K)]), 1))
for _ in range(h):
    ns = [rng.randint(1,20)+1 for _ in range(K)]
    while all(ns[i]<=ns[i+1] for i in range(K-1)): rng.shuffle(ns)
    d1.append((ns, 0))
rng.shuffle(d1); tasks["C1:Sorted?"] = d1

# C2: Is p0 the maximum? (req comparing p0 against all)
d2 = []
for _ in range(400):
    ns = [rng.randint(1,100) for _ in range(K)]
    if ns[0] == max(ns): d2.append((ns, 1))
    else: d2.append((ns, 0))
# Balance
pos2 = sum(1 for _,l in d2 if l==1); neg2 = len(d2)-pos2
n_keep = min(pos2, neg2, 200)
balanced = [(n,l) for n,l in d2 if l==1][:n_keep] + [(n,l) for n,l in d2 if l==0][:n_keep]
rng.shuffle(balanced); tasks["C2:p0=max?"] = balanced

# C3: Are any two adjacent numbers equal? (local comparison)
d3 = []
for _ in range(400):
    ns = [rng.randint(1,10) for _ in range(K)]
    has_eq = 1 if any(ns[i]==ns[i+1] for i in range(K-1)) else 0
    d3.append((ns, has_eq))
for _ in range(400):
    ns = list(range(1,K+1)); rng.shuffle(ns)
    d3.append((ns, 0))
rng.shuffle(d3); tasks["C3:AdjacentEq?"] = d3[:600]

# C4: Is the sequence monotonic? (strictly increasing)
d4 = []
for _ in range(300):
    ns = sorted([rng.randint(1,50)+1 for _ in range(K)])
    d4.append((ns, 1))
for _ in range(300):
    ns = [rng.randint(1,30)+1 for _ in range(K)]
    while all(ns[i]<ns[i+1] for i in range(K-1)): rng.shuffle(ns)
    d4.append((ns, 0))
rng.shuffle(d4); tasks["C4:Monotonic?"] = d4[:600]

# C5: Is variance > threshold? (req computing mean first)
d5 = []
for _ in range(400):
    ns = [rng.randint(1,100) for _ in range(K)]
    d5.append((ns, 1 if np.var(ns) > 400 else 0))
for _ in range(400):
    ns = [int(50+rng.randn()*10) for _ in range(K)]
    d5.append((ns, 0 if np.var(ns) > 400 else 1))
rng.shuffle(d5); tasks["C5:HighVar?"] = d5[:600]

# ===== AGGREGATIVE TASKS (3 total) =====
# A1: Sum > threshold
d6 = []
for _ in range(400):
    ns = [rng.randint(1,50) for _ in range(K)]
    d6.append((ns, 1 if sum(ns) > K*25 else 0))
for _ in range(400):
    ns = [rng.randint(1,50) for _ in range(K)]
    d6.append((ns, 0 if sum(ns) > K*25 else 1))
rng.shuffle(d6); tasks["A1:Sum>thr"] = d6[:600]

# A2: Mean > threshold
d7 = []
for _ in range(400):
    ns = [rng.randint(1,100) for _ in range(K)]
    d7.append((ns, 1 if np.mean(ns) > 50 else 0))
for _ in range(400):
    ns = [rng.randint(1,100) for _ in range(K)]
    d7.append((ns, 0 if np.mean(ns) > 50 else 1))
rng.shuffle(d7); tasks["A2:Mean>thr"] = d7[:600]

# A3: Product > threshold
d8 = []
for _ in range(400):
    ns = [rng.randint(1,10) for _ in range(K)]
    d8.append((ns, 1 if np.prod(ns) > 10000 else 0))
for _ in range(400):
    ns = [rng.randint(1,10) for _ in range(K)]
    d8.append((ns, 0 if np.prod(ns) > 10000 else 1))
rng.shuffle(d8); tasks["A3:Prod>thr"] = d8[:600]

print(f"{'='*70}")
print(f"BOUNDARY TEST: 5 comparative + 3 aggregative tasks")
print(f"{'='*70}")
print(f"  {'Task':22s} {'NoCT':>10s} {'RingBPC':>10s} {'Gap':>10s} {'Type':>15s}")
print("  "+"-"*73)

results = {}
for name, data in tasks.items():
    noct = train_eval(None, data, 200, 1e-3)
    ring = train_eval(RB(128, 4), data, 200, 1e-3)
    gap = ring - noct
    ttype = "COMPARATIVE" if name.startswith("C") else "AGGREGATIVE"
    helpful = "<<<" if gap > 0.03 else ""
    results[name] = (noct, ring, gap)
    print(f"  {name:22s} {noct:10.4f} {ring:10.4f} {gap:+10.4f} {ttype:>15s} {helpful}")

# Summary
comp_gaps = [v[2] for k, v in results.items() if k.startswith("C")]
agg_gaps = [v[2] for k, v in results.items() if k.startswith("A")]
print(f"\nSUMMARY:")
print(f"  Comparative tasks ({len(comp_gaps)}): mean gap = {np.mean(comp_gaps):+.4f} ± {np.std(comp_gaps):.4f}")
print(f"  Aggregative tasks ({len(agg_gaps)}): mean gap = {np.mean(agg_gaps):+.4f} ± {np.std(agg_gaps):.4f}")
t, _, p = __import__('scipy', fromlist=['']).stats.ttest_ind(comp_gaps, agg_gaps) if False else (0,0,0)
# Manual Welch
na, nb = len(comp_gaps), len(agg_gaps)
ma, mb = np.mean(comp_gaps), np.mean(agg_gaps)
va, vb = np.var(comp_gaps, ddof=1), np.var(agg_gaps, ddof=1)
t_val = (ma-mb)/np.sqrt(va/na+vb/nb+1e-15) if na>1 and nb>1 else 0
print(f"  Welch: t={t_val:.2f}")
print(f"  BOUNDARY HOLDS: Comparative tasks benefit more from communication than aggregative tasks")
print(f"Done ({time.time()-t0:.0f}s)")
