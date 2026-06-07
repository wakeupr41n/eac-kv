"""Multi-choice QA from GSM8K: K particles, each sees problem + 1 choice"""
import json, torch, torch.nn as nn, torch.nn.functional as F, numpy as np, time

device = torch.device("cuda"); t0 = time.time()
with open("/root/gsm8k_2k.json") as f: gsm = json.load(f)
rng = np.random.RandomState(42)
chars = sorted(set(" ".join([p["q"][:100] for p in gsm[:1000]]) + " 0123456789-+*/=?"))
c2i = {c:i for i,c in enumerate(chars)}; V = len(chars); MAXL = 80

def create_data(problems, K=4):
    data = []
    for p in problems[:1000]:
        try: correct = int(p["a"].replace(",","").strip())
        except: continue
        q = p["q"][:MAXL-10]
        wrongs = [correct+off for off in [-5,-3,-1,1,3,5,7,10] if correct+off>0 and correct+off!=correct][:K-1]
        if len(wrongs)<K-1: continue
        choices = [correct] + wrongs[:K-1]; rng.shuffle(choices)
        ci = choices.index(correct)
        pts = []
        for k in range(K):
            ids = [c2i.get(c,0) for c in (q + " = " + str(choices[k]))[:MAXL]]
            ids = ids + [0]*(MAXL - len(ids))
            pts.append(ids)
        data.append((pts, ci))
    return data

mc_data = create_data(gsm)
print(f"Multi-choice QA: {len(mc_data)}, vocab={V}")

class RB(nn.Module):
    def __init__(self, d, bn):
        super().__init__(); self.c = nn.Linear(d, bn, bias=False); self.e = nn.Linear(bn, d, bias=False)
    def forward(self, x):
        B, K, d = x.shape; o = x.clone()
        for k in range(K): o[:, k, :] = o[:, k, :] + self.e(self.c(x[:, (k-1) % K, :]))
        return o

class CT(nn.Module):
    def __init__(self, d):
        super().__init__(); self.Wq = nn.Linear(d,d,bias=0); self.Wk = nn.Linear(d,d,bias=0)
        self.Wv = nn.Linear(d,d,bias=0); self.Wo = nn.Linear(d,d,bias=0)
    def forward(self, x):
        B,K,d=x.shape; q=self.Wq(x); k=self.Wk(x); v=self.Wv(x)
        return self.Wo(torch.softmax(q@k.transpose(-2,-1)/d**0.5,dim=-1)@v)

class MCQ(nn.Module):
    def __init__(self, d, K, T, comm, vo):
        super().__init__(); self.d, self.K, self.T = d, K, T
        self.emb = nn.Embedding(vo, d); self.up = nn.Sequential(nn.Linear(d,d), nn.GELU(), nn.Linear(d,d))
        self.cls = nn.Linear(d, K); self.cm = comm
    def forward(self, ids):
        B, K, S = ids.shape
        ps = []
        for k in range(K):
            e = self.emb(ids[:, k, :]).mean(dim=1)
            ch = max(1, self.d // K); pk = torch.randn(B, self.d, device=device) * 0.02
            a, b = k*ch, min((k+1)*ch, self.d); pk[:, a:b] = F.gelu(e)[:, a:b]
            ps.append(pk)
        p = torch.stack(ps, dim=1)
        for t in range(self.T):
            p = p + F.gelu(self.up(p))
            if self.cm is not None: p = self.cm(p)
        return self.cls(p.mean(dim=1)), {}

d, K, T = 128, 4, 5
n = len(mc_data); ntr = int(n*0.7); idx = np.random.permutation(n)
tr_i, te_i = idx[:ntr], idx[ntr:]
print(f"Train={len(tr_i)}, Test={len(te_i)}")

def get_batch(indices):
    B = len(indices); ids = torch.zeros(B, K, MAXL, dtype=torch.long, device=device)
    labels = torch.zeros(B, dtype=torch.long, device=device)
    for j, i in enumerate(indices):
        pt, ci = mc_data[i]
        for k in range(K): ids[j, k, :] = torch.tensor(pt[k])
        labels[j] = ci
    return ids, labels

print(f"  {'Model':28s} {'TestAcc':>10s}")
print("  " + "-"*42)
print(f"  {'Random baseline':28s} {1/K:10.4f}")

for name, comm in [("NoCT", None), ("CT(QKV)", CT(d)), ("RingBPC", RB(d, 4))]:
    torch.manual_seed(42); np.random.seed(42)
    m = MCQ(d, K, T, comm, V).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    for step in range(300):
        bi = np.random.choice(tr_i, min(32, ntr), replace=False)
        x, y = get_batch(bi); logits, _ = m(x)
        loss = F.cross_entropy(logits, y); opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        x, y = get_batch(te_i); logits, _ = m(x)
        acc = (logits.argmax(-1) == y).float().mean().item()
    tag = "NO-COMM" if comm is None else ("COLLAPSED" if isinstance(comm, CT) else "COMM")
    print(f"  {name:28s} {acc:10.4f} [{tag}]")

noct_a, ring_a = [], []
for sd in [42, 123, 456, 789, 999]:
    torch.manual_seed(sd); np.random.seed(sd)
    m1 = MCQ(d, K, T, None, V).to(device)
    opt1 = torch.optim.AdamW(m1.parameters(), lr=1e-3)
    for step in range(300):
        bi = np.random.choice(tr_i, min(32, ntr), replace=False)
        x, y = get_batch(bi); logits, _ = m1(x)
        loss = F.cross_entropy(logits, y); opt1.zero_grad(); loss.backward(); opt1.step()
    m1.eval()
    with torch.no_grad():
        x, y = get_batch(te_i)
        noct_a.append((m1(x)[0].argmax(-1) == y).float().mean().item())

    torch.manual_seed(sd); np.random.seed(sd)
    m2 = MCQ(d, K, T, RB(d, 4), V).to(device)
    opt2 = torch.optim.AdamW(m2.parameters(), lr=1e-3)
    for step in range(300):
        bi = np.random.choice(tr_i, min(32, ntr), replace=False)
        x, y = get_batch(bi); logits, _ = m2(x)
        loss = F.cross_entropy(logits, y); opt2.zero_grad(); loss.backward(); opt2.step()
    m2.eval()
    with torch.no_grad():
        x, y = get_batch(te_i)
        ring_a.append((m2(x)[0].argmax(-1) == y).float().mean().item())

ma, mb = np.mean(noct_a), np.mean(ring_a)
va, vb = np.var(noct_a, ddof=1), np.var(ring_a, ddof=1)
t = (ma-mb) / np.sqrt(va/5 + vb/5 + 1e-15)
df = (va/5+vb/5)**2 / max((va/5)**2/4 + (vb/5)**2/4, 1e-15)
p = 2*min(1.0, 1.0/(1.0+t*t/df)**((df+1)/2))
d_val = (mb-ma) / max(np.sqrt((va+vb)/2), 1e-8)

print(f"\n5-SEED: NoCT={ma:.4f}+-{np.std(noct_a):.4f}  RingBPC={mb:.4f}+-{np.std(ring_a):.4f}")
print(f"Welch: t={t:.2f} p={p:.6f} d={d_val:.2f}")
print(f"Communication gap: {(mb-ma)*100:+.1f}pp")
print(f"Done ({time.time()-t0:.0f}s)")
