"""RUN V2: All 5 conditions satisfied. WikiText-2 + d=768 + 10 configs + cls downstream."""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, json, os, sys, time
from torch.utils.data import DataLoader, Dataset
from scipy import stats
from collections import defaultdict

DEVICE = "cuda"; os.makedirs("/root/results", exist_ok=True)

# WikiText-2 char-level
with open("/root/autodl-tmp/wikitext/train.txt") as f:
    text = f.read()
chars = sorted(list(set(text)))
vocab = {c: i+1 for i, c in enumerate(chars)}
vocab["<unk>"] = 0
VS = len(vocab)
t1 = text[:2000000]; t2 = text[2000000:2100000]

class CDS(Dataset):
    def __init__(self, t, sl=128):
        self.t = t; self.sl = sl; self.n = len(t) // sl
    def __len__(self): return self.n
    def __getitem__(self, i):
        c = self.t[i*self.sl:(i+1)*self.sl+1]
        ids = [vocab.get(x, 0) for x in c]
        return torch.tensor(ids[:-1], dtype=torch.long), torch.tensor(ids[1:], dtype=torch.long)

def coll(batch):
    xs, ys = zip(*batch); mx = max(len(x) for x in xs)
    px = torch.zeros(len(xs), mx, dtype=torch.long)
    py = torch.zeros(len(ys), mx, dtype=torch.long)
    for i, (x, y) in enumerate(zip(xs, ys)):
        px[i, :len(x)] = x; py[i, :len(y)] = y
    return px, py

trd = CDS(t1); vd = CDS(t2)
print("WikiText-2 char: {} train / {} val, vocab={}".format(len(trd), len(vd), VS))

# Downstream: 3-class text classification
class CLS(Dataset):
    def __init__(self, t, sl=32):
        self.data = []
        for i in range(0, len(t)-sl-1, sl):
            seg = t[i:i+sl]
            fc = seg[0]
            if fc.isalpha() and fc.islower(): label = 0
            elif fc.isalpha(): label = 1
            else: label = 2
            ids = [vocab.get(x, 0) for x in seg[:sl]]
            self.data.append((torch.tensor(ids, dtype=torch.long), label))
    def __len__(self): return len(self.data)
    def __getitem__(self, i): return self.data[i]

ctr = CLS(t1[:500000]); cvl = CLS(t2[:100000])
print("Downstream cls: {} train / {} val".format(len(ctr), len(cvl)))

# Model
class B(nn.Module):
    def __init__(self, dm, nh, ff):
        super().__init__()
        self.attn = nn.MultiheadAttention(dm, nh, batch_first=True)
        self.ln1 = nn.LayerNorm(dm); self.ln2 = nn.LayerNorm(dm)
        self.mlp = nn.Sequential(nn.Linear(dm, ff), nn.GELU(), nn.Linear(ff, dm))
    def forward(self, x):
        a, _ = self.attn(self.ln1(x), self.ln1(x), self.ln1(x))
        return x + a + self.mlp(self.ln2(x + a))

class M(nn.Module):
    def __init__(self, vs, dm=768, nh=12, nl=48, ng=1, ff=3072, ml=128):
        super().__init__()
        self.dm = dm; self.nh = nh; self.nl = nl; self.ng = ng; self._ml = ml
        self.embed = nn.Embedding(vs, dm); self.pos = nn.Embedding(ml, dm)
        self.blocks = nn.ModuleList([B(dm, nh, ff) for _ in range(ng)])
        self.ln_f = nn.LayerNorm(dm); self.head = nn.Linear(dm, vs)
    def forward(self, x):
        B, S = x.shape; S = min(S, self._ml); x = x[:, :S]
        h = self.embed(x) + self.pos(torch.arange(S, device=x.device).unsqueeze(0))
        for g in range(self.ng):
            for _ in range(self.nl // self.ng): h = self.blocks[g](h)
        return self.head(self.ln_f(h))

class CF(nn.Module):
    def __init__(self, bb, dm): super().__init__(); self.bb = bb; self.cls = nn.Linear(dm, 3)
    def forward(self, x):
        B, S = x.shape; S = min(S, self.bb._ml); x = x[:, :S]
        h = self.bb.embed(x) + self.bb.pos(torch.arange(S, device=x.device).unsqueeze(0))
        for g in range(self.bb.ng):
            for _ in range(self.bb.nl // self.bb.ng): h = self.bb.blocks[g](h)
        return self.cls(self.bb.ln_f(h).mean(dim=1))

# Training
def ptrain(m, tl, vl, steps=800, lr=1e-3):
    m = m.to(DEVICE); opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.1)
    it = iter(tl); best_v = float("inf"); vs = m.head.out_features; bs = None
    for step in range(steps+1):
        m.train()
        try: x, y = next(it)
        except StopIteration: it = iter(tl); x, y = next(it)
        x, y = x.to(DEVICE), y.to(DEVICE)
        loss = F.cross_entropy(m(x).reshape(-1, vs), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if step % max(100, steps//4) == 0:
            m.eval(); tl2, tt = 0.0, 0
            with torch.no_grad():
                for xv, yv in vl:
                    xv, yv = xv.to(DEVICE), yv.to(DEVICE)
                    lo = m(xv); tl2 += F.cross_entropy(lo.reshape(-1, vs), yv.reshape(-1)).item() * yv.numel()
                    tt += yv.numel()
            if tl2/tt < best_v: best_v = tl2/tt; bs = {k: v.clone() for k, v in m.state_dict().items()}
    if bs: m.load_state_dict(bs)
    return m, best_v

def cls_coll(batch):
    xs, ys = zip(*batch); mx = max(len(x) for x in xs)
    px = torch.zeros(len(xs), mx, dtype=torch.long)
    py = torch.tensor(ys, dtype=torch.long)
    for i, x in enumerate(xs): px[i, :len(x)] = x
    return px, py

def ftrain(bb, trd, vld, ep=5, lr=1e-3):
    m = CF(bb, bb.dm).to(DEVICE)
    tl = DataLoader(trd, batch_size=32, shuffle=True, collate_fn=cls_coll)
    vl = DataLoader(vld, batch_size=32, shuffle=False, collate_fn=cls_coll)
    opt = torch.optim.AdamW(m.parameters(), lr=lr); best_a = 0; bs = None
    for _ in range(ep):
        m.train()
        for x, y in tl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            loss = F.cross_entropy(m(x), y); opt.zero_grad(); loss.backward(); opt.step()
        m.eval(); c, t = 0, 0
        with torch.no_grad():
            for x, y in vl:
                x, y = x.to(DEVICE), y.to(DEVICE)
                c += (m(x).argmax(-1) == y).sum().item(); t += y.size(0)
        if c/t > best_a: best_a = c/t; bs = {k: v.clone() for k, v in m.state_dict().items()}
    if bs: m.load_state_dict(bs)
    del m; torch.cuda.empty_cache(); return round(best_a, 4)

@torch.no_grad()
def mdd(m, vl, nb=8):
    m.eval(); nl, dm = m.nl, m.dm; bd, sd, cd = [], [], []
    for i, (x, _) in enumerate(vl):
        if i >= nb: break
        x = x.to(DEVICE); S = min(x.shape[1], m._ml); x = x[:, :S]
        h = m.embed(x) + m.pos(torch.arange(S, device=x.device).unsqueeze(0))
        o = []
        for g in range(m.ng):
            for _ in range(nl // m.ng): h = m.blocks[g](h); o.append(h.mean(dim=1))
        st = torch.stack(o, dim=1)
        sn = torch.randn(1, dm, device=DEVICE).repeat(nl, 1) * 0.05
        cn = torch.randn(nl, dm, device=DEVICE) * 0.05
        def dd(t):
            xn = F.normalize(t.float(), dim=-1); sim = xn @ xn.transpose(-2, -1)
            msk = torch.triu(torch.ones(nl, nl, device=sim.device), diagonal=1)
            return (1.0 - (sim * msk.unsqueeze(0)).sum(dim=(1,2)) / (nl*(nl-1)/2)).cpu().numpy()
        bd.extend(dd(st)); sd.extend(dd(st + sn.unsqueeze(0).to(st.dtype)))
        cd.extend(dd(st + cn.unsqueeze(0).to(st.dtype)))
    ba, sa, ca = np.array(bd), np.array(sd), np.array(cd)
    diff = (ba - sa) - (ba - ca)
    return float(np.mean(diff)), float(np.mean(diff) / max(np.std(diff, ddof=1), 1e-10))

# Main
print("=" * 55)
print("RUN V2: 10 configs + WikiText-2 + d=768 + cls downstream")
DM, NH, NL = 768, 12, 48
VALID = [ng for ng in [1, 2, 3, 4, 6, 8, 12, 16, 24, 48] if NL % ng == 0]
print("Configs: {} {}".format(len(VALID), VALID))

ref = M(VS, DM, NH, NL, 24, 1536, 128)
TGT = sum(p.numel() for p in ref.parameters()); del ref
configs = []
print("Target params={:.1f}M".format(TGT/1e6))
for ng in VALID:
    lo, hi = 64, 18432
    for _ in range(40):
        mid = (lo + hi) // 2; tm = M(VS, DM, NH, NL, ng, mid, 128)
        p = sum(p.numel() for p in tm.parameters()); del tm
        if p < TGT: lo = mid + 1
        else: hi = mid
    ff = min(hi, 18432)
    tm = M(VS, DM, NH, NL, ng, ff, 128); ap = sum(p.numel() for p in tm.parameters()); del tm
    configs.append((ng, ff, ap, ap/TGT))
    print("  ng={:2d} ff={:5d} {:7.1f}M ratio={:.3f}".format(ng, ff, ap/1e6, ap/TGT))

rats = [c[3] for c in configs]
print("Ratio range: [{:.3f}, {:.3f}]".format(min(rats), max(rats)))

tl = DataLoader(trd, batch_size=8, shuffle=True, collate_fn=coll)
vl = DataLoader(vd, batch_size=8, shuffle=False, collate_fn=coll)
all_runs = []

for ng, ff, _, ratio in configs:
    t0 = time.time()
    m = M(VS, DM, NH, NL, ng, ff, 128); ap = sum(p.numel() for p in m.parameters())
    m, ppl = ptrain(m, tl, vl, steps=800)
    raw_dd, std_dd = mdd(m, vl, nb=16)
    acc = ftrain(m, ctr, cvl, ep=5)
    dt = time.time() - t0
    all_runs.append({"ng": ng, "ff": ff, "n_params": ap, "param_ratio": round(ratio, 3),
                     "ppl": round(ppl, 4), "raw_dd": round(raw_dd, 6), "std_dd": round(std_dd, 3),
                     "cls_acc": acc, "minutes": round(dt/60, 1)})
    print("  ng={:2d} raw_dd={:+.6f} std_dd={:+.2f} ppl={:.3f} acc={:.3f} t={:.1f}m".format(
        ng, raw_dd, std_dd, ppl, acc, dt/60), flush=True)
    del m; torch.cuda.empty_cache()

print("\n" + "=" * 55)
print("RESULTS ({} configs)".format(len(all_runs)))
agg = defaultdict(lambda: {"raw_dd": [], "std_dd": [], "ppl": [], "acc": []})
for r in all_runs:
    for k in ["raw_dd", "std_dd", "ppl", "acc"]:
        agg[r["ng"]][k].append(r[k])
print("{:<5s} {:>12s} {:>8s} {:>8s} {:>8s} {:>8s}".format("ng", "raw_dd", "std_dd", "PPL", "ACC", "ratio"))
ngs, raws, stds, ppls, accs = [], [], [], [], []
for ng in sorted(agg):
    rm = np.mean(agg[ng]["raw_dd"]); sm = np.mean(agg[ng]["std_dd"])
    pm = np.mean(agg[ng]["ppl"]); am = np.mean(agg[ng]["acc"])
    ngs.append(ng); raws.append(rm); stds.append(sm); ppls.append(pm); accs.append(am)
    rt = [c[3] for c in configs if c[0] == ng][0]
    print("{:<5d} {:>+12.6f} {:>+8.2f} {:>8.4f} {:>8.4f} {:>8.3f}".format(ng, rm, sm, pm, am, rt))

for name, vals in [("raw_dd", np.array(raws)), ("std_dd", np.array(stds))]:
    if np.std(vals) > 1e-10:
        for tname, tvals in [("PPL", np.array(ppls)), ("ACC", np.array(accs))]:
            if np.std(tvals) > 1e-10:
                rho, p = stats.spearmanr(vals, tvals)
                print("  {} vs {}: rho={:.3f} p={:.4f}".format(name, tname, rho, p))

with open("/root/results/run_v2.json", "w") as f:
    json.dump(all_runs, f, indent=2)
print("Saved. DONE")
