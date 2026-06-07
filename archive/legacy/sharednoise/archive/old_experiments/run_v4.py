"""RUN V4: All 5 conditions. 10-class downstream, 12 configs (nl=60), d=768, WikiText-2."""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, json, os, time
from torch.utils.data import DataLoader, Dataset
from scipy import stats

DEVICE = "cuda"; os.makedirs("/root/results", exist_ok=True)

# WikiText-2
with open("/root/autodl-tmp/wikitext/train.txt") as f: text = f.read()
chars = sorted(list(set(text))); vocab = {c: i+1 for i, c in enumerate(chars)}; vocab["<unk>"] = 0
VS = len(vocab); t1 = text[:2000000]; t2 = text[2000000:2100000]

class CDS(Dataset):
    def __init__(self, t, sl=128): self.t = t; self.sl = sl; self.n = len(t)//sl
    def __len__(self): return self.n
    def __getitem__(self, i): c = self.t[i*self.sl:(i+1)*self.sl+1]; ids = [vocab.get(x, 0) for x in c]; return torch.tensor(ids[:-1], dtype=torch.long), torch.tensor(ids[1:], dtype=torch.long)

def coll(batch):
    xs, ys = zip(*batch); mx = max(len(x) for x in xs)
    px = torch.zeros(len(xs), mx, dtype=torch.long); py = torch.zeros(len(ys), mx, dtype=torch.long)
    for i, (x, y) in enumerate(zip(xs, ys)): px[i,:len(x)] = x; py[i,:len(y)] = y
    return px, py

# Harder downstream: 10-class (predict which of 10 groups the first char belongs to)
class CLS(Dataset):
    def __init__(self, t, sl=32):
        self.data = []
        for i in range(0, len(t)-sl-1, sl):
            seg = t[i:i+sl]; fc = seg[0]
            o = ord(fc) if fc.isalpha() or fc.isdigit() else 0
            label = o % 10  # 10 classes
            ids = [vocab.get(x, 0) for x in seg[:sl]]
            self.data.append((torch.tensor(ids, dtype=torch.long), label))
    def __len__(self): return len(self.data)
    def __getitem__(self, i): return self.data[i]

def cls_coll(batch):
    xs, ys = zip(*batch); mx = max(len(x) for x in xs)
    px = torch.zeros(len(xs), mx, dtype=torch.long); py = torch.tensor(ys, dtype=torch.long)
    for i, x in enumerate(xs): px[i,:len(x)] = x
    return px, py

class B(nn.Module):
    def __init__(self, dm, nh, ff): super().__init__(); self.attn = nn.MultiheadAttention(dm, nh, batch_first=True); self.ln1 = nn.LayerNorm(dm); self.ln2 = nn.LayerNorm(dm); self.mlp = nn.Sequential(nn.Linear(dm, ff), nn.GELU(), nn.Linear(ff, dm))
    def forward(self, x): a, _ = self.attn(self.ln1(x), self.ln1(x), self.ln1(x)); return x + a + self.mlp(self.ln2(x + a))

class M(nn.Module):
    def __init__(self, vs, dm, nh, nl, ng, ff, ml=128):
        super().__init__(); self.dm = dm; self.nh = nh; self.nl = nl; self.ng = ng; self._ml = ml
        self.embed = nn.Embedding(vs, dm); self.pos = nn.Embedding(ml, dm)
        self.blocks = nn.ModuleList([B(dm, nh, ff) for _ in range(ng)])
        self.ln_f = nn.LayerNorm(dm); self.head = nn.Linear(dm, vs)
    def forward(self, x):
        B, S = x.shape; S = min(S, self._ml); x = x[:,:S]
        h = self.embed(x) + self.pos(torch.arange(S, device=x.device).unsqueeze(0))
        for g in range(self.ng):
            for _ in range(self.nl // self.ng): h = self.blocks[g](h)
        return self.head(self.ln_f(h))

class CF(nn.Module):
    def __init__(self, bb, dm): super().__init__(); self.bb = bb; self.cls = nn.Linear(dm, 10)
    def forward(self, x):
        B, S = x.shape; S = min(S, self.bb._ml); x = x[:,:S]
        h = self.bb.embed(x) + self.bb.pos(torch.arange(S, device=x.device).unsqueeze(0))
        for g in range(self.bb.ng):
            for _ in range(self.bb.nl // self.bb.ng): h = self.bb.blocks[g](h)
        return self.cls(self.bb.ln_f(h).mean(dim=1))

def ptrain(m, tl, vl, steps=400, lr=1e-3):
    m = m.cuda(); opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.1)
    it = iter(tl); best_v = float("inf"); vs = m.head.out_features; bs = None
    for step in range(steps+1):
        m.train()
        try: x, y = next(it)
        except StopIteration: it = iter(tl); x, y = next(it)
        x, y = x.cuda(), y.cuda(); loss = F.cross_entropy(m(x).reshape(-1, vs), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 150 == 0:
            m.eval(); tl2, tt = 0.0, 0
            with torch.no_grad():
                for xv, yv in vl: xv, yv = xv.cuda(), yv.cuda(); lo = m(xv); tl2 += F.cross_entropy(lo.reshape(-1, vs), yv.reshape(-1)).item() * yv.numel(); tt += yv.numel()
            if tl2/tt < best_v: best_v = tl2/tt; bs = {k: v.clone() for k, v in m.state_dict().items()}
    if bs: m.load_state_dict(bs)
    return m, best_v

def ftrain(bb, trd, vld, ep=5, lr=1e-3):
    m = CF(bb, bb.dm).cuda(); tl = DataLoader(trd, batch_size=32, shuffle=True, collate_fn=cls_coll); vl = DataLoader(vld, batch_size=32, shuffle=False, collate_fn=cls_coll)
    opt = torch.optim.AdamW(m.parameters(), lr=lr); best_a = 0; bs = None
    for _ in range(ep):
        m.train()
        for x, y in tl: x, y = x.cuda(), y.cuda(); loss = F.cross_entropy(m(x), y); opt.zero_grad(); loss.backward(); opt.step()
        m.eval(); c, t = 0, 0
        with torch.no_grad():
            for x, y in vl: x, y = x.cuda(), y.cuda(); c += (m(x).argmax(-1) == y).sum().item(); t += y.size(0)
        if c/t > best_a: best_a = c/t; bs = {k: v.clone() for k, v in m.state_dict().items()}
    if bs: m.load_state_dict(bs)
    del m; torch.cuda.empty_cache(); return round(best_a, 4)

@torch.no_grad()
def mdd(m, vl, nb=12, noise_std=0.10):
    m.eval(); nl = m.nl; dm = m.dm; bd, sd, cd = [], [], []
    for i, (x, _) in enumerate(vl):
        if i >= nb: break
        x = x.cuda(); S = min(x.shape[1], m._ml); x = x[:, :S]
        h = m.embed(x) + m.pos(torch.arange(S, device="cuda").unsqueeze(0)); o = []
        for g in range(m.ng):
            for _ in range(nl // m.ng): h = m.blocks[g](h); o.append(h.mean(dim=1))
        st = torch.stack(o, dim=1); sn = torch.randn(1, dm, device="cuda").repeat(nl, 1) * noise_std; cn = torch.randn(nl, dm, device="cuda") * noise_std
        def dd(t): xn = F.normalize(t.float(), dim=-1); sim = xn @ xn.transpose(-2, -1); msk = torch.triu(torch.ones(nl, nl, device=sim.device), diagonal=1); return (1.0 - (sim * msk.unsqueeze(0)).sum(dim=(1,2)) / (nl*(nl-1)/2)).cpu().numpy()
        bd.extend(dd(st)); sd.extend(dd(st + sn.unsqueeze(0).to(st.dtype))); cd.extend(dd(st + cn.unsqueeze(0).to(st.dtype)))
    ba, sa, ca = np.array(bd), np.array(sd), np.array(cd); diff = (ba - sa) - (ba - ca)
    return float(np.mean(diff)), float(np.mean(diff) / max(np.std(diff, ddof=1), 1e-10))

# Main
DM, NH, NL = 768, 12, 60  # nl=60 gives 12 divisible configs
VALID_NG = sorted([ng for ng in [1,2,3,4,5,6,10,12,15,20,30,60] if NL%ng==0])
print("RUN V4: {} configs (nl=60), d={}, 10-class downstream".format(len(VALID_NG), DM))

# Param matching: use ng=12 with ffn=2048 as reference (smaller = more matchable)
ref = M(VS, DM, NH, NL, 12, 2048, 128); TGT = sum(p.numel() for p in ref.parameters()); del ref
print("Target params={:.1f}M (ng=12, ffn=2048)".format(TGT/1e6))

CONFIGS = []
for ng in VALID_NG:
    lo, hi = 64, 18432
    for _ in range(40):
        mid = (lo + hi) // 2
        tm = M(VS, DM, NH, NL, ng, mid, 128)
        p = sum(p.numel() for p in tm.parameters())
        del tm
        if p < TGT:
            lo = mid + 1
        else:
            hi = mid
    ff = min(hi, 18432)
    tm = M(VS, DM, NH, NL, ng, ff, 128)
    ap = sum(p.numel() for p in tm.parameters())
    del tm
    CONFIGS.append((ng, ff, ap/TGT))
for ng, ff, ratio in CONFIGS: print("  ng={:2d} ff={:5d} ratio={:.3f}".format(ng, ff, ratio))
rats = [c[2] for c in CONFIGS]; print("Ratio range: [{:.3f}, {:.3f}]".format(min(rats), max(rats)))

tl = DataLoader(CDS(t1), batch_size=8, shuffle=True, collate_fn=coll)
vl = DataLoader(CDS(t2), batch_size=8, shuffle=False, collate_fn=coll)
ctr = CLS(t1[:500000]); cvl = CLS(t2[:100000])
results = []

for ng, ff, ratio in CONFIGS:
    t0 = time.time()
    m = M(VS, DM, NH, NL, ng, ff, 128); ap = sum(p.numel() for p in m.parameters())
    m, ppl = ptrain(m, tl, vl, steps=400)
    raw_dd, std_dd = mdd(m, vl, nb=12, noise_std=0.10)
    acc = ftrain(m, ctr, cvl, ep=5)
    dt = time.time() - t0
    torch.cuda.empty_cache()  # CRITICAL: free memory
    results.append({"ng": ng, "ff": ff, "n_params": ap, "ratio": round(ratio, 3), "ppl": round(ppl, 4), "raw_dd": round(raw_dd, 6), "std_dd": round(std_dd, 3), "cls_acc": acc, "min": round(dt/60, 1)})
    print("  ng={:2d} raw_dd={:+.6f} std_dd={:+.2f} ppl={:.3f} acc={:.3f} t={:.1f}m".format(ng, raw_dd, std_dd, ppl, acc, dt/60), flush=True)
    del m; torch.cuda.empty_cache()

# Report
print("\nRESULTS ({} configs)".format(len(results)))
print("{:<5s} {:>12s} {:>8s} {:>8s} {:>8s} {:>8s}".format("ng", "raw_dd", "std_dd", "PPL", "ACC", "ratio"))
ngs, raws, stds, ppls, accs = [], [], [], [], []
for r in results:
    print("{:<5d} {:>+12.6f} {:>+8.2f} {:>8.4f} {:>8.4f} {:>8.3f}".format(r["ng"], r["raw_dd"], r["std_dd"], r["ppl"], r["cls_acc"], r["ratio"]))
    ngs.append(r["ng"]); raws.append(r["raw_dd"]); stds.append(r["std_dd"]); ppls.append(r["ppl"]); accs.append(r["cls_acc"])

for name, vals in [("raw_dd", np.array(raws)), ("std_dd", np.array(stds))]:
    for tname, tvals in [("PPL", np.array(ppls)), ("ACC", np.array(accs))]:
        if np.std(vals) > 1e-10 and np.std(tvals) > 1e-10:
            rho, p = stats.spearmanr(vals, tvals)
            sig = "***" if p<0.05 else "*" if p<0.1 else ""
            print("  {} vs {}: rho={:.3f} p={:.4f} {}".format(name, tname, rho, p, sig))

with open("/root/results/run_v4.json", "w") as f: json.dump(results, f, indent=2)
print("Done. {} configs, d={}, WikiText-2, 10-class downstream".format(len(results), DM))
