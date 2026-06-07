"""RUN V3: Faster. 8 configs (ng>=3, param>=0.81x), d=768, noise=0.10, cls downstream."""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, json, os, time
from torch.utils.data import DataLoader, Dataset
from scipy import stats

DEVICE = "cuda"; os.makedirs("/root/results", exist_ok=True)

# WikiText-2
with open("/root/autodl-tmp/wikitext/train.txt") as f: text = f.read()
chars = sorted(list(set(text))); vocab = {c: i+1 for i, c in enumerate(chars)}; vocab["<unk>"] = 0
VS = len(vocab); t1 = text[:2000000]; t2 = text[2000000:2100000]

class CDS(Dataset):
    def __init__(s, t, sl=128): s.t = t; s.sl = sl; s.n = len(t)//sl
    def __len__(s): return s.n
    def __getitem__(s, i): c = s.t[i*s.sl:(i+1)*s.sl+1]; ids = [vocab.get(x, 0) for x in c]; return torch.tensor(ids[:-1], dtype=torch.long), torch.tensor(ids[1:], dtype=torch.long)

def coll(batch):
    xs, ys = zip(*batch); mx = max(len(x) for x in xs)
    px = torch.zeros(len(xs), mx, dtype=torch.long); py = torch.zeros(len(ys), mx, dtype=torch.long)
    for i, (x, y) in enumerate(zip(xs, ys)): px[i,:len(x)] = x; py[i,:len(y)] = y
    return px, py

class CLS(Dataset):
    def __init__(s, t, sl=32):
        s.data = []
        for i in range(0, len(t)-sl-1, sl):
            seg = t[i:i+sl]; fc = seg[0]; label = 0 if fc.isalpha() and fc.islower() else (1 if fc.isalpha() else 2)
            ids = [vocab.get(x, 0) for x in seg[:sl]]; s.data.append((torch.tensor(ids, dtype=torch.long), label))
    def __len__(s): return len(s.data)
    def __getitem__(s, i): return s.data[i]

def cls_coll(batch):
    xs, ys = zip(*batch); mx = max(len(x) for x in xs)
    px = torch.zeros(len(xs), mx, dtype=torch.long); py = torch.tensor(ys, dtype=torch.long)
    for i, x in enumerate(xs): px[i,:len(x)] = x
    return px, py

class B(nn.Module):
    def __init__(s, dm, nh, ff): super().__init__(); s.attn = nn.MultiheadAttention(dm, nh, batch_first=True); s.ln1 = nn.LayerNorm(dm); s.ln2 = nn.LayerNorm(dm); s.mlp = nn.Sequential(nn.Linear(dm, ff), nn.GELU(), nn.Linear(ff, dm))
    def forward(s, x): a, _ = s.attn(s.ln1(x), s.ln1(x), s.ln1(x)); return x + a + s.mlp(s.ln2(x + a))

class M(nn.Module):
    def __init__(s, vs, dm, nh, nl, ng, ff, ml=128):
        super().__init__(); s.dm = dm; s.nh = nh; s.nl = nl; s.ng = ng; s._ml = ml
        s.embed = nn.Embedding(vs, dm); s.pos = nn.Embedding(ml, dm)
        s.blocks = nn.ModuleList([B(dm, nh, ff) for _ in range(ng)])
        s.ln_f = nn.LayerNorm(dm); s.head = nn.Linear(dm, vs)
    def forward(s, x):
        B, S = x.shape; S = min(S, s._ml); x = x[:,:S]
        h = s.embed(x) + s.pos(torch.arange(S, device=x.device).unsqueeze(0))
        for g in range(s.ng):
            for _ in range(s.nl // s.ng): h = s.blocks[g](h)
        return s.head(s.ln_f(h))

class CF(nn.Module):
    def __init__(s, bb, dm): super().__init__(); s.bb = bb; s.cls = nn.Linear(dm, 3)
    def forward(s, x):
        B, S = x.shape; S = min(S, s.bb._ml); x = x[:,:S]
        h = s.bb.embed(x) + s.bb.pos(torch.arange(S, device=x.device).unsqueeze(0))
        for g in range(s.bb.ng):
            for _ in range(s.bb.nl // s.bb.ng): h = s.bb.blocks[g](h)
        return s.cls(s.bb.ln_f(h).mean(dim=1))

def ptrain(m, tl, vl, steps=500, lr=1e-3):
    m = m.to("cuda"); opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.1)
    it = iter(tl); best_v = float("inf"); vs = m.head.out_features; bs = None
    for step in range(steps+1):
        m.train()
        try: x, y = next(it)
        except StopIteration: it = iter(tl); x, y = next(it)
        x, y = x.to("cuda"), y.to("cuda"); loss = F.cross_entropy(m(x).reshape(-1, vs), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 150 == 0:
            m.eval(); tl2, tt = 0.0, 0
            with torch.no_grad():
                for xv, yv in vl: xv, yv = xv.to("cuda"), yv.to("cuda"); lo = m(xv); tl2 += F.cross_entropy(lo.reshape(-1, vs), yv.reshape(-1)).item() * yv.numel(); tt += yv.numel()
            if tl2/tt < best_v: best_v = tl2/tt; bs = {k: v.clone() for k, v in m.state_dict().items()}
    if bs: m.load_state_dict(bs)
    return m, best_v

def ftrain(bb, trd, vld, ep=3, lr=1e-3):
    m = CF(bb, bb.dm).to("cuda"); tl = DataLoader(trd, batch_size=32, shuffle=True, collate_fn=cls_coll); vl = DataLoader(vld, batch_size=32, shuffle=False, collate_fn=cls_coll)
    opt = torch.optim.AdamW(m.parameters(), lr=lr); best_a = 0; bs = None
    for _ in range(ep):
        m.train()
        for x, y in tl: x, y = x.to("cuda"), y.to("cuda"); loss = F.cross_entropy(m(x), y); opt.zero_grad(); loss.backward(); opt.step()
        m.eval(); c, t = 0, 0
        with torch.no_grad():
            for x, y in vl: x, y = x.to("cuda"), y.to("cuda"); c += (m(x).argmax(-1) == y).sum().item(); t += y.size(0)
        if c/t > best_a: best_a = c/t; bs = {k: v.clone() for k, v in m.state_dict().items()}
    if bs: m.load_state_dict(bs)
    del m; torch.cuda.empty_cache(); return round(best_a, 4)

@torch.no_grad()
def mdd(m, vl, nb=12, noise_std=0.10):
    m.eval(); nl = m.nl; dm = m.dm
    bd, sd, cd = [], [], []
    for i, batch_data in enumerate(vl):
        if i >= nb: break
        x = batch_data[0]
        x = x.cuda()
        S = min(x.shape[1], m._ml)
        x = x[:, :S]
        h = m.embed(x) + m.pos(torch.arange(S, device="cuda").unsqueeze(0))
        o = []
        for g in range(m.ng):
            for _ in range(nl // m.ng):
                h = m.blocks[g](h)
                o.append(h.mean(dim=1))
        st = torch.stack(o, dim=1)
        sn = torch.randn(1, dm, device="cuda").repeat(nl, 1) * noise_std
        cn = torch.randn(nl, dm, device="cuda") * noise_std
        def dd(t):
            xn = F.normalize(t.float(), dim=-1)
            sim = xn @ xn.transpose(-2, -1)
            msk = torch.triu(torch.ones(nl, nl, device=sim.device), diagonal=1)
            npairs = nl * (nl - 1) / 2
            return (1.0 - (sim * msk.unsqueeze(0)).sum(dim=(1,2)) / npairs).cpu().numpy()
        bd.extend(dd(st))
        sd.extend(dd(st + sn.unsqueeze(0).to(st.dtype)))
        cd.extend(dd(st + cn.unsqueeze(0).to(st.dtype)))
    ba = np.array(bd); sa = np.array(sd); ca = np.array(cd)
    diff = (ba - sa) - (ba - ca)
    return float(np.mean(diff)), float(np.mean(diff) / max(np.std(diff, ddof=1), 1e-10))

# Main
DM, NH, NL = 768, 12, 48
ref = M(VS, DM, NH, NL, 24, 1536, 128); TGT = sum(p.numel() for p in ref.parameters()); del ref
# All 10 valid n_groups for nl=48
VALID_NG = sorted([ng for ng in [1,2,3,4,6,8,12,16,24,48] if NL%ng==0])
CONFIGS = []
for ng in VALID_NG:
    lo, hi = 64, 18432
    for _ in range(40): mid=(lo+hi)//2; tm=M(VS,DM,NH,NL,ng,mid,128); p=sum(p.numel() for p in tm.parameters()); del tm
    if p<TGT: lo=mid+1
    else: hi=mid
    ff=min(hi,18432); tm=M(VS,DM,NH,NL,ng,ff,128); ap=sum(p.numel() for p in tm.parameters()); del tm; CONFIGS.append((ng,ff,ap/TGT))
print("RUN V3: {} configs, d={}, noise=0.10, WikiText-2".format(len(CONFIGS), DM))
print("Param ratios: ng=1:{:.3f} ng=2:{:.3f} ng>=3 all ~1.0".format(CONFIGS[0][2], CONFIGS[1][2]))
print("Configs:", [c[0] for c in CONFIGS])

tl = DataLoader(CDS(t1), batch_size=8, shuffle=True, collate_fn=coll)
vl = DataLoader(CDS(t2), batch_size=8, shuffle=False, collate_fn=coll)
ctr = CLS(t1[:500000]); cvl = CLS(t2[:100000])
results = []

for ng, ff, ratio in CONFIGS:
    t0 = time.time()
    m = M(VS, DM, NH, NL, ng, ff, 128); ap = sum(p.numel() for p in m.parameters())
    m, ppl = ptrain(m, tl, vl, steps=500)
    raw_dd, std_dd = mdd(m, vl, nb=12, noise_std=0.10)
    acc = ftrain(m, ctr, cvl, ep=3)
    dt = time.time() - t0
    results.append({"ng": ng, "ff": ff, "n_params": ap, "ppl": round(ppl, 4), "raw_dd": round(raw_dd, 6), "std_dd": round(std_dd, 3), "cls_acc": acc, "min": round(dt/60, 1)})
    print("  ng={:2d} raw_dd={:+.6f} std_dd={:+.2f} ppl={:.3f} acc={:.3f} t={:.1f}m".format(ng, raw_dd, std_dd, ppl, acc, dt/60), flush=True)
    del m; torch.cuda.empty_cache()

# Report
print("\n" + "="*55)
print("RESULTS ({} configs)".format(len(results)))
print("{:<5s} {:>12s} {:>8s} {:>8s} {:>8s}".format("ng", "raw_dd", "std_dd", "PPL", "ACC"))
for r in results: print("{:<5d} {:>+12.6f} {:>+8.2f} {:>8.4f} {:>8.4f}".format(r["ng"], r["raw_dd"], r["std_dd"], r["ppl"], r["cls_acc"]))

ngs = [r["ng"] for r in results]
ppls = np.array([r["ppl"] for r in results])
accs = np.array([r["cls_acc"] for r in results])
raws = np.array([r["raw_dd"] for r in results])
stds = np.array([r["std_dd"] for r in results])

for name, vals in [("raw_dd", raws), ("std_dd", stds)]:
    for tname, tvals in [("PPL", ppls), ("ACC", accs)]:
        if np.std(vals) > 1e-10 and np.std(tvals) > 1e-10:
            rho, p = stats.spearmanr(vals, tvals)
            print("  {} vs {}: rho={:.3f} p={:.4f}".format(name, tname, rho, p))

with open("/root/results/run_v3.json", "w") as f: json.dump(results, f, indent=2)
print("Saved. DONE")
