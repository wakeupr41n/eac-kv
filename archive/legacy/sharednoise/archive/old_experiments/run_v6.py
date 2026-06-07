"""RUN V6: Large-noise representation d_diff at d=768.
Key insight: trained models at d=768 need sigma >= 2.0 for measurable d_diff.
nl=48, d=768, 7 configs, WikiText-2, 10-class downstream.
"""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, json, os, time
from torch.utils.data import DataLoader, Dataset
from scipy import stats

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
DEVICE = "cuda"; os.makedirs("/root/results", exist_ok=True)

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

class CLS(Dataset):
    def __init__(self, t, sl=32):
        self.data = []
        for i in range(0, len(t)-sl-1, sl):
            seg = t[i:i+sl]; fc = seg[0]; label = ord(fc) % 10 if (fc.isalpha() or fc.isdigit()) else 0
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

def ptrain(m, tl, vl, steps=500, lr=1e-3):
    m = m.cuda(); opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.1)
    it = iter(tl); best_v = float("inf"); vs = m.head.out_features; bs = None
    t0 = time.time()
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
            print("[s{} v{:.3f} b{:.3f}]".format(step, tl2/tt, best_v), end="", flush=True)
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
def large_noise_dd(m, vl, nb=12, sigmas=[2.0, 5.0]):
    """Compute d_diff at large noise levels for trained models."""
    m.eval(); nl = m.nl; dm = m.dm
    results = {f"s{sigma}": {"bd": [], "sd": [], "cd": []} for sigma in sigmas}

    for i, (x, _) in enumerate(vl):
        if i >= nb: break
        x = x.cuda(); S = min(x.shape[1], m._ml); x = x[:,:S]
        h = m.embed(x) + m.pos(torch.arange(S, device="cuda").unsqueeze(0)); o = []
        for g in range(m.ng):
            for _ in range(nl // m.ng): h = m.blocks[g](h); o.append(h.mean(dim=1))
        st = torch.stack(o, dim=1)
        msk = torch.triu(torch.ones(nl, nl, device="cuda"), diagonal=1)
        npairs = nl * (nl - 1) / 2

        def dd(t):
            xn = F.normalize(t.float(), dim=-1)
            sim = xn @ xn.transpose(-2, -1)
            return (1.0 - (sim * msk.unsqueeze(0)).sum(dim=(1,2)) / npairs).cpu().numpy()

        bd_val = dd(st)  # shared baseline for all sigmas

        for sigma in sigmas:
            # Scale noise to representation norm
            rep_norm = st.norm(dim=-1).mean().item()
            sn = torch.randn(1, dm, device="cuda").repeat(nl, 1) * sigma
            cn = torch.randn(nl, dm, device="cuda") * sigma
            sd_val = dd(st + sn.unsqueeze(0))
            cd_val = dd(st + cn.unsqueeze(0))
            results[f"s{sigma}"]["bd"].extend(bd_val)
            results[f"s{sigma}"]["sd"].extend(sd_val)
            results[f"s{sigma}"]["cd"].extend(cd_val)
            if i == 0:
                ratio = (sigma * np.sqrt(dm)) / rep_norm
                print(f"[σ={sigma}/n={ratio:.2f}]", end="", flush=True)

    output = {}
    for sigma in sigmas:
        key = f"s{sigma}"
        ba=np.array(results[key]["bd"]); sa=np.array(results[key]["sd"]); ca=np.array(results[key]["cd"])
        diff = ca - sa
        output[key] = {
            "raw_dd": float(np.mean(diff)),
            "std_dd": float(np.mean(diff) / max(np.std(diff, ddof=1), 1e-10)),
            "bd_dissim": float(np.mean(ba)),
            "sd_dissim": float(np.mean(sa)),
            "cd_dissim": float(np.mean(ca)),
        }
    return output


# Main
DM, NH, NL = 768, 12, 48
VALID_NG = [1, 2, 3, 4, 6, 8, 12]
NOISE_SIGMAS = [2.0, 5.0]

print(f"RUN V6: {len(VALID_NG)} configs, d={DM}, large_noise sigmas={NOISE_SIGMAS}")
print(f"Configs: {VALID_NG}")

# Fixed ffn=2048 for all
CONFIGS = [(ng, 2048) for ng in VALID_NG]
for ng, ff in CONFIGS:
    tm = M(VS, DM, NH, NL, ng, ff, 128)
    ap = sum(p.numel() for p in tm.parameters())
    del tm
    print(f"  ng={ng:2d} ff={ff:5d} params={ap/1e6:.1f}M")

tl = DataLoader(CDS(t1), batch_size=8, shuffle=True, collate_fn=coll)
vl = DataLoader(CDS(t2), batch_size=8, shuffle=False, collate_fn=coll)
ctr = CLS(t1[:500000]); cvl = CLS(t2[:100000])
results = []

for ng, ff in CONFIGS:
    t0 = time.time()
    m = M(VS, DM, NH, NL, ng, ff, 128)
    ap = sum(p.numel() for p in m.parameters())

    print(f"\nng={ng:2d} train", end="", flush=True)
    m, ppl = ptrain(m, tl, vl, steps=500)
    print(f" ppl={ppl:.3f}", end="", flush=True)

    print(f" noise", end="", flush=True)
    dd_results = large_noise_dd(m, vl, nb=12, sigmas=NOISE_SIGMAS)

    print(f" cls", end="", flush=True)
    acc = ftrain(m, ctr, cvl, ep=5)

    dt = time.time() - t0

    entry = {
        "ng": ng, "ff": ff, "n_params": ap,
        "ppl": round(ppl, 4), "cls_acc": acc, "min": round(dt/60, 1),
        "dd": dd_results
    }
    results.append(entry)

    dd2 = dd_results["s2.0"]["raw_dd"]
    dd5 = dd_results["s5.0"]["raw_dd"]
    print(f" dd2={dd2:+.6f} dd5={dd5:+.6f} acc={acc:.3f} {dt/60:.1f}m", flush=True)

    del m; torch.cuda.empty_cache()

# Report
print(f"\n{'='*80}")
print(f"RESULTS ({len(results)} configs)")
print(f"{'='*80}")

for sigma in NOISE_SIGMAS:
    print(f"\n--- σ={sigma:.1f} ---")
    print(f"{'ng':<5s} {'raw_dd':>12s} {'std_dd':>8s} {'PPL':>8s} {'ACC':>8s} {'bd_dissim':>10s}")
    raws, ppls, accs = [], [], []
    for r in results:
        d = r["dd"][f"s{sigma}"]
        print(f"{r['ng']:<5d} {d['raw_dd']:>+12.6f} {d['std_dd']:>+8.1f} {r['ppl']:>8.4f} {r['cls_acc']:>8.4f} {d['bd_dissim']:>10.6f}")
        raws.append(d['raw_dd']); ppls.append(r['ppl']); accs.append(r['cls_acc'])

    for name, vals in [("raw_dd", np.array(raws))]:
        for tname, tvals in [("PPL", np.array(ppls)), ("ACC", np.array(accs))]:
            if np.std(vals) > 1e-10 and np.std(tvals) > 1e-10:
                rho, p = stats.spearmanr(vals, tvals)
                sig = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""
                print(f"  {name} vs {tname}: ρ={rho:.3f} p={p:.4f} {sig}")

with open("/root/results/run_v6.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved to /root/results/run_v6.json")
