"""RUN V5: Multi-noise sweep. nl=48, d=768, WikiText-2, 10-class downstream.
Key fix: noise_std ∈ {0.10, 0.25, 0.50} to show d=768 sensitivity scaling.
Param matching: ng≤8 matched to ng=4 reference.

Fixes from V4:
1. Multi-noise sweep — shows raw_dd scales with sigma²
2. nl=48 (not 60) to avoid OOM (10 configs, 48 has 10 divisors)
3. Proper indentation in binary search
4. PYTORCH_CUDA_ALLOC_CONF for memory
"""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, json, os, time
from torch.utils.data import DataLoader, Dataset
from scipy import stats

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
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
    def __init__(self, dm, nh, ff):
        super().__init__()
        self.attn = nn.MultiheadAttention(dm, nh, batch_first=True)
        self.ln1 = nn.LayerNorm(dm); self.ln2 = nn.LayerNorm(dm)
        self.mlp = nn.Sequential(nn.Linear(dm, ff), nn.GELU(), nn.Linear(ff, dm))
    def forward(self, x):
        a, _ = self.attn(self.ln1(x), self.ln1(x), self.ln1(x))
        return x + a + self.mlp(self.ln2(x + a))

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
            print("    [step{} val={:.3f} best={:.3f} {:.0f}s]".format(step, tl2/tt, best_v, time.time()-t0), flush=True)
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
def mdd_multi(m, vl, nb=12, noise_levels=[0.10, 0.25, 0.50]):
    """Compute d_diff at multiple noise levels."""
    m.eval(); nl = m.nl; dm = m.dm
    results = {f"sigma_{s}": {"bd": [], "sd": [], "cd": []} for s in noise_levels}

    for i, (x, _) in enumerate(vl):
        if i >= nb: break
        x = x.cuda(); S = min(x.shape[1], m._ml); x = x[:, :S]
        h = m.embed(x) + m.pos(torch.arange(S, device="cuda").unsqueeze(0)); o = []
        for g in range(m.ng):
            for _ in range(nl // m.ng): h = m.blocks[g](h); o.append(h.mean(dim=1))
        st = torch.stack(o, dim=1)

        # Baseline (same for all noise levels)
        xn_b = F.normalize(st.float(), dim=-1)
        sim_b = xn_b @ xn_b.transpose(-2, -1)
        msk = torch.triu(torch.ones(nl, nl, device=sim_b.device), diagonal=1)
        npairs = nl * (nl - 1) / 2
        bd_val = (1.0 - (sim_b * msk.unsqueeze(0)).sum(dim=(1,2)) / npairs).cpu().numpy()

        for sigma in noise_levels:
            sn = torch.randn(1, dm, device="cuda").repeat(nl, 1) * sigma
            cn = torch.randn(nl, dm, device="cuda") * sigma

            xn_s = F.normalize((st + sn.unsqueeze(0)).float(), dim=-1)
            sim_s = xn_s @ xn_s.transpose(-2, -1)
            sd_val = (1.0 - (sim_s * msk.unsqueeze(0)).sum(dim=(1,2)) / npairs).cpu().numpy()

            xn_c = F.normalize((st + cn.unsqueeze(0)).float(), dim=-1)
            sim_c = xn_c @ xn_c.transpose(-2, -1)
            cd_val = (1.0 - (sim_c * msk.unsqueeze(0)).sum(dim=(1,2)) / npairs).cpu().numpy()

            results[f"sigma_{sigma}"]["bd"].extend(bd_val)
            results[f"sigma_{sigma}"]["sd"].extend(sd_val)
            results[f"sigma_{sigma}"]["cd"].extend(cd_val)

    output = {}
    for sigma in noise_levels:
        key = f"sigma_{sigma}"
        ba = np.array(results[key]["bd"]); sa = np.array(results[key]["sd"]); ca = np.array(results[key]["cd"])
        diff = ca - sa  # d_diff = control_dissim - shared_dissim
        output[key] = {
            "raw_dd": float(np.mean(diff)),
            "std_dd": float(np.mean(diff) / max(np.std(diff, ddof=1), 1e-10)),
            "baseline_dissim": float(np.mean(ba)),
            "shared_dissim": float(np.mean(sa)),
            "control_dissim": float(np.mean(ca)),
        }
    return output


# Main
DM, NH, NL = 768, 12, 48
NOISE_LEVELS = [0.10, 0.25, 0.50]

# All valid n_groups
VALID_NG = sorted([ng for ng in [1,2,3,4,6,8,12,16,24,48] if NL % ng == 0])
print(f"RUN V5: {len(VALID_NG)} configs (nl={NL}), d={DM}, noise∈{NOISE_LEVELS}")
print(f"Configs: {VALID_NG}")

# Param matching: use ng=4, ffn=2048 as reference
ref = M(VS, DM, NH, NL, 4, 2048, 128)
TGT = sum(p.numel() for p in ref.parameters())
del ref
print(f"Target params={TGT/1e6:.1f}M (ng=4, ffn=2048)")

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
    CONFIGS.append((ng, ff, ap / TGT))

for ng, ff, ratio in CONFIGS:
    print(f"  ng={ng:2d} ff={ff:5d} ratio={ratio:.3f}")
rats = [c[2] for c in CONFIGS]
print(f"Ratio range: [{min(rats):.3f}, {max(rats):.3f}]")

tl = DataLoader(CDS(t1), batch_size=8, shuffle=True, collate_fn=coll)
vl = DataLoader(CDS(t2), batch_size=8, shuffle=False, collate_fn=coll)
ctr = CLS(t1[:500000]); cvl = CLS(t2[:100000])
results = []

for ng, ff, ratio in CONFIGS:
    t0 = time.time()
    m = M(VS, DM, NH, NL, ng, ff, 128)
    ap = sum(p.numel() for p in m.parameters())

    # 1. Pretrain
    m, ppl = ptrain(m, tl, vl, steps=500)

    # 2. Multi-noise d_diff
    dd_results = mdd_multi(m, vl, nb=12, noise_levels=NOISE_LEVELS)

    # 3. Downstream
    acc = ftrain(m, ctr, cvl, ep=5)

    dt = time.time() - t0
    torch.cuda.empty_cache()

    entry = {
        "ng": ng, "ff": ff, "n_params": ap, "ratio": round(ratio, 3),
        "ppl": round(ppl, 4), "cls_acc": acc, "min": round(dt/60, 1),
        "dd": dd_results
    }
    results.append(entry)

    # Print summary
    dd_strs = []
    for sigma in NOISE_LEVELS:
        d = dd_results[f"sigma_{sigma}"]
        dd_strs.append(f"σ={sigma:.2f}:dd={d['raw_dd']:+.6f}/std={d['std_dd']:+.1f}")
    print(f"  ng={ng:2d} ppl={ppl:.3f} acc={acc:.3f} | {' | '.join(dd_strs)} | {dt/60:.1f}m", flush=True)

    del m; torch.cuda.empty_cache()

# Report
print(f"\n{'='*80}")
print(f"RESULTS ({len(results)} configs, noise∈{NOISE_LEVELS})")
print(f"{'='*80}")

for sigma in NOISE_LEVELS:
    print(f"\n--- σ={sigma:.2f} ---")
    print(f"{'ng':<5s} {'raw_dd':>12s} {'std_dd':>8s} {'PPL':>8s} {'ACC':>8s} {'ratio':>8s}")
    raws, stds, ppls, accs = [], [], [], []
    for r in results:
        d = r["dd"][f"sigma_{sigma}"]
        print(f"{r['ng']:<5d} {d['raw_dd']:>+12.6f} {d['std_dd']:>+8.1f} {r['ppl']:>8.4f} {r['cls_acc']:>8.4f} {r['ratio']:>8.3f}")
        raws.append(d['raw_dd']); stds.append(d['std_dd'])
        ppls.append(r['ppl']); accs.append(r['cls_acc'])

    for name, vals in [("raw_dd", np.array(raws)), ("std_dd", np.array(stds))]:
        for tname, tvals in [("PPL", np.array(ppls)), ("ACC", np.array(accs))]:
            if np.std(vals) > 1e-10 and np.std(tvals) > 1e-10:
                rho, p = stats.spearmanr(vals, tvals)
                sig = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""
                print(f"  {name} vs {tname}: ρ={rho:.3f} p={p:.4f} {sig}")

with open("/root/results/run_v5.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved to /root/results/run_v5.json. {len(results)} configs, {len(NOISE_LEVELS)} noise levels.")
