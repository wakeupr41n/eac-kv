"""REPAIR V5: ALBERT-extreme sharing with character-level data.
Key: ng=1 (1 block for ALL layers → ALBERT pattern → guaranteed repair gap).
d=512, nl=12, character-level, 5M training chars.
"""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, json, os
from torch.utils.data import DataLoader, Dataset
from scipy import stats

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
DEVICE = torch.device("cuda"); os.makedirs("/root/results", exist_ok=True)

with open("/root/rivermind-data/wikitext/train.txt") as f:
    text = f.read()
chars = sorted(list(set(text)))
vocab = {c: i + 1 for i, c in enumerate(chars)}; vocab["<unk>"] = 0
VS = len(vocab); t1 = text[:5000000]; t2 = text[5000000:5500000]


class CDS(Dataset):
    def __init__(self, t, sl=128): self.t = t; self.sl = sl; self.n = len(t) // sl

    def __len__(self): return self.n

    def __getitem__(self, i):
        c = self.t[i * self.sl:(i + 1) * self.sl + 1]
        return torch.tensor([vocab.get(x, 0) for x in c[:-1]], dtype=torch.long), torch.tensor(
            [vocab.get(x, 0) for x in c[1:]], dtype=torch.long)


def coll(batch):
    xs, ys = zip(*batch); mx = max(len(x) for x in xs)
    px = torch.zeros(len(xs), mx, dtype=torch.long); py = torch.zeros(len(ys), mx, dtype=torch.long)
    for i, (x, y) in enumerate(zip(xs, ys)): px[i, :len(x)] = x; py[i, :len(y)] = y
    return px, py


tl = DataLoader(CDS(t1), batch_size=16, shuffle=True, collate_fn=coll)
vl = DataLoader(CDS(t2), batch_size=16, shuffle=False, collate_fn=coll)
print(f"Char vocab={VS}, train={len(tl)}batches, val={len(vl)}batches")


class Block(nn.Module):
    def __init__(self, dm, nh, ff):
        super().__init__()
        self.attn = nn.MultiheadAttention(dm, nh, batch_first=True)
        self.ln1 = nn.LayerNorm(dm); self.ln2 = nn.LayerNorm(dm)
        self.mlp = nn.Sequential(nn.Linear(dm, ff), nn.GELU(), nn.Linear(ff, dm))

    def forward(self, x):
        a, _ = self.attn(self.ln1(x), self.ln1(x), self.ln1(x))
        return x + a + self.mlp(self.ln2(x + a))


class Model(nn.Module):
    def __init__(self, vs, dm, nh, nl, ng, ff):
        super().__init__()
        self.dm = dm; self.nh = nh; self.nl = nl
        self.embed = nn.Embedding(vs, dm); self.pos = nn.Embedding(128, dm)
        lpb = nl // ng
        blks = []
        for g in range(ng):
            b = Block(dm, nh, ff)
            blks.extend([b] * lpb)
        self.blocks = nn.ModuleList(blks)
        self.ln_f = nn.LayerNorm(dm); self.head = nn.Linear(dm, vs)

    def forward(self, x):
        B, S = x.shape; S = min(S, 128); x = x[:, :S]
        h = self.embed(x) + self.pos(torch.arange(S, device=x.device).unsqueeze(0))
        for blk in self.blocks: h = blk(h)
        return self.head(self.ln_f(h))


def train_model(m, tl, vl, steps, lr=1e-3):
    m.to(DEVICE); opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.1)
    it = iter(tl); best_v = float("inf"); bs = None; vs_out = m.head.out_features
    for step in range(steps + 1):
        m.train()
        try: x, y = next(it)
        except StopIteration: it = iter(tl); x, y = next(it)
        x, y = x.to(DEVICE), y.to(DEVICE)
        loss = F.cross_entropy(m(x).reshape(-1, vs_out), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 500 == 0 and step > 0:
            m.eval(); tl2, tt = 0.0, 0
            with torch.no_grad():
                for xv, yv in vl:
                    xv, yv = xv.to(DEVICE), yv.to(DEVICE)
                    lo = m(xv); tl2 += F.cross_entropy(lo.reshape(-1, vs_out), yv.reshape(-1)).item() * yv.numel()
                    tt += yv.numel()
            if tl2 / tt < best_v: best_v = tl2 / tt; bs = {k: v.clone() for k, v in m.state_dict().items()}
    if bs: m.load_state_dict(bs)
    return best_v


@torch.no_grad()
def diagnose_sn(model, vl, sigma=2.0, nb=8):
    model.to(DEVICE); model.eval(); nl = len(model.blocks); dm = model.dm
    per_layer_dd = np.zeros(nl); count = 0
    for x, _ in vl:
        if count >= nb: break
        x = x.to(DEVICE); S = min(x.shape[1], 128); x = x[:, :S]
        h = model.embed(x) + model.pos(torch.arange(S, device=DEVICE).unsqueeze(0))
        orig_w = [{n: p.data.clone() for n, p in blk.named_parameters()} for blk in model.blocks]
        g_s = torch.Generator(device=DEVICE).manual_seed(42)
        for blk in model.blocks:
            for n, p in blk.named_parameters():
                p.data.add_(torch.randn_like(p, generator=g_s) * sigma)
        h_s = h.clone(); s_reps = []; [s_reps.append((h_s := blk(h_s)).mean(dim=1)) for blk in model.blocks]
        for bi, blk in enumerate(model.blocks):
            for n, p in blk.named_parameters(): p.data.copy_(orig_w[bi][n])
        for bi, blk in enumerate(model.blocks):
            g_c = torch.Generator(device=DEVICE).manual_seed(42 + bi * 1000)
            for n, p in blk.named_parameters():
                p.data.add_(torch.randn_like(p, generator=g_c) * sigma)
        h_c = h.clone(); c_reps = []; [c_reps.append((h_c := blk(h_c)).mean(dim=1)) for blk in model.blocks]
        for bi, blk in enumerate(model.blocks):
            for n, p in blk.named_parameters(): p.data.copy_(orig_w[bi][n])
        s_st = torch.stack(s_reps, dim=1); c_st = torch.stack(c_reps, dim=1)
        xn_s = F.normalize(s_st.float(), dim=-1); xn_c = F.normalize(c_st.float(), dim=-1)
        sim_s = xn_s @ xn_s.transpose(-2, -1); sim_c = xn_c @ xn_c.transpose(-2, -1)
        eye = torch.eye(nl, device=DEVICE)
        for l in range(nl):
            mask = 1.0 - eye[l]
            per_layer_dd[l] += float(((sim_c[:, l, :] - sim_s[:, l, :]) * mask).sum() / max(mask.sum(), 1))
        count += 1
    return per_layer_dd / count if count > 0 else per_layer_dd


@torch.no_grad()
def diagnose_cka(model, vl, nb=12):
    model.to(DEVICE); model.eval(); nl = len(model.blocks); all_reps = []
    for x, _ in vl:
        if len(all_reps) >= nb: break
        x = x.to(DEVICE); S = min(x.shape[1], 128); x = x[:, :S]
        h = model.embed(x) + model.pos(torch.arange(S, device=DEVICE).unsqueeze(0))
        reps = []; [reps.append((h := blk(h)).mean(dim=1)) for blk in model.blocks]
        all_reps.append(torch.stack(reps, dim=1))
    lst = torch.cat(all_reps, dim=0)
    per_layer_cka = np.zeros(nl)
    for l in range(nl):
        ckas = []
        for j in range(nl):
            if l == j: continue
            a = F.normalize(lst[:, l, :].float(), dim=-1); b = F.normalize(lst[:, j, :].float(), dim=-1)
            ckas.append(float((a * b).sum(-1).mean().cpu()))
        per_layer_cka[l] = np.mean(ckas)
    return per_layer_cka


def unshare_layers(model, layer_indices):
    nl = len(model.blocks)
    new_blocks = [Block(model.dm, model.nh, model.blocks[l].mlp[0].out_features).to(DEVICE) if l in layer_indices
                  else model.blocks[l] for l in range(nl)]
    for l in layer_indices:
        new_blocks[l].load_state_dict({k: v.clone() for k, v in model.blocks[l].state_dict().items()})
    model.blocks = nn.ModuleList(new_blocks)
    return model


DM, NH, NL, FF = 256, 8, 12, 1024
SEEDS = [42, 123, 456]; K_VALUES = [2, 4, 8]; NG = 1; SIGMA = 2.0

print(f"REPAIR V5: ALBERT (ng=1), d={DM} L={NL}, char-level, {len(SEEDS)} seeds")
all_results = []

for seed in SEEDS:
    print(f"\nSeed {seed}")
    torch.manual_seed(seed); np.random.seed(seed)
    base = Model(VS, DM, NH, NL, NG, FF)
    base_loss = train_model(base, tl, vl, steps=5000)
    base_ppl = np.exp(base_loss)
    print(f"  Base(ng=1): PPL={base_ppl:.2f}")

    torch.manual_seed(seed); np.random.seed(seed)
    full = Model(VS, DM, NH, NL, NL, FF)
    full_loss = train_model(full, tl, vl, steps=5000)
    full_ppl = np.exp(full_loss)
    gap = base_ppl - full_ppl
    print(f"  Full(ng=12): PPL={full_ppl:.2f} gap={gap:+.2f}")
    del full; torch.cuda.empty_cache()

    base.to(DEVICE)
    sn_scores = diagnose_sn(base, vl, sigma=SIGMA); base.to(DEVICE)
    cka_scores = diagnose_cka(base, vl); base.to(DEVICE)
    sn_rank = sorted(range(NL), key=lambda l: sn_scores[l], reverse=True)
    cka_rank = sorted(range(NL), key=lambda l: cka_scores[l], reverse=True)
    print(f"  SN top-4: {sn_rank[:4]} CKA top-4: {cka_rank[:4]} overlap={len(set(sn_rank[:4])&set(cka_rank[:4]))}/4")

    sd = {"seed": seed, "base_ppl": float(base_ppl), "full_ppl": float(full_ppl),
          "gap": float(gap), "sn_rank": [int(x) for x in sn_rank],
          "cka_rank": [int(x) for x in cka_rank], "repairs": []}

    for K in K_VALUES:
        for method in ["sn", "cka", "random"]:
            layers = sn_rank[:K] if method == "sn" else (cka_rank[:K] if method == "cka" else list(
                np.random.RandomState(seed * 100 + K).choice(NL, K, replace=False)))
            repair = Model(VS, DM, NH, NL, NG, FF)
            repair.load_state_dict({k: v.clone() for k, v in base.state_dict().items()})
            repair.to(DEVICE); repair = unshare_layers(repair, layers)
            r_loss = train_model(repair, tl, vl, steps=2000, lr=1e-3)
            r_ppl = np.exp(r_loss); delta = base_ppl - r_ppl
            print(f"    [{method}] K={K}: PPL={r_ppl:.2f} Δ={delta:+.2f}")
            sd["repairs"].append({"method": method, "K": K, "ppl": float(r_ppl), "delta": float(delta)})
            del repair; torch.cuda.empty_cache()
    all_results.append(sd); del base; torch.cuda.empty_cache()

print(f"\n=== RESULTS ===")
for K in K_VALUES:
    print(f"\nK={K}:")
    for m in ["sn", "cka", "random"]:
        ds = [r["delta"] for rd in all_results for r in rd["repairs"] if r["method"] == m and r["K"] == K]
        if ds: print(f"  {m}: Δ={np.mean(ds):+.2f}±{np.std(ds):.2f}")

print(f"\nSN vs CKA:")
for K in K_VALUES:
    sn_d = [r["delta"] for rd in all_results for r in rd["repairs"] if r["method"] == "sn" and r["K"] == K]
    ck_d = [r["delta"] for rd in all_results for r in rd["repairs"] if r["method"] == "cka" and r["K"] == K]
    if len(sn_d) >= 2:
        t, p = stats.ttest_rel(sn_d, ck_d); wins = np.mean(sn_d) > np.mean(ck_d)
        print(f"  K={K}: SN={np.mean(sn_d):+.2f} CKA={np.mean(ck_d):+.2f} wins={wins} p={p:.4f}")

with open("/root/results/repair_v5.json", "w") as f: json.dump(all_results, f, indent=2)
print(f"Saved.")
