"""PWCCA vs SharedNoise: Empirical comparison on layer sharing detection.
Tests whether PWCCA (observational, weighted CCA) can detect block boundaries
like SharedNoise can. Prediction: PWCCA, like CKA, cannot detect boundaries."""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, json, os
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

os.environ["HF_HUB_OFFLINE"] = "1"
DEVICE = torch.device("cuda"); os.makedirs("/root/results", exist_ok=True)

tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2", local_files_only=True)
tokenizer.pad_token = tokenizer.eos_token; VS = tokenizer.vocab_size
with open("/root/rivermind-data/wikitext/train.txt") as f: raw_text = f.read()
tokens = tokenizer.encode(raw_text[:5000000])
sl = 128; samples = []
for i in range(0, len(tokens) - sl - 1, sl):
    samples.append((torch.tensor(tokens[i:i + sl], dtype=torch.long),
                    torch.tensor(tokens[i + 1:i + sl + 1], dtype=torch.long)))
split = int(0.8 * len(samples)); td = samples[:split]; vd = samples[split:]


def coll(batch):
    xs, ys = zip(*batch); mx = max(len(x) for x in xs)
    px = torch.zeros(len(xs), mx, dtype=torch.long); py = torch.zeros(len(ys), mx, dtype=torch.long)
    for i, (x, y) in enumerate(zip(xs, ys)): px[i, :len(x)] = x; py[i, :len(y)] = y
    return px, py


tl = DataLoader(td, batch_size=16, shuffle=True, collate_fn=coll)
vl = DataLoader(vd, batch_size=16, shuffle=False, collate_fn=coll)
print(f"BPE: {len(td)} train, {len(vd)} val")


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
        lpb = nl // ng; blks = [Block(dm, nh, ff) for _ in range(nl)]
        for g in range(ng):
            base = blks[g * lpb]
            for i in range(1, lpb): blks[g * lpb + i] = base
        self.blocks = nn.ModuleList(blks)
        self.ln_f = nn.LayerNorm(dm); self.head = nn.Linear(dm, vs)

    def forward(self, x):
        B, S = x.shape; S = min(S, 128); x = x[:, :S]
        h = self.embed(x) + self.pos(torch.arange(S, device=x.device).unsqueeze(0))
        for blk in self.blocks: h = blk(h)
        return self.head(self.ln_f(h))


def train_model(m, tl, vl, steps=5000, lr=1e-3):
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
def pwcca_pairwise(X, Y):
    """Projection-Weighted CCA between two matrices (n, d1) and (n, d2)."""
    Xf = X.float(); Yf = Y.float()
    Xc = Xf - Xf.mean(0, keepdim=True); Yc = Yf - Yf.mean(0, keepdim=True)
    try:
        Ux, Sx, Vx = torch.svd_lowrank(Xc, q=min(50, min(Xc.shape)))
        Uy, Sy, Vy = torch.svd_lowrank(Yc, q=min(50, min(Yc.shape)))
    except:
        return 0.0
    min_dim = min(Ux.shape[1], Uy.shape[1])
    Ux_r = Ux[:, :min_dim]; Uy_r = Uy[:, :min_dim]
    _, S, _ = torch.svd(torch.mm(Ux_r.T, Uy_r))
    S = torch.clamp(S, 0, 1)
    weights = Sx[:min_dim] / (Sx[:min_dim].sum() + 1e-10)
    return float((weights * S).sum().cpu())


@torch.no_grad()
def diagnose_all(model, vl, nb=8, sigma=2.0):
    """Per-layer SN, CKA, and PWCCA. Returns adjacent-pair values for all 3."""
    model.to(DEVICE); model.eval(); nl = len(model.blocks); dm = model.dm
    adj_sn = [[] for _ in range(nl - 1)]
    adj_cka = [[] for _ in range(nl - 1)]
    adj_pwcca = [[] for _ in range(nl - 1)]
    count = 0

    for x, _ in vl:
        if count >= nb: break
        x = x.to(DEVICE); S = min(x.shape[1], 128); x = x[:, :S]
        h0 = model.embed(x) + model.pos(torch.arange(S, device=DEVICE).unsqueeze(0))
        B = x.shape[0]

        # Clean forward
        h_c = h0.clone(); reps_c = []
        for blk in model.blocks: h_c = blk(h_c); reps_c.append(h_c.reshape(B, -1))
        st_c = torch.stack(reps_c, dim=1)

        for l in range(nl - 1):
            adj_cka[l].append(float(F.cosine_similarity(
                st_c[:, l, :].float(), st_c[:, l + 1, :].float(), dim=-1).mean().cpu()))
            adj_pwcca[l].append(pwcca_pairwise(st_c[:, l, :], st_c[:, l + 1, :]))

        # Weight-level SN
        orig_w = [{n: p.data.clone() for n, p in blk.named_parameters()} for blk in model.blocks]
        g_s = torch.Generator(device=DEVICE).manual_seed(42)
        for blk in model.blocks:
            for n, p in blk.named_parameters():
                p.data.add_(torch.randn_like(p, generator=g_s) * sigma)
        h_s = h0.clone(); reps_s = []
        for blk in model.blocks: h_s = blk(h_s); reps_s.append(h_s.reshape(B, -1))
        for bi, blk in enumerate(model.blocks):
            for n, p in blk.named_parameters(): p.data.copy_(orig_w[bi][n])

        for bi, blk in enumerate(model.blocks):
            g_c = torch.Generator(device=DEVICE).manual_seed(42 + bi * 1000)
            for n, p in blk.named_parameters():
                p.data.add_(torch.randn_like(p, generator=g_c) * sigma)
        h_ct = h0.clone(); reps_ct = []
        for blk in model.blocks: h_ct = blk(h_ct); reps_ct.append(h_ct.reshape(B, -1))
        for bi, blk in enumerate(model.blocks):
            for n, p in blk.named_parameters(): p.data.copy_(orig_w[bi][n])

        for l in range(nl - 1):
            cos_s = float(F.cosine_similarity(reps_s[l].float(), reps_s[l + 1].float(), dim=-1).mean().cpu())
            cos_c = float(F.cosine_similarity(reps_ct[l].float(), reps_ct[l + 1].float(), dim=-1).mean().cpu())
            adj_sn[l].append(cos_c - cos_s)
        count += 1

    adj_sn_mean = [np.mean(v) for v in adj_sn]
    adj_cka_mean = [np.mean(v) for v in adj_cka]
    adj_pwcca_mean = [np.mean(v) for v in adj_pwcca]
    return adj_sn_mean, adj_cka_mean, adj_pwcca_mean


# Run
DM, NH, NL, FF = 768, 12, 12, 3072
SEEDS = [42, 123, 456]

print(f"PWCCA COMPARISON: d={DM} L={NL} ng=3, {len(SEEDS)} seeds")
all_results = {}

for seed in SEEDS:
    torch.manual_seed(seed); np.random.seed(seed)
    m = Model(VS, DM, NH, NL, 3, FF)
    ppl = np.exp(train_model(m, tl, vl, steps=5000))
    sn, cka, pwcca = diagnose_all(m, vl, nb=8, sigma=2.0)
    del m; torch.cuda.empty_cache()

    boundaries = [3, 7]
    non_bound = [i for i in range(len(sn)) if i not in boundaries]
    sn_b = np.mean([sn[i] for i in boundaries]); sn_nb = np.mean([sn[i] for i in non_bound])
    cka_b = np.mean([cka[i] for i in boundaries]); cka_nb = np.mean([cka[i] for i in non_bound])
    pwcca_b = np.mean([pwcca[i] for i in boundaries]); pwcca_nb = np.mean([pwcca[i] for i in non_bound])

    sn_drop = abs(sn_b - sn_nb)
    cka_drop = abs(cka_b - cka_nb)
    pwcca_drop = abs(pwcca_b - pwcca_nb)

    print(f"\nSeed {seed}: PPL={ppl:.2f}")
    print(f"  Adjacent SN:    {[f'{x:+.3f}' for x in sn]}")
    print(f"  Adjacent CKA:   {[f'{x:.3f}' for x in cka]}")
    print(f"  Adjacent PWCCA: {[f'{x:.3f}' for x in pwcca]}")
    print(f"  Boundary drop: SN={sn_drop:.4f} CKA={cka_drop:.4f} PWCCA={pwcca_drop:.4f}")
    print(f"  SN > CKA: {sn_drop > cka_drop} | SN > PWCCA: {sn_drop > pwcca_drop}")

    all_results[seed] = {"sn": sn, "cka": cka, "pwcca": pwcca,
                         "sn_drop": float(sn_drop), "cka_drop": float(cka_drop),
                         "pwcca_drop": float(pwcca_drop)}

print(f"\n=== SUMMARY ===")
for method, key in [("SN", "sn_drop"), ("CKA", "cka_drop"), ("PWCCA", "pwcca_drop")]:
    vals = [all_results[s][key] for s in SEEDS]
    print(f"  {method} boundary drop: {np.mean(vals):.4f} ± {np.std(vals):.4f}")

sn_d = [all_results[s]["sn_drop"] for s in SEEDS]
pw_d = [all_results[s]["pwcca_drop"] for s in SEEDS]
from scipy import stats
t, p = stats.ttest_rel(sn_d, pw_d)
print(f"  SN > PWCCA: t={t:.2f} p={p:.4f}")

with open("/root/results/pwcca_comparison.json", "w") as f: json.dump(all_results, f, indent=2)
print(f"Saved.")
