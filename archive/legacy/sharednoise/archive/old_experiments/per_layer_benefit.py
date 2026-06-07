"""PER-LAYER BENEFIT: Test which diagnostic predicts unshare benefit.
No overall repair gap needed. For each layer:
1. Unshare JUST that layer (give it independent params)
2. Fine-tune and measure PPL change
3. Rank layers by actual benefit (ground truth)
4. Compare: SN ranking vs CKA ranking correlation with ground truth
5. SN should have HIGHER correlation if it's capturing causal coupling

Uses BPE + more data to prevent memorization.
"""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, json, os
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer
from scipy import stats

os.environ["HF_HUB_OFFLINE"] = "1"
DEVICE = torch.device("cuda"); os.makedirs("/root/results", exist_ok=True)

tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2", local_files_only=True)
tokenizer.pad_token = tokenizer.eos_token; VS = tokenizer.vocab_size
with open("/root/rivermind-data/wikitext/train.txt") as f:
    raw_text = f.read()
tokens = tokenizer.encode(raw_text[:20000000])  # 20M chars → more data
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
print(f"BPE data: {len(td)} train, {len(vd)} val, vocab={VS}")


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
def diagnose(model, vl, nb=8, sigma=2.0):
    model.to(DEVICE); model.eval(); nl = len(model.blocks); dm = model.dm
    per_layer_dd = np.zeros(nl); per_layer_cka = np.zeros(nl); count = 0
    for x, _ in vl:
        if count >= nb: break
        x = x.to(DEVICE); S = min(x.shape[1], 128); x = x[:, :S]
        h0 = model.embed(x) + model.pos(torch.arange(S, device=DEVICE).unsqueeze(0))

        # Clean
        h_c = h0.clone(); reps_c = []
        for blk in model.blocks: h_c = blk(h_c); reps_c.append(h_c.mean(dim=1))
        st_c = torch.stack(reps_c, dim=1)

        # CKA per layer: mean cos_sim with other layers
        xn = F.normalize(st_c.float(), dim=-1)
        for l in range(nl):
            others = [float((xn[:, l, :] * xn[:, j, :]).sum(-1).mean().cpu()) for j in range(nl) if j != l]
            per_layer_cka[l] += np.mean(others)

        # SN per layer: weight-level perturbation
        orig_w = [{n: p.data.clone() for n, p in blk.named_parameters()} for blk in model.blocks]

        # Shared
        g_s = torch.Generator(device=DEVICE).manual_seed(42)
        for blk in model.blocks:
            for n, p in blk.named_parameters():
                p.data.add_(torch.randn_like(p, generator=g_s) * sigma)
        h_s = h0.clone(); reps_s = []
        for blk in model.blocks: h_s = blk(h_s); reps_s.append(h_s.mean(dim=1))
        for bi, blk in enumerate(model.blocks):
            for n, p in blk.named_parameters(): p.data.copy_(orig_w[bi][n])

        # Control
        for bi, blk in enumerate(model.blocks):
            g_c = torch.Generator(device=DEVICE).manual_seed(42 + bi * 1000)
            for n, p in blk.named_parameters():
                p.data.add_(torch.randn_like(p, generator=g_c) * sigma)
        h_ct = h0.clone(); reps_ct = []
        for blk in model.blocks: h_ct = blk(h_ct); reps_ct.append(h_ct.mean(dim=1))
        for bi, blk in enumerate(model.blocks):
            for n, p in blk.named_parameters(): p.data.copy_(orig_w[bi][n])

        s_st = torch.stack(reps_s, dim=1); ct_st = torch.stack(reps_ct, dim=1)
        xn_s = F.normalize(s_st.float(), dim=-1); xn_ct = F.normalize(ct_st.float(), dim=-1)
        sim_s = xn_s @ xn_s.transpose(-2, -1); sim_ct = xn_ct @ xn_ct.transpose(-2, -1)
        eye = torch.eye(nl, device=DEVICE)
        for l in range(nl):
            mask = 1.0 - eye[l]
            per_layer_dd[l] += float(((sim_ct[:, l, :] - sim_s[:, l, :]) * mask).sum() / max(mask.sum(), 1))
        count += 1
    return per_layer_dd / max(count, 1), per_layer_cka / max(count, 1)


def measure_per_layer_benefit(base_model, tl, vl):
    """For each layer, unshare it, fine-tune, measure PPL change. Returns ground truth ranking."""
    nl = len(base_model.blocks)
    benefits = np.zeros(nl)
    base_loss = train_model(base_model, tl, vl, steps=0)  # Evaluate without training
    base_ppl = np.exp(base_loss)

    for l in range(nl):
        m = Model(VS, base_model.dm, base_model.nh, nl, 1, base_model.blocks[0].mlp[0].out_features)
        m.load_state_dict({k: v.clone() for k, v in base_model.state_dict().items()})
        m.to(DEVICE)
        # Unshare just layer l
        nb = Block(m.dm, m.nh, m.blocks[l].mlp[0].out_features).to(DEVICE)
        nb.load_state_dict({k: v.clone() for k, v in m.blocks[l].state_dict().items()})
        new_blocks = list(m.blocks)
        new_blocks[l] = nb
        m.blocks = nn.ModuleList(new_blocks)
        r_loss = train_model(m, tl, vl, steps=1000, lr=5e-4)
        r_ppl = np.exp(r_loss)
        benefits[l] = base_ppl - r_ppl
        del m; torch.cuda.empty_cache()
    return benefits


# ============================================================
DM, NH, NL, FF = 384, 8, 12, 1536
SEEDS = [42, 123, 456]
NG = 3  # 4 layers/block
SIGMA = 2.0

print(f"PER-LAYER BENEFIT: d={DM} L={NL} ng={NG}, BPE 20M chars, {len(SEEDS)} seeds")

all_results = []
for seed in SEEDS:
    print(f"\nSeed {seed}")
    torch.manual_seed(seed); np.random.seed(seed)
    base = Model(VS, DM, NH, NL, NG, FF)
    base_loss = train_model(base, tl, vl, steps=5000)
    base_ppl = np.exp(base_loss)
    print(f"  Base PPL={base_ppl:.2f}")

    # Full independent comparison
    torch.manual_seed(seed); np.random.seed(seed)
    full = Model(VS, DM, NH, NL, NL, FF)
    full_loss = train_model(full, tl, vl, steps=5000)
    full_ppl = np.exp(full_loss)
    gap = base_ppl - full_ppl
    print(f"  Full PPL={full_ppl:.2f} gap={gap:+.2f}")
    del full; torch.cuda.empty_cache()

    # Diagnose
    base.to(DEVICE)
    sn_scores, cka_scores = diagnose(base, vl, nb=8, sigma=SIGMA)
    sn_rank = np.argsort(sn_scores)[::-1]
    cka_rank = np.argsort(cka_scores)[::-1]

    # Measure per-layer benefit (ground truth)
    print(f"  Measuring per-layer unshare benefit...")
    benefits = measure_per_layer_benefit(base, tl, vl)
    benefit_rank = np.argsort(benefits)[::-1]

    # Correlation
    rho_sn, p_sn = stats.spearmanr(benefits, sn_scores)
    rho_cka, p_cka = stats.spearmanr(benefits, cka_scores)

    print(f"  ρ(SN, benefit)={rho_sn:.3f} p={p_sn:.4f}")
    print(f"  ρ(CKA, benefit)={rho_cka:.3f} p={p_cka:.4f}")
    print(f"  SN better: {abs(rho_sn) > abs(rho_cka)}")

    all_results.append({
        "seed": seed, "base_ppl": float(base_ppl), "full_ppl": float(full_ppl),
        "gap": float(gap), "benefits": benefits.tolist(),
        "sn_scores": sn_scores.tolist(), "cka_scores": cka_scores.tolist(),
        "sn_rank": [int(x) for x in sn_rank], "cka_rank": [int(x) for x in cka_rank],
        "benefit_rank": [int(x) for x in benefit_rank],
        "rho_sn": float(rho_sn), "rho_cka": float(rho_cka),
        "p_sn": float(p_sn), "p_cka": float(p_cka),
    })
    del base; torch.cuda.empty_cache()

# Summary
print(f"\n=== SUMMARY ===")
rho_sns = [r["rho_sn"] for r in all_results]
rho_ckas = [r["rho_cka"] for r in all_results]
print(f"ρ(SN, benefit): {np.mean(rho_sns):.3f} ± {np.std(rho_sns):.3f}")
print(f"ρ(CKA, benefit): {np.mean(rho_ckas):.3f} ± {np.std(rho_ckas):.3f}")
sn_better = sum(1 for r in all_results if abs(r["rho_sn"]) > abs(r["rho_cka"]))
print(f"SN better in {sn_better}/{len(all_results)} seeds")

with open("/root/results/per_layer_benefit.json", "w") as f:
    json.dump(all_results, f, indent=2)
print(f"Saved.")
