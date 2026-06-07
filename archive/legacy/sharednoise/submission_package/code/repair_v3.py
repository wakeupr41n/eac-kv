"""REPAIR V3: Properly scaled experiment.
Fixes:
1. d=256, nl=8 → 4.5M params (can't memorize 10M chars)
2. BPE tokenization, 10M chars training data
3. Base PPL should be > 3.0 (not memorized)
4. ng=2 (extreme sharing) → repair gap should be positive
5. All values are TRUE PPL = exp(loss)
"""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, json, os
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer
from scipy import stats

os.environ["HF_HUB_OFFLINE"] = "1"
DEVICE = "cuda"; os.makedirs("/root/results", exist_ok=True)

# BPE tokenization, MORE data
tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2", local_files_only=True)
tokenizer.pad_token = tokenizer.eos_token
VS = tokenizer.vocab_size

with open("/root/rivermind-data/wikitext/train.txt") as f:
    raw_text = f.read()
# Use 10M chars for BPE → ~80k tokens → ~600 samples at seq_len=128
tokens = tokenizer.encode(raw_text[:10000000])
sl = 128; samples = []
for i in range(0, len(tokens) - sl - 1, sl):
    samples.append((torch.tensor(tokens[i:i + sl], dtype=torch.long),
                    torch.tensor(tokens[i + 1:i + sl + 1], dtype=torch.long)))
split = int(0.8 * len(samples))
train_data = samples[:split]; val_data = samples[split:]
print(f"BPE data: {len(train_data)} train, {len(val_data)} val, vocab={VS}")


def coll(batch):
    xs, ys = zip(*batch); mx = max(len(x) for x in xs)
    px = torch.zeros(len(xs), mx, dtype=torch.long); py = torch.zeros(len(ys), mx, dtype=torch.long)
    for i, (x, y) in enumerate(zip(xs, ys)): px[i, :len(x)] = x; py[i, :len(y)] = y
    return px, py


tl = DataLoader(train_data, batch_size=16, shuffle=True, collate_fn=coll)
vl = DataLoader(val_data, batch_size=16, shuffle=False, collate_fn=coll)


class Block(nn.Module):
    def __init__(self, dm, nh, ff):
        super().__init__()
        self.attn = nn.MultiheadAttention(dm, nh, batch_first=True)
        self.ln1 = nn.LayerNorm(dm); self.ln2 = nn.LayerNorm(dm)
        self.mlp = nn.Sequential(nn.Linear(dm, ff), nn.GELU(), nn.Linear(ff, dm))

    def forward(self, x):
        a, _ = self.attn(self.ln1(x), self.ln1(x), self.ln1(x))
        return x + a + self.mlp(self.ln2(x + a))


class LayerSharedModel(nn.Module):
    def __init__(self, vs, dm, nh, nl, ng, ff):
        super().__init__()
        self.dm = dm; self.nh = nh; self.nl = nl
        lpb = nl // ng
        self.embed = nn.Embedding(vs, dm); self.pos = nn.Embedding(128, dm)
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
    m = m.cuda(); opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.1)
    it = iter(tl); best_v = float("inf"); bs = None; vs_out = m.head.out_features
    for step in range(steps + 1):
        m.train()
        try: x, y = next(it)
        except StopIteration: it = iter(tl); x, y = next(it)
        x, y = x.cuda(), y.cuda()
        loss = F.cross_entropy(m(x).reshape(-1, vs_out), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 500 == 0 and step > 0:
            m.eval(); tl2, tt = 0.0, 0
            with torch.no_grad():
                for xv, yv in vl: xv, yv = xv.cuda(), yv.cuda()
                lo = m(xv); tl2 += F.cross_entropy(lo.reshape(-1, vs_out), yv.reshape(-1)).item() * yv.numel()
                tt += yv.numel()
            if tl2 / tt < best_v: best_v = tl2 / tt; bs = {k: v.clone() for k, v in m.state_dict().items()}
    if bs: m.load_state_dict(bs)
    return best_v  # Returns loss, caller converts to PPL


@torch.no_grad()
def diagnose_sn(model, vl, sigma=2.0, nb=8):
    model = model.cuda()
    model.eval(); nl = len(model.blocks); dm = model.dm
    per_layer_dd = np.zeros(nl); count = 0
    for x, _ in vl:
        if count >= nb: break; x = x.cuda(); S = min(x.shape[1], 128); x = x[:, :S]
        h = model.embed(x) + model.pos(torch.arange(S, device=DEVICE).unsqueeze(0))
        orig_w = []
        for blk in model.blocks:
            bw = {}
            for n, p in blk.named_parameters(): bw[n] = p.data.clone()
            orig_w.append(bw)
        # Shared noise
        g_s = torch.Generator(device=DEVICE).manual_seed(42)
        for blk in model.blocks:
            for n, p in blk.named_parameters():
                p.data.add_(torch.randn_like(p, generator=g_s) * sigma)
        h_s = h.clone(); s_reps = []
        for blk in model.blocks: h_s = blk(h_s); s_reps.append(h_s.mean(dim=1))
        for bi, blk in enumerate(model.blocks):
            for n, p in blk.named_parameters(): p.data.copy_(orig_w[bi][n])
        # Control noise
        for bi, blk in enumerate(model.blocks):
            g_c = torch.Generator(device=DEVICE).manual_seed(42 + bi * 1000)
            for n, p in blk.named_parameters():
                p.data.add_(torch.randn_like(p, generator=g_c) * sigma)
        h_c = h.clone(); c_reps = []
        for blk in model.blocks: h_c = blk(h_c); c_reps.append(h_c.mean(dim=1))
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
    return per_layer_dd / count


@torch.no_grad()
def diagnose_cka(model, vl, nb=12):
    model = model.cuda()
    model.eval(); nl = len(model.blocks)
    all_reps = []
    for x, _ in vl:
        if len(all_reps) >= nb: break; x = x.cuda(); S = min(x.shape[1], 128); x = x[:, :S]
        h = model.embed(x) + model.pos(torch.arange(S, device=DEVICE).unsqueeze(0))
        reps = []
        for blk in model.blocks: h = blk(h); reps.append(h.mean(dim=1))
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
    new_blocks = []
    for l in range(nl):
        if l in layer_indices:
            nb = Block(model.dm, model.nh, model.blocks[l].mlp[0].out_features)
            nb.load_state_dict(model.blocks[l].state_dict())
            new_blocks.append(nb)
        else:
            new_blocks.append(model.blocks[l])
    model.blocks = nn.ModuleList(new_blocks)
    return model


# ============================================================
DM, NH, NL, FF = 256, 8, 8, 1024  # Smaller model → can't memorize
SEEDS = [42, 123, 456]
K_VALUES = [1, 2, 4]
NG = 2  # Extreme sharing: 4 layers/block
SIGMA = 2.0

print("=" * 60)
print(f"REPAIR V3: d={DM} L={NL} ng={NG}, BPE 10M chars")
print(f"{len(SEEDS)} seeds, K={K_VALUES}")
print("=" * 60)

all_results = []

for seed in SEEDS:
    print(f"\nSeed {seed}")
    torch.manual_seed(seed); np.random.seed(seed)

    # Base model
    base = LayerSharedModel(VS, DM, NH, NL, NG, FF)
    base_loss = train_model(base, tl, vl, steps=5000)
    base_ppl = np.exp(base_loss)
    base_params = sum(p.numel() for p in base.parameters())
    print(f"  Base: loss={base_loss:.4f} PPL={base_ppl:.2f} params={base_params/1e6:.1f}M")

    # Full independent
    torch.manual_seed(seed); np.random.seed(seed)
    full = LayerSharedModel(VS, DM, NH, NL, NL, FF)  # ng=NL = all independent
    full_loss = train_model(full, tl, vl, steps=5000)
    full_ppl = np.exp(full_loss)
    full_params = sum(p.numel() for p in full.parameters())
    gap = base_ppl - full_ppl
    print(f"  Full: loss={full_loss:.4f} PPL={full_ppl:.2f} params={full_params/1e6:.1f}M gap={gap:+.2f}")

    if gap < 0.5:
        print(f"  ⚠ Gap too small ({gap:.2f}), sharing not harmful enough")
    del full; torch.cuda.empty_cache()

    # Diagnose
    base.cuda()
    sn_scores = diagnose_sn(base, vl, sigma=SIGMA)
    cka_scores = diagnose_cka(base, vl)
    sn_rank = sorted(range(NL), key=lambda l: sn_scores[l], reverse=True)
    cka_rank = sorted(range(NL), key=lambda l: cka_scores[l], reverse=True)
    overlap = len(set(sn_rank[:3]) & set(cka_rank[:3]))
    print(f"  SN top: {sn_rank[:4]} CKA top: {cka_rank[:4]} overlap={overlap}/3")

    seed_data = {"seed": seed, "base_ppl": float(base_ppl), "full_ppl": float(full_ppl),
                 "gap": float(gap), "sn_rank": [int(x) for x in sn_rank],
                 "cka_rank": [int(x) for x in cka_rank], "repairs": []}

    for K in K_VALUES:
        for method in ["sn", "cka", "random"]:
            layers = sn_rank[:K] if method == "sn" else (
                cka_rank[:K] if method == "cka" else list(np.random.RandomState(seed * 100 + K).choice(NL, K, replace=False)))

            repair = LayerSharedModel(VS, DM, NH, NL, NG, FF)
            repair.load_state_dict({k: v.clone() for k, v in base.state_dict().items()})
            repair = unshare_layers(repair, layers)
            r_loss = train_model(repair, tl, vl, steps=2000, lr=1e-3)
            r_ppl = np.exp(r_loss)
            delta = base_ppl - r_ppl
            r_params = sum(p.numel() for p in repair.parameters())
            print(f"    [{method}] K={K}: PPL={r_ppl:.2f} Δ={delta:+.2f} params={r_params/1e6:.1f}M")
            seed_data["repairs"].append({"method": method, "K": K, "ppl": float(r_ppl), "delta": float(delta)})
            del repair; torch.cuda.empty_cache()

    all_results.append(seed_data)
    del base; torch.cuda.empty_cache()

# Summary
print(f"\n{'=' * 50}")
print("REPAIR V3 RESULTS (True PPL)")
print(f"{'=' * 50}")

for K in K_VALUES:
    print(f"\nK={K}:")
    for method in ["sn", "cka", "random"]:
        deltas = [r["delta"] for rd in all_results for r in rd["repairs"] if r["method"] == method and r["K"] == K]
        if deltas:
            print(f"  {method}: ΔPPL={np.mean(deltas):+.2f} ± {np.std(deltas):.2f}")

print(f"\nSN vs CKA:")
for K in K_VALUES:
    sn_d = [r["delta"] for rd in all_results for r in rd["repairs"] if r["method"] == "sn" and r["K"] == K]
    ck_d = [r["delta"] for rd in all_results for r in rd["repairs"] if r["method"] == "cka" and r["K"] == K]
    if len(sn_d) >= 2:
        t, p = stats.ttest_rel(sn_d, ck_d)
        wins = np.mean(sn_d) > np.mean(ck_d)
        print(f"  K={K}: SN={np.mean(sn_d):+.2f} CKA={np.mean(ck_d):+.2f} wins={wins} p={p:.4f}")

with open("/root/results/repair_v3.json", "w") as f:
    json.dump({"config": {"DM": DM, "NL": NL, "NG": NG}, "results": all_results}, f, indent=2)
print(f"\nSaved.")
