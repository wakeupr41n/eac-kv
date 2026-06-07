"""REPAIR V2: Fixed engineering issues.
Bug fixes:
1. PPL=1.0 memorization → use CHARACTER-level (small vocab, harder task)
2. unshare_layers breaks forward pass → fix to iterate blocks directly
3. ng=2 for extreme sharing → larger repair gap
4. 2000 fine-tuning steps → enough for expanded params
5. Base model trained on MORE data (2M chars)
"""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, json, os
from torch.utils.data import DataLoader, Dataset
from scipy import stats

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
DEVICE = "cuda"; os.makedirs("/root/results", exist_ok=True)

# Character-level data (harder, prevents memorization)
with open("/root/rivermind-data/wikitext/train.txt") as f:
    text = f.read()
chars = sorted(list(set(text)))
vocab = {c: i + 1 for i, c in enumerate(chars)}; vocab["<unk>"] = 0
VS = len(vocab)
t1 = text[:2000000]; t2 = text[2000000:2500000]  # 2M train, 500k val
print(f"Char vocab: {VS}, train: {len(t1)} chars, val: {len(t2)} chars")


class CDS(Dataset):
    def __init__(self, t, sl=128):
        self.t = t; self.sl = sl; self.n = len(t) // sl

    def __len__(self): return self.n

    def __getitem__(self, i):
        c = self.t[i * self.sl:(i + 1) * self.sl + 1]
        ids = [vocab.get(x, 0) for x in c]
        return torch.tensor(ids[:-1], dtype=torch.long), torch.tensor(ids[1:], dtype=torch.long)


def coll(batch):
    xs, ys = zip(*batch); mx = max(len(x) for x in xs)
    px = torch.zeros(len(xs), mx, dtype=torch.long); py = torch.zeros(len(ys), mx, dtype=torch.long)
    for i, (x, y) in enumerate(zip(xs, ys)): px[i, :len(x)] = x; py[i, :len(y)] = y
    return px, py


tl = DataLoader(CDS(t1), batch_size=16, shuffle=True, collate_fn=coll)
vl = DataLoader(CDS(t2), batch_size=16, shuffle=False, collate_fn=coll)
print(f"DataLoader: {len(tl)} train batches, {len(vl)} val batches")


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
    """Fixed: forward iterates blocks directly, not by ng/nl ratio."""

    def __init__(self, vs, dm, nh, nl, ng, ff):
        super().__init__()
        self.dm = dm; self.nh = nh; self.nl = nl; self.ng = ng
        self.embed = nn.Embedding(vs, dm); self.pos = nn.Embedding(128, dm)
        # Build block sequence: each block appears nl/ng times
        lpb = nl // ng
        self.block_seq = []
        for g in range(ng):
            blk = Block(dm, nh, ff)
            self.block_seq.extend([blk] * lpb)
        self.blocks = nn.ModuleList([b for b in self.block_seq])
        self.ln_f = nn.LayerNorm(dm); self.head = nn.Linear(dm, vs)

    def forward(self, x):
        B, S = x.shape; S = min(S, 128); x = x[:, :S]
        h = self.embed(x) + self.pos(torch.arange(S, device=x.device).unsqueeze(0))
        for blk in self.blocks:
            h = blk(h)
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
    return best_v


class IndependentModel(nn.Module):
    """Full independent: each layer has its own block."""

    def __init__(self, vs, dm, nh, nl, ff):
        super().__init__()
        self.embed = nn.Embedding(vs, dm); self.pos = nn.Embedding(128, dm)
        self.blocks = nn.ModuleList([Block(dm, nh, ff) for _ in range(nl)])
        self.ln_f = nn.LayerNorm(dm); self.head = nn.Linear(dm, vs)

    def forward(self, x):
        B, S = x.shape; S = min(S, 128); x = x[:, :S]
        h = self.embed(x) + self.pos(torch.arange(S, device=x.device).unsqueeze(0))
        for blk in self.blocks: h = blk(h)
        return self.head(self.ln_f(h))


@torch.no_grad()
def diagnose_sn(model, vl, sigma=2.0, nb=8):
    """SN diagnosis with weight-level perturbation."""
    model.eval(); nl = len(model.blocks); dm = model.dm
    per_layer_dd = np.zeros(nl); count = 0
    for x, _ in vl:
        if count >= nb: break
        x = x.cuda(); S = min(x.shape[1], 128); x = x[:, :S]
        h = model.embed(x) + model.pos(torch.arange(S, device=DEVICE).unsqueeze(0))

        # Save weights
        orig_w = []
        for blk in model.blocks:
            bw = {}
            for n, p in blk.named_parameters(): bw[n] = p.data.clone()
            orig_w.append(bw)

        # Shared: same noise to ALL blocks
        for bi, blk in enumerate(model.blocks):
            g = torch.Generator(device=DEVICE).manual_seed(42)
            for n, p in blk.named_parameters():
                p.data.add_(torch.randn_like(p, generator=g) * sigma)

        h_s = h.clone(); shared_reps = []
        for blk in model.blocks:
            h_s = blk(h_s); shared_reps.append(h_s.mean(dim=1))
        for bi, blk in enumerate(model.blocks):
            for n, p in blk.named_parameters(): p.data.copy_(orig_w[bi][n])

        # Control: different noise per block
        for bi, blk in enumerate(model.blocks):
            g = torch.Generator(device=DEVICE).manual_seed(42 + bi * 1000)
            for n, p in blk.named_parameters():
                p.data.add_(torch.randn_like(p, generator=g) * sigma)

        h_c = h.clone(); control_reps = []
        for blk in model.blocks:
            h_c = blk(h_c); control_reps.append(h_c.mean(dim=1))
        for bi, blk in enumerate(model.blocks):
            for n, p in blk.named_parameters(): p.data.copy_(orig_w[bi][n])

        s_st = torch.stack(shared_reps, dim=1); c_st = torch.stack(control_reps, dim=1)
        xn_s = F.normalize(s_st.float(), dim=-1)
        xn_c = F.normalize(c_st.float(), dim=-1)
        sim_s = xn_s @ xn_s.transpose(-2, -1)
        sim_c = xn_c @ xn_c.transpose(-2, -1)
        eye = torch.eye(nl, device=DEVICE)
        for l in range(nl):
            mask = 1.0 - eye[l]
            per_layer_dd[l] += float(((sim_c[:, l, :] - sim_s[:, l, :]) * mask).sum() / max(mask.sum(), 1))
        count += 1
    return per_layer_dd / count


@torch.no_grad()
def diagnose_cka(model, vl, nb=12):
    """CKA diagnosis: mean cos_sim with other layers."""
    model.eval(); nl = len(model.blocks)
    all_reps = []
    for x, _ in vl:
        if len(all_reps) >= nb: break
        x = x.cuda(); S = min(x.shape[1], 128); x = x[:, :S]
        h = model.embed(x) + model.pos(torch.arange(S, device=DEVICE).unsqueeze(0))
        reps = []
        for blk in model.blocks:
            h = blk(h); reps.append(h.mean(dim=1))
        all_reps.append(torch.stack(reps, dim=1))
    lst = torch.cat(all_reps, dim=0); nl_act = lst.shape[1]
    per_layer_cka = np.zeros(nl_act)
    for l in range(nl_act):
        ckas = []
        for j in range(nl_act):
            if l == j: continue
            a = F.normalize(lst[:, l, :].float(), dim=-1)
            b = F.normalize(lst[:, j, :].float(), dim=-1)
            ckas.append(float((a * b).sum(-1).mean().cpu()))
        per_layer_cka[l] = np.mean(ckas)
    return per_layer_cka


def unshare_layers_fixed(base_model, layer_indices):
    """Fixed unshare: create independent blocks for specified layers.
    All other layers keep their shared blocks. Forward uses flat block list."""
    nl = len(base_model.blocks); ng = base_model.ng; lpb = nl // ng
    block_of_layer = [l // lpb for l in range(nl)]

    # Create new block sequence
    new_blocks = []
    for l in range(nl):
        g = block_of_layer[l]
        if l in layer_indices:
            # Create independent copy for this layer
            new_blk = Block(base_model.dm, base_model.nh,
                            base_model.blocks[l].mlp[0].out_features)
            new_blk.load_state_dict(base_model.blocks[l].state_dict())
            new_blocks.append(new_blk)
        else:
            # Keep the existing block (may be shared with other un-unshared layers)
            new_blocks.append(base_model.blocks[l])

    base_model.blocks = nn.ModuleList(new_blocks)
    return base_model


# ============================================================
DM, NH, NL, FF = 768, 12, 12, 3072
SEEDS = [42, 123, 456]
K_VALUES = [2, 4, 6]
SIGMA_SN = 2.0  # Character-level needs larger sigma
NG_BASE = 2  # Extreme sharing: 2 blocks for 12 layers

print("=" * 60)
print("REPAIR V2: Fixed engineering, character-level, ng=2")
print(f"d={DM} L={NL} ng={NG_BASE} ({NL//NG_BASE} layers/block)")
print(f"{len(SEEDS)} seeds, K={K_VALUES}, σ={SIGMA_SN}")
print("=" * 60)

all_results = []

for seed in SEEDS:
    print(f"\n{'=' * 50}")
    print(f"Seed {seed}")
    print(f"{'=' * 50}")

    torch.manual_seed(seed); np.random.seed(seed)

    # 1. Train base model (ng=2, extreme sharing)
    print("  Base model (ng=2)...", flush=True)
    base = LayerSharedModel(VS, DM, NH, NL, NG_BASE, FF)
    base_ppl = train_model(base, tl, vl, steps=5000)
    base_params = sum(p.numel() for p in base.parameters())
    print(f"    PPL={base_ppl:.4f} params={base_params/1e6:.1f}M", flush=True)

    # 2. Train full independent
    print("  Full independent...", flush=True)
    torch.manual_seed(seed); np.random.seed(seed)
    full = IndependentModel(VS, DM, NH, NL, FF)
    full_ppl = train_model(full, tl, vl, steps=5000)
    full_params = sum(p.numel() for p in full.parameters())
    gap = base_ppl - full_ppl
    print(f"    PPL={full_ppl:.4f} params={full_params/1e6:.1f}M gap={gap:+.4f}", flush=True)

    if gap < 0.01:
        print(f"    ⚠ Repair gap too small! Base PPL may be too high.", flush=True)
    del full; torch.cuda.empty_cache()

    # 3. SN diagnosis
    sn_scores = diagnose_sn(base, vl, sigma=SIGMA_SN)
    sn_ranking = sorted(range(NL), key=lambda l: sn_scores[l], reverse=True)
    print(f"    SN top-6: {sn_ranking[:6]}", flush=True)

    # 4. CKA diagnosis
    cka_scores = diagnose_cka(base, vl)
    cka_ranking = sorted(range(NL), key=lambda l: cka_scores[l], reverse=True)
    print(f"    CKA top-6: {cka_ranking[:6]}", flush=True)
    print(f"    SN-CKA overlap top-4: {len(set(sn_ranking[:4]) & set(cka_ranking[:4]))}/4", flush=True)

    seed_data = {"seed": seed, "base_ppl": float(base_ppl), "full_ppl": float(full_ppl),
                 "gap": float(gap), "sn_ranking": [int(x) for x in sn_ranking],
                 "cka_ranking": [int(x) for x in cka_ranking],
                 "sn_scores": [float(x) for x in sn_scores],
                 "cka_scores": [float(x) for x in cka_scores], "repairs": []}

    # 5. Repair
    for K in K_VALUES:
        for method in ["sn", "cka", "random"]:
            if method == "sn":
                layers = sn_ranking[:K]
            elif method == "cka":
                layers = cka_ranking[:K]
            else:
                layers = list(np.random.RandomState(seed * 100 + K).choice(NL, K, replace=False))

            # Clone and unshare
            repair = LayerSharedModel(VS, DM, NH, NL, NG_BASE, FF)
            repair.load_state_dict({k: v.clone() for k, v in base.state_dict().items()})
            repair = unshare_layers_fixed(repair, layers)

            r_params = sum(p.numel() for p in repair.parameters())
            r_ppl = train_model(repair, tl, vl, steps=2000, lr=1e-3)
            delta = base_ppl - r_ppl
            print(f"    [{method}] K={K}: PPL={r_ppl:.4f} Δ={delta:+.4f} params={r_params/1e6:.1f}M", flush=True)
            seed_data["repairs"].append({
                "method": method, "K": K, "layers": [int(l) for l in layers],
                "ppl": float(r_ppl), "delta": float(delta), "params": r_params
            })
            del repair; torch.cuda.empty_cache()

    all_results.append(seed_data)
    del base; torch.cuda.empty_cache()

# Summary
print(f"\n{'=' * 60}")
print("REPAIR V2 RESULTS")
print(f"{'=' * 60}")

for K in K_VALUES:
    print(f"\nK={K}:")
    for method in ["sn", "cka", "random"]:
        deltas = []
        for r in all_results:
            for repair in r["repairs"]:
                if repair["method"] == method and repair["K"] == K:
                    deltas.append(repair["delta"])
        if deltas:
            print(f"  {method:>6s}: ΔPPL={np.mean(deltas):+.4f} ± {np.std(deltas):.4f}")

print(f"\n--- SN vs CKA ---")
for K in K_VALUES:
    sn_d = [r2["delta"] for r in all_results for r2 in r["repairs"] if r2["method"] == "sn" and r2["K"] == K]
    cka_d = [r2["delta"] for r in all_results for r2 in r["repairs"] if r2["method"] == "cka" and r2["K"] == K]
    if len(sn_d) >= 2:
        t, p = stats.ttest_rel(sn_d, cka_d)
        d = (np.mean(sn_d) - np.mean(cka_d)) / max(np.sqrt((np.var(sn_d) + np.var(cka_d)) / 2), 1e-10)
        wins = np.mean(sn_d) > np.mean(cka_d)
        print(f"  K={K}: SN={np.mean(sn_d):+.4f} CKA={np.mean(cka_d):+.4f} wins={wins} p={p:.4f} d={d:.3f}")

with open("/root/results/repair_v2.json", "w") as f:
    json.dump({"config": {"DM": DM, "NL": NL, "NG": NG_BASE, "K": K_VALUES, "sigma": SIGMA_SN},
               "results": all_results}, f, indent=2)
print(f"\nSaved to /root/results/repair_v2.json")
