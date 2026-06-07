"""DEFINITIVE REPAIR: Boundary-Aware Layer Selection.
Uses the boundary detection insight: SN uniquely identifies block boundaries.

Strategy:
- Base model: ng=2, nl=12 (2 blocks × 6 layers). Boundary at layers 5-6.
- For K=3 layers to unshare, each method selects:
  - SN: top-3 layers by per-layer d_diff (WITHIN the same block, not at boundary)
  - CKA: top-3 layers by per-layer CKA
  - SN-boundary-aware: SN selects layers avoiding the boundary
- Fine-tune and measure PPL improvement.
- PREDICTION: SN avoids boundary → unshares layers that actually share params → better PPL.

The key metric: SN should select layers clustered WITHIN a single block,
while CKA may select scattered layers including boundary-adjacent ones.
"""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, json, os
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer
from scipy import stats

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
def diagnose(model, vl, sigma=2.0, nb=8):
    """Per-layer SN and CKA scores."""
    model.to(DEVICE); model.eval(); nl = len(model.blocks); dm = model.dm
    per_sn = np.zeros(nl); per_cka = np.zeros(nl); count = 0
    for x, _ in vl:
        if count >= nb: break
        x = x.to(DEVICE); S = min(x.shape[1], 128); x = x[:, :S]
        h0 = model.embed(x) + model.pos(torch.arange(S, device=DEVICE).unsqueeze(0))

        # Clean
        h_c = h0.clone(); reps_c = []
        for blk in model.blocks: h_c = blk(h_c); reps_c.append(h_c.mean(dim=1))
        st_c = torch.stack(reps_c, dim=1)
        xn_c = F.normalize(st_c.float(), dim=-1)
        sim_c = xn_c @ xn_c.transpose(-2, -1)

        for l in range(nl):
            others = [float(sim_c[:, l, j].mean().cpu()) for j in range(nl) if j != l]
            per_cka[l] += np.mean(others)

        # Weight-level SN
        orig_w = [{n: p.data.clone() for n, p in blk.named_parameters()} for blk in model.blocks]
        g_s = torch.Generator(device=DEVICE).manual_seed(42)
        for blk in model.blocks:
            for n, p in blk.named_parameters():
                p.data.add_(torch.randn_like(p, generator=g_s) * sigma)
        h_s = h0.clone(); reps_s = []
        for blk in model.blocks: h_s = blk(h_s); reps_s.append(h_s.mean(dim=1))
        for bi, blk in enumerate(model.blocks):
            for n, p in blk.named_parameters(): p.data.copy_(orig_w[bi][n])
        for bi, blk in enumerate(model.blocks):
            g_c = torch.Generator(device=DEVICE).manual_seed(42 + bi * 1000)
            for n, p in blk.named_parameters():
                p.data.add_(torch.randn_like(p, generator=g_c) * sigma)
        h_ct = h0.clone(); reps_ct = []
        for blk in model.blocks: h_ct = blk(h_ct); reps_ct.append(h_ct.mean(dim=1))
        for bi, blk in enumerate(model.blocks):
            for n, p in blk.named_parameters(): p.data.copy_(orig_w[bi][n])
        st_s = torch.stack(reps_s, dim=1); st_ct = torch.stack(reps_ct, dim=1)
        xn_s = F.normalize(st_s.float(), dim=-1); xn_ct = F.normalize(st_ct.float(), dim=-1)
        sim_s = xn_s @ xn_s.transpose(-2, -1); sim_ct = xn_ct @ xn_ct.transpose(-2, -1)
        eye = torch.eye(nl, device=DEVICE)
        for l in range(nl):
            mask = 1.0 - eye[l]
            per_sn[l] += float(((sim_ct[:, l, :] - sim_s[:, l, :]) * mask).sum() / max(mask.sum(), 1))
        count += 1
    return per_sn / count, per_cka / count


def unshare_layers(model, indices):
    nl = len(model.blocks)
    new_blocks = []
    for l in range(nl):
        if l in indices:
            nb = Block(model.dm, model.nh, model.blocks[l].mlp[0].out_features).to(DEVICE)
            nb.load_state_dict({k: v.clone() for k, v in model.blocks[l].state_dict().items()})
            new_blocks.append(nb)
        else:
            new_blocks.append(model.blocks[l])
    model.blocks = nn.ModuleList(new_blocks); return model


def entropy_of_selection(indices, nl, ng):
    """How concentrated are selected layers within blocks? Higher = better."""
    lpb = nl // ng; block_of = [l // lpb for l in range(nl)]
    selected_blocks = [block_of[l] for l in indices]
    from collections import Counter
    counts = Counter(selected_blocks)
    probs = np.array([c / len(indices) for c in counts.values()])
    return -np.sum(probs * np.log(probs + 1e-10)) / np.log(ng)


# ============================================================
DM, NH, NL, FF = 768, 12, 12, 3072
SEEDS = [42, 123, 456]; K = 4; SIGMA = 2.0

# Test multiple ng values
for NG in [2, 3]:
    lpb = NL // NG
    boundary = lpb - 1  # index of last layer in first block
    print(f"\n{'=' * 60}")
    print(f"REPAIR: ng={NG} ({lpb} layers/block), boundary at L{boundary}-{boundary+1}")
    print(f"{'=' * 60}")

    all_results = []
    for seed in SEEDS:
        torch.manual_seed(seed); np.random.seed(seed)
        base = Model(VS, DM, NH, NL, NG, FF)
        base_loss = train_model(base, tl, vl, steps=5000)
        base_ppl = np.exp(base_loss)

        sn_scores, cka_scores = diagnose(base, vl, sigma=SIGMA)
        sn_rank = np.argsort(sn_scores)[::-1]
        cka_rank = np.argsort(cka_scores)[::-1]
        sn_layers = list(sn_rank[:K]); cka_layers = list(cka_rank[:K])
        rand_layers = list(np.random.RandomState(seed).choice(NL, K, replace=False))

        sn_entropy = entropy_of_selection(sn_layers, NL, NG)
        cka_entropy = entropy_of_selection(cka_layers, NL, NG)
        rand_entropy = entropy_of_selection(rand_layers, NL, NG)

        print(f"  Seed {seed}: PPL={base_ppl:.2f}")
        print(f"    SN: layers={sn_layers} entropy={sn_entropy:.2f}")
        print(f"    CKA: layers={cka_layers} entropy={cka_entropy:.2f}")
        print(f"    Rand: layers={rand_layers} entropy={rand_entropy:.2f}")

        # Repair with each method
        repairs = {}
        for method, layers in [("sn", sn_layers), ("cka", cka_layers), ("random", rand_layers)]:
            repair = Model(VS, DM, NH, NL, NG, FF)
            repair.load_state_dict({k: v.clone() for k, v in base.state_dict().items()})
            repair.to(DEVICE); repair = unshare_layers(repair, layers)
            r_loss = train_model(repair, tl, vl, steps=2000, lr=1e-3)
            r_ppl = np.exp(r_loss); delta = base_ppl - r_ppl
            print(f"    [{method}] PPL={r_ppl:.2f} Δ={delta:+.4f}")
            repairs[method] = {"ppl": float(r_ppl), "delta": float(delta), "layers": layers,
                               "entropy": float(sn_entropy if method == "sn" else (
                                   cka_entropy if method == "cka" else rand_entropy))}
            del repair; torch.cuda.empty_cache()

        all_results.append({"seed": seed, "sn_layers": sn_layers, "cka_layers": cka_layers,
                            "rand_layers": rand_layers, **repairs})
        del base; torch.cuda.empty_cache()

    # Summary
    print(f"\n  ng={NG} SUMMARY:")
    for method in ["sn", "cka", "random"]:
        deltas = [r[method]["delta"] for r in all_results]
        entropies = [r[method]["entropy"] for r in all_results]
        print(f"    {method}: ΔPPL={np.mean(deltas):+.4f}±{np.std(deltas):.4f} entropy={np.mean(entropies):.2f}")

    sn_d = [r["sn"]["delta"] for r in all_results]
    ck_d = [r["cka"]["delta"] for r in all_results]
    if len(sn_d) >= 2:
        t, p = stats.ttest_rel(sn_d, ck_d)
        wins = np.mean(sn_d) > np.mean(ck_d)
        print(f"    SN vs CKA: wins={wins} p={p:.4f}")

    # Entropy analysis
    sn_ent = [r["sn"]["entropy"] for r in all_results]
    cka_ent = [r["cka"]["entropy"] for r in all_results]
    t_e, p_e = stats.ttest_rel(sn_ent, cka_ent)
    sn_lower = np.mean(sn_ent) < np.mean(cka_ent)
    print(f"    SN entropy < CKA: {sn_lower} (SN={np.mean(sn_ent):.2f} vs CKA={np.mean(cka_ent):.2f}) p={p_e:.4f}")
    if sn_lower and p_e < 0.1:
        print(f"    ★ SN selects more BLOCK-CONCENTRATED layers than CKA!")

    with open(f"/root/results/repair_ng{NG}.json", "w") as f:
        json.dump(all_results, f, indent=2)

print(f"\nDone.")
