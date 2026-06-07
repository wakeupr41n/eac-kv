"""FINAL REPAIR: SN-guided vs CKA-guided Layer Unsharing.
THE critical experiment: does SN's causal diagnosis lead to BETTER repair decisions?

Design:
1. Train layer-shared model (ng=3, nl=12, 3 blocks × 4 layers)
2. SN diagnosis: rank layers by d_diff coupling
3. CKA diagnosis: rank layers by CKA-based coupling
4. For K ∈ {2, 4, 6} layers to unshare:
   - SN-guided: unshare top-K layers by SN ranking
   - CKA-guided: unshare top-K layers by CKA ranking
   - Random: unshare K random layers
   - Full: unshare all layers (ng=12, upper bound)
5. Fine-tune each for 500 steps, measure PPL
6. Compare: does SN achieve more PPL reduction per unshared layer?

PREDICTION: SN should identify layers where parameter sharing causes
the MOST constraint → unsharing them gives the MOST improvement.
CKA identifies layers that are observationally similar, which may or may not
be causally coupled.
"""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, json, os, copy
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer
from scipy import stats

os.environ["HF_HUB_OFFLINE"] = "1"
DEVICE = "cuda"; os.makedirs("/root/results", exist_ok=True)

tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2", local_files_only=True)
tokenizer.pad_token = tokenizer.eos_token
VS = tokenizer.vocab_size

with open("/root/rivermind-data/wikitext/train.txt") as f:
    raw_text = f.read()
tokens = tokenizer.encode(raw_text[:800000])
sl = 128; samples = []
for i in range(0, len(tokens) - sl - 1, sl):
    samples.append((torch.tensor(tokens[i:i + sl], dtype=torch.long),
                    torch.tensor(tokens[i + 1:i + sl + 1], dtype=torch.long)))
    if len(samples) >= 1500: break


def coll(batch):
    xs, ys = zip(*batch); mx = max(len(x) for x in xs)
    px = torch.zeros(len(xs), mx, dtype=torch.long); py = torch.zeros(len(ys), mx, dtype=torch.long)
    for i, (x, y) in enumerate(zip(xs, ys)): px[i, :len(x)] = x; py[i, :len(y)] = y
    return px, py


split = int(0.8 * len(samples))
tl = DataLoader(samples[:split], batch_size=8, shuffle=True, collate_fn=coll)
vl = DataLoader(samples[split:], batch_size=8, shuffle=False, collate_fn=coll)
print(f"Data: {len(samples[:split])} train, {len(samples[split:])} val, BPE")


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
        self.dm = dm; self.nh = nh; self.nl = nl; self.ng = ng
        self.embed = nn.Embedding(vs, dm); self.pos = nn.Embedding(128, dm)
        self.blocks = nn.ModuleList([Block(dm, nh, ff) for _ in range(ng)])
        self.ln_f = nn.LayerNorm(dm); self.head = nn.Linear(dm, vs)

    def forward(self, x):
        B, S = x.shape; S = min(S, 128); x = x[:, :S]
        h = self.embed(x) + self.pos(torch.arange(S, device=x.device).unsqueeze(0))
        for g in range(self.ng):
            for _ in range(self.nl // self.ng):
                h = self.blocks[g](h)
        return self.head(self.ln_f(h))


def train_model(m, tl, vl, steps, lr=1e-3, freeze_except=None):
    m = m.cuda()
    if freeze_except:
        for name, param in m.named_parameters():
            param.requires_grad = any(x in name for x in freeze_except)
    opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, m.parameters()), lr=lr, weight_decay=0.1)
    it = iter(tl); best_v = float("inf"); bs = None; vs_out = m.head.out_features
    for step in range(steps + 1):
        m.train()
        try: x, y = next(it)
        except StopIteration: it = iter(tl); x, y = next(it)
        x, y = x.cuda(), y.cuda()
        loss = F.cross_entropy(m(x).reshape(-1, vs_out), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 200 == 0 and step > 0:
            m.eval(); tl2, tt = 0.0, 0
            with torch.no_grad():
                for xv, yv in vl: xv, yv = xv.cuda(), yv.cuda()
                lo = m(xv); tl2 += F.cross_entropy(lo.reshape(-1, vs_out), yv.reshape(-1)).item() * yv.numel()
                tt += yv.numel()
            if tl2 / tt < best_v: best_v = tl2 / tt; bs = {k: v.clone() for k, v in m.state_dict().items()}
    if bs: m.load_state_dict(bs)
    return best_v


@torch.no_grad()
def diagnose_layers_sn(model, vl, sigma=0.10):
    """SN diagnosis: per-layer d_diff using weight-level perturbation."""
    model.eval(); nl = model.nl; ng = model.ng; dm = model.dm
    lpb = nl // ng

    per_layer_dd = np.zeros(nl)
    count = 0
    for x, _ in vl:
        if count >= 8: break
        x = x.cuda(); B = x.shape[0]; S = min(x.shape[1], 128); x = x[:, :S]
        h = model.embed(x) + model.pos(torch.arange(S, device=DEVICE).unsqueeze(0))

        # Clean forward
        h_clean = h.clone()
        clean_reps = []
        for g in range(ng):
            for _ in range(lpb):
                h_clean = model.blocks[g](h_clean)
                clean_reps.append(h_clean.mean(dim=1))

        # Save block weights
        orig_weights = []
        for blk in model.blocks:
            blk_w = {}
            for name, param in blk.named_parameters():
                blk_w[name] = param.data.clone()
            orig_weights.append(blk_w)

        # Shared noise
        shared_reps = []
        h_shared = h.clone()
        for bi, blk in enumerate(model.blocks):
            for name, param in blk.named_parameters():
                param.data.add_(torch.randn_like(param) * sigma)
        for g in range(ng):
            for _ in range(lpb):
                h_shared = model.blocks[g](h_shared)
                shared_reps.append(h_shared.mean(dim=1))
        for bi, blk in enumerate(model.blocks):
            for name, param in blk.named_parameters():
                param.data.copy_(orig_weights[bi][name])

        # Control noise
        control_reps = []
        h_control = h.clone()
        for bi, blk in enumerate(model.blocks):
            for name, param in blk.named_parameters():
                param.data.add_(torch.randn_like(param) * sigma * (1 + bi * 0.1))
        for g in range(ng):
            for _ in range(lpb):
                h_control = model.blocks[g](h_control)
                control_reps.append(h_control.mean(dim=1))
        for bi, blk in enumerate(model.blocks):
            for name, param in blk.named_parameters():
                param.data.copy_(orig_weights[bi][name])

        clean_st = torch.stack(clean_reps, dim=1)
        shared_st = torch.stack(shared_reps, dim=1)
        control_st = torch.stack(control_reps, dim=1)

        def cos_sim_to_others(st, l):
            xn = F.normalize(st.float(), dim=-1)
            sims = xn @ xn.transpose(-2, -1)
            mask = torch.ones(nl, device=DEVICE) - torch.eye(nl, device=DEVICE)[l]
            other_sims = sims[:, l, :] * mask
            return other_sims.sum() / mask.sum()

        for l in range(nl):
            cs = cos_sim_to_others(shared_st, l)
            cc = cos_sim_to_others(control_st, l)
            per_layer_dd[l] += float((cc - cs).cpu())
        count += 1

    return per_layer_dd / count


@torch.no_grad()
def diagnose_layers_cka(model, vl):
    """CKA diagnosis: per-layer mean cosine similarity with other layers."""
    model.eval(); nl = model.nl; ng = model.ng; lpb = nl // ng

    all_reps = []
    for x, _ in vl:
        if len(all_reps) >= 8: break
        x = x.cuda(); S = min(x.shape[1], 128); x = x[:, :S]
        h = model.embed(x) + model.pos(torch.arange(S, device=DEVICE).unsqueeze(0))
        reps = []
        for g in range(ng):
            for _ in range(lpb):
                h = model.blocks[g](h)
                reps.append(h.mean(dim=1))
        all_reps.append(torch.stack(reps, dim=1))

    lst = torch.cat(all_reps, dim=0)
    per_layer_cka = np.zeros(nl)
    for l in range(nl):
        ckas = []
        for j in range(nl):
            if l == j: continue
            a = F.normalize(lst[:, l, :].float(), dim=-1)
            b = F.normalize(lst[:, j, :].float(), dim=-1)
            ckas.append(float((a * b).sum(dim=-1).mean().cpu()))
        per_layer_cka[l] = np.mean(ckas)
    return per_layer_cka


def unshare_layers(model, layer_indices):
    """Create independent block copies for specified layers."""
    nl = model.nl; ng = model.ng; lpb = nl // ng

    # Map each layer to its block, expand blocks as needed
    block_of_layer = [l // lpb for l in range(nl)]
    blocks_to_expand = set(block_of_layer[l] for l in layer_indices)

    new_blocks = nn.ModuleList()
    block_mapping = {}  # old_block_idx -> new_block_idx
    for g in range(ng):
        if g in blocks_to_expand:
            for _ in range(lpb):
                new_blk = Block(model.dm, model.nh, model.blocks[g].mlp[0].out_features)
                new_blk.load_state_dict(model.blocks[g].state_dict())
                new_blocks.append(new_blk)
            block_mapping[g] = list(range(len(new_blocks) - lpb, len(new_blocks)))
        else:
            new_blocks.append(model.blocks[g])
            block_mapping[g] = [len(new_blocks) - 1] * lpb

    model.blocks = new_blocks
    model.ng = len(new_blocks)
    return model


# ============================================================
DM, NH, NL, FF = 768, 12, 12, 3072
SEEDS = [42, 123, 456]
NG_BASE = 3
K_VALUES = [2, 4, 6]
SIGMA_SN = 0.10

print("=" * 60)
print("FINAL REPAIR: SN vs CKA Layer Unsharing")
print(f"Base: ng={NG_BASE} ({NL//NG_BASE} layers/block), {len(SEEDS)} seeds")
print(f"Unshare K={K_VALUES} layers, SN σ={SIGMA_SN}")
print("=" * 60)

all_results = []

for seed in SEEDS:
    print(f"\n{'=' * 50}")
    print(f"Seed {seed}")
    print(f"{'=' * 50}")

    torch.manual_seed(seed); np.random.seed(seed)

    # 1. Train base model
    print("  Training base model (ng=3)...", flush=True)
    base_model = LayerSharedModel(VS, DM, NH, NL, NG_BASE, FF)
    base_ppl = train_model(base_model, tl, vl, steps=5000)
    base_params = sum(p.numel() for p in base_model.parameters())
    print(f"    Base PPL={base_ppl:.4f} params={base_params/1e6:.1f}M", flush=True)

    # 2. Train full independent model (upper bound)
    print("  Training full independent model (ng=12)...", flush=True)
    torch.manual_seed(seed); np.random.seed(seed)
    full_model = LayerSharedModel(VS, DM, NH, NL, NL, FF)
    full_ppl = train_model(full_model, tl, vl, steps=5000)
    full_params = sum(p.numel() for p in full_model.parameters())
    print(f"    Full PPL={full_ppl:.4f} params={full_params/1e6:.1f}M", flush=True)
    repair_gap = base_ppl - full_ppl
    print(f"    Repair gap: ΔPPL={repair_gap:+.4f}", flush=True)
    del full_model; torch.cuda.empty_cache()

    # 3. SN diagnosis
    print("  SN diagnosis...", flush=True)
    sn_scores = diagnose_layers_sn(base_model, vl, sigma=SIGMA_SN)
    sn_ranking = sorted(range(NL), key=lambda l: sn_scores[l], reverse=True)
    print(f"    SN top-6: {sn_ranking[:6]} (scores: {[f'{sn_scores[l]:.4f}' for l in sn_ranking[:6]]})", flush=True)

    # 4. CKA diagnosis
    print("  CKA diagnosis...", flush=True)
    cka_scores = diagnose_layers_cka(base_model, vl)
    cka_ranking = sorted(range(NL), key=lambda l: cka_scores[l], reverse=True)
    print(f"    CKA top-6: {cka_ranking[:6]} (scores: {[f'{cka_scores[l]:.4f}' for l in cka_ranking[:6]]})", flush=True)

    sn_cka_overlap = len(set(sn_ranking[:4]) & set(cka_ranking[:4]))
    print(f"    SN-CKA overlap in top-4: {sn_cka_overlap}/4", flush=True)

    # 5. Repair: unshare K layers guided by SN / CKA / Random
    seed_results = {"seed": int(seed), "base_ppl": float(base_ppl), "full_ppl": float(full_ppl),
                    "repair_gap": float(repair_gap), "sn_ranking": [int(x) for x in sn_ranking],
                    "cka_ranking": [int(x) for x in cka_ranking], "sn_scores": [float(x) for x in sn_scores],
                    "cka_scores": [float(x) for x in cka_scores], "repairs": []}

    for K in K_VALUES:
        for method in ["sn", "cka", "random"]:
            # Select layers
            if method == "sn":
                layers = sn_ranking[:K]
            elif method == "cka":
                layers = cka_ranking[:K]
            else:
                layers = list(np.random.RandomState(seed + K).choice(NL, K, replace=False))

            # Create repaired model
            repair_model = LayerSharedModel(VS, DM, NH, NL, NG_BASE, FF)
            repair_model.load_state_dict({k: v.clone() for k, v in base_model.state_dict().items()})
            repair_model = unshare_layers(repair_model, layers)

            print(f"    [{method}] K={K} unshare layers {sorted(layers)}...", end="", flush=True)
            repair_ppl = train_model(repair_model, tl, vl, steps=500, lr=5e-4)
            repair_params = sum(p.numel() for p in repair_model.parameters())
            delta = base_ppl - repair_ppl
            gain_per_param = delta / max(repair_params - base_params, 1)

            print(f" PPL={repair_ppl:.4f} Δ={delta:+.4f} params={repair_params/1e6:.1f}M", flush=True)

            seed_results["repairs"].append({
                "method": method, "K": K, "layers": [int(l) for l in layers],
                "ppl": float(repair_ppl), "delta": float(delta),
                "params": repair_params, "gain_per_param": float(gain_per_param),
            })
            del repair_model; torch.cuda.empty_cache()

    all_results.append(seed_results)
    del base_model; torch.cuda.empty_cache()

# ============================================================
# Summary
# ============================================================
print(f"\n{'=' * 60}")
print("REPAIR RESULTS")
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

# CRITICAL: SN vs CKA comparison
print(f"\n{'=' * 60}")
print("SN vs CKA STATISTICAL TEST")
print(f"{'=' * 60}")

for K in K_VALUES:
    sn_deltas = []
    cka_deltas = []
    for r in all_results:
        for repair in r["repairs"]:
            if repair["method"] == "sn" and repair["K"] == K:
                sn_deltas.append(repair["delta"])
            if repair["method"] == "cka" and repair["K"] == K:
                cka_deltas.append(repair["delta"])

    if len(sn_deltas) >= 2 and len(cka_deltas) >= 2:
        t, p = stats.ttest_rel(sn_deltas, cka_deltas)
        d = (np.mean(sn_deltas) - np.mean(cka_deltas)) / max(
            np.sqrt((np.var(sn_deltas) + np.var(cka_deltas)) / 2), 1e-10)
        sn_wins = np.mean(sn_deltas) > np.mean(cka_deltas)
        print(f"  K={K}: SN={np.mean(sn_deltas):+.4f} CKA={np.mean(cka_deltas):+.4f} "
              f"SN wins={sn_wins} t={t:.2f} p={p:.4f} d={d:.3f}")

with open("/root/results/repair_final.json", "w") as f:
    json.dump({"config": {"DM": DM, "NH": NH, "NL": NL, "NG": NG_BASE, "K": K_VALUES},
               "results": all_results}, f, indent=2)
print(f"\nSaved to /root/results/repair_final.json")
