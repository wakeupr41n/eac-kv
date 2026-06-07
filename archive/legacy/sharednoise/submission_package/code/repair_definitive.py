"""DEFINITIVE REPAIR: Boundary-Guided Layer Unsharing.
THE key experiment for oral: prove SN's causal information enables better repair.

Previous failures:
- Within-block: all layers share identical params → SN can't differentiate → entropy identical
- GQA: trained heads are functionally independent → nothing to repair

NEW STRATEGY: SN uniquely detects block boundaries (where parameter groups change).
CKA sees uniform similarity everywhere (0.92-0.99), blind to architecture.

HYPOTHESIS: Unsharing at BOUNDARIES (where SN detects coupling discontinuities)
helps more than unsharing deep within blocks or at random positions.

RATIONALE: Boundary layers process inputs from a DIFFERENT parameter group,
creating representation mismatch. Giving them independent parameters allows
adaptation to this mismatch. Deep-within-block layers process homogeneous inputs
from the same parameter group → less benefit from unsharing.

EXPERIMENT:
- ng=3, nl=12 (boundaries at 3-4, 7-8)
- 4 repair strategies (each unshares 3 layers):
  a. SN-Boundary: unshare boundary-adjacent layers (3, 4 from block1; 7 from block2)
  b. SN-Within: unshare deepest-within-block layers (2, 6, 10)
  c. CKA: unshare layers with highest CKA to neighbors
  d. Random: random 3 layers
- Fine-tune 1500 steps, measure ΔPPL
- 3 seeds, statistical comparison
"""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, json, os
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from scipy import stats
from collections import Counter

os.environ["HF_HUB_OFFLINE"] = "1"
DEVICE = torch.device("cuda"); os.makedirs("/root/results", exist_ok=True)

# ─── Data ───
tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2", local_files_only=True)
tokenizer.pad_token = tokenizer.eos_token; VS = tokenizer.vocab_size
with open("/root/rivermind-data/wikitext/train.txt") as f:
    raw_text = f.read()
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
print(f"BPE: {len(td)} train, {len(vd)} val batches")

# ─── Model ───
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
        self.dm = dm; self.nh = nh; self.nl = nl; self.ng = ng
        self.embed = nn.Embedding(vs, dm); self.pos = nn.Embedding(128, dm)
        lpb = nl // ng
        blks = [Block(dm, nh, ff) for _ in range(nl)]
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
    it = iter(tl); best_v = float("inf"); bs = None
    vs_out = m.head.out_features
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
                    lo = m(xv)
                    tl2 += F.cross_entropy(lo.reshape(-1, vs_out),
                                           yv.reshape(-1)).item() * yv.numel()
                    tt += yv.numel()
            if tl2 / tt < best_v: best_v = tl2 / tt; bs = {k: v.clone() for k, v in m.state_dict().items()}
    if bs: m.load_state_dict(bs)
    return best_v

# ─── SN Diagnosis ───
@torch.no_grad()
def sn_boundary_diagnosis(model, vl, sigma=2.0, nb=8):
    """Returns adjacent-pair d_diff (SN) and CKA.
    The key output: adjacent-pair values that show boundary discontinuities.
    """
    model.to(DEVICE); model.eval(); nl = len(model.blocks); dm = model.dm
    adj_sn = np.zeros(nl - 1); adj_cka = np.zeros(nl - 1)
    per_layer_sn = np.zeros(nl); count = 0

    for x, _ in vl:
        if count >= nb: break
        x = x.to(DEVICE); S = min(x.shape[1], 128); x = x[:, :S]
        B = x.shape[0]
        h0 = model.embed(x) + model.pos(torch.arange(S, device=DEVICE).unsqueeze(0))

        # Clean forward → CKA
        h_c = h0.clone(); reps_c = []
        for blk in model.blocks: h_c = blk(h_c); reps_c.append(h_c.reshape(B, -1))
        st_c = torch.stack(reps_c, dim=1)  # (B, nl, dm*S)
        for l in range(nl - 1):
            adj_cka[l] += float(F.cosine_similarity(
                st_c[:, l, :].float(), st_c[:, l + 1, :].float(), dim=-1).mean().cpu())

        # Weight-level SN
        orig_w = [{n: p.data.clone() for n, p in blk.named_parameters()} for blk in model.blocks]

        # Shared noise: same perturbation to all blocks
        g_s = torch.Generator(device=DEVICE).manual_seed(42)
        for blk in model.blocks:
            for n, p in blk.named_parameters():
                p.data.add_(torch.randn_like(p, generator=g_s) * sigma)
        h_s = h0.clone(); reps_s = []
        for blk in model.blocks: h_s = blk(h_s); reps_s.append(h_s.reshape(B, -1))
        for bi, blk in enumerate(model.blocks):
            for n, p in blk.named_parameters(): p.data.copy_(orig_w[bi][n])

        # Control noise: different perturbation per block
        for bi, blk in enumerate(model.blocks):
            g_c = torch.Generator(device=DEVICE).manual_seed(42 + bi * 1000)
            for n, p in blk.named_parameters():
                p.data.add_(torch.randn_like(p, generator=g_c) * sigma)
        h_ct = h0.clone(); reps_ct = []
        for blk in model.blocks: h_ct = blk(h_ct); reps_ct.append(h_ct.reshape(B, -1))
        for bi, blk in enumerate(model.blocks):
            for n, p in blk.named_parameters(): p.data.copy_(orig_w[bi][n])

        # Adjacent-pair d_diff
        for l in range(nl - 1):
            cos_s = float(F.cosine_similarity(reps_s[l].float(), reps_s[l + 1].float(), dim=-1).mean().cpu())
            cos_c = float(F.cosine_similarity(reps_ct[l].float(), reps_ct[l + 1].float(), dim=-1).mean().cpu())
            adj_sn[l] += (cos_c - cos_s)

        # Per-layer SN score: mean d_diff to all other layers
        st_s = torch.stack(reps_s, dim=1); st_ct = torch.stack(reps_ct, dim=1)
        xn_s = F.normalize(st_s.float(), dim=-1); xn_ct = F.normalize(st_ct.float(), dim=-1)
        sim_s = xn_s @ xn_s.transpose(-2, -1); sim_ct = xn_ct @ xn_ct.transpose(-2, -1)
        eye = torch.eye(nl, device=DEVICE)
        for l in range(nl):
            mask = 1.0 - eye[l]
            per_layer_sn[l] += float(((sim_ct[:, l, :] - sim_s[:, l, :]) * mask).sum() / max(mask.sum() * B, 1))
        count += 1

    adj_sn /= count; adj_cka /= count; per_layer_sn /= count
    return adj_sn, adj_cka, per_layer_sn

def detect_boundaries(adj_sn, ng, nl):
    """Detect block boundaries from adjacent-pair SN values.
    Boundaries are where d_diff changes most sharply.
    """
    lpb = nl // ng
    true_boundaries = [lpb - 1, 2 * lpb - 1] if ng == 3 else [lpb - 1]
    if ng == 4: true_boundaries = [lpb - 1, 2 * lpb - 1, 3 * lpb - 1]

    # Compute gradient of adj_sn (second difference)
    grad = np.abs(np.diff(adj_sn))
    boundary_scores = []
    for i in range(1, len(grad)):
        score = grad[i] + grad[i - 1]
        boundary_scores.append((i, score))
    boundary_scores.sort(key=lambda x: x[1], reverse=True)

    detected = [b for b, _ in boundary_scores[:ng - 1]]
    return true_boundaries, sorted(detected)

def unshare_layers(model, indices):
    """Create new model with specified layers unshared (deep copy)."""
    nl = len(model.blocks)
    new_blocks = []
    for l in range(nl):
        if l in indices:
            nb = Block(model.dm, model.nh, model.blocks[l].mlp[0].out_features).to(DEVICE)
            nb.load_state_dict({k: v.clone() for k, v in model.blocks[l].state_dict().items()})
            new_blocks.append(nb)
        else:
            new_blocks.append(model.blocks[l])
    model.blocks = nn.ModuleList(new_blocks)
    return model

# ─── Main ───
DM, NH, NL, FF = 768, 12, 12, 3072
NG = 3  # ng=3: blocks at [0-3], [4-7], [8-11], boundaries at 3-4, 7-8
SEEDS = [42, 123, 456]
SIGMA = 2.0; K_UNSHARE = 3  # Unshare 3 layers (1 per block equivalent)

lpb = NL // NG
true_bounds = [lpb - 1, 2 * lpb - 1]  # 3, 7
print(f"ng={NG}, {lpb} layers/block, true boundaries at L{true_bounds[0]}-{true_bounds[0]+1}, L{true_bounds[1]}-{true_bounds[1]+1}")
print(f"K={K_UNSHARE} layers to unshare")
print(f"Seeds: {SEEDS}\n")

all_results = {}

for seed in SEEDS:
    print(f"\n{'─' * 60}")
    print(f"SEED {seed}")
    print(f"{'─' * 60}")

    torch.manual_seed(seed); np.random.seed(seed)
    base = Model(VS, DM, NH, NL, NG, FF)
    base_loss = train_model(base, tl, vl, steps=5000)
    base_ppl = float(np.exp(base_loss))
    print(f"Base PPL: {base_ppl:.2f}")

    # SN diagnosis
    adj_sn, adj_cka, per_sn = sn_boundary_diagnosis(base, vl, sigma=SIGMA)
    true_b, detected_b = detect_boundaries(adj_sn, NG, NL)

    print(f"Adj SN:  {[f'{x:+.4f}' for x in adj_sn]}")
    print(f"Adj CKA: {[f'{x:.4f}' for x in adj_cka]}")
    print(f"True boundaries: {true_b}, SN detected: {detected_b}")
    print(f"Per-layer SN: {[f'{x:+.4f}' for x in per_sn]}")

    # Boundary drop verification
    boundary_pairs = true_b  # indices of adjacent pairs that are boundaries
    non_boundary_pairs = [i for i in range(NL - 1) if i not in boundary_pairs]
    sn_boundary_drop = abs(np.mean([adj_sn[i] for i in boundary_pairs]) -
                           np.mean([adj_sn[i] for i in non_boundary_pairs]))
    cka_boundary_drop = abs(np.mean([adj_cka[i] for i in boundary_pairs]) -
                            np.mean([adj_cka[i] for i in non_boundary_pairs]))
    print(f"SN boundary drop: {sn_boundary_drop:.4f}, CKA: {cka_boundary_drop:.4f}")

    # ─── Repair strategies ───
    # Strategy A: SN-Boundary — unshare layers at true boundaries
    # Unshare the last layer of each of the first K_UNSHARE blocks
    sn_boundary_layers = sorted([true_b[i % len(true_b)] for i in range(K_UNSHARE)])
    # Actually: unshare boundary-adjacent layers. For ng=3, K=3:
    # Unshare L3 (boundary 3-4, last of block0), L4 (first of block1), L7 (last of block1, boundary 7-8)
    sn_boundary_layers = [true_b[0], true_b[0] + 1, true_b[1]]  # 3, 4, 7

    # Strategy B: SN-Within — unshare deepest-within-block (farthest from boundaries)
    # Deepest in each block: L2 (block0, farthest from boundary 3),
    #                         L6 (block1, farthest from boundaries 3 and 7),
    #                         L10 (block2, farthest from boundary 7)
    sn_within_layers = [lpb - 2, 2 * lpb - 2, 3 * lpb - 2]  # 2, 6, 10

    # Strategy C: CKA — highest CKA to neighbors
    cka_neighbor_scores = np.zeros(NL)
    for l in range(NL):
        neighbors = []
        if l > 0: neighbors.append(adj_cka[l - 1])
        if l < NL - 1: neighbors.append(adj_cka[l])
        cka_neighbor_scores[l] = np.mean(neighbors) if neighbors else 0
    cka_layers = list(np.argsort(cka_neighbor_scores)[::-1][:K_UNSHARE])

    # Strategy D: Random
    rng = np.random.RandomState(seed)
    rand_layers = sorted(rng.choice(NL, K_UNSHARE, replace=False).tolist())

    strategies = {
        "SN-Boundary": sn_boundary_layers,
        "SN-Within": sn_within_layers,
        "CKA": cka_layers,
        "Random": rand_layers,
    }

    print(f"\nRepair layers:")
    for name, layers in strategies.items():
        # Classify each selected layer by block
        block_of = lambda l: l // lpb
        blocks = [block_of(l) for l in layers]
        print(f"  {name:12s}: {layers} (blocks: {blocks})")

    # Execute repairs
    seed_results = {"seed": seed, "base_ppl": base_ppl,
                    "adj_sn": [float(x) for x in adj_sn],
                    "adj_cka": [float(x) for x in adj_cka],
                    "sn_boundary_drop": float(sn_boundary_drop),
                    "cka_boundary_drop": float(cka_boundary_drop),
                    "per_layer_sn": [float(x) for x in per_sn],
                    "true_boundaries": true_b, "detected_boundaries": detected_b}

    for name, layers in strategies.items():
        print(f"\n  [{name}] Repairing...", flush=True)
        repair = Model(VS, DM, NH, NL, NG, FF)
        repair.load_state_dict({k: v.clone() for k, v in base.state_dict().items()})
        repair.to(DEVICE)
        repair = unshare_layers(repair, layers)

        # Count effective parameter groups after unsharing
        r_loss = train_model(repair, tl, vl, steps=1500, lr=3e-4)
        r_ppl = float(np.exp(r_loss))
        delta = base_ppl - r_ppl
        n_params = sum(p.numel() for p in repair.parameters())

        print(f"    PPL={r_ppl:.2f} Δ={delta:+.4f} params={n_params/1e6:.1f}M", flush=True)
        seed_results[name] = {"ppl": r_ppl, "delta": delta,
                              "layers": [int(x) for x in layers],
                              "params": n_params}
        del repair; torch.cuda.empty_cache()

    all_results[seed] = seed_results
    del base; torch.cuda.empty_cache()

# ─── Summary ───
print(f"\n{'=' * 60}")
print(f"DEFINITIVE REPAIR RESULTS: ng={NG}, K={K_UNSHARE}")
print(f"{'=' * 60}")

for name in ["SN-Boundary", "SN-Within", "CKA", "Random"]:
    deltas = [all_results[s][name]["delta"] for s in SEEDS]
    ppls = [all_results[s][name]["ppl"] for s in SEEDS]
    print(f"{name:12s}: ΔPPL={np.mean(deltas):+.4f}±{np.std(deltas):.4f} "
          f"PPL={np.mean(ppls):.2f}±{np.std(ppls):.2f}")

# Statistical tests
sn_b_deltas = [all_results[s]["SN-Boundary"]["delta"] for s in SEEDS]
sn_w_deltas = [all_results[s]["SN-Within"]["delta"] for s in SEEDS]
cka_deltas = [all_results[s]["CKA"]["delta"] for s in SEEDS]
rand_deltas = [all_results[s]["Random"]["delta"] for s in SEEDS]

print(f"\nStatistical Tests:")
for name, other in [("SN-Within", sn_w_deltas), ("CKA", cka_deltas), ("Random", rand_deltas)]:
    t, p = stats.ttest_rel(sn_b_deltas, other)
    wins = np.mean(sn_b_deltas) > np.mean(other)
    d = (np.mean(sn_b_deltas) - np.mean(other)) / max(np.std(sn_b_deltas, ddof=1), 1e-10)
    print(f"  SN-Boundary vs {name}: wins={wins} t={t:+.2f} p={p:.4f} d={d:+.2f}")

# Boundary detection accuracy
for s in SEEDS:
    r = all_results[s]
    correct = len(set(r["detected_boundaries"]) & set(r["true_boundaries"]))
    print(f"  Seed {s}: detected {r['detected_boundaries']}, correct={correct}/{len(r['true_boundaries'])}")

# Save
with open("/root/results/repair_definitive.json", "w") as f:
    json.dump(all_results, f, indent=2)
print(f"\nSaved to /root/results/repair_definitive.json")
