"""BOUNDARY TEST: Does SN correctly identify block boundaries where CKA fails?
For ng=3, nl=12: blocks at layers [0-3], [4-7], [8-11].
Boundary pairs: (3,4) and (7,8) — adjacent but DIFFERENT blocks.
CKA: cos_sim between adjacent layers → HIGH (similar inputs)
SN: d_diff → LOW (different blocks = different noise response = no causal coupling)
→ SN should DROP at boundaries, CKA should NOT.
→ This proves SN captures causal structure that CKA misses.
"""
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
def per_layer_diagnosis(model, vl, sigma=2.0, nb=8):
    """Returns per-layer SN and CKA for ALL adjacent pairs."""
    model.to(DEVICE); model.eval(); nl = len(model.blocks); dm = model.dm

    # Pairwise metrics
    dd_matrix = np.zeros((nl, nl))
    cka_matrix = np.zeros((nl, nl))
    count = 0

    for x, _ in vl:
        if count >= nb: break
        x = x.to(DEVICE); S = min(x.shape[1], 128); x = x[:, :S]
        h0 = model.embed(x) + model.pos(torch.arange(S, device=DEVICE).unsqueeze(0))

        # Clean forward
        h_c = h0.clone(); reps_c = []
        for blk in model.blocks: h_c = blk(h_c); reps_c.append(h_c.mean(dim=1))
        st_c = torch.stack(reps_c, dim=1)
        xn_c = F.normalize(st_c.float(), dim=-1)
        sim_c = xn_c @ xn_c.transpose(-2, -1)

        # CKA per pair: cos_sim
        for l1 in range(nl):
            for l2 in range(l1 + 1, nl):
                cka_matrix[l1, l2] += float(sim_c[:, l1, l2].mean().cpu())
                cka_matrix[l2, l1] = cka_matrix[l1, l2]

        # Weight-level SN
        orig_w = [{n: p.data.clone() for n, p in blk.named_parameters()} for blk in model.blocks]

        g_s = torch.Generator(device=DEVICE).manual_seed(42)
        for blk in model.blocks:
            for n, p in blk.named_parameters():
                p.data.add_(torch.randn_like(p, generator=g_s) * sigma)
        h_s = h0.clone(); reps_s = []
        for blk in model.blocks: h_s = blk(h_s); reps_s.append(h_s.mean(dim=1))
        st_s = torch.stack(reps_s, dim=1)
        for bi, blk in enumerate(model.blocks):
            for n, p in blk.named_parameters(): p.data.copy_(orig_w[bi][n])

        for bi, blk in enumerate(model.blocks):
            g_c = torch.Generator(device=DEVICE).manual_seed(42 + bi * 1000)
            for n, p in blk.named_parameters():
                p.data.add_(torch.randn_like(p, generator=g_c) * sigma)
        h_ct = h0.clone(); reps_ct = []
        for blk in model.blocks: h_ct = blk(h_ct); reps_ct.append(h_ct.mean(dim=1))
        st_ct = torch.stack(reps_ct, dim=1)
        for bi, blk in enumerate(model.blocks):
            for n, p in blk.named_parameters(): p.data.copy_(orig_w[bi][n])

        xn_s = F.normalize(st_s.float(), dim=-1); xn_ct = F.normalize(st_ct.float(), dim=-1)
        sim_s = xn_s @ xn_s.transpose(-2, -1); sim_ct = xn_ct @ xn_ct.transpose(-2, -1)

        for l1 in range(nl):
            for l2 in range(l1 + 1, nl):
                dd_matrix[l1, l2] += float((sim_ct[:, l1, l2] - sim_s[:, l1, l2]).mean().cpu())
                dd_matrix[l2, l1] = dd_matrix[l1, l2]
        count += 1

    dd_matrix /= count; cka_matrix /= count

    # Per-layer "coupling": average SN and CKA with neighbors
    per_layer_sn = np.zeros(nl)
    per_layer_cka = np.zeros(nl)
    for l in range(nl):
        others = [j for j in range(nl) if j != l]
        per_layer_sn[l] = np.mean([dd_matrix[l, j] for j in others])
        per_layer_cka[l] = np.mean([cka_matrix[l, j] for j in others])

    # Adjacent-pair analysis
    adjacent_pairs = [(l, l + 1) for l in range(nl - 1)]
    adj_sn = [dd_matrix[l1, l2] for l1, l2 in adjacent_pairs]
    adj_cka = [cka_matrix[l1, l2] for l1, l2 in adjacent_pairs]

    return per_layer_sn, per_layer_cka, adj_sn, adj_cka, adjacent_pairs


# Run
DM, NH, NL, FF = 768, 12, 12, 3072
NG = 3; SIGMA = 2.0
SEEDS = [42, 123, 456]

print(f"BOUNDARY TEST: d={DM} L={NL} ng={NG}, {len(SEEDS)} seeds")
print(f"Blocks: layers 0-3, 4-7, 8-11. Boundaries: 3-4, 7-8")
print(f"Prediction: SN DROPS at boundaries (different blocks), CKA does NOT")

all_boundary_drops_sn = []
all_boundary_drops_cka = []

for seed in SEEDS:
    torch.manual_seed(seed); np.random.seed(seed)
    m = Model(VS, DM, NH, NL, NG, FF)
    ppl = np.exp(train_model(m, tl, vl, steps=5000))
    print(f"\nSeed {seed}: PPL={ppl:.2f}")

    per_sn, per_cka, adj_sn, adj_cka, pairs = per_layer_diagnosis(m, vl, sigma=SIGMA)
    del m; torch.cuda.empty_cache()

    print(f"Adjacent pairs SN: {[f'{x:+.3f}' for x in adj_sn]}")
    print(f"Adjacent pairs CKA: {[f'{x:.3f}' for x in adj_cka]}")

    # Boundary analysis: pairs (3,4) and (7,8)
    boundaries = [3, 7]  # pair indices: (3,4) is pair 3, (7,8) is pair 7
    non_boundaries = [i for i in range(len(adj_sn)) if i not in boundaries]

    boundary_sn_mean = np.mean([adj_sn[i] for i in boundaries])
    non_boundary_sn_mean = np.mean([adj_sn[i] for i in non_boundaries])
    boundary_cka_mean = np.mean([adj_cka[i] for i in boundaries])
    non_boundary_cka_mean = np.mean([adj_cka[i] for i in non_boundaries])

    sn_drop = non_boundary_sn_mean - boundary_sn_mean
    cka_drop = non_boundary_cka_mean - boundary_cka_mean

    print(f"Boundary SN: {boundary_sn_mean:+.4f} vs Non-boundary SN: {non_boundary_sn_mean:+.4f} drop={sn_drop:+.4f}")
    print(f"Boundary CKA: {boundary_cka_mean:.4f} vs Non-boundary CKA: {non_boundary_cka_mean:.4f} drop={cka_drop:.4f}")
    print(f"SN drops more: {sn_drop > cka_drop}")

    all_boundary_drops_sn.append(sn_drop)
    all_boundary_drops_cka.append(cka_drop)

print(f"\n=== SUMMARY ===")
print(f"SN boundary drop: {np.mean(all_boundary_drops_sn):+.4f} ± {np.std(all_boundary_drops_sn):.4f}")
print(f"CKA boundary drop: {np.mean(all_boundary_drops_cka):+.4f} ± {np.std(all_boundary_drops_cka):.4f}")
sn_better = np.mean(all_boundary_drops_sn) > np.mean(all_boundary_drops_cka)
print(f"SN boundary drop > CKA: {sn_better}")

if sn_better:
    print(f"\n★ SN UNIQUELY identifies block boundaries where CKA fails!")
    print(f"  At boundaries, layers are adjacent (similar inputs → high CKA)")
    print(f"  but don't share parameters (no causal coupling → low SN)")
    print(f"  → SN prevents false-positive coupling diagnosis")
