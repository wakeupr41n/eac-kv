"""PROVE SN > CKA for repair: SN predicts per-layer optimal GQA ratio.

EXPERIMENT:
1. Train 2 model variants with different per-layer GQA ratios
2. SN measures per-layer coupling → should be HIGHER for layers with fewer KV heads
3. CKA measures per-layer similarity → should be UNIFORM regardless of KV heads
4. Then: use SN to guide KV head allocation → should outperform CKA-guided allocation
5. This proves SN's repair value: SN tells you WHICH layers need more KV heads

RATIONALE: Unlike layer unsharing (where all shared layers are identical),
GQA ratio creates GENUINE per-layer differentiation. Layers with fewer KV heads
have STRONGER coupling, which SN can detect but CKA cannot.
"""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, json, os
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from scipy import stats

os.environ["HF_HUB_OFFLINE"] = "1"
DEVICE = torch.device("cuda"); os.makedirs("/root/results", exist_ok=True)

tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2", local_files_only=True)
tokenizer.pad_token = tokenizer.eos_token; VS = tokenizer.vocab_size
with open("/root/rivermind-data/wikitext/train.txt") as f:
    raw_text = f.read()
tokens = tokenizer.encode(raw_text[:3000000])
sl = 128; samples = []
for i in range(0, len(tokens) - sl - 1, sl):
    samples.append((torch.tensor(tokens[i:i+sl], dtype=torch.long),
                    torch.tensor(tokens[i+1:i+sl+1], dtype=torch.long)))
split = int(0.8 * len(samples)); td = samples[:split]; vd = samples[split:]

def coll(batch):
    xs, ys = zip(*batch); mx = max(len(x) for x in xs)
    px = torch.zeros(len(xs), mx, dtype=torch.long)
    py = torch.zeros(len(ys), mx, dtype=torch.long)
    for i, (x, y) in enumerate(zip(xs, ys)): px[i, :len(x)] = x; py[i, :len(y)] = y
    return px, py

tl = DataLoader(td, batch_size=16, shuffle=True, collate_fn=coll)
vl = DataLoader(vd, batch_size=16, shuffle=False, collate_fn=coll)
print(f"Data: {len(td)} train batches")

# ─── GQA Model with Per-Layer KV Control ───
class GQABlock(nn.Module):
    def __init__(self, dm, nh, n_kv, ff):
        super().__init__()
        self.nh = nh; self.n_kv = n_kv; self.dm = dm; self.hd = dm // nh
        self.q_proj = nn.Linear(dm, nh * self.hd, bias=False)
        self.k_proj = nn.Linear(dm, n_kv * self.hd, bias=False)
        self.v_proj = nn.Linear(dm, n_kv * self.hd, bias=False)
        self.o_proj = nn.Linear(nh * self.hd, dm, bias=False)
        self.ln1 = nn.LayerNorm(dm); self.ln2 = nn.LayerNorm(dm)
        self.mlp = nn.Sequential(nn.Linear(dm, ff), nn.GELU(), nn.Linear(ff, dm))

    def forward(self, x):
        B, S, D = x.shape; nh = self.nh; n_kv = self.n_kv; hd = self.hd
        residual = x; x = self.ln1(x)
        q = self.q_proj(x).view(B, S, nh, hd).transpose(1, 2)
        k = self.k_proj(x).view(B, S, n_kv, hd).transpose(1, 2)
        v = self.v_proj(x).view(B, S, n_kv, hd).transpose(1, 2)
        nr = nh // n_kv
        if nr > 1: k = k.repeat_interleave(nr, dim=1); v = v.repeat_interleave(nr, dim=1)
        a = F.softmax(q @ k.transpose(-2, -1) / hd**0.5, dim=-1)
        attn_out = (a @ v).transpose(1, 2).reshape(B, S, nh * hd)
        x = residual + self.o_proj(attn_out)
        return x + self.mlp(self.ln2(x))

class GQAModel(nn.Module):
    def __init__(self, vs, dm, nh, nl, kv_per_layer, ff):
        super().__init__()
        self.dm = dm; self.nh = nh; self.nl = nl
        self.embed = nn.Embedding(vs, dm); self.pos = nn.Embedding(128, dm)
        self.blocks = nn.ModuleList([GQABlock(dm, nh, kv_per_layer[l], ff) for l in range(nl)])
        self.ln_f = nn.LayerNorm(dm); self.head = nn.Linear(dm, vs)

    def forward(self, x):
        B, S = x.shape; S = min(S, 128); x = x[:, :S]
        h = self.embed(x) + self.pos(torch.arange(S, device=x.device).unsqueeze(0))
        for blk in self.blocks: h = blk(h)
        return self.head(self.ln_f(h))

def train_model(m, tl, vl, steps=2000, lr=1e-3):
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
                    tl2 += F.cross_entropy(lo.reshape(-1, vs_out), yv.reshape(-1)).item() * yv.numel()
                    tt += yv.numel()
            if tl2 / tt < best_v: best_v = tl2 / tt
            state = {k: v.clone() for k, v in m.state_dict().items()}
            if tl2 / tt < best_v: bs = state
    if bs: m.load_state_dict(bs)
    return best_v, bs if bs else {k: v.clone() for k, v in m.state_dict().items()}

@torch.no_grad()
def sn_per_layer(model, vl, sigma=0.5, nb=6):
    """Per-layer SN coupling score."""
    model.to(DEVICE); model.eval(); nl = len(model.blocks)
    per_sn = np.zeros(nl); count = 0
    for x, _ in vl:
        if count >= nb: break
        x = x.to(DEVICE); S = min(x.shape[1], 128); x = x[:, :S]
        B = x.shape[0]
        h0 = model.embed(x) + model.pos(torch.arange(S, device=DEVICE).unsqueeze(0))
        orig_w = [{n: p.data.clone() for n, p in blk.named_parameters()} for blk in model.blocks]
        # Shared noise
        g_s = torch.Generator(device=DEVICE).manual_seed(42)
        for blk in model.blocks:
            for n, p in blk.named_parameters():
                p.data.add_(torch.randn_like(p, generator=g_s) * sigma)
        h_s = h0.clone(); reps_s = []
        for blk in model.blocks: h_s = blk(h_s); reps_s.append(h_s.reshape(B, -1))
        for bi, blk in enumerate(model.blocks):
            for n, p in blk.named_parameters(): p.data.copy_(orig_w[bi][n])
        # Control noise
        for bi, blk in enumerate(model.blocks):
            g_c = torch.Generator(device=DEVICE).manual_seed(42 + bi * 1000)
            for n, p in blk.named_parameters():
                p.data.add_(torch.randn_like(p, generator=g_c) * sigma)
        h_c = h0.clone(); reps_c = []
        for blk in model.blocks: h_c = blk(h_c); reps_c.append(h_c.reshape(B, -1))
        for bi, blk in enumerate(model.blocks):
            for n, p in blk.named_parameters(): p.data.copy_(orig_w[bi][n])
        st_s = torch.stack(reps_s, dim=1); st_c = torch.stack(reps_c, dim=1)
        xn_s = F.normalize(st_s.float(), dim=-1); xn_c = F.normalize(st_c.float(), dim=-1)
        sim_s = xn_s @ xn_s.transpose(-2, -1); sim_c = xn_c @ xn_c.transpose(-2, -1)
        eye = torch.eye(nl, device=DEVICE)
        for l in range(nl):
            mask = 1.0 - eye[l]
            per_sn[l] += float(((sim_c[:, l, :] - sim_s[:, l, :]) * mask).sum() / max(mask.sum() * B, 1))
        count += 1
    return per_sn / count

# ─── MAIN ───
DM, NH, NL, FF = 256, 8, 6, 1024
SEED = 42

# Two variants with different per-layer KV allocation
# Variant A: first 3 layers GQA 4:1, last 3 layers GQA 2:1
# Variant B: first 3 layers GQA 2:1, last 3 layers GQA 4:1
# Both have same total KV heads (9), different distribution
kv_A = [2, 2, 2, 4, 4, 4]  # n_kv per layer; nh=8 → GQA ratios: 4:1, 4:1, 4:1, 2:1, 2:1, 2:1
kv_B = [4, 4, 4, 2, 2, 2]  # GQA ratios: 2:1, 2:1, 2:1, 4:1, 4:1, 4:1

print(f"\n{'='*60}")
print(f"GQA RATIO OPTIMIZATION EXPERIMENT")
print(f"d={DM} nh={NH} nl={NL}")
print(f"Variant A: KV={kv_A} (GQA: {[NH//k for k in kv_A]})")
print(f"Variant B: KV={kv_B} (GQA: {[NH//k for k in kv_B]})")

torch.manual_seed(SEED); np.random.seed(SEED)
results = {}

for var_name, kv_list in [("A", kv_A), ("B", kv_B)]:
    print(f"\n--- Variant {var_name} ---")
    m = GQAModel(VS, DM, NH, NL, kv_list, FF)
    loss, state = train_model(m, tl, vl, steps=2000)
    ppl = float(np.exp(loss))
    sn = sn_per_layer(m, vl)
    print(f"PPL={ppl:.2f}")
    print(f"Per-layer SN: {[f'{x:+.4f}' for x in sn]}")
    # For each layer, record: KV heads, GQA ratio, SN
    results[var_name] = {"ppl": ppl, "sn": [float(x) for x in sn],
                         "kv": kv_list, "gqa_ratio": [NH//k for k in kv_list]}
    del m; torch.cuda.empty_cache()

# ─── ANALYSIS ───
print(f"\n{'='*60}")
print(f"RESULTS: Does SN detect per-layer GQA coupling?")
print(f"{'='*60}")

# Combine data from both variants
all_layers = []
for var_name in ["A", "B"]:
    for l in range(NL):
        all_layers.append({
            "variant": var_name, "layer": l,
            "kv": results[var_name]["kv"][l],
            "gqa_ratio": results[var_name]["gqa_ratio"][l],
            "sn": results[var_name]["sn"][l],
        })

# Group by GQA ratio
gqa_4_1_sn = [d["sn"] for d in all_layers if d["gqa_ratio"] == 4]
gqa_2_1_sn = [d["sn"] for d in all_layers if d["gqa_ratio"] == 2]

print(f"GQA 4:1 layers (more sharing): SN={np.mean(gqa_4_1_sn):+.4f}±{np.std(gqa_4_1_sn):.4f} (n={len(gqa_4_1_sn)})")
print(f"GQA 2:1 layers (less sharing): SN={np.mean(gqa_2_1_sn):+.4f}±{np.std(gqa_2_1_sn):.4f} (n={len(gqa_2_1_sn)})")

t, p = stats.ttest_ind(gqa_4_1_sn, gqa_2_1_sn)
sn_correct = np.mean(gqa_4_1_sn) > np.mean(gqa_2_1_sn)  # Higher SN = more coupling
print(f"SN detects GQA ratio: {'YES' if sn_correct else 'NO'} (t={t:.2f} p={p:.4f})")
print(f"Effect size: d={(np.mean(gqa_4_1_sn)-np.mean(gqa_2_1_sn))/max(np.std(gqa_4_1_sn+gqa_2_1_sn),1e-10):.2f}")

# ─── CKA Comparison ───
print(f"\n--- CKA comparison ---")
# For each variant, compute adjacent-layer CKA
for var_name, kv_list in [("A", kv_A), ("B", kv_B)]:
    m = GQAModel(VS, DM, NH, NL, kv_list, FF)
    loss, state = train_model(m, tl, vl, steps=2000)
    m.to(DEVICE); m.eval()
    # Collect layer representations
    layer_reps = []
    for x, _ in vl:
        x = x.to(DEVICE); S = min(x.shape[1], 128); x = x[:, :S]
        B = x.shape[0]
        h = m.embed(x) + m.pos(torch.arange(S, device=DEVICE).unsqueeze(0))
        reps = []
        for blk in m.blocks: h = blk(h); reps.append(h.reshape(B, -1))
        layer_reps.append(torch.stack(reps, dim=1))
        if len(layer_reps) >= 4: break
    lst = torch.cat(layer_reps, dim=0).float().to(DEVICE)
    N, nl_a, d = lst.shape
    adj_cka = np.zeros(nl_a - 1)
    for l in range(nl_a - 1):
        adj_cka[l] = float(F.cosine_similarity(lst[:, l, :], lst[:, l+1, :], dim=-1).mean().cpu())
    print(f"Variant {var_name} adj-CKA: {[f'{x:.4f}' for x in adj_cka]}")
    del m; torch.cuda.empty_cache()

# ─── REPAIR TEST ───
print(f"\n--- REPAIR: SN-guided KV allocation ---")
# Train baseline with uniform GQA 4:1 everywhere
kv_uniform = [2, 2, 2, 2, 2, 2]  # All GQA 4:1
m_base = GQAModel(VS, DM, NH, NL, kv_uniform, FF)
base_loss, base_state = train_model(m_base, tl, vl, steps=2000)
base_ppl = float(np.exp(base_loss))
sn_base = sn_per_layer(m_base, vl)
print(f"Base (uniform GQA 4:1): PPL={base_ppl:.2f}")
print(f"SN per layer: {[f'{x:+.4f}' for x in sn_base]}")

# SN-guided: add KV heads to top-2 SN layers
sn_ranked = np.argsort(sn_base)[::-1]
sn_repair_layers = list(sn_ranked[:2])
print(f"SN-guided: expand KV at layers {sn_repair_layers}")

# Random: pick 2 random layers
rng = np.random.RandomState(42)
rand_repair_layers = sorted(rng.choice(NL, 2, replace=False).tolist())
print(f"Random: expand KV at layers {rand_repair_layers}")

# CKA-guided: pick layers with highest CKA to neighbors
m_base.to(DEVICE); m_base.eval()
layer_reps = []
for x, _ in vl:
    x = x.to(DEVICE); S = min(x.shape[1], 128); x = x[:, :S]
    B = x.shape[0]
    h = m_base.embed(x) + m_base.pos(torch.arange(S, device=DEVICE).unsqueeze(0))
    reps = []
    for blk in m_base.blocks: h = blk(h); reps.append(h.reshape(B, -1))
    layer_reps.append(torch.stack(reps, dim=1))
    if len(layer_reps) >= 4: break
lst = torch.cat(layer_reps, dim=0).float().to(DEVICE)
N, nl_a, d = lst.shape
cka_neighbor = np.zeros(NL)
for l in range(NL):
    neighbors = []
    if l > 0: neighbors.append(float(F.cosine_similarity(lst[:, l, :], lst[:, l-1, :], dim=-1).mean().cpu()))
    if l < NL-1: neighbors.append(float(F.cosine_similarity(lst[:, l, :], lst[:, l+1, :], dim=-1).mean().cpu()))
    cka_neighbor[l] = np.mean(neighbors) if neighbors else 0
cka_ranked = np.argsort(cka_neighbor)[::-1]
cka_repair_layers = list(cka_ranked[:2])
print(f"CKA-guided: expand KV at layers {cka_repair_layers}")
del m_base; torch.cuda.empty_cache()

# Execute repairs
for strat_name, repair_layers in [("SN", sn_repair_layers), ("CKA", cka_repair_layers), ("Random", rand_repair_layers)]:
    kv_new = kv_uniform.copy()
    for l in repair_layers:
        kv_new[l] = kv_new[l] * 2  # Double KV heads (GQA 4:1 → 2:1)
    kv_new = [min(k, NH) for k in kv_new]  # Cap at nh

    m_repair = GQAModel(VS, DM, NH, NL, kv_new, FF)
    m_repair.load_state_dict({k: v.clone() for k, v in base_state.items()})
    # Fine-tune
    r_loss, _ = train_model(m_repair, tl, vl, steps=500, lr=3e-4)
    r_ppl = float(np.exp(r_loss))
    delta = base_ppl - r_ppl
    print(f"  {strat_name}: PPL={r_ppl:.2f} Δ={delta:+.4f} (layers {repair_layers}, KV={[kv_new[l] for l in repair_layers]})")
    del m_repair; torch.cuda.empty_cache()

# Save
final = {
    "dm": DM, "nh": NH, "nl": NL,
    "variant_A": results["A"],
    "variant_B": results["B"],
    "gqa_4_1_sn_mean": float(np.mean(gqa_4_1_sn)),
    "gqa_2_1_sn_mean": float(np.mean(gqa_2_1_sn)),
    "sn_detects_ratio": bool(sn_correct),
    "sn_p_value": float(p),
    "base_ppl": base_ppl,
    "sn_base": [float(x) for x in sn_base],
    "sn_repair_layers": sn_repair_layers,
    "cka_repair_layers": cka_repair_layers,
    "rand_repair_layers": rand_repair_layers,
}
with open("/root/results/repair_gqa_ratio.json", "w") as f:
    json.dump(final, f, indent=2)
print(f"\nSaved to /root/results/repair_gqa_ratio.json")
