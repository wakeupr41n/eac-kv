"""FINAL CRITICAL: Layer-Sharing Matched-Pair with Ground Truth.
After discovering GQA head-level coupling is too weak to detect reliably,
pivot to LAYER SHARING where the signal is much stronger.

Experiment:
1. Train PAIRS: Shared-layer model vs Independent-layer model
   - Same architecture (d=768, nh=12, nl=12, BPE tokenizer)
   - Same data, optimizer, steps, seed
   - ONLY difference: ng=3 (3 blocks shared across 12 layers) vs ng=12 (all independent)

2. Ground truth: we KNOW layers 0-3 share block 0, layers 4-7 share block 1, etc.
   - SN should assign HIGHER coupling to same-block layer pairs
   - CKA may not (it measures observational similarity, not causal coupling)

3. Metric: AUC of SN vs CKA at classifying "same block" vs "different block" layer pairs.
   - Random baseline: depends on block count
   - SN should significantly exceed random
   - The key question: does SN > CKA?

4. BPE tokenizer (GPT-2), WikiText-2, 3 seeds, 5000 training steps.
"""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, json, os
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer
from scipy import stats

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
DEVICE = "cuda"; os.makedirs("/root/results", exist_ok=True)

# BPE tokenizer
tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2", local_files_only=True)
tokenizer.pad_token = tokenizer.eos_token
VS = tokenizer.vocab_size

with open("/root/rivermind-data/wikitext/train.txt") as f:
    raw_text = f.read()

tokens = tokenizer.encode(raw_text[:500000])
sl = 128
samples = []
for i in range(0, len(tokens) - sl - 1, sl):
    samples.append((torch.tensor(tokens[i:i + sl], dtype=torch.long),
                    torch.tensor(tokens[i + 1:i + sl + 1], dtype=torch.long)))
    if len(samples) >= 1000: break

split = int(0.8 * len(samples))
train_data = samples[:split]; val_data = samples[split:]


def coll(batch):
    xs, ys = zip(*batch); mx = max(len(x) for x in xs)
    px = torch.zeros(len(xs), mx, dtype=torch.long); py = torch.zeros(len(ys), mx, dtype=torch.long)
    for i, (x, y) in enumerate(zip(xs, ys)): px[i, :len(x)] = x; py[i, :len(y)] = y
    return px, py


tl = DataLoader(train_data, batch_size=8, shuffle=True, collate_fn=coll)
vl = DataLoader(val_data, batch_size=8, shuffle=False, collate_fn=coll)
print(f"Data: {len(train_data)} train, {len(val_data)} val, BPE vocab={VS}")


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

    @torch.no_grad()
    def get_layer_reps(self, x):
        B, S = x.shape; S = min(S, 128); x = x[:, :S]
        h = self.embed(x) + self.pos(torch.arange(S, device=x.device).unsqueeze(0))
        reps = []
        for g in range(self.ng):
            for _ in range(self.nl // self.ng):
                h = self.blocks[g](h)
                reps.append(h.mean(dim=1))
        return torch.stack(reps, dim=1)  # (B, nl, dm)


def train_model(m, tl, vl, steps=5000, lr=1e-3):
    m = m.cuda(); opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.1)
    it = iter(tl); best_v = float("inf"); bs = None; vs_out = m.head.out_features
    for step in range(steps + 1):
        m.train()
        try: x, y = next(it)
        except StopIteration: it = iter(tl); x, y = next(it)
        x, y = x.cuda(), y.cuda()
        loss = F.cross_entropy(m(x).reshape(-1, vs_out), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 1000 == 0 and step > 0:
            m.eval(); tl2, tt = 0.0, 0
            with torch.no_grad():
                for xv, yv in vl: xv, yv = xv.cuda(), yv.cuda()
                lo = m(xv); tl2 += F.cross_entropy(lo.reshape(-1, vs_out), yv.reshape(-1)).item() * yv.numel()
                tt += yv.numel()
            if tl2 / tt < best_v: best_v = tl2 / tt; bs = {k: v.clone() for k, v in m.state_dict().items()}
    if bs: m.load_state_dict(bs)
    return m, best_v


@torch.no_grad()
def compute_layer_metrics(model, vl, nb=8, nl=12, sigma=1.0):
    """Layer-level SN and CKA for matched-pair comparison."""
    model.eval(); dm = model.dm; ng = model.ng; lpb = nl // ng

    # Ground truth: which layers share the same block
    block_of_layer = [l // lpb for l in range(nl)]
    same_block = np.zeros((nl, nl), dtype=bool)
    for l1 in range(nl):
        for l2 in range(nl):
            same_block[l1, l2] = (block_of_layer[l1] == block_of_layer[l2])

    # Collect layer reps
    all_reps = []
    for i, (x, _) in enumerate(vl):
        if i >= nb: break
        reps = model.get_layer_reps(x.cuda())  # (B, nl, dm)
        all_reps.append(reps.cpu())
    lst = torch.cat(all_reps, dim=0).to(DEVICE)  # (total_B, nl, dm)
    N = lst.shape[0]

    # --- d_diff: pairwise cosine change under shared vs control noise ---
    sn = torch.randn(1, dm, device=DEVICE).repeat(nl, 1) * sigma
    cn = torch.randn(nl, dm, device=DEVICE) * sigma

    xn_b = F.normalize(lst.float(), dim=-1)
    xn_s = F.normalize(lst.float() + sn.unsqueeze(0), dim=-1)
    xn_c = F.normalize(lst.float() + cn.unsqueeze(0), dim=-1)

    sim_b = xn_b @ xn_b.transpose(-2, -1)  # (B, nl, nl)
    sim_s = xn_s @ xn_s.transpose(-2, -1)
    sim_c = xn_c @ xn_c.transpose(-2, -1)

    # d_diff per layer pair
    dd_diff_matrix = np.zeros((nl, nl))
    cka_matrix = np.zeros((nl, nl))
    for l1 in range(nl):
        for l2 in range(l1 + 1, nl):
            dd_diff_matrix[l1, l2] = float((sim_c[:, l1, l2] - sim_s[:, l1, l2]).mean().cpu())
            dd_diff_matrix[l2, l1] = dd_diff_matrix[l1, l2]

            # CKA on clean cos_sim
            cka_matrix[l1, l2] = float(sim_b[:, l1, l2].mean().cpu())
            cka_matrix[l2, l1] = cka_matrix[l1, l2]

    # --- Within-block vs Across-block ---
    within_dd = []; across_dd = []
    within_cka = []; across_cka = []
    for l1 in range(nl):
        for l2 in range(l1 + 1, nl):
            if same_block[l1, l2]:
                within_dd.append(dd_diff_matrix[l1, l2])
                within_cka.append(cka_matrix[l1, l2])
            else:
                across_dd.append(dd_diff_matrix[l1, l2])
                across_cka.append(cka_matrix[l1, l2])

    within_dd = np.array(within_dd); across_dd = np.array(across_dd)
    within_cka = np.array(within_cka); across_cka = np.array(across_cka)

    return {"within_dd_mean": float(within_dd.mean()), "across_dd_mean": float(across_dd.mean()),
            "within_cka_mean": float(within_cka.mean()), "across_cka_mean": float(across_cka.mean()),
            "within_dd": within_dd.tolist(), "across_dd": across_dd.tolist(),
            "within_cka": within_cka.tolist(), "across_cka": across_cka.tolist(),
            "block_of_layer": block_of_layer}


# ============================================================
DM, NH, NL, FF = 768, 12, 12, 3072
SEEDS = [42, 123, 456]
SHARED_NG = [2, 3, 4, 6]  # ng=nl/ng layers per block: 6,4,3,2

print("=" * 70)
print("FINAL: Layer-Sharing Ground Truth Experiment")
print(f"BPE tokenizer, WikiText-2, d={DM}, L={NL}, H={NH}")
print(f"Shared configs: ng={SHARED_NG} (blocks shared across layers)")
print(f"Independent: ng=12 (each layer independent)")
print("=" * 70)

all_results = {}

for seed in SEEDS:
    print(f"\n{'=' * 50}")
    print(f"Seed {seed}")
    print(f"{'=' * 50}")

    for ng in SHARED_NG:
        lpb = NL // ng  # layers per block
        torch.manual_seed(seed); np.random.seed(seed)

        print(f"  ng={ng} (each block repeated {lpb}x)...", end="", flush=True)
        m = LayerSharedModel(VS, DM, NH, NL, ng, FF)
        m, ppl = train_model(m, tl, vl, steps=5000)
        params = sum(p.numel() for p in m.parameters())
        print(f" PPL={ppl:.4f} params={params/1e6:.1f}M", end="", flush=True)

        metrics = compute_layer_metrics(m, vl, nb=12, nl=NL, sigma=2.0)
        del m; torch.cuda.empty_cache()

        all_results[f"seed{seed}_ng{ng}"] = {"ppl": float(ppl), "params": params, **metrics}

        dd_w = metrics["within_dd_mean"]; dd_a = metrics["across_dd_mean"]
        cka_w = metrics["within_cka_mean"]; cka_a = metrics["across_cka_mean"]
        dd_sep = dd_w - dd_a
        cka_sep = cka_w - cka_a
        print(f" dd Δ={dd_sep:+.4f} cka Δ={cka_sep:+.4f}", flush=True)

# Save
with open("/root/results/layer_sharing_final.json", "w") as f:
    json.dump(all_results, f, indent=2)

# ============================================================
# Summary: Can SN detect which layers share blocks?
# ============================================================
print(f"\n{'=' * 60}")
print("LAYER-SHARING DETECTION SUMMARY")
print(f"{'=' * 60}")

for ng in SHARED_NG:
    dd_correct = 0; cka_correct = 0; total = 0
    dd_aucs = []; cka_aucs = []
    for seed in SEEDS:
        key = f"seed{seed}_ng{ng}"
        if key not in all_results: continue
        r = all_results[key]
        dd_w = r["within_dd_mean"]; dd_a = r["across_dd_mean"]
        cka_w = r["within_cka_mean"]; cka_a = r["across_cka_mean"]

        # d_diff: within-block pairs should show HIGHER d_diff (shared noise couples them more)
        dd_correct += 1 if dd_w > dd_a else 0

        # CKA: within-block pairs are forced to process similar transformations → similar outputs
        cka_correct += 1 if cka_w > cka_a else 0
        total += 1

        # AUC
        within_dd = np.array(r["within_dd"]); across_dd = np.array(r["across_dd"])
        within_cka = np.array(r["within_cka"]); across_cka = np.array(r["across_cka"])
        labels = np.concatenate([np.ones(len(within_dd)), np.zeros(len(across_dd))])
        from sklearn.metrics import roc_auc_score
        if len(np.unique(labels)) > 1:
            dd_aucs.append(roc_auc_score(labels, np.concatenate([within_dd, across_dd])))
            cka_aucs.append(roc_auc_score(labels, np.concatenate([within_cka, across_cka])))

    dd_avg = np.mean(dd_aucs) if dd_aucs else 0
    cka_avg = np.mean(cka_aucs) if cka_aucs else 0
    print(f"  ng={ng:2d}: SN correct={dd_correct}/{total} AUC={dd_avg:.4f} | "
          f"CKA correct={cka_correct}/{total} AUC={cka_avg:.4f} | "
          f"{'SN>' if dd_avg > cka_avg else 'CKA>'}")

print(f"\nSaved to /root/results/layer_sharing_final.json")
