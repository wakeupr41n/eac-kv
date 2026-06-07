"""CAUSAL VALIDATION: Matched-Pair Ground Truth Experiment.
THE experiment that proves SharedNoise is genuinely causal.

Design:
- Train PAIRS of models that are IDENTICAL in every way EXCEPT weight sharing
- Same architecture dimensions (d=768, nh=12, nl=12)
- Same data (WikiText-2)
- Same optimizer, LR, steps, seed
- ONLY difference: whether certain components share parameters or not

PAIR 1 (GQA): Model A has GQA 4:1 (n_kv=3) vs Model B has full MHA (n_kv=12)
PAIR 2 (Layer): Model A has layer sharing (ng=6, nl=12) vs Model B has independent layers

Ground truth: We KNOW exactly which components share parameters.
→ SN should ONLY flag the actually-shared components
→ CKA may flag any similar components regardless of sharing

THE CRITICAL METRIC: Precision@K of SN vs CKA at identifying GROUND TRUTH shared components.
If SN Precision@K > CKA Precision@K, SN captures causal structure better.

Training: BPE tokenizer (HuggingFace GPT-2 tokenizer), not character-level.
"""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, json, os, time
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer
from scipy import stats

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
DEVICE = "cuda"; os.makedirs("/root/results", exist_ok=True)

# ============================================================
# Data: WikiText-2 with BPE tokenization
# ============================================================
tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")
tokenizer.pad_token = tokenizer.eos_token
VS = tokenizer.vocab_size

with open("/root/rivermind-data/wikitext/train.txt") as f:
    raw_text = f.read()


class TextDataset(Dataset):
    def __init__(self, text, tokenizer, sl=128, nsamples=2000):
        self.sl = sl
        # Tokenize the full text
        tokens = tokenizer.encode(text[:500000])  # Use first 500k chars
        self.data = []
        for i in range(0, len(tokens) - sl - 1, sl):
            self.data.append((torch.tensor(tokens[i:i + sl], dtype=torch.long),
                              torch.tensor(tokens[i + 1:i + sl + 1], dtype=torch.long)))
            if len(self.data) >= nsamples:
                break

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        return self.data[i]


def collate(batch):
    xs, ys = zip(*batch)
    mx = max(len(x) for x in xs)
    px = torch.zeros(len(xs), mx, dtype=torch.long)
    py = torch.zeros(len(ys), mx, dtype=torch.long)
    for i, (x, y) in enumerate(zip(xs, ys)):
        px[i, :len(x)] = x; py[i, :len(y)] = y
    return px, py


dataset = TextDataset(raw_text, tokenizer, sl=128, nsamples=2000)
split = int(0.8 * len(dataset))
train_ds = torch.utils.data.Subset(dataset, range(split))
val_ds = torch.utils.data.Subset(dataset, range(split, len(dataset)))
tl = DataLoader(train_ds, batch_size=8, shuffle=True, collate_fn=collate)
vl = DataLoader(val_ds, batch_size=8, shuffle=False, collate_fn=collate)

print(f"Data: {len(train_ds)} train, {len(val_ds)} val, BPE tokenizer (GPT-2 vocab={VS})")

# ============================================================
# Models: GQA and Layer-Sharing
# ============================================================


class GQAAttention(nn.Module):
    def __init__(self, dm, nh, n_kv):
        super().__init__()
        self.nh = nh; self.n_kv = n_kv; self.hd = dm // nh
        self.n_rep = nh // n_kv
        self.Wq = nn.Linear(dm, nh * self.hd, bias=False)
        self.Wk = nn.Linear(dm, n_kv * self.hd, bias=False)
        self.Wv = nn.Linear(dm, n_kv * self.hd, bias=False)
        self.proj = nn.Linear(dm, dm, bias=False)

    def forward(self, x):
        B, S, E = x.shape; hd = self.hd
        q = self.Wq(x).view(B, S, self.nh, hd).transpose(1, 2)
        k = self.Wk(x).view(B, S, self.n_kv, hd).transpose(1, 2)
        v = self.Wv(x).view(B, S, self.n_kv, hd).transpose(1, 2)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)
        y = F.scaled_dot_product_attention(q, k, v)
        return self.proj(y.transpose(1, 2).reshape(B, S, E))


class GQABlock(nn.Module):
    def __init__(self, dm, nh, n_kv, ff):
        super().__init__()
        self.ln1 = nn.LayerNorm(dm)
        self.attn = GQAAttention(dm, nh, n_kv)
        self.ln2 = nn.LayerNorm(dm)
        self.mlp = nn.Sequential(nn.Linear(dm, ff), nn.GELU(), nn.Linear(ff, dm))

    def forward(self, x):
        return x + self.mlp(self.ln2(x + self.attn(self.ln1(x))))


class GQAModel(nn.Module):
    def __init__(self, vs, dm, nh, n_kv, nl, ff):
        super().__init__()
        self.dm = dm; self.nh = nh; self.n_kv = n_kv; self.nl = nl
        self.embed = nn.Embedding(vs, dm)
        self.pos = nn.Embedding(128, dm)
        self.layers = nn.ModuleList([GQABlock(dm, nh, n_kv, ff) for _ in range(nl)])
        self.ln_f = nn.LayerNorm(dm)
        self.head = nn.Linear(dm, vs)

    def forward(self, x):
        B, S = x.shape; S = min(S, 128); x = x[:, :S]
        h = self.embed(x) + self.pos(torch.arange(S, device=x.device).unsqueeze(0))
        for layer in self.layers:
            h = layer(h)
        return self.head(self.ln_f(h))

    def get_head_representations(self, x):
        """Extract per-head representations from all layers."""
        B, S = x.shape; S = min(S, 128); x = x[:, :S]
        h = self.embed(x) + self.pos(torch.arange(S, device=x.device).unsqueeze(0))
        head_reps = []
        for layer in self.layers:
            ln_x = layer.ln1(h)
            # Compute per-head Q vectors as proxy for head representations
            q = layer.attn.Wq(ln_x).view(B, S, self.nh, self.dm // self.nh).transpose(1, 2)
            head_vec = q.mean(dim=2)  # (B, nh, hd) — mean over sequence
            head_reps.append(head_vec.detach())
            h = layer(h)
        return head_reps  # list of (B, nh, hd) × nl


def train_model(model, tl, vl, steps=5000, lr=1e-3):
    model = model.cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1)
    it = iter(tl); best_v = float("inf"); bs = None
    vs_out = model.head.out_features
    for step in range(steps + 1):
        model.train()
        try:
            x, y = next(it)
        except StopIteration:
            it = iter(tl); x, y = next(it)
        x, y = x.cuda(), y.cuda()
        loss = F.cross_entropy(model(x).reshape(-1, vs_out), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 1000 == 0 and step > 0:
            model.eval(); tl2, tt = 0.0, 0
            with torch.no_grad():
                for xv, yv in vl:
                    xv, yv = xv.cuda(), yv.cuda()
                    lo = model(xv); tl2 += F.cross_entropy(lo.reshape(-1, vs_out),
                                                            yv.reshape(-1)).item() * yv.numel()
                    tt += yv.numel()
            if tl2 / tt < best_v: best_v = tl2 / tt; bs = {k: v.clone() for k, v in
                                                            model.state_dict().items()}
    if bs: model.load_state_dict(bs)
    return model, best_v


@torch.no_grad()
def compute_head_level_metrics(model, vl, nb=8):
    """Compute pairwise head-level CKA and d_diff."""
    model.eval()
    nh = model.nh; nl = model.nl; hd = model.dm // model.nh
    n_kv = model.n_kv; nr = nh // n_kv

    # Collect head representations
    layer_heads = {li: [] for li in range(nl)}
    for i, (x, _) in enumerate(vl):
        if i >= nb: break
        head_reps = model.get_head_representations(x.cuda())
        for li in range(nl):
            layer_heads[li].append(head_reps[li].cpu())
        if i == 0:
            print(f"    Head reps shape: {head_reps[0].shape}", flush=True)

    for li in range(nl):
        layer_heads[li] = torch.cat(layer_heads[li], dim=0)  # (total_B, nh, hd)

    # Ground truth: which heads share KV
    head_to_kv = {h: h // nr for h in range(nh)}
    ground_truth = np.zeros((nh, nh), dtype=bool)
    for h1 in range(nh):
        for h2 in range(nh):
            ground_truth[h1, h2] = (head_to_kv[h1] == head_to_kv[h2])

    # Per-layer metrics
    results = {}
    for li in range(nl):
        reps = layer_heads[li].to(DEVICE)  # (N, nh, hd)
        N = reps.shape[0]

        # --- d_diff matrix ---
        sigma = 2.0
        sn = torch.randn(1, hd, device=DEVICE).repeat(nh, 1) * sigma
        cn = torch.randn(nh, hd, device=DEVICE) * sigma

        xn_s = F.normalize(reps.float() + sn.unsqueeze(0), dim=-1)
        xn_c = F.normalize(reps.float() + cn.unsqueeze(0), dim=-1)
        sim_s = xn_s @ xn_s.transpose(-2, -1)
        sim_c = xn_c @ xn_c.transpose(-2, -1)

        dd_matrix = np.zeros((nh, nh))
        cka_matrix = np.zeros((nh, nh))
        for h1 in range(nh):
            for h2 in range(h1 + 1, nh):
                dd_matrix[h1, h2] = float((sim_c[:, h1, h2] - sim_s[:, h1, h2]).mean().cpu())
                dd_matrix[h2, h1] = dd_matrix[h1, h2]

                # CKA
                X = reps[:, h1, :].float()
                Y = reps[:, h2, :].float()
                X = X - X.mean(0, keepdim=True); Y = Y - Y.mean(0, keepdim=True)
                K = X @ X.T; L = Y @ Y.T
                n = K.shape[0]
                H_mat = torch.eye(n, device=DEVICE) - 1.0 / n
                Kc = H_mat @ K @ H_mat; Lc = H_mat @ L @ H_mat
                hsic_xy = torch.trace(Kc @ Lc)
                hsic_xx = torch.trace(Kc @ Kc); hsic_yy = torch.trace(Lc @ Lc)
                cka_val = float(hsic_xy / max((hsic_xx * hsic_yy).sqrt(), 1e-12))
                cka_matrix[h1, h2] = cka_val
                cka_matrix[h2, h1] = cka_val

        # --- Precision@K: how well does each metric identify ground truth? ---
        # For each head, rank the other heads by metric score
        n_pairs = nh - 1  # pairs per head (excluding self)
        max_k = min(nr - 1, n_pairs)  # at most nr-1 heads share same KV

        sn_precisions = []
        cka_precisions = []
        for h in range(nh):
            # Rank other heads by d_diff (higher = more coupled)
            sn_scores = [(h2, dd_matrix[h, h2]) for h2 in range(nh) if h2 != h]
            sn_ranked = sorted(sn_scores, key=lambda x: x[1], reverse=True)

            cka_scores = [(h2, cka_matrix[h, h2]) for h2 in range(nh) if h2 != h]
            cka_ranked = sorted(cka_scores, key=lambda x: x[1], reverse=True)

            # Top-K precision
            for k in range(1, max_k + 1):
                sn_topk = set(h2 for h2, _ in sn_ranked[:k])
                cka_topk = set(h2 for h2, _ in cka_ranked[:k])
                true_positives = set(h2 for h2 in range(nh) if h2 != h and ground_truth[h, h2])

                sn_prec = len(sn_topk & true_positives) / k if k > 0 else 0
                cka_prec = len(cka_topk & true_positives) / k if k > 0 else 0
                sn_precisions.append(sn_prec)
                cka_precisions.append(cka_prec)

        results[li] = {
            "sn_precision": float(np.mean(sn_precisions)),
            "cka_precision": float(np.mean(cka_precisions)),
            "sn_better": float(np.mean(sn_precisions)) > float(np.mean(cka_precisions)),
            "dd_within_kv": float(np.mean([dd_matrix[h1, h2] for h1 in range(nh) for h2 in range(h1 + 1, nh) if
                                   ground_truth[h1, h2]])),
            "dd_across_kv": float(np.mean([dd_matrix[h1, h2] for h1 in range(nh) for h2 in range(h1 + 1, nh) if
                                   not ground_truth[h1, h2]])),
            "cka_within_kv": float(np.mean([cka_matrix[h1, h2] for h1 in range(nh) for h2 in range(h1 + 1, nh) if
                                    ground_truth[h1, h2]])),
            "cka_across_kv": float(np.mean([cka_matrix[h1, h2] for h1 in range(nh) for h2 in range(h1 + 1, nh) if
                                    not ground_truth[h1, h2]])),
        }

    # Aggregate
    avg_sn_prec = np.mean([r["sn_precision"] for r in results.values()])
    avg_cka_prec = np.mean([r["cka_precision"] for r in results.values()])
    n_better = sum(1 for r in results.values() if r["sn_better"])

    return {
        "average_sn_precision": float(avg_sn_prec),
        "average_cka_precision": float(avg_cka_prec),
        "sn_better_layers": n_better,
        "total_layers": nl,
        "per_layer": {str(k): v for k, v in results.items()},
        "ground_truth_groups": {int(h): int(head_to_kv[h]) for h in range(nh)},
    }


# ============================================================
# Main Experiment
# ============================================================
DM, NH, NL, FF = 768, 12, 12, 3072
SEEDS = [42, 123, 456]
NOISE_SIGMA = 2.0

print("=" * 70)
print("CAUSAL VALIDATION: Matched-Pair Ground Truth")
print(f"GQA model: H={NH}, KV∈{{3(4:1), 12(1:1=MHA)}}, d={DM}, L={NL}")
print(f"BPE tokenizer, WikiText-2, {len(SEEDS)} seeds")
print("=" * 70)

all_results = {}

# --- PAIR 1: GQA 4:1 vs Full MHA ---
print("\n" + "=" * 50)
print("PAIR 1: GQA 4:1 (n_kv=3) vs Full MHA (n_kv=12)")
print("=" * 50)

for seed in SEEDS:
    print(f"\n--- Seed {seed} ---")
    torch.manual_seed(seed); np.random.seed(seed)

    # Train GQA 4:1
    print("  Training GQA 4:1...", flush=True)
    m_gqa = GQAModel(VS, DM, NH, 3, NL, FF)
    m_gqa, ppl_gqa = train_model(m_gqa, tl, vl, steps=5000)
    print(f"    PPL={ppl_gqa:.4f}", flush=True)

    # Train Full MHA (same seed, same data, only KV heads differ)
    print("  Training Full MHA...", flush=True)
    torch.manual_seed(seed); np.random.seed(seed)  # Reset seed!
    m_mha = GQAModel(VS, DM, NH, NH, NL, FF)  # n_kv = nh = full MHA
    m_mha, ppl_mha = train_model(m_mha, tl, vl, steps=5000)
    print(f"    PPL={ppl_mha:.4f}", flush=True)

    # Compute metrics on both
    print("  Computing SN/CKA metrics...", flush=True)
    gqa_metrics = compute_head_level_metrics(m_gqa, vl, nb=8)
    mha_metrics = compute_head_level_metrics(m_mha, vl, nb=8)

    all_results[f"seed{seed}"] = {
        "gqa_ppl": float(ppl_gqa), "mha_ppl": float(ppl_mha),
        "gqa": gqa_metrics, "mha": mha_metrics,
    }

    # Print key result
    print(f"  GQA (ground truth: within-KV groups):")
    print(f"    SN Precision: {gqa_metrics['average_sn_precision']:.3f}")
    print(f"    CKA Precision: {gqa_metrics['average_cka_precision']:.3f}")
    print(f"    SN better in {gqa_metrics['sn_better_layers']}/{gqa_metrics['total_layers']} layers")
    print(f"  MHA (ground truth: all independent):")
    print(f"    SN Precision: {mha_metrics['average_sn_precision']:.3f}")
    print(f"    CKA Precision: {mha_metrics['average_cka_precision']:.3f}")

    del m_gqa, m_mha; torch.cuda.empty_cache()

# --- Summary ---
print("\n" + "=" * 60)
print("GROUND TRUTH RECOVERY SUMMARY")
print("=" * 60)

gqa_sn_prec = [all_results[f"seed{s}"]["gqa"]["average_sn_precision"] for s in SEEDS]
gqa_cka_prec = [all_results[f"seed{s}"]["gqa"]["average_cka_precision"] for s in SEEDS]

print(f"GQA (true groups exist):")
print(f"  SN Precision@K:  {np.mean(gqa_sn_prec):.3f} ± {np.std(gqa_sn_prec):.3f}")
print(f"  CKA Precision@K: {np.mean(gqa_cka_prec):.3f} ± {np.std(gqa_cka_prec):.3f}")

t_p, p_p = stats.ttest_rel(gqa_sn_prec, gqa_cka_prec)
d_p = (np.mean(gqa_sn_prec) - np.mean(gqa_cka_prec)) / max(
    np.sqrt((np.var(gqa_sn_prec) + np.var(gqa_cka_prec)) / 2), 1e-10)
print(f"  SN > CKA: t={t_p:.3f} p={p_p:.4f} d={d_p:.3f}")

if np.mean(gqa_sn_prec) > np.mean(gqa_cka_prec) + 0.1:
    print(f"\n★ CAUSAL SUPERIORITY: SN recovers ground-truth KV groups better than CKA")
    print(f"  SN uniquely identifies which heads are coupled BY weight sharing")
    print(f"  CKA conflates all sources of similarity (shared inputs, shared training, shared params)")
else:
    print(f"\n⚠ SN does NOT significantly outperform CKA at ground truth recovery")
    print(f"  This undermines the causal claim")

# Save
output = {"config": {"dm": DM, "nh": NH, "nl": NL, "ff": FF, "seeds": SEEDS},
           "results": all_results,
           "summary": {"sn_precision_mean": float(np.mean(gqa_sn_prec)),
                       "sn_precision_std": float(np.std(gqa_sn_prec)),
                       "cka_precision_mean": float(np.mean(gqa_cka_prec)),
                       "cka_precision_std": float(np.std(gqa_cka_prec)),
                       "sn_better": bool(np.mean(gqa_sn_prec) > np.mean(gqa_cka_prec)),
                       "t_stat": float(t_p), "p_value": float(p_p), "cohens_d": float(d_p)}}
with open("/root/results/causal_validation.json", "w") as f:
    json.dump(output, f, indent=2)
print(f"\nSaved to /root/results/causal_validation.json")
