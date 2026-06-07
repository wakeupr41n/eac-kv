#!/usr/bin/env python3
"""See README.md for usage. Configure paths via environment variables or CLI args."""
"""Gradient Cosine Similarity (GCS) baseline for weight-sharing coupling detection.

Compares SN d_diff against a natural L2 baseline: gradient alignment between layers
that share parameters. If shared layers receive anti-aligned gradients, the shared
parameters receive conflicting updates → coupling is constraining.

GCS(i,j) = cos(dL/dh_i, dL/dh_j)
- High GCS → layers agree on direction → sharing efficient
- Low GCS → layers disagree → sharing constraining

Compare: SN d_diff, CKA, GCS on controlled layer-sharing (ng=3) and GQA setups.
"""
import os
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np, json, os, sys, time
from torch.utils.data import DataLoader, Dataset, TensorDataset
from scipy import stats

DEVICE = torch.device("cuda"); RESULT_DIR = "/root/results"; os.makedirs(RESULT_DIR, exist_ok=True)

DM, NH, NL, NG = 384, 12, 12, 3
STEPS = 2000; SEEDS = [42, 123, 456, 789, 1024]
BATCH = 16; SEQ = 128; VOCAB = 50257
SIGMA = 0.05

print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"GRADIENT BASELINE: GCS vs SN vs CKA for shared-weight coupling")
print(f"d={DM} nh={NH} nl={NL} ng={NG} | {STEPS} steps | {len(SEEDS)} seeds")
sys.stdout.flush()

class Data(Dataset):
    def __init__(self):
        data = np.load(os.environ.get("DATA_DIR", "") + "/wikitext_tokens_gpt2.npy")
        n_total = len(data) // SEQ; n = min(1800, n_total); s = int(n * 0.8)
        self.all = data[:n*SEQ].reshape(-1, SEQ)
        self.t_data = self.all[:s]; self.v_data = self.all[s:]
    def __len__(self): return len(self.t_data)
    def __getitem__(self, i):
        return (torch.tensor(self.t_data[i,:-1], dtype=torch.long),
                torch.tensor(self.t_data[i,1:], dtype=torch.long))

class Block(nn.Module):
    def __init__(self):
        super().__init__(); self.ln1 = nn.LayerNorm(DM); self.ln2 = nn.LayerNorm(DM)
        self.attn = nn.MultiheadAttention(DM, NH, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(DM, DM*4), nn.GELU(), nn.Linear(DM*4, DM))
    def forward(self, x):
        x = x + self.attn(self.ln1(x), self.ln1(x), self.ln1(x))[0]
        return x + self.mlp(self.ln2(x))

class SharedModel(nn.Module):
    def __init__(self):
        super().__init__(); self.nl = NL
        self.embed = nn.Embedding(VOCAB, DM); self.pos = nn.Embedding(512, DM)
        self.blocks = nn.ModuleList([Block() for _ in range(NG)])
        self.block_map = [i % NG for i in range(NL)]
        self.ln_f = nn.LayerNorm(DM); self.head = nn.Linear(DM, VOCAB)
    def forward(self, x):
        B, S = x.shape
        h = self.embed(x) + self.pos(torch.arange(S, device=x.device).unsqueeze(0))
        for l in range(NL): h = self.blocks[self.block_map[l]](h)
        return self.head(self.ln_f(h))
    def get_hs(self, x):
        B, S = x.shape
        h = self.embed(x) + self.pos(torch.arange(S, device=x.device).unsqueeze(0))
        hs = [h.reshape(B, -1)]
        for l in range(NL): h = self.blocks[self.block_map[l]](h); hs.append(h.reshape(B, -1))
        return torch.stack(hs, dim=1)

def train(m, dl, steps, lr=3e-4):
    m.train(); opt = torch.optim.AdamW(m.parameters(), lr=lr); s = 0
    while s < steps:
        for x, y in dl:
            if s >= steps: break
            x, y = x.to(DEVICE), y.to(DEVICE)
            loss = F.cross_entropy(m(x).reshape(-1, m(x).shape[-1]), y.reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step(); s += 1
    return m

@torch.no_grad()
def measure_cka(model, x_eval):
    nl = model.nl; hs = model.get_hs(x_eval)
    hs_n = F.normalize(hs[:,1:].float(), dim=-1)
    cka = np.zeros(nl-1)
    for l in range(nl-1):
        K = hs_n[:,l] @ hs_n[:,l+1].T
        cka[l] = float((K**2).mean().cpu())
    return cka

@torch.no_grad()
def measure_sn(model, x_eval, sigma=SIGMA):
    """Per-layer SN coupling: perturb shared block, measure representation change."""
    nl = model.nl; ddiff = np.zeros(nl-1)
    hc = model.get_hs(x_eval)
    for i in range(nl):
        blk = model.blocks[model.block_map[i]]
        saved = {n: p.data.clone() for n, p in blk.named_parameters()}
        g = torch.Generator(device=DEVICE).manual_seed(i*1000)
        for p in blk.parameters():
            if p.dim() >= 2: p.data.add_(torch.randn_like(p, generator=g) * sigma)
        hp = model.get_hs(x_eval)
        if i < nl-1:
            ddiff[i] = float((1-F.cosine_similarity(hc[:,i+1], hp[:,i+1], dim=-1)).mean().cpu())
        for n, p in blk.named_parameters(): p.data.copy_(saved[n])
    return ddiff

def measure_gcs(model, x_eval, y_eval):
    """Gradient Cosine Similarity: cos(dL/dh_i, dL/dh_j) for adjacent layers.

    High GCS → layers want similar changes → sharing is efficient.
    Low/negative GCS → layers need different changes → sharing constraining.
    """
    nl = model.nl; B = x_eval.shape[0]
    x_eval = x_eval.to(DEVICE); y_eval = y_eval.to(DEVICE)

    # We need per-layer output gradients. Use hooks to capture intermediate grads.
    hs = []; hs_grad = []

    def make_hook(idx):
        def hook(m, inp, outp):
            hs.append(outp)
            # Register hook on this output to capture its gradient
            def grad_hook(g):
                hs_grad.append(g.detach())
                return g
            outp.register_hook(grad_hook)
        return hook

    hooks = []
    for l in range(nl):
        blk = model.blocks[model.block_map[l]]
        h = blk.ln2.register_forward_hook(make_hook(l))
        hooks.append(h)

    # Forward
    hs.clear(); hs_grad.clear()
    logits = model(x_eval)
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y_eval.reshape(-1))

    # Backward
    model.zero_grad()
    loss.backward()

    # Remove hooks
    for h in hooks: h.remove()

    # Compute GCS between adjacent layers
    gcs = np.zeros(nl-1)
    for l in range(nl-1):
        if l < len(hs_grad) and l+1 < len(hs_grad):
            g_i = hs_grad[l].reshape(B, -1)
            g_j = hs_grad[l+1].reshape(B, -1)
            cos_sim = F.cosine_similarity(g_i, g_j, dim=-1)
            gcs[l] = float(cos_sim.mean().cpu())

    return gcs

@torch.no_grad()
def ppl(m, vx, vy, nb=10):
    m.eval(); t, n = 0, 0
    for i in range(0, min(nb*BATCH, len(vx)-BATCH), BATCH):
        x = vx[i:i+BATCH].to(DEVICE); y = vy[i:i+BATCH].to(DEVICE)
        t += F.cross_entropy(m(x).reshape(-1, m(x).shape[-1]), y.reshape(-1)).item(); n += 1
    return float(np.exp(t/n))

def boundary_separation(metric_vals):
    """For ng=3 (boundaries at 3 and 7), compute separation:
    within-block vs cross-boundary difference."""
    boundaries = [2, 6]  # 0-indexed adjacent pair indices for boundaries (3-4 and 7-8)
    within = [metric_vals[i] for i in range(len(metric_vals)) if i not in boundaries]
    cross = [metric_vals[i] for i in boundaries]
    return float(np.mean(within) - np.mean(cross))

def main():
    ds = Data()
    all_results = {}

    for seed in SEEDS:
        t0 = time.time()
        torch.manual_seed(seed); np.random.seed(seed)
        td = torch.tensor(ds.t_data.reshape(-1), dtype=torch.long).reshape(-1, SEQ)
        vd = torch.tensor(ds.v_data.reshape(-1), dtype=torch.long).reshape(-1, SEQ)
        dl = DataLoader(TensorDataset(td[:,:-1], td[:,1:]), batch_size=BATCH, shuffle=True)
        vx, vy = vd[:,:-1].to(DEVICE), vd[:,1:].to(DEVICE)

        print(f"\n{'='*35} SEED {seed} {'='*35}")

        # Train model
        m = SharedModel().to(DEVICE)
        n_p = sum(p.numel() for p in m.parameters())
        m = train(m, dl, STEPS)

        # Evaluate
        x_eval = next(iter(dl))[0][:8].to(DEVICE)
        y_eval = next(iter(dl))[1][:8].to(DEVICE)
        x_eval_sn = x_eval[:8]  # Use same batch for all methods

        # CKA
        cka_vals = measure_cka(m, x_eval)

        # SN
        sn_vals = measure_sn(m, x_eval_sn)

        # GCS
        gcs_vals = measure_gcs(m, x_eval, y_eval)

        # Compute boundary separation for each method
        sn_sep = boundary_separation(sn_vals)
        cka_sep = boundary_separation(cka_vals)
        gcs_sep = boundary_separation(gcs_vals)

        # Correlation between methods across pairs
        sn_cka_rho = stats.spearmanr(sn_vals, cka_vals)[0]
        sn_gcs_rho = stats.spearmanr(sn_vals, gcs_vals)[0]
        cka_gcs_rho = stats.spearmanr(cka_vals, gcs_vals)[0]

        p = ppl(m, vx, vy)

        rs = {
            'ppl': p, 'n_params': n_p,
            'sn_vals': sn_vals.tolist(), 'cka_vals': cka_vals.tolist(),
            'gcs_vals': gcs_vals.tolist(),
            'sn_boundary_sep': sn_sep, 'cka_boundary_sep': cka_sep,
            'gcs_boundary_sep': gcs_sep,
            'sn_cka_rho': sn_cka_rho, 'sn_gcs_rho': sn_gcs_rho,
            'cka_gcs_rho': cka_gcs_rho,
        }
        all_results[str(seed)] = rs

        print(f"  PPL={p:.2f} Params={n_p/1e6:.1f}M")
        print(f"  Boundary sep: SN={sn_sep:.4f} CKA={cka_sep:.4f} GCS={gcs_sep:.4f}")
        print(f"  SN-CKA ρ={sn_cka_rho:.3f} SN-GCS ρ={sn_gcs_rho:.3f} CKA-GCS ρ={cka_gcs_rho:.3f}")
        print(f"  Time: {(time.time()-t0)/60:.0f}min")
        sys.stdout.flush()

        del m; torch.cuda.empty_cache()

    # Summary statistics
    sn_seps = [all_results[str(s)]['sn_boundary_sep'] for s in SEEDS]
    cka_seps = [all_results[str(s)]['cka_boundary_sep'] for s in SEEDS]
    gcs_seps = [all_results[str(s)]['gcs_boundary_sep'] for s in SEEDS]
    sn_gcs_rhos = [all_results[str(s)]['sn_gcs_rho'] for s in SEEDS]
    sn_cka_rhos = [all_results[str(s)]['sn_cka_rho'] for s in SEEDS]

    summary = {
        'SN_boundary_sep': f"{np.mean(sn_seps):.4f}+/-{np.std(sn_seps):.4f}",
        'CKA_boundary_sep': f"{np.mean(cka_seps):.4f}+/-{np.std(cka_seps):.4f}",
        'GCS_boundary_sep': f"{np.mean(gcs_seps):.4f}+/-{np.std(gcs_seps):.4f}",
        'SN_vs_CKA_boundary_p': float(stats.ttest_rel(sn_seps, cka_seps).pvalue),
        'SN_vs_GCS_boundary_p': float(stats.ttest_rel(sn_seps, gcs_seps).pvalue),
        'CKA_vs_GCS_boundary_p': float(stats.ttest_rel(cka_seps, gcs_seps).pvalue),
        'SN_CKA_corr': f"{np.mean(sn_cka_rhos):.3f}+/-{np.std(sn_cka_rhos):.3f}",
        'SN_GCS_corr': f"{np.mean(sn_gcs_rhos):.3f}+/-{np.std(sn_gcs_rhos):.3f}",
        'SN_best_boundary': bool(np.mean(sn_seps) > max(np.mean(cka_seps), np.mean(gcs_seps))),
    }
    all_results['summary'] = summary

    with open(f"{RESULT_DIR}/e5_gradient_baseline.json", 'w') as f:
        json.dump(all_results, f, indent=2, default=str)

    print(f"\n{'='*50} GRADIENT BASELINE {'='*50}")
    print(f"Boundary Separation (higher=better):")
    print(f"  SN:  {summary['SN_boundary_sep']}")
    print(f"  CKA: {summary['CKA_boundary_sep']}")
    print(f"  GCS: {summary['GCS_boundary_sep']}")
    print(f"SN vs GCS boundary: p={summary['SN_vs_GCS_boundary_p']:.4f}")
    print(f"SN-CKA corr: {summary['SN_CKA_corr']}")
    print(f"SN-GCS corr: {summary['SN_GCS_corr']}")
    print(f"SN best at boundary detection: {summary['SN_best_boundary']}")

if __name__ == '__main__':
    main()
