#!/usr/bin/env python3
"""
D2: GQA Utilization — Ablation Study
======================================
Systematic ablation of factors affecting GQA utilization.

Ablation variables (one at a time, others fixed):
  1. GQA ratio: 2:1, 4:1, 8:1  (fixed: d=384, nl=12, lr=3e-4)
  2. d_model: 256, 384, 512    (fixed: GQA 4:1, nl=12, lr=3e-4)
  3. n_layers: 8, 12, 16       (fixed: GQA 4:1, d=384, lr=3e-4)
  4. Learning rate: 1e-4, 3e-4, 1e-3 (fixed: GQA 4:1, d=384, nl=12)
  5. Training duration: 5K, 10K, 20K steps

For each config: 2 seeds, final SN measurement, compare u_mean.

Usage: python d2_ablation.py [--quick]
Output: $RESULT_DIR/d2_ablation.json
"""
from __future__ import annotations

import os, sys, time, json, argparse
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from scipy import stats

from utils import WikiTextDataset, compute_ppl, DEVICE

RESULT_DIR = os.environ.get("RESULT_DIR", "./results")
os.makedirs(RESULT_DIR, exist_ok=True)


# ── Model (reused from D1) ──────────────────────────────────
class GQABlock(nn.Module):
    def __init__(self, d_model, n_heads, n_kv_heads):
        super().__init__()
        self.head_dim = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.W_q = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.W_k = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.W_v = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.W_o = nn.Linear(n_heads * self.head_dim, d_model, bias=False)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 4), nn.GELU(),
            nn.Linear(d_model * 4, d_model),
        )
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads

    def forward(self, x):
        B, S, D = x.shape
        hd = self.head_dim
        q = self.W_q(self.ln1(x)).view(B, S, self.n_heads, hd).transpose(1, 2)
        k = self.W_k(self.ln1(x)).view(B, S, self.n_kv_heads, hd).transpose(1, 2)
        v = self.W_v(self.ln1(x)).view(B, S, self.n_kv_heads, hd).transpose(1, 2)
        if self.n_heads > self.n_kv_heads:
            n_rep = self.n_heads // self.n_kv_heads
            k = k.repeat_interleave(n_rep, dim=1)
            v = v.repeat_interleave(n_rep, dim=1)
        ao = F.scaled_dot_product_attention(q, k, v)
        ao = ao.transpose(1, 2).reshape(B, S, -1)
        return x + self.W_o(ao) + self.mlp(self.ln2(x))


class FromScratchModel(nn.Module):
    def __init__(self, d_model, n_heads, n_layers, n_kv_heads, vocab_size=50257):
        super().__init__()
        self.n_layers = n_layers
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(512, d_model)
        self.blocks = nn.ModuleList([
            GQABlock(d_model, n_heads, n_kv_heads) for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        B, S = x.shape
        h = self.embed(x) + self.pos(torch.arange(S, device=x.device).unsqueeze(0))
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.ln_f(h))

    @torch.no_grad()
    def get_hidden_states(self, x):
        B, S = x.shape
        h = self.embed(x) + self.pos(torch.arange(S, device=x.device).unsqueeze(0))
        hs = [h.reshape(B, -1)]
        for blk in self.blocks:
            h = blk(h)
            hs.append(h.reshape(B, -1))
        return torch.stack(hs, dim=1)


# ── SN Measurement ──────────────────────────────────────────
@torch.no_grad()
def measure_sn(model, x_eval, sigma=0.05, n_seeds=3):
    """Per-layer SN: perturb KV weights, measure representation change."""
    nl = model.n_layers
    h_clean = model.get_hidden_states(x_eval)[:, 1:, :]
    h_norms = torch.norm(h_clean.float(), dim=-1).mean(0) + 1e-8
    sn_self = np.zeros(nl)

    for l in range(nl):
        blk = model.blocks[l]
        W_k_orig = blk.W_k.weight.data.clone()
        W_v_orig = blk.W_v.weight.data.clone()

        for si in range(n_seeds):
            gen = torch.Generator(device=DEVICE).manual_seed(l * 100 + si)
            blk.W_k.weight.data.add_(torch.randn_like(W_k_orig, generator=gen) * sigma)
            blk.W_v.weight.data.add_(torch.randn_like(W_v_orig, generator=gen) * sigma)

            h_pert = model.get_hidden_states(x_eval)[:, 1:, :]
            blk.W_k.weight.data.copy_(W_k_orig)
            blk.W_v.weight.data.copy_(W_v_orig)

            diff = torch.norm((h_pert[:, l, :] - h_clean[:, l, :]).float(), dim=-1).mean()
            sn_self[l] += float((diff / h_norms[l]).cpu()) / n_seeds

    return sn_self

# ── Training ────────────────────────────────────────────────
def train_and_measure(d_model, n_heads, n_layers, n_kv, lr, steps, seed,
                      sigma=0.05, batch_size=16, seq_len=128):
    """Train one model and return final SN metrics."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    ds = WikiTextDataset(seq_len=seq_len, n_seqs=2500)
    td = torch.tensor(ds.train_data.reshape(-1), dtype=torch.long)
    td = td[:len(td) // seq_len * seq_len].reshape(-1, seq_len)
    vd = torch.tensor(ds.val_data.reshape(-1), dtype=torch.long)
    vd = vd[:len(vd) // seq_len * seq_len].reshape(-1, seq_len)
    dl = DataLoader(TensorDataset(td[:, :-1], td[:, 1:]),
                    batch_size=batch_size, shuffle=True)
    vx = vd[:, :-1].to(DEVICE)
    vy = vd[:, 1:].to(DEVICE)

    model = FromScratchModel(d_model, n_heads, n_layers, n_kv).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    dl_iter = iter(dl)
    s = 0
    while s < steps:
        try:
            x, y = next(dl_iter)
        except StopIteration:
            dl_iter = iter(dl)
            x, y = next(dl_iter)
        x, y = x.to(DEVICE), y.to(DEVICE)
        model.train()
        loss = F.cross_entropy(model(x).reshape(-1, model(x).shape[-1]), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        s += 1

    # Final measurement
    model.eval()
    x_eval = next(iter(dl))[0][:8].to(DEVICE)
    sn_self = measure_sn(model, x_eval, sigma=sigma)
    ppl_val = compute_ppl(model, vx, vy, nb=8)
    del model
    torch.cuda.empty_cache()

    return {
        'sn_mean': float(np.mean(sn_self)),
        'sn_std': float(np.std(sn_self)),
        'sn_max': float(np.max(sn_self)),
        'sn_per_layer': sn_self.tolist(),
        'ppl': ppl_val,
        'n_params': n_params,
    }


# ── Main ────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--quick', action='store_true')
    args = parser.parse_args()

    if args.quick:
        SEEDS = [42]
        BASE_STEPS = 2000
        GQA_RATIOS = [2, 4]
        D_MODELS_ABL = [256, 384]
        N_LAYERS_ABL = [8, 12]
        LR_ABL = [1e-4, 3e-4]
        STEPS_ABL = [2000, 5000]
    else:
        SEEDS = [42, 123]
        BASE_STEPS = 5000
        GQA_RATIOS = [2, 4, 8]
        D_MODELS_ABL = [256, 384, 512]
        N_LAYERS_ABL = [8, 12, 16]
        LR_ABL = [1e-4, 3e-4, 1e-3]
        STEPS_ABL = [5000, 10000]

    BASE_D = 384
    BASE_NH = BASE_D // 64
    BASE_NL = 12
    BASE_LR = 3e-4

    print("=" * 70)
    print("D2: ABLATION STUDY — GQA UTILIZATION DETERMINANTS")
    print(f"Seeds={SEEDS} base_steps={BASE_STEPS}")
    print("=" * 70)
    sys.stdout.flush()

    all_results = {}

    # Ablation 1: GQA ratio
    print(f"\n{'=' * 40}")
    print("ABLATION 1: GQA Ratio")
    print(f"Fixed: d={BASE_D} nl={BASE_NL} lr={BASE_LR}")
    print(f"{'=' * 40}")
    for ratio in GQA_RATIOS:
        n_kv = max(1, BASE_NH // ratio)
        actual_ratio = BASE_NH // n_kv
        key = f"ratio_{actual_ratio}to1"
        print(f"  GQA {actual_ratio}:1 (n_kv={n_kv})...")
        for seed in SEEDS:
            r = train_and_measure(BASE_D, BASE_NH, BASE_NL, n_kv,
                                  BASE_LR, BASE_STEPS, seed)
            all_results[f"{key}_s{seed}"] = {**r, 'ablation': 'gqa_ratio',
                                              'ratio': actual_ratio, 'seed': seed}
            print(f"    s{seed}: SN_mean={r['sn_mean']:.5f} PPL={r['ppl']:.2f}")

    # Ablation 2: d_model
    print(f"\n{'=' * 40}")
    print("ABLATION 2: Model Width (d_model)")
    print(f"Fixed: GQA=4:1 nl={BASE_NL} lr={BASE_LR}")
    print(f"{'=' * 40}")
    for d_m in D_MODELS_ABL:
        nh = d_m // 64
        n_kv = max(1, nh // 4)
        ratio = nh // n_kv
        key = f"dm_{d_m}"
        print(f"  d_model={d_m} (nh={nh}, nk={n_kv}, {ratio}:1)...")
        for seed in SEEDS:
            r = train_and_measure(d_m, nh, BASE_NL, n_kv,
                                  BASE_LR, BASE_STEPS, seed)
            all_results[f"{key}_s{seed}"] = {**r, 'ablation': 'd_model',
                                              'd_model': d_m, 'seed': seed}
            print(f"    s{seed}: SN_mean={r['sn_mean']:.5f} PPL={r['ppl']:.2f}")

    # Ablation 3: n_layers
    print(f"\n{'=' * 40}")
    print("ABLATION 3: Model Depth (n_layers)")
    print(f"Fixed: GQA=4:1 d={BASE_D} lr={BASE_LR}")
    print(f"{'=' * 40}")
    for nl in N_LAYERS_ABL:
        n_kv = max(1, BASE_NH // 4)
        key = f"nl_{nl}"
        print(f"  n_layers={nl}...")
        for seed in SEEDS:
            r = train_and_measure(BASE_D, BASE_NH, nl, n_kv,
                                  BASE_LR, BASE_STEPS, seed)
            all_results[f"{key}_s{seed}"] = {**r, 'ablation': 'n_layers',
                                              'n_layers': nl, 'seed': seed}
            print(f"    s{seed}: SN_mean={r['sn_mean']:.5f} PPL={r['ppl']:.2f}")

    # Ablation 4: Learning rate
    print(f"\n{'=' * 40}")
    print("ABLATION 4: Learning Rate")
    print(f"Fixed: GQA=4:1 d={BASE_D} nl={BASE_NL}")
    print(f"{'=' * 40}")
    for lr in LR_ABL:
        n_kv = max(1, BASE_NH // 4)
        key = f"lr_{lr:.0e}"
        print(f"  lr={lr:.0e}...")
        for seed in SEEDS:
            r = train_and_measure(BASE_D, BASE_NH, BASE_NL, n_kv,
                                  lr, BASE_STEPS, seed)
            all_results[f"{key}_s{seed}"] = {**r, 'ablation': 'lr',
                                              'lr': lr, 'seed': seed}
            print(f"    s{seed}: SN_mean={r['sn_mean']:.5f} PPL={r['ppl']:.2f}")

    # Ablation 5: Training steps
    print(f"\n{'=' * 40}")
    print("ABLATION 5: Training Duration")
    print(f"Fixed: GQA=4:1 d={BASE_D} nl={BASE_NL} lr={BASE_LR}")
    print(f"{'=' * 40}")
    for st in STEPS_ABL:
        n_kv = max(1, BASE_NH // 4)
        key = f"steps_{st}"
        print(f"  steps={st}...")
        for seed in SEEDS:
            r = train_and_measure(BASE_D, BASE_NH, BASE_NL, n_kv,
                                  BASE_LR, st, seed)
            all_results[f"{key}_s{seed}"] = {**r, 'ablation': 'steps',
                                              'steps': st, 'seed': seed}
            print(f"    s{seed}: SN_mean={r['sn_mean']:.5f} PPL={r['ppl']:.2f}")

    # ── Summary ──────────────────────────────────────────────
    print(f"\n{'=' * 70}")
    print("ABLATION SUMMARY")
    print(f"{'=' * 70}")

    # Aggregate by ablation type
    ablations = {}
    for key, r in all_results.items():
        abl_type = r['ablation']
        if abl_type not in ablations:
            ablations[abl_type] = []
        ablations[abl_type].append(r)

    summary = {}
    for abl_name, items in ablations.items():
        print(f"\n{abl_name}:")
        # Group by the variable
        var_name = {
            'gqa_ratio': 'ratio',
            'd_model': 'd_model',
            'n_layers': 'n_layers',
            'lr': 'lr',
            'steps': 'steps',
        }[abl_name]
        groups = {}
        for item in items:
            val = item[var_name]
            if val not in groups:
                groups[val] = []
            groups[val].append(item['sn_mean'])

        summary[abl_name] = {}
        for val, sn_vals in sorted(groups.items()):
            m = np.mean(sn_vals)
            s = np.std(sn_vals)
            ppls = [item['ppl'] for item in items if item[var_name] == val]
            ppl_m = np.mean(ppls) if ppls else 0
            print(f"  {var_name}={val}: SN={m:.5f}±{s:.5f} PPL={ppl_m:.2f}")
            summary[abl_name][str(val)] = {
                'sn_mean': float(m), 'sn_std': float(s), 'ppl_mean': float(ppl_m),
            }

        # Compute sensitivity: max difference / base value
        vals = list(groups.keys())
        if len(vals) >= 2:
            sns = [np.mean(groups[v]) for v in vals]
            sensitivity = (max(sns) - min(sns)) / (np.mean(sns) + 1e-8)
            print(f"  → sensitivity: {sensitivity:.2%}")
            summary[abl_name]['sensitivity'] = float(sensitivity)

    all_results['summary'] = summary

    # Rank importance
    sensitivities = [(k, v.get('sensitivity', 0))
                    for k, v in summary.items()
                    if 'sensitivity' in v]
    sensitivities.sort(key=lambda x: x[1], reverse=True)
    print(f"\nFactor importance ranking:")
    for i, (name, sens) in enumerate(sensitivities):
        print(f"  {i+1}. {name}: {sens:.1%}")

    # ── Predictive Formula (Plan D2 requirement) ──
    print(f"\nPredictive Formula:")
    # Fit: u ≈ α + β_d·d + β_r·ratio + β_nl·nl + β_lr·lr + β_s·steps
    # Collect data points
    X_data = []
    for key, r in all_results.items():
        if key == 'summary':
            continue
        d_m = r.get('d_model', 384)
        ratio = r.get('ratio', r.get('gqa_ratio', 4))
        nl = r.get('n_layers', 12)
        lr = r.get('lr', 3e-4)
        st = r.get('steps', 5000)
        sn = r['sn_mean']
        X_data.append([d_m, ratio, nl, lr, st, sn])

    if len(X_data) >= 10:
        X = np.array([[1, x[0]/384, x[1]/4, x[2]/12, x[3]/3e-4, x[4]/5000]
                       for x in X_data])
        y = np.array([x[5] for x in X_data])
        try:
            coeffs = np.linalg.lstsq(X, y, rcond=None)[0]
            print(f"  u ≈ {coeffs[0]:.4f} + {coeffs[1]:.4f}·(d/384)"
                  f" + {coeffs[2]:.4f}·(ratio/4) + {coeffs[3]:.4f}·(nl/12)"
                  f" + {coeffs[4]:.4f}·(lr/3e-4) + {coeffs[5]:.4f}·(steps/5000)")
            r2 = 1 - np.sum((y - X @ coeffs)**2) / np.sum((y - y.mean())**2)
            print(f"  R² = {r2:.3f}")
            summary['predictive_formula'] = {
                'coeffs': coeffs.tolist(),
                'r2': float(r2),
                'n_points': len(X_data),
            }
        except Exception as e:
            print(f"  Fit failed: {e}")
    else:
        print(f"  Not enough data points ({len(X_data)}), need ≥10")

    # Save
    output_path = f"{RESULT_DIR}/d2_ablation.json"
    with open(output_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nSaved to {output_path}")


if __name__ == "__main__":
    main()
