#!/usr/bin/env python3
"""
D1: Training Dynamics — When Does GQA Utilization Emerge?
==========================================================
Trains GQA (4:1) and MHA (1:1) from scratch, tracks SN coupling throughout
training to answer: when does GQA functional coupling first appear?

Design:
  - 2 architectures: GQA (4:1), MHA (1:1)
  - 2 d_model scales: 384, 512
  - n_layers=12, 3 seeds each, 10,000 steps
  - 11 measurement checkpoints (dense early, sparse late)
  - Metrics: SN per-layer coupling, CKA, GCS, PPL, KV weight spectrum

Usage: python d1_training_dynamics.py [--quick]
Output: $RESULT_DIR/d1_training_dynamics.json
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

# ── Model ───────────────────────────────────────────────────
class GQABlock(nn.Module):
    """Transformer block with GQA support."""
    def __init__(self, d_model, n_heads, n_kv_heads):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads

        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.W_q = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.W_k = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.W_v = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.W_o = nn.Linear(n_heads * self.head_dim, d_model, bias=False)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model),
        )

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

        attn_out = F.scaled_dot_product_attention(q, k, v)
        attn_out = attn_out.transpose(1, 2).reshape(B, S, -1)

        x = x + self.W_o(attn_out)
        x = x + self.mlp(self.ln2(x))
        return x


class FromScratchModel(nn.Module):
    """Transformer with configurable GQA ratio, trained from scratch."""
    def __init__(self, d_model, n_heads, n_layers, n_kv_heads, vocab_size=50257):
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_kv_heads = n_kv_heads
        self.n_heads = n_heads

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
def measure_sn_gqa(model, x_eval, sigma=0.05):
    """
    Per-layer SN: perturb W_k, W_v of each layer, measure representation change.
    Returns:
      sn_self: [nl] self-effect (Δh at perturbed layer)
      sn_cross: [nl, nl] cross-effect (Δh at other layers)
    """
    nl = model.n_layers
    h_clean = model.get_hidden_states(x_eval)[:, 1:, :]  # [B, nl, D]
    h_norms = torch.norm(h_clean.float(), dim=-1).mean(0) + 1e-8

    sn_self = np.zeros(nl)
    sn_cross = np.zeros((nl, nl))

    for l in range(nl):
        blk = model.blocks[l]
        # Save original KV weights
        W_k_orig = blk.W_k.weight.data.clone()
        W_v_orig = blk.W_v.weight.data.clone()

        # Apply noise (3 seeds averaged)
        for seed_idx in range(3):
            gen = torch.Generator(device=DEVICE).manual_seed(l * 100 + seed_idx)
            blk.W_k.weight.data.add_(torch.randn_like(W_k_orig, generator=gen) * sigma)
            blk.W_v.weight.data.add_(torch.randn_like(W_v_orig, generator=gen) * sigma)

            h_pert = model.get_hidden_states(x_eval)[:, 1:, :]

            # Restore
            blk.W_k.weight.data.copy_(W_k_orig)
            blk.W_v.weight.data.copy_(W_v_orig)

            # Normalized L2 change
            for j in range(nl):
                diff = torch.norm(
                    (h_pert[:, j, :] - h_clean[:, j, :]).float(), dim=-1
                ).mean()
                sn_cross[l, j] += float((diff / h_norms[j]).cpu()) / 3

        sn_self[l] = sn_cross[l, l]

    return sn_self, sn_cross


@torch.no_grad()
def measure_cka(model, x_eval):
    """Adjacent-layer CKA."""
    nl = model.n_layers
    hs = model.get_hidden_states(x_eval)[:, 1:, :]
    hs_n = F.normalize(hs.float(), dim=-1)
    cka_adj = np.zeros(nl - 1)
    for l in range(nl - 1):
        K = (hs_n[:, l, :] @ hs_n[:, l + 1, :].T)
        cka_adj[l] = float((K ** 2).mean().cpu())
    return cka_adj


def compute_gcs(model, x_eval, y_eval):
    """Per-layer GCS via gradient hooks on block outputs."""
    nl = model.n_layers
    B = x_eval.shape[0]
    x_eval = x_eval.to(DEVICE)
    y_eval = y_eval.to(DEVICE)

    layer_grads = []

    def make_hook(l_idx):
        def hook(module, inp, outp):
            def grad_hook(g):
                layer_grads.append((l_idx, g.detach()))
                return g
            outp.register_hook(grad_hook)
        return hook

    hooks = []
    for l in range(nl):
        h = model.blocks[l].register_forward_hook(make_hook(l))
        hooks.append(h)

    layer_grads.clear()
    logits = model(x_eval)
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y_eval.reshape(-1))
    model.zero_grad()
    loss.backward()

    for h in hooks:
        h.remove()

    grads_by_layer = {}
    for l_idx, g in layer_grads:
        grads_by_layer.setdefault(l_idx, []).append(g)

    gcs_adj = np.zeros(nl - 1)
    for l in range(nl - 1):
        if l in grads_by_layer and l + 1 in grads_by_layer:
            gi = grads_by_layer[l][0].reshape(B, -1)
            gj = grads_by_layer[l + 1][0].reshape(B, -1)
            gcs_adj[l] = float(F.cosine_similarity(gi, gj, dim=-1).mean().cpu())

    return gcs_adj


@torch.no_grad()
def measure_kv_spectrum(model):
    """Spectral properties of KV weight matrices."""
    nl = model.n_layers
    sv_info = []
    for l in range(nl):
        blk = model.blocks[l]
        W_k = blk.W_k.weight.data.float()
        W_v = blk.W_v.weight.data.float()
        try:
            sk = torch.linalg.svdvals(W_k).cpu().numpy()
            sv = torch.linalg.svdvals(W_v).cpu().numpy()
            sk_norm = sk / (sk.sum() + 1e-8)
            sv_norm = sv / (sv.sum() + 1e-8)
            eff_rank_k = float(np.exp(-np.sum(sk_norm * np.log(sk_norm + 1e-8))))
            eff_rank_v = float(np.exp(-np.sum(sv_norm * np.log(sv_norm + 1e-8))))
            sv_info.append({
                'layer': l,
                'eff_rank_k': eff_rank_k,
                'eff_rank_v': eff_rank_v,
                'sv_max_k': float(sk[0]),
                'sv_min_k': float(sk[-1]),
                'sv_cond_k': float(sk[0] / (sk[-1] + 1e-8)),
            })
        except Exception:
            sv_info.append({'layer': l, 'error': 'svd_failed'})
    return sv_info

# ── Main ────────────────────────────────────────────────────
def run_training(d_model, n_heads, n_kv_heads, seed, steps, measure_every,
                 sigma, batch_size, seq_len):
    """Train one model from scratch, return trajectory."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    ds = WikiTextDataset(seq_len=seq_len, n_seqs=3000)
    td = torch.tensor(ds.train_data.reshape(-1), dtype=torch.long)
    td = td[:len(td) // seq_len * seq_len].reshape(-1, seq_len)
    vd = torch.tensor(ds.val_data.reshape(-1), dtype=torch.long)
    vd = vd[:len(vd) // seq_len * seq_len].reshape(-1, seq_len)

    dl = DataLoader(
        TensorDataset(td[:, :-1], td[:, 1:]),
        batch_size=batch_size, shuffle=True
    )
    vx = vd[:, :-1].to(DEVICE)
    vy = vd[:, 1:].to(DEVICE)

    model = FromScratchModel(d_model, n_heads, 12, n_kv_heads).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)

    trajectory = []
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
        loss = F.cross_entropy(
            model(x).reshape(-1, model(x).shape[-1]), y.reshape(-1)
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        s += 1

        if s in measure_every or s == 1 or s == steps:
            model.eval()
            x_eval = next(iter(dl))[0][:8].to(DEVICE)
            y_eval = next(iter(dl))[1][:8].to(DEVICE)

            sn_self, sn_cross = measure_sn_gqa(model, x_eval, sigma=sigma)
            cka_adj = measure_cka(model, x_eval)
            gcs_adj = compute_gcs(model, x_eval, y_eval)
            ppl_val = compute_ppl(model, vx, vy)
            kv_spec = measure_kv_spectrum(model)

            # SN metrics
            sn_mean = float(np.mean(sn_self))
            sn_max = float(np.max(sn_self))
            sn_self_cross_ratio = float(np.mean(sn_self) / (sn_cross.mean() + 1e-8))

            # CKA range
            cka_range = float(np.max(cka_adj) - np.min(cka_adj))

            # KV spectral summary
            kv_eff_rank_mean = float(np.mean([
                sv['eff_rank_k'] for sv in kv_spec if 'eff_rank_k' in sv
            ]))

            trajectory.append({
                'step': s,
                'loss': float(loss.detach()),
                'ppl': ppl_val,
                'sn_mean': sn_mean,
                'sn_max': sn_max,
                'sn_self_cross_ratio': sn_self_cross_ratio,
                'sn_per_layer': sn_self.tolist(),
                'cka_mean': float(np.mean(cka_adj)),
                'cka_range': cka_range,
                'gcs_mean': float(np.mean(gcs_adj)),
                'gcs_range': float(np.max(gcs_adj) - np.min(gcs_adj)),
                'kv_eff_rank_mean': kv_eff_rank_mean,
            })

            if s == 1 or s % (steps // 5) == 0 or s == steps:
                model_type = "GQA" if n_kv_heads < n_heads else "MHA"
                print(f"  [{model_type}] step{s}: PPL={ppl_val:.2f} "
                      f"SN_mean={sn_mean:.5f} SN_max={sn_max:.5f} "
                      f"CKA_mean={np.mean(cka_adj):.3f} "
                      f"KV_erank={kv_eff_rank_mean:.1f}")

    return {
        'trajectory': trajectory,
        'n_params': n_params,
        'final_ppl': trajectory[-1]['ppl'],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--quick', action='store_true')
    args = parser.parse_args()

    if args.quick:
        D_MODELS = [512]  # n_heads=8, GQA 4:1 → n_kv=2
        SEEDS = [42]
        STEPS = 2000
        MEASURE_EVERY = {1, 250, 500, 1000, 1500, 2000}
    else:
        # Plan: GQA (4:1). Need n_heads divisible by 4.
        # d=512 → n_heads=8, n_kv=2 for 4:1; d=768 → n_heads=12, n_kv=3 for 4:1
        D_MODELS = [512, 768]
        SEEDS = [42, 123, 456]
        STEPS = 10000
        MEASURE_EVERY = {1, 50, 100, 250, 500, 1000, 2000, 4000, 6000, 8000, 10000}

    BATCH_SIZE = 16
    SEQ_LEN = 128
    SIGMA = 0.05

    print("=" * 70)
    print("D1: TRAINING DYNAMICS — GQA COUPLING EMERGENCE")
    print(f"d_models={D_MODELS} GQA=4:1 seeds={SEEDS} steps={STEPS}")
    print(f"checkpoints={sorted(MEASURE_EVERY)}")
    print("=" * 70)
    sys.stdout.flush()

    all_results = {}

    for d_model in D_MODELS:
        n_heads = d_model // 64  # head_dim = 64
        # Plan requires GQA 4:1. Verify n_heads divisible by 4.
        assert n_heads % 4 == 0, f"d={d_model} → {n_heads} heads, not divisible by 4"
        gqa_kv = n_heads // 4  # GQA 4:1
        mha_kv = n_heads      # MHA 1:1
        configs = [
            ('GQA_4to1', gqa_kv),
            ('MHA', mha_kv),
        ]
        for arch_name, n_kv in configs:
            config_key = f"d{d_model}_{arch_name}"
            print(f"\n{'=' * 50}")
            print(f"CONFIG: d={d_model} heads={n_heads} KV={n_kv} ({arch_name})")
            print(f"{'=' * 50}")
            sys.stdout.flush()

            seed_results = {}
            for seed in SEEDS:
                t0 = time.time()
                print(f"  Seed {seed} ({n_kv} KV heads)...")
                sys.stdout.flush()

                r = run_training(
                    d_model, n_heads, n_kv, seed, STEPS,
                    MEASURE_EVERY, SIGMA, BATCH_SIZE, SEQ_LEN
                )
                elapsed = time.time() - t0
                print(f"    done ({elapsed:.0f}s) final PPL={r['final_ppl']:.2f} "
                      f"SN_mean={r['trajectory'][-1]['sn_mean']:.5f}")
                sys.stdout.flush()

                seed_results[str(seed)] = r

            # Summarize
            final_sn = [seed_results[str(s)]['trajectory'][-1]['sn_mean']
                       for s in SEEDS]
            final_ppl = [seed_results[str(s)]['final_ppl'] for s in SEEDS]
            init_sn = [seed_results[str(s)]['trajectory'][0]['sn_mean']
                      for s in SEEDS]

            summary = {
                'd_model': d_model,
                'n_heads': n_heads,
                'n_kv_heads': n_kv,
                'arch': arch_name,
                'steps': STEPS,
                'sn_mean_final': float(np.mean(final_sn)),
                'sn_std_final': float(np.std(final_sn)),
                'sn_mean_init': float(np.mean(init_sn)),
                'sn_change_ratio': float(np.mean(final_sn) / (np.mean(init_sn) + 1e-8)),
                'ppl_final': float(np.mean(final_ppl)),
            }
            seed_results['summary'] = summary
            all_results[config_key] = seed_results

            print(f"  SUMMARY: SN {np.mean(init_sn):.5f}→{np.mean(final_sn):.5f} "
                  f"({np.mean(final_sn)/(np.mean(init_sn)+1e-8):.1f}x) "
                  f"PPL={np.mean(final_ppl):.2f}")
            sys.stdout.flush()

    # ── Cross-config comparison ──────────────────────────────
    print(f"\n{'=' * 70}")
    print("CROSS-CONFIG COMPARISON")
    print(f"{'=' * 70}")

    for key, cr in all_results.items():
        s = cr['summary']
        print(f"  {key}: SN {s['sn_mean_init']:.5f}→{s['sn_mean_final']:.5f} "
              f"(×{s['sn_change_ratio']:.1f}) PPL={s['ppl_final']:.2f}")

    # GQA vs MHA comparison
    for d_model in D_MODELS:
        gqa_key = f"d{d_model}_GQA_4to1"
        mha_key = f"d{d_model}_MHA"
        if gqa_key in all_results and mha_key in all_results:
            gqa_sn = all_results[gqa_key]['summary']['sn_mean_final']
            mha_sn = all_results[mha_key]['summary']['sn_mean_final']
            ratio = gqa_sn / (mha_sn + 1e-8)
            print(f"\n  d={d_model}: GQA/MHA SN ratio = {ratio:.2f}x")

            # Coupling emergence point
            for arch_key in [gqa_key, mha_key]:
                traj = all_results[arch_key][str(SEEDS[0])]['trajectory']
                init_sn_val = traj[0]['sn_mean']
                for tp in traj:
                    if tp['sn_mean'] > init_sn_val * 1.5:
                        print(f"  {arch_key}: SN > 1.5× init at step {tp['step']} "
                              f"(PPL={tp['ppl']:.2f})")
                        break

    # Save
    output_path = f"{RESULT_DIR}/d1_training_dynamics.json"
    with open(output_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nSaved to {output_path}")


if __name__ == "__main__":
    main()
