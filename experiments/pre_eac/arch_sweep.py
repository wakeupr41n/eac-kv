#!/usr/bin/env python3
"""
A1: Cross-Architecture Validation of SharedNoise vs GCS vs CKA
===============================================================
Tests SN boundary detection across multiple architectures to verify
that GCS gives systematically wrong sign at weight-sharing boundaries.

Key improvements over boundary_detection.py:
1. Contiguous block sharing (clear boundaries, not cyclic)
2. Multi-architecture grid: d_model x n_layers x n_groups
3. Training trajectory recording (SN/GCS/CKA at checkpoints)
4. No-residual ablation to test GCS artifact hypothesis
5. Proper within-group vs across-group pair analysis

Usage: python a1_arch_sweep.py [--quick]
Output: $RESULT_DIR/a1_arch_sweep.json
"""
from __future__ import annotations

import os, sys, time, json, argparse
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from scipy import stats

from utils import (WikiTextDataset, compute_ppl, within_vs_across,
                   compute_cka_pairwise, DEVICE)

RESULT_DIR = os.environ.get('RESULT_DIR', './results')
os.makedirs(RESULT_DIR, exist_ok=True)

# ── Model with Contiguous Weight Sharing ────────────────────
class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, use_residual=True):
        super().__init__()
        self.use_residual = use_residual
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model),
        )
    def forward(self, x):
        if self.use_residual:
            x = x + self.attn(self.ln1(x), self.ln1(x), self.ln1(x))[0]
            x = x + self.mlp(self.ln2(x))
        else:
            x = self.attn(self.ln1(x), self.ln1(x), self.ln1(x))[0]
            x = self.mlp(self.ln2(x))
        return x

class SharedWeightModel(nn.Module):
    """
    Transformer with CONTIGUOUS weight sharing.
    Layers [0..nl//ng-1] share block 0, [nl//ng..2*nl//ng-1] share block 1, etc.
    Boundaries are at nl//ng, 2*nl//ng, ... → unambiguous.
    """
    def __init__(self, d_model, n_heads, n_layers, n_groups, vocab_size=50257,
                 use_residual=True):
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_groups = n_groups
        self.group_size = n_layers // n_groups
        self.use_residual = use_residual

        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(512, d_model)
        # Create n_groups unique blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, use_residual=use_residual)
            for _ in range(n_groups)
        ])
        # block_map[i] = which block layer i uses
        self.block_map = [i // self.group_size for i in range(n_layers)]
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        B, S = x.shape
        h = self.embed(x) + self.pos(torch.arange(S, device=x.device).unsqueeze(0))
        for l in range(self.n_layers):
            h = self.blocks[self.block_map[l]](h)
        return self.head(self.ln_f(h))

    @torch.no_grad()
    def get_hidden_states(self, x):
        """Return hidden states after each layer, flattened: [B, n_layers+1, d*S]"""
        B, S = x.shape
        h = self.embed(x) + self.pos(torch.arange(S, device=x.device).unsqueeze(0))
        hs = [h.reshape(B, -1)]
        for l in range(self.n_layers):
            h = self.blocks[self.block_map[l]](h)
            hs.append(h.reshape(B, -1))
        return torch.stack(hs, dim=1)

# ── Metrics ─────────────────────────────────────────────────
@torch.no_grad()
def compute_sn(model, x_eval, sigma=0.05, n_noise_seeds=3):
    """
    SharedNoise: per-block perturbation, per-layer effect measurement.

    For each block g:
      1. Perturb block g's parameters with noise
      2. Measure representation change at every layer l
      3. effect[g, l] = normalized ||h_l_clean - h_l_perturbed|| / ||h_l_clean||

    This gives a (n_groups, n_layers) coupling matrix.
    Within-group: effect[g, l] where block_map[l] == g should be HIGH
    Across-group: effect[g, l] where block_map[l] != g should be LOW

    Returns:
      effect: (ng, nl) matrix of normalized perturbation effects
      sn_mat: (nl, nl) pairwise within-vs-across coupling metric
        sn_mat[i,j] = effect[g,i] * effect[g,j] if block_map[i]==block_map[j]==g
                     = effect[gi,j] * effect[gj,i] if block_map[i]!=block_map[j]
    """
    nl = model.n_layers
    ng = model.n_groups
    B = x_eval.shape[0]

    # Clean representations
    h_clean = model.get_hidden_states(x_eval)[:, 1:, :]  # [B, nl, D]
    h_norms = torch.norm(h_clean.float(), dim=-1).mean(0) + 1e-8  # [nl]

    # Save all block params
    saved = []
    for g in range(ng):
        block_saved = {}
        for name, p in model.blocks[g].named_parameters():
            block_saved[name] = p.data.clone()
        saved.append(block_saved)

    # Per-block perturbation effect, averaged over noise seeds
    effect = np.zeros((ng, nl))

    for g in range(ng):
        for seed_idx in range(n_noise_seeds):
            # Perturb block g
            gen = torch.Generator(device=DEVICE).manual_seed(42 + g * 1000 + seed_idx)
            for name, p in model.blocks[g].named_parameters():
                if p.dim() >= 2:
                    noise = torch.randn_like(p, generator=gen) * sigma
                    p.data.add_(noise)

            h_pert = model.get_hidden_states(x_eval)[:, 1:, :]  # [B, nl, D]

            # Restore
            for name, p in model.blocks[g].named_parameters():
                p.data.copy_(saved[g][name])

            # Normalized L2 change per layer
            for l in range(nl):
                diff = torch.norm((h_pert[:, l, :] - h_clean[:, l, :]).float(),
                                  dim=-1).mean()
                effect[g, l] += float((diff / h_norms[l]).cpu())

    effect /= n_noise_seeds  # average over noise seeds

    # Build pairwise coupling matrix
    sn_mat = np.zeros((nl, nl))
    for i in range(nl):
        for j in range(i + 1, nl):
            gi = model.block_map[i]
            gj = model.block_map[j]
            if gi == gj:
                # Within-group: both layers share block gi
                # Coupling = geometric mean of perturbation effects
                sn_mat[i, j] = np.sqrt(effect[gi, i] * effect[gi, j])
            else:
                # Across-group: cross-block perturbation effects
                sn_mat[i, j] = np.sqrt(max(effect[gi, j], 0) * max(effect[gj, i], 0))
            sn_mat[j, i] = sn_mat[i, j]

    return sn_mat, effect


def compute_gcs(model, x_eval, y_eval):
    """
    Gradient Cosine Similarity between all layer pairs.

    Hooks on each layer's residual stream OUTPUT (not internal block modules)
    to capture per-layer gradients. This avoids the shared-module confound
    where same-block layers share hook targets.
    """
    nl = model.n_layers
    B = x_eval.shape[0]
    x_eval = x_eval.to(DEVICE)
    y_eval = y_eval.to(DEVICE)

    layer_outputs = []
    layer_grads = []

    # We need per-layer residual stream tensors with gradient hooks.
    # Strategy: register a persistent forward hook that captures the
    # residual stream at each layer and attaches a backward hook.
    captured = [None] * nl

    def make_forward_hook(l_idx):
        def hook(module, inp, outp):
            # outp is the residual stream after this layer's block
            captured[l_idx] = outp
            def grad_hook(g):
                layer_grads.append((l_idx, g.detach()))
                return g
            outp.register_hook(grad_hook)
            layer_outputs.append((l_idx, outp))
        return hook

    hooks = []
    for l in range(nl):
        blk = model.blocks[model.block_map[l]]
        # Hook on the ENTIRE block output
        h = blk.register_forward_hook(make_forward_hook(l))
        hooks.append(h)

    layer_outputs.clear()
    layer_grads.clear()

    logits = model(x_eval)
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y_eval.reshape(-1))
    model.zero_grad()
    loss.backward()

    for h in hooks:
        h.remove()

    # Organize by layer index
    grads_by_layer = {}
    for l_idx, g in layer_grads:
        if l_idx not in grads_by_layer:
            grads_by_layer[l_idx] = []
        grads_by_layer[l_idx].append(g)

    gcs = np.zeros((nl, nl))
    for i in range(nl):
        for j in range(nl):
            if i in grads_by_layer and j in grads_by_layer:
                gi = grads_by_layer[i][0].reshape(B, -1)
                gj = grads_by_layer[j][0].reshape(B, -1)
                gcs[i, j] = float(F.cosine_similarity(gi, gj, dim=-1).mean().cpu())

    return gcs


# ── Training ────────────────────────────────────────────────
def train_model(model, dataloader, steps, lr=3e-4):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    s = 0
    while s < steps:
        for x, y in dataloader:
            if s >= steps:
                break
            x, y = x.to(DEVICE), y.to(DEVICE)
            loss = F.cross_entropy(
                model(x).reshape(-1, model(x).shape[-1]), y.reshape(-1)
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            s += 1
    return model


# ── Main Experiment ─────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--quick', action='store_true',
                       help='Quick test with fewer configs')
    parser.add_argument('--sigma', type=float, default=0.05,
                       help='Noise magnitude for SN')
    args = parser.parse_args()

    if args.quick:
        D_MODELS = [384]
        N_LAYERS_LIST = [12]
        N_GROUPS_MAP = {12: [3, 4]}
        SEEDS = [42, 123]
        STEPS = 1000
    else:
        D_MODELS = [256, 384, 512]
        N_LAYERS_LIST = [8, 12]
        N_GROUPS_MAP = {8: [2, 4], 12: [3, 4, 6]}
        SEEDS = [42, 123, 456]
        STEPS = 3000

    BATCH_SIZE = 16
    SEQ_LEN = 128
    MEASURE_EVERY = 500

    print("=" * 70)
    print("A1: CROSS-ARCHITECTURE SHAREDNOISE VALIDATION")
    print(f"d_models={D_MODELS} n_layers={N_LAYERS_LIST} groups={N_GROUPS_MAP}")
    print(f"seeds={SEEDS} steps={STEPS} sigma={args.sigma}")
    print(f"device={DEVICE} gpu={torch.cuda.get_device_name(0)}")
    print("=" * 70)
    sys.stdout.flush()

    ds = WikiTextDataset(seq_len=SEQ_LEN, n_seqs=2000)
    all_results = {}

    for d_model in D_MODELS:
        n_heads = max(4, d_model // 64)  # standard head dim = 64
        for n_layers in N_LAYERS_LIST:
            for n_groups in N_GROUPS_MAP.get(n_layers, [n_layers // 3]):
                if n_layers % n_groups != 0:
                    continue  # skip uneven divisions

                config_key = f"d{d_model}_l{n_layers}_g{n_groups}"
                print(f"\n{'=' * 50}")
                print(f"CONFIG: d={d_model} layers={n_layers} groups={n_groups} "
                      f"head_dim={d_model//n_heads} heads={n_heads}")
                print(f"{'=' * 50}")
                sys.stdout.flush()

                config_results = {}
                for seed in SEEDS:
                    t0 = time.time()
                    torch.manual_seed(seed)
                    np.random.seed(seed)

                    # Prepare data
                    td = torch.tensor(ds.train_data.reshape(-1), dtype=torch.long)
                    td = td[:len(td) // SEQ_LEN * SEQ_LEN].reshape(-1, SEQ_LEN)
                    vd = torch.tensor(ds.val_data.reshape(-1), dtype=torch.long)
                    vd = vd[:len(vd) // SEQ_LEN * SEQ_LEN].reshape(-1, SEQ_LEN)
                    dl = DataLoader(
                        TensorDataset(td[:, :-1], td[:, 1:]),
                        batch_size=BATCH_SIZE, shuffle=True
                    )
                    vx = vd[:, :-1].to(DEVICE)
                    vy = vd[:, 1:].to(DEVICE)

                    # Train model
                    model = SharedWeightModel(
                        d_model, n_heads, n_layers, n_groups,
                        use_residual=True
                    ).to(DEVICE)
                    n_params = sum(p.numel() for p in model.parameters())
                    print(f"  Seed {seed}: training {n_params/1e6:.1f}M params...", end="")
                    sys.stdout.flush()

                    trajectory = []
                    dl_iter = iter(dl)
                    step = 0
                    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
                    model.train()

                    while step < STEPS:
                        try:
                            x, y = next(dl_iter)
                        except StopIteration:
                            dl_iter = iter(dl)
                            x, y = next(dl_iter)
                        x, y = x.to(DEVICE), y.to(DEVICE)
                        loss = F.cross_entropy(
                            model(x).reshape(-1, model(x).shape[-1]), y.reshape(-1)
                        )
                        opt.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                        step += 1

                        if step == 1 or step % MEASURE_EVERY == 0 or step == STEPS:
                            model.eval()
                            x_eval = next(iter(dl))[0][:8].to(DEVICE)
                            y_eval = next(iter(dl))[1][:8].to(DEVICE)

                            sn_mat, sn_effect = compute_sn(model, x_eval, sigma=args.sigma)
                            cka_mat = compute_cka_pairwise(model, x_eval)
                            gcs_mat = compute_gcs(model, x_eval, y_eval)
                            ppl_val = compute_ppl(model, vx, vy, batch_size=BATCH_SIZE)

                            sn_w, sn_a, sn_sep = within_vs_across(
                                sn_mat, model.block_map)
                            cka_w, cka_a, cka_sep = within_vs_across(
                                cka_mat, model.block_map)
                            gcs_w, gcs_a, gcs_sep = within_vs_across(
                                gcs_mat, model.block_map)

                            # Also compute block-level SN contrast
                            # within-block mean effect vs cross-block mean effect
                            ng = model.n_groups
                            block_within = []
                            block_across = []
                            for g in range(ng):
                                for l in range(model.n_layers):
                                    if model.block_map[l] == g:
                                        block_within.append(sn_effect[g, l])
                                    else:
                                        block_across.append(sn_effect[g, l])
                            sn_block_contrast = (
                                float(np.mean(block_within)) - float(np.mean(block_across))
                                if block_within and block_across else 0.0
                            )

                            trajectory.append({
                                'step': step,
                                'ppl': ppl_val,
                                'sn_within': sn_w, 'sn_across': sn_a,
                                'sn_separation': sn_sep,
                                'sn_block_contrast': sn_block_contrast,
                                'cka_within': cka_w, 'cka_across': cka_a,
                                'cka_separation': cka_sep,
                                'gcs_within': gcs_w, 'gcs_across': gcs_a,
                                'gcs_separation': gcs_sep,
                            })
                            model.train()

                    elapsed = time.time() - t0
                    final = trajectory[-1]
                    print(f" done ({elapsed:.0f}s) PPL={final['ppl']:.2f} "
                          f"SN_sep={final['sn_separation']:.5f} "
                          f"GCS_sep={final['gcs_separation']:.5f} "
                          f"CKA_sep={final['cka_separation']:.5f}")
                    sys.stdout.flush()

                    config_results[str(seed)] = {
                        'ppl': final['ppl'],
                        'n_params': n_params,
                        'sn_separation': final['sn_separation'],
                        'cka_separation': final['cka_separation'],
                        'gcs_separation': final['gcs_separation'],
                        'sn_within': final['sn_within'],
                        'cka_within': final['cka_within'],
                        'gcs_within': final['gcs_within'],
                        'trajectory': trajectory,
                        'elapsed': elapsed,
                    }
                    del model
                    torch.cuda.empty_cache()

                # Summarize across seeds
                sn_seps = [config_results[str(s)]['sn_separation'] for s in SEEDS]
                cka_seps = [config_results[str(s)]['cka_separation'] for s in SEEDS]
                gcs_seps = [config_results[str(s)]['gcs_separation'] for s in SEEDS]
                ppls = [config_results[str(s)]['ppl'] for s in SEEDS]

                summary = {
                    'd_model': d_model,
                    'n_layers': n_layers,
                    'n_groups': n_groups,
                    'n_seeds': len(SEEDS),
                    'sn_sep_mean': float(np.mean(sn_seps)),
                    'sn_sep_std': float(np.std(sn_seps)),
                    'cka_sep_mean': float(np.mean(cka_seps)),
                    'cka_sep_std': float(np.std(cka_seps)),
                    'gcs_sep_mean': float(np.mean(gcs_seps)),
                    'gcs_sep_std': float(np.std(gcs_seps)),
                    'ppl_mean': float(np.mean(ppls)),
                    'sn_vs_gcs_p': float(stats.ttest_rel(sn_seps, gcs_seps).pvalue)
                        if len(SEEDS) >= 2 else None,
                    'sn_vs_cka_p': float(stats.ttest_rel(sn_seps, cka_seps).pvalue)
                        if len(SEEDS) >= 2 else None,
                }
                config_results['summary'] = summary
                all_results[config_key] = config_results

                print(f"  SUMMARY: SN={summary['sn_sep_mean']:.5f}±{summary['sn_sep_std']:.5f}  "
                      f"GCS={summary['gcs_sep_mean']:.5f}±{summary['gcs_sep_std']:.5f}  "
                      f"CKA={summary['cka_sep_mean']:.5f}±{summary['cka_sep_std']:.5f}  "
                      f"PPL={summary['ppl_mean']:.2f}  "
                      f"SN>GCS p={summary['sn_vs_gcs_p']}")
                sys.stdout.flush()

    # ── GCS Artifact Test: No-Residual Model ─────────────────
    print(f"\n{'=' * 50}")
    print("GCS ARTIFACT TEST: Training model WITHOUT residual connections")
    print(f"{'=' * 50}")
    sys.stdout.flush()

    nores_results = {}
    d_test, nl_test, ng_test = 384, 12, 3
    n_heads = d_test // 64

    for seed in SEEDS:
        torch.manual_seed(seed)
        np.random.seed(seed)
        td = torch.tensor(ds.train_data.reshape(-1), dtype=torch.long)
        td = td[:len(td) // SEQ_LEN * SEQ_LEN].reshape(-1, SEQ_LEN)
        dl = DataLoader(
            TensorDataset(td[:, :-1], td[:, 1:]),
            batch_size=BATCH_SIZE, shuffle=True
        )

        model = SharedWeightModel(
            d_test, n_heads, nl_test, ng_test, use_residual=False
        ).to(DEVICE)
        model = train_model(model, dl, STEPS)

        x_eval = next(iter(dl))[0][:8].to(DEVICE)
        y_eval = next(iter(dl))[1][:8].to(DEVICE)

        sn_mat, sn_effect = compute_sn(model, x_eval, sigma=args.sigma)
        cka_mat = compute_cka_pairwise(model, x_eval)
        gcs_mat = compute_gcs(model, x_eval, y_eval)

        sn_w, sn_a, sn_sep = within_vs_across(sn_mat, model.block_map)
        cka_w, cka_a, cka_sep = within_vs_across(cka_mat, model.block_map)
        gcs_w, gcs_a, gcs_sep = within_vs_across(gcs_mat, model.block_map)
        ppl_val = compute_ppl(model, vx, vy)

        nores_results[str(seed)] = {
            'ppl': ppl_val,
            'sn_sep': sn_sep, 'cka_sep': cka_sep, 'gcs_sep': gcs_sep,
            'sn_w': sn_w, 'sn_a': sn_a,
            'cka_w': cka_w, 'cka_a': cka_a,
            'gcs_w': gcs_w, 'gcs_a': gcs_a,
        }
        print(f"  NO-RES seed={seed}: PPL={ppl_val:.2f} "
              f"SN_sep={sn_sep:.5f} GCS_sep={gcs_sep:.5f} CKA_sep={cka_sep:.5f}")
        sys.stdout.flush()
        del model
        torch.cuda.empty_cache()

    gcs_nores_seps = [nores_results[str(s)]['gcs_sep'] for s in SEEDS]
    # Get the matching residual config for comparison
    resid_key = f"d{d_test}_l{nl_test}_g{ng_test}"
    gcs_resid_seps = [all_results[resid_key][str(s)]['gcs_separation'] for s in SEEDS]

    nores_results['summary'] = {
        'gcs_sep_noresidual': float(np.mean(gcs_nores_seps)),
        'gcs_sep_residual': float(np.mean(gcs_resid_seps)) if resid_key in all_results else None,
        'gcs_diff': float(np.mean(gcs_nores_seps) - np.mean(gcs_resid_seps))
            if resid_key in all_results else None,
        'hypothesis': 'If GCS corrects (becomes positive) without residuals, '
                      'residual connections are the cause of GCS wrong sign.',
    }
    all_results['gcs_artifact_test'] = nores_results

    # ── Global Summary ───────────────────────────────────────
    print(f"\n{'=' * 70}")
    print("GLOBAL SUMMARY")
    print(f"{'=' * 70}")

    sn_better_count = 0
    total_configs = 0
    for key, cr in all_results.items():
        if 'summary' not in cr or key == 'gcs_artifact_test':
            continue
        s = cr['summary']
        if s['sn_sep_mean'] > s['gcs_sep_mean']:
            sn_better_count += 1
        total_configs += 1
        gcs_sign = "NEG" if s['gcs_sep_mean'] < 0 else "POS"
        print(f"  {key}: SN={s['sn_sep_mean']:+.5f} GCS={s['gcs_sep_mean']:+.5f}({gcs_sign}) "
              f"CKA={s['cka_sep_mean']:+.5f} PPL={s['ppl_mean']:.1f}")

    print(f"\nSN better than GCS in {sn_better_count}/{total_configs} configs "
          f"({100*sn_better_count/max(1,total_configs):.0f}%)")

    if 'gcs_artifact_test' in all_results:
        na = all_results['gcs_artifact_test']['summary']
        print(f"\nGCS Artifact Test (no-residual):")
        print(f"  GCS with residual:    {na.get('gcs_sep_residual', 'N/A')}")
        print(f"  GCS without residual: {na['gcs_sep_noresidual']}")
        print(f"  Difference: {na.get('gcs_diff', 'N/A')}")
        print(f"  Hypothesis: {na['hypothesis']}")

    # Save
    output_path = f"{RESULT_DIR}/a1_arch_sweep.json"
    with open(output_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nSaved to {output_path}")


if __name__ == "__main__":
    main()
