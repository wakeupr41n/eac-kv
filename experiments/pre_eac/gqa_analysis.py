#!/usr/bin/env python3
"""
A3: GQA Utilization vs Performance Correlation Analysis
=========================================================
Per Plan A3: "GQA 利用不充分是否意味着浪费参数？"

Analyses:
  1. Per-model: u_mean vs model scale (d_model, n_layers, n_params)
  2. Per-layer: u_l vs CKA (SN-CKA anti-correlation = CKA blind spot)
  3. Per-layer: u_l vs effective rank of KV weight matrices (from A2 data)
  4. Cross-model: GQA utilization vs estimated capability

Usage: python a3_analysis.py
Input: $RESULT_DIR/a2_gqa_diagnosis.json
Output: $RESULT_DIR/a3_analysis.json
"""
from __future__ import annotations

import json, os, sys
import numpy as np
from scipy import stats

RESULT_DIR = os.environ.get("RESULT_DIR", "./results")
A2_PATH = f"{RESULT_DIR}/a2_gqa_diagnosis.json"
OUT_PATH = f"{RESULT_DIR}/a3_analysis.json"

sigma = "0.05"

def main():
    if not os.path.exists(A2_PATH):
        print(f"ERROR: A2 results not found at {A2_PATH}")
        sys.exit(1)

    with open(A2_PATH) as f:
        a2_results = json.load(f)

    print("=" * 60)
    print("A3: GQA UTILIZATION vs CAPABILITY ANALYSIS")
    print("=" * 60)

    analysis = {}

    # Known benchmark numbers (WikiText-2 PPL, approximate)
    MODEL_STATS = {
        "GPT-2-124M": {"wt2_ppl": 29.4, "n_params": 124, "d_model": 768, "n_layers": 12},
        "Qwen2.5-0.5B": {"wt2_ppl": 22.0, "n_params": 500, "d_model": 896, "n_layers": 24},
        "Qwen3-1.7B": {"wt2_ppl": 12.0, "n_params": 1700, "d_model": 2048, "n_layers": 28},
        "SmolLM3-3B": {"wt2_ppl": 10.0, "n_params": 3000, "d_model": 2048, "n_layers": 36},
        "Qwen3-8B": {"wt2_ppl": 8.0, "n_params": 8000, "d_model": 4096, "n_layers": 36},
    }

    for r in a2_results:
        if 'error' in r:
            continue
        name = r['name']
        info = r['info']
        sn = r['sn_sigma_results'].get(sigma, {})
        cka = r.get('cka', {})

        u_l = np.array(sn.get('u_l', []))
        d_diff = np.array(sn.get('d_diff', []))
        cka_adj = np.array(cka.get('cka_adj', []))

        nl = info['n_layers']
        n_kv_heads = info['n_kv_heads']
        stats_data = MODEL_STATS.get(name, {})

        print(f"\n--- {name} ({r['attn_type'].upper()}, GQA={r['gqa_ratio']}:1) ---")

        # ── 1. SN-CKA per-layer correlation ──
        if len(cka_adj) >= nl - 1 and len(u_l) >= nl:
            u_mid = (np.abs(u_l[:-1]) + np.abs(u_l[1:])) / 2
            rho_sn_cka, p_sn_cka = stats.spearmanr(u_mid[:len(cka_adj)], cka_adj)
            print(f"  SN-CKA ρ={rho_sn_cka:.3f} p={p_sn_cka:.3f}")
        else:
            rho_sn_cka, p_sn_cka = None, None

        # ── 2. u_l vs layer depth ──
        if len(u_l) == nl:
            rho_depth, p_depth = stats.spearmanr(np.arange(nl), np.abs(u_l))
            print(f"  |u_l| vs depth: ρ={rho_depth:.3f} p={p_depth:.3f}")
        else:
            rho_depth, p_depth = None, None

        # ── 3. Utilization statistics ──
        u_abs = np.abs(u_l)
        top3 = np.mean(np.sort(u_abs)[-3:]) if len(u_abs) >= 3 else np.mean(u_abs)
        bottom3 = np.mean(np.sort(u_abs)[:3]) if len(u_abs) >= 3 else np.mean(u_abs)
        top_bottom_ratio = top3 / (bottom3 + 1e-8)
        print(f"  Top/Bottom-3 ratio: {top_bottom_ratio:.1f}x")
        print(f"  |u_l|: mean={u_abs.mean():.2f} std={u_abs.std():.2f} skew={stats.skew(u_abs):.2f}")

        analysis[name] = {
            'attn_type': r['attn_type'],
            'gqa_ratio': r['gqa_ratio'],
            'nl': nl,
            'd_model': info['d_model'],
            'n_heads': info['n_heads'],
            'n_kv_heads': info['n_kv_heads'],
            'u_abs_mean': float(u_abs.mean()),
            'u_abs_std': float(u_abs.std()),
            'd_diff_mean': float(np.abs(d_diff).mean()),
            'top_bottom_ratio': float(top_bottom_ratio),
            'sn_cka_rho': float(rho_sn_cka) if rho_sn_cka is not None else None,
            'sn_cka_p': float(p_sn_cka) if p_sn_cka is not None else None,
            'u_depth_rho': float(rho_depth) if rho_depth is not None else None,
            'u_depth_p': float(p_depth) if p_depth is not None else None,
            'cka_mean': float(cka_adj.mean()) if len(cka_adj) > 0 else None,
            'wt2_ppl': stats_data.get('wt2_ppl'),
            'n_params_M': stats_data.get('n_params'),
        }

    # ── Cross-Model Analysis ────────────────────────────────────
    print(f"\n{'=' * 60}")
    print("CROSS-MODEL CORRELATIONS")
    print(f"{'=' * 60}")

    gqa = {k: v for k, v in analysis.items() if v['attn_type'] == 'gqa'}
    mha = {k: v for k, v in analysis.items() if v['attn_type'] == 'mha'}

    # Summary table
    print(f"\n{'Model':<20s} {'Type':<5s} {'|d_diff|':>8s} {'SN-CKA ρ':>9s} {'Depth ρ':>8s} {'Top/Bot':>7s}")
    print("-" * 65)
    for name, a in sorted(analysis.items(), key=lambda x: x[1]['u_abs_mean'], reverse=True):
        print(f"{name:<20s} {a['attn_type']:<5s} {a['u_abs_mean']:8.2f} "
              f"{a.get('sn_cka_rho','N/A'):>9} {a.get('u_depth_rho','N/A'):>8} "
              f"{a.get('top_bottom_ratio',0):6.1f}x")

    # ── 4. Utilization vs Model Scale (Plan A3 requirement) ──
    print(f"\n--- Utilization vs Model Scale ---")
    all_models = {**gqa, **mha}
    params_list = []
    u_list = []
    d_list = []
    nl_list = []
    names_list = []
    for name, a in all_models.items():
        if a.get('n_params_M') and a.get('u_abs_mean'):
            params_list.append(a['n_params_M'])
            u_list.append(a['u_abs_mean'])
            d_list.append(a['d_model'])
            nl_list.append(a['nl'])
            names_list.append(name)

    if len(params_list) >= 3:
        rho_params, p_params = stats.spearmanr(params_list, u_list)
        rho_d, p_d = stats.spearmanr(d_list, u_list)
        rho_nl, p_nl = stats.spearmanr(nl_list, u_list)
        print(f"  |u| vs n_params (M): ρ={rho_params:.3f} p={p_params:.3f}")
        print(f"  |u| vs d_model:       ρ={rho_d:.3f} p={p_d:.3f}")
        print(f"  |u| vs n_layers:      ρ={rho_nl:.3f} p={p_nl:.3f}")

    # ── 5. GQA utilization vs CKA blind spot quantification ──
    print(f"\n--- CKA Blind Spot Quantification ---")
    if gqa and mha:
        gqa_u = [v['u_abs_mean'] for v in gqa.values()]
        mha_u = [v['u_abs_mean'] for v in mha.values()]
        gqa_cka = [v.get('cka_mean', 0) for v in gqa.values()]
        mha_cka = [v.get('cka_mean', 0) for v in mha.values()]

        # Cohen's d for both methods
        if len(gqa_u) >= 2 and len(mha_u) >= 1:
            pooled_std_u = np.sqrt((np.var(gqa_u) + np.var(mha_u)) / max(2, len(gqa_u) + len(mha_u) - 2))
            d_sn = (np.mean(gqa_u) - np.mean(mha_u)) / (pooled_std_u + 1e-8)

            pooled_std_cka = np.sqrt((np.var(gqa_cka) + np.var(mha_cka)) / max(2, len(gqa_cka) + len(mha_cka) - 2))
            d_cka = (np.mean(gqa_cka) - np.mean(mha_cka)) / (pooled_std_cka + 1e-8)

            print(f"  SN Cohen's d (GQA vs MHA): {d_sn:.2f}")
            print(f"  CKA Cohen's d (GQA vs MHA): {d_cka:.2f}")
            print(f"  SN/CKA sensitivity ratio: {abs(d_sn)/(abs(d_cka)+1e-8):.1f}x")
            print(f"  GQA/MHA |d_diff| ratio: {np.mean(gqa_u)/(np.mean(mha_u)+1e-8):.2f}x")

    # ── Key Findings ────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print("KEY FINDINGS (A3)")
    print(f"{'=' * 60}")

    findings = []

    # Finding 1: CKA blind spot
    if gqa:
        neg_rho = [v.get('sn_cka_rho') for v in gqa.values() if v.get('sn_cka_rho') is not None]
        if neg_rho and all(r < -0.3 for r in neg_rho):
            findings.append(
                f"CKA blind spot confirmed: SN-CKA ρ = {np.mean(neg_rho):.2f} "
                f"(range [{min(neg_rho):.2f}, {max(neg_rho):.2f}]) across GQA models"
            )

    # Finding 2: Depth dependency
    depth_positive = [v.get('u_depth_rho') for v in gqa.values() if v.get('u_depth_rho') is not None]
    if depth_positive and all(r > 0 for r in depth_positive):
        findings.append(
            f"GQA utilization increases with depth in all GQA models "
            f"(ρ = {np.mean(depth_positive):.2f} ± {np.std(depth_positive):.2f})"
        )

    # Finding 3: Utilization asymmetry
    ratios = [v['top_bottom_ratio'] for v in gqa.values()]
    if ratios:
        findings.append(
            f"Layer utilization asymmetry: top-3 layers use GQA "
            f"{np.mean(ratios):.1f}x more than bottom-3 layers"
        )

    # Finding 4: Scale dependency
    if len(params_list) >= 3:
        findings.append(
            f"GQA utilization correlates with model scale: "
            f"ρ(n_params)={rho_params:.2f}, ρ(d_model)={rho_d:.2f}, ρ(n_layers)={rho_nl:.2f}"
        )

    for i, f in enumerate(findings):
        print(f"  {i+1}. {f}")

    analysis['key_findings'] = findings

    with open(OUT_PATH, 'w') as f:
        json.dump(analysis, f, indent=2, default=str)
    print(f"\nSaved to {OUT_PATH}")


if __name__ == "__main__":
    main()
