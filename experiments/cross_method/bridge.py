#!/usr/bin/env python3
"""
SOTA Bridge v5: EAC activation-PCA vs CARE-style optimal low-rank projection.
"""
from __future__ import annotations
import argparse, json, os, sys, glob
from pathlib import Path
import numpy as np

try:
    from scipy.stats import spearmanr
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    def spearmanr(x, y): return 0.0, 1.0


def load_json(path):
    with open(path) as f:
        return json.load(f)


def model_key_from_scan(scan):
    reg = scan.get('model_registry_entry', {})
    if isinstance(reg, dict):
        return reg.get('id', reg.get('name', 'unknown'))
    mi = scan.get('model_info', {})
    if isinstance(mi, dict):
        for k in ('model', 'name', 'model_id'):
            v = mi.get(k)
            if v:
                return v
    return 'unknown'


def find_matching_policies(scan_path, policy_dir):
    """Find all policy JSONs linked to this scan."""
    scan_abs = os.path.realpath(scan_path)
    abs_pd = os.path.realpath(policy_dir)
    matches = []

    for f in sorted(glob.glob(os.path.join(policy_dir, '*policy*.json'))):
        try:
            pol = load_json(f)
        except Exception:
            continue
        srcs = pol.get('source_scan_jsons', [])
        if isinstance(srcs, str):
            srcs = [srcs]
        if isinstance(srcs, list):
            for s in srcs:
                s_full = os.path.realpath(os.path.join(os.path.dirname(f), s))
                if s_full == scan_abs:
                    matches.append(f)
                    break
                # Also try relative from policy_dir
                s_full2 = os.path.realpath(os.path.join(policy_dir, s))
                if s_full2 == scan_abs:
                    matches.append(f)
                    break
        # Fallback: name-based matching
        if not matches:
            scan_stem = os.path.basename(scan_path).rsplit('.', 1)[0]
            pol_stem = os.path.basename(f).rsplit('.', 1)[0]
            # Check if policy stem starts with scan stem or vice versa
            if scan_stem in pol_stem:
                matches.append(f)
    return matches


def analyze_bridge_entry(scan_path, policy_dir=None):
    """Analyze a single scan JSON."""
    scan = load_json(scan_path)
    rows = scan.get('rows', [])
    if not rows:
        return None

    model_key = model_key_from_scan(scan)

    sources = {}
    for r in rows:
        src = r.get('rank_basis_source', 'weight_svd')
        sources.setdefault(src, []).append(r)

    result = {
        'file': os.path.basename(scan_path),
        'model': model_key,
        'n_rows': len(rows),
        'n_layers': len(set(r['layer'] for r in rows)),
        'sources': list(sources.keys()),
        'source_counts': {k: len(v) for k, v in sources.items()},
        'config': scan.get('measurement_config', {}),
    }

    # Cross-basis comparison
    if len(sources) >= 2 and HAS_SCIPY:
        pairs = []
        ws = {f"{r['layer']}_{r.get('saved_fraction',r.get('budget',0))}": r
              for r in sources.get('weight_svd', [])}
        ap = {f"{r['layer']}_{r.get('saved_fraction',r.get('budget',0))}": r
              for r in sources.get('activation_pca', [])}
        common = [(k, ws[k], ap[k]) for k in ws if k in ap]
        if len(common) >= 4:
            nll_ws = [p[1]['local_nll_delta'] for p in common]
            nll_ap = [p[2]['local_nll_delta'] for p in common]
            kl_ws = [p[1]['local_kl'] for p in common]
            kl_ap = [p[2]['local_kl'] for p in common]
            rho_nll, p_nll = spearmanr(nll_ws, nll_ap)
            rho_kl, p_kl = spearmanr(kl_ws, kl_ap)
            result['cross_basis_bridge'] = {
                'n_pairs': len(common),
                'rho_nll': rho_nll, 'p_nll': p_nll,
                'rho_kl': rho_kl, 'p_kl': p_kl,
                'weight_svd_mean_nll': float(np.mean(nll_ws)),
                'activation_pca_mean_nll': float(np.mean(nll_ap)),
            }

    # Per-source stats
    per_source = {}
    for src, src_rows in sources.items():
        per_layer = {}
        for r in src_rows:
            per_layer.setdefault(r['layer'], []).append(r)
        per_source[src] = {
            'n_rows': len(src_rows), 'n_layers': len(per_layer),
            'mean_local_nll': float(np.mean([r['local_nll_delta'] for r in src_rows])),
            'mean_local_kl': float(np.mean([r['local_kl'] for r in src_rows])),
            'mean_full_edit_nll': float(np.mean([r.get('full_edit_nll_delta', 0) for r in src_rows])),
        }
    result['per_source'] = per_source

    # Policy matching
    if policy_dir:
        policies = find_matching_policies(scan_path, policy_dir)
        if policies:
            pol_results = []
            for pol_path in policies:
                pol = load_json(pol_path)
                s = pol.get('summary', {})
                pol_results.append({
                    'file': os.path.basename(pol_path),
                    'eac_wins': s.get('eac_group_wins', -1),
                    'n_groups': s.get('n_comparison_groups', -1),
                    'fair_groups': s.get('fair_saving_groups', -1),
                    'primary_endpoint': s.get('primary_endpoint', '?'),
                    'mean_endpoint': s.get('mean_endpoint', 0),
                })
            result['policies'] = pol_results

    return result


def compute_unified_bridge(results_list):
    if not HAS_SCIPY or len(results_list) < 4:
        return None

    # Pool per-entry means (only activation_pca or weight_svd)
    entries = {'local': [], 'heldout': [], 'models': set()}
    for r in results_list:
        src = r.get('per_source', {})
        for src_name in ('activation_pca', 'weight_svd'):
            info = src.get(src_name)
            if info and abs(info.get('mean_local_nll', 0)) < 100:
                entries['local'].append(info['mean_local_nll'])
                entries['heldout'].append(info.get('mean_full_edit_nll', 0))
                entries['models'].add(r['model'])
                break

    if len(entries['local']) >= 4:
        rho, p = spearmanr(entries['local'], entries['heldout'])
        return {
            'pooled_spearman': rho, 'p': p,
            'n_entries': len(entries['local']),
            'n_models': len(entries['models']),
            'models': sorted(entries['models']),
        }
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scan-dir', default='results/redesign_gpu/rank_convert_longctx')
    ap.add_argument('--policy-dir', default=None)
    ap.add_argument('--output', default='results/sota_bridge_v5.json')
    ap.add_argument('--min-rows', type=int, default=8)
    args = ap.parse_args()

    scan_dir = Path(args.scan_dir)
    policy_dir = Path(args.policy_dir or args.scan_dir)
    scan_files = sorted(glob.glob(str(scan_dir / '*rank_convert*scan*.json')))
    if not scan_files:
        scan_files = sorted(glob.glob(str(scan_dir / '*scan*.json')))

    print(f'Scan dir: {scan_dir}')
    print(f'Policy dir: {policy_dir}')
    print(f'Found {len(scan_files)} scan files\n')

    all_results = [r for sf in scan_files
                   if (r := analyze_bridge_entry(sf, str(policy_dir)))
                   and r['n_rows'] >= args.min_rows]

    for r in all_results:
        info = (r.get('per_source', {})
                .get('activation_pca',
                     r.get('per_source', {}).get('weight_svd', {})))
        pol_info = ''
        if 'policies' in r:
            wins = [p['eac_wins'] for p in r['policies'] if p['eac_wins'] >= 0]
            pol_info = f', policy wins={wins}'
        bridge = r.get('cross_basis_bridge', {})
        bi = f', cross-rho={bridge["rho_nll"]:.4f}' if bridge else ''
        print(f'  {r["model"]:30s} | {r["file"]:60s} | layers={r["n_layers"]:3d} rows={r["n_rows"]:4d}'
              f' | meanNLL={info.get("mean_local_nll",0):.6f}{bi}{pol_info}')

    unified = compute_unified_bridge(all_results)

    print(f'\n{"="*70}')
    print('SOTA Bridge v5 Summary')
    print(f'='*70)
    print(f'Scans analyzed: {len(scan_files)}')
    print(f'Valid entries: {len(all_results)}')

    cross = [r for r in all_results if 'cross_basis_bridge' in r]
    if cross:
        print(f'\nCross-Basis (weight_svd vs activation_pca) Bridge:')
        for c in cross:
            b = c['cross_basis_bridge']
            print(f'  {c["model"]:30s}: rho_nll={b["rho_nll"]:.4f} p={b["p_nll"]:.2e} n={b["n_pairs"]}')

    pol_wins = [r for r in all_results if 'policies' in r]
    if pol_wins:
        print(f'\nPolicy Results:')
        for p in pol_wins:
            for pol in p['policies']:
                print(f'  {p["model"]:30s} ({pol["file"]}): EAC {pol["eac_wins"]}/{pol["n_groups"]} groups [{pol["primary_endpoint"]}]')

    if unified:
        print(f'\nPooled Local-vs-Heldout: rho={unified["pooled_spearman"]:.4f} p={unified["p"]:.2e} n_entries={unified["n_entries"]} n_models={unified["n_models"]}')
        print(f'  Models: {unified["models"]}')

    out = {'n_scans': len(scan_files), 'n_valid': len(all_results),
           'entries': all_results, 'unified_bridge': unified}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(out, f, indent=2)
    print(f'\nOutput: {args.output}')


if __name__ == '__main__':
    main()
