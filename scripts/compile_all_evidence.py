#!/usr/bin/env python3
"""Compile ALL evidence into one master table for AAAI oral assessment."""
import json, os, glob, sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

def examine_policy_files():
    """Check what policy result files exist and extract summaries."""
    d = os.path.join(BASE, 'results', 'redesign_gpu')
    all_pol = []
    
    for root, dirs, files in os.walk(d):
        for f in files:
            if 'policy' in f and f.endswith('.json'):
                path = os.path.join(root, f)
                sz = os.path.getsize(path)
                try:
                    data = json.load(open(path))
                    if isinstance(data, dict):
                        s = data.get('summary', {})
                        all_pol.append({
                            'file': os.path.relpath(path, BASE),
                            'size': sz,
                            'n_groups': s.get('n_comparison_groups', s.get('fair_saving_groups', 0)),
                            'eac_wins': s.get('eac_group_wins', s.get('eac_wins', -1)),
                            'mean_endpoint': s.get('mean_endpoint', s.get('mean_endpoint_delta', 0)),
                            'best_baseline': s.get('best_baseline_name', '?'),
                            'relative_gain': s.get('mean_relative_gain_vs_best_baseline', 
                                                   s.get('relative_gain_over_best_baseline', 0)),
                        })
                except:
                    pass
    
    return all_pol

def extract_model_edit_summary(policies):
    """Group by model and edit family."""
    rows = []
    for p in policies:
        fname = os.path.basename(p['file'])
        # Parse model
        parts = fname.split('_')
        model = parts[0]
        # Parse edit family
        if 'head' in fname and 'policy' in fname:
            family = 'head-wise'
        elif 'rank_convert' in fname:
            family = 'rank-convert'
        elif 'rank_activation_pca' in fname or 'rank_compress' in fname:
            family = 'rank-compress'
        elif 'depth_reuse' in fname:
            family = 'depth-reuse'
        else:
            family = 'other'
        
        # Parse dataset
        dataset = 'c4' if 'c4' in fname else ('prompt_smoke' if 'smoke' in fname else '?')
        # Parse context length
        ctx = 0
        for pn in parts:
            if pn.isdigit() and 128 <= int(pn) <= 8192:
                ctx = int(pn)
        
        rows.append({
            'model': model,
            'family': family,
            'file': p['file'],
            'dataset': dataset,
            'context': ctx,
            'n_groups': p['n_groups'],
            'eac_wins': p['eac_wins'],
            'best_baseline': p['best_baseline'],
            'gain': p['relative_gain'],
        })
    
    return rows

def print_master_table(rows):
    """Print master evidence table."""
    print(f"{'Model':>15} {'Family':>15} {'Dataset':>10} {'Ctx':>5} {'Groups':>6} {'Wins':>5} {'Gain':>8} {'BestBaseline':>20}")
    print('=' * 90)
    
    total_groups = 0
    total_wins = 0
    
    for r in sorted(rows, key=lambda x: (x['family'], x['model'], -x['context'])):
        gain_str = f"{r['gain']:.1%}" if r['gain'] else '?'
        wins_str = f"{r['eac_wins']}/{r['n_groups']}" if r['n_groups'] else '?'
        print(f"{r['model']:>15} {r['family']:>15} {r['dataset']:>10} {r['context']:>5} "
              f"{r['n_groups']:>6} {wins_str:>5} {gain_str:>8} {r['best_baseline']:>20}")
        
        if r['n_groups']:
            total_groups += r['n_groups']
            if r['eac_wins'] >= 0:
                total_wins += r['eac_wins']
    
    print('=' * 90)
    if total_groups:
        print(f"Total: {total_wins}/{total_groups} = {total_wins/total_groups:.1%} win rate")

if __name__ == '__main__':
    policies = examine_policy_files()
    print(f"Found {len(policies)} policy result files\n")
    rows = extract_model_edit_summary(policies)
    print_master_table(rows)
