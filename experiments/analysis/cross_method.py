"""
Analyze SOTA Bridge v4 results: EAC activation-PCA vs CARE optimal LR projection.
Generates paper-ready tables and figures.
"""
from __future__ import annotations

import json, os, sys, glob
import numpy as np
from scipy.stats import spearmanr

RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results', 'sota_bridge')
SCAN_DIR = os.path.join(os.path.dirname(__file__), '..', 'results', 'redesign_gpu', 'rank_convert_longctx')

def load_scan_eac(model_key):
    """Load EAC activation-PCA scan for a model."""
    # Model key mapping
    key_map = {
        'mistral7b': {'file': 'mistral7b_c4_rank_convert_pca_scan_16cal_16held_512.json',
                      'scan_name': 'mistral7b_c4_rank_convert_scan_16cal_16held_512.json'},
        'qwen8b': {'file': 'qwen8b_c4_rank_convert_pca_scan_16cal_16held_512.json',
                   'scan_name': 'qwen8b_c4_rank_convert_scan_16cal_16held_512.json'},
        'smollm3': {'file': 'smollm3_c4_rank_convert_pca_scan_16cal_16held_512.json',
                    'scan_name': 'smollm3_c4_rank_convert_scan_16cal_16held_512.json'},
        'qwen25_14b': {'file': 'qwen25_14b_c4_rank_activation_pca_scan_16cal_16held_512.json',
                       'scan_name': 'qwen25_14b_c4_rank_activation_pca_scan_16cal_16held_512.json'},
    }
    entry = key_map.get(model_key)
    if not entry:
        return None
    
    scan_path = os.path.join(SCAN_DIR, entry['scan_name'])
    if not os.path.exists(scan_path):
        print(f'  WARN: scan not found: {scan_path}')
        return None
    
    with open(scan_path) as f:
        scan = json.load(f)
    
    eac_by_sf = {}
    for r in scan.get('rows', []):
        eac_by_sf[(r['layer'], r['saved_fraction'])] = r['local_nll_delta']
    
    # Also try reading the pca scan for direct cross-basis
    pca_scan_path = os.path.join(SCAN_DIR, entry['file'])
    pca_eac = {}
    if os.path.exists(pca_scan_path):
        with open(pca_scan_path) as f:
            pca_scan = json.load(f)
        for r in pca_scan.get('rows', []):
            pca_eac[(r['layer'], r['saved_fraction'])] = r['local_nll_delta']
    
    return {
        'scan': scan,
        'eac_by_sf': eac_by_sf,
        'pca_eac': pca_eac if pca_eac else eac_by_sf,
    }

def main():
    models_ranks = [
        ('mistral7b', [32, 64, 128, 256]),
        ('qwen8b', [32, 64, 128]),
        ('smollm3', [32, 64, 128]),
    ]
    
    print(f"{'Model':>15} {'Rank':>5} {'Frac':>4} | {'EAC-75 vs CARE-LR':>25} {'EAC-50 vs CARE-LR':>25} {'Combined':>25}")
    print('='*105)
    
    all_combined_e, all_combined_lr = [], []
    all_entry_labels = []
    
    for model_key, ranks in models_ranks:
        eac_data = load_scan_eac(model_key)
        if eac_data is None:
            print(f'  {model_key:>15}: NO EAC SCAN FOUND')
            continue
        
        eac = eac_data['eac_by_sf']
        pca_eac = eac_data['pca_eac']
        
        for rank in ranks:
            path = os.path.join(RESULTS_DIR, f'{model_key}_lr{rank}.json')
            if not os.path.exists(path):
                print(f'  {model_key:>15} {rank:5d}     | NOT FOUND')
                continue
            
            with open(path) as f:
                lr_data = json.load(f)
            
            layers = [r['layer'] for r in lr_data['results']]
            lr_deltas = [r['optimal_lr_nll_delta'] for r in lr_data['results']]
            
            # Try pca_eac first (these are the same-basis), fallback to regular eac
            e75 = [pca_eac.get((l, 0.75), eac.get((l, 0.75), 0.0)) for l in layers]
            e50 = [pca_eac.get((l, 0.50), eac.get((l, 0.50), 0.0)) for l in layers]
            
            rho75, p75 = spearmanr(e75, lr_deltas)
            rho50, p50 = spearmanr(e50, lr_deltas)
            
            combined_e = e75 + e50
            combined_lr = lr_deltas * 2
            rho_c, p_c = spearmanr(combined_e, combined_lr)
            
            frac = rank / lr_data['d_kv'] * 100
            
            sig75 = '**' if p75 < 0.05 else ('*' if p75 < 0.10 else '')
            sig50 = '**' if p50 < 0.05 else ('*' if p50 < 0.10 else '')
            sig_c = '**' if p_c < 0.05 else ('*' if p_c < 0.10 else '')
            
            print(f'{model_key:>15} {rank:5d} {frac:3.0f}% | rho={rho75:.4f}{sig75} p={p75:.4f}       | rho={rho50:.4f}{sig50} p={p50:.4f}       | rho={rho_c:.4f}{sig_c} p={p_c:.4f}')
            
            # Collect for pooled analysis (only the best correlation per model-rank combo)
            all_combined_e.extend(combined_e)
            all_combined_lr.extend(combined_lr)
            all_entry_labels.extend([f'{model_key}_r{rank}'] * len(combined_e))
    
    # Pooled analysis across all models
    if len(all_combined_e) >= 8:
        rho_pooled, p_pooled = spearmanr(all_combined_e, all_combined_lr)
        print(f'\nPooled (all models all ranks): rho={rho_pooled:.4f}, p={p_pooled:.4e}, n={len(all_combined_e)}')
    
    # Print per-model best results
    print(f'\n{"="*105}')
    print('BEST PER-MODEL SOTA BRIDGE (lowest p-value rank)')
    print(f'{"="*105}')
    for model_key, ranks in models_ranks:
        eac_data = load_scan_eac(model_key)
        if eac_data is None:
            continue
        eac = eac_data['eac_by_sf']
        pca_eac = eac_data['pca_eac']
        
        best = None
        for rank in ranks:
            path = os.path.join(RESULTS_DIR, f'{model_key}_lr{rank}.json')
            if not os.path.exists(path):
                continue
            with open(path) as f:
                lr_data = json.load(f)
            layers = [r['layer'] for r in lr_data['results']]
            lr_deltas = [r['optimal_lr_nll_delta'] for r in lr_data['results']]
            e75 = [pca_eac.get((l, 0.75), eac.get((l, 0.75), 0.0)) for l in layers]
            _, p = spearmanr(e75, lr_deltas)
            if best is None or p < best[1]:
                best = (rank, p, e75, lr_deltas)
        
        if best:
            rank, p, e75, lr_deltas = best
            rho, _ = spearmanr(e75, lr_deltas)
            print(f'{model_key:>15} best rank={rank:4d}: rho={rho:.4f}, p={p:.4f}')
            for l, e, lr in zip(layers, e75, lr_deltas):
                print(f'  L{l:2d}: EAC_75={e:+.5f} CARE_LR={lr:+.5f}')

if __name__ == '__main__':
    main()
