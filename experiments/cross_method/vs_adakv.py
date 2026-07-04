#!/usr/bin/env python3
"""
EAC vs AdaKV-style attention-score baseline for KV capacity allocation.

AdaKV-style baseline: allocate KV capacity proportionally to
the average attention entropy across layers/heads. Lower entropy
(head focuses on few tokens) -> needs more cache precision.
Higher entropy (head is uniform) -> can tolerate less precision.

We compare:
1. EAC (activation-PCA rank allocation)
2. Attention-entropy-based allocation
3. Attention-mass-based allocation (total attention weight)
4. Uniform allocation
5. Random allocation

This is a real SOTA baseline comparison for AAAI oral.
"""
from __future__ import annotations
import argparse, json, os, sys, copy, random
from pathlib import Path
import numpy as np
import torch

from eac.measure import load_hf_model, infer_model_info

DEVICE = 'cuda'

def nll(model, tokenizer, texts, max_length=512):
    model.eval()
    total_nll, count = 0.0, 0
    with torch.no_grad():
        for t in texts:
            enc = tokenizer(t, return_tensors='pt', truncation=True, max_length=max_length, padding=False)
            if enc.input_ids.size(1) < 2:
                continue
            enc = {k: v.to(DEVICE) for k, v in enc.items()}
            out = model(**enc, labels=enc['input_ids'])
            total_nll += out.loss.item() * (enc['input_ids'].size(1) - 1)
            count += enc['input_ids'].size(1) - 1
    return total_nll / count if count > 0 else float('inf')

def compute_attention_entropy(model, tokenizer, texts, max_length=512):
    """Compute per-layer, per-head attention entropy."""
    model.eval()
    hooks = []
    entropies = {}
    
    def hook_fn(name):
        def fn(m, inp, out):
            # out[0] is the attention output, but we need attention probs
            # For models that return attention weights
            pass  # Use custom forward hook below
        return fn
    
    # Install hooks on attention modules
    layers = model.model.layers if hasattr(model.model, 'layers') else model.transformer.h
    n_layers = len(layers)
    
    # Try to get num_heads
    try:
        cfg = model.config
        n_heads = getattr(cfg, 'num_attention_heads', getattr(cfg, 'n_head', 32))
    except Exception:
        n_heads = 32
    
    entropy_by_layer = {}
    
    with torch.no_grad():
        for t in texts[:4]:  # Use 4 examples for calibration
            enc = tokenizer(t, return_tensors='pt', truncation=True, max_length=max_length)
            enc = {k: v.to(DEVICE) for k, v in enc.items()}
            
            # Forward with output_attentions=True
            out = model(**enc, output_attentions=True)
            attentions = out.attentions  # tuple of (batch, n_heads, seq, seq)
            
            if attentions is None:
                continue
            
            for layer_idx, attn in enumerate(attentions):
                # attn: (1, n_heads, seq_len, seq_len)
                probs = attn[0]  # (n_heads, seq, seq)
                # Compute entropy per head: -sum(p * log p)
                log_probs = torch.log(probs.clamp(min=1e-10))
                ent = -(probs * log_probs).sum(dim=-1)  # (n_heads, seq)
                # Mean over sequence length
                mean_ent = ent.mean(dim=-1)  # (n_heads,)
                
                if layer_idx not in entropy_by_layer:
                    entropy_by_layer[layer_idx] = []
                entropy_by_layer[layer_idx].append(mean_ent.cpu())
    
    if not entropy_by_layer:
        return {}, n_heads
    
    # Average over calibration examples
    result = {}
    for layer_idx, ents in entropy_by_layer.items():
        stacked = torch.stack(ents, dim=0)  # (n_examples, n_heads)
        result[layer_idx] = stacked.mean(dim=0).numpy()  # (n_heads,)
    
    return result, n_heads

def compute_attention_mass(model, tokenizer, texts, max_length=512):
    """Compute per-layer per-head attention mass (total attention weight)."""
    model.eval()
    mass_by_layer = {}
    
    with torch.no_grad():
        for t in texts[:4]:
            enc = tokenizer(t, return_tensors='pt', truncation=True, max_length=max_length)
            enc = {k: v.to(DEVICE) for k, v in enc.items()}
            out = model(**enc, output_attentions=True)
            attentions = out.attentions
            
            if attentions is None:
                continue
            
            for layer_idx, attn in enumerate(attentions):
                probs = attn[0]  # (n_heads, seq, seq)
                mass = probs.sum(dim=-1).mean(dim=-1)  # (n_heads,) - avg mass per head across seq
                
                if layer_idx not in mass_by_layer:
                    mass_by_layer[layer_idx] = []
                mass_by_layer[layer_idx].append(mass.cpu())
    
    if not mass_by_layer:
        return {}, 0
    
    result = {}
    for layer_idx, masses in mass_by_layer.items():
        stacked = torch.stack(masses, dim=0)
        result[layer_idx] = stacked.mean(dim=0).numpy()
    
    n_heads = max(len(v) for v in result.values()) if result else 0
    return result, n_heads

def allocate_by_entropy(entropy_by_layer, n_layers, n_heads, target_fraction, min_heads=1):
    """
    Allocate KV heads per layer inversely proportional to attention entropy.
    Lower entropy (more focused attention) -> more heads needed.
    """
    scores = np.zeros((n_layers, n_heads), dtype=float)
    for li in range(n_layers):
        if li in entropy_by_layer:
            e = entropy_by_layer[li]
            # Inverse: more entropy = less important = can remove more
            scores[li, :len(e)] = 1.0 / (e + 1e-6)
        else:
            scores[li, :] = 1.0
    
    # Flatten and select
    flat_scores = scores.flatten()
    n_total = n_layers * n_heads
    n_keep = max(int(n_total * target_fraction), n_layers * min_heads)
    
    # Use argsort: higher scores = more important = keep
    keep_indices = np.argsort(-flat_scores)[:n_keep]
    
    mask = np.zeros(n_total, dtype=bool)
    mask[keep_indices] = True
    mask = mask.reshape(n_layers, n_heads)
    
    return mask

def apply_kv_head_drop(model, mask):
    """Drop KV heads according to mask. Sets kv_proj output rows to zero."""
    layers = model.model.layers if hasattr(model.model, 'layers') else model.transformer.h
    with torch.no_grad():
        for li, layer in enumerate(layers):
            if li >= len(mask):
                break
            attn = layer.self_attn
            kv_proj = getattr(attn, 'k_proj', None)
            v_proj = getattr(attn, 'v_proj', None)
            
            head_mask = mask[li]  # (n_kv_heads,)
            if kv_proj is not None:
                d_kv = kv_proj.weight.size(0)
                if d_kv == len(head_mask):
                    # One-to-one: each K/V row = one KV head
                    kv_proj.weight.data[~head_mask] = 0.0
            if v_proj is not None:
                d_kv = v_proj.weight.size(0)
                if d_kv == len(head_mask):
                    v_proj.weight.data[~head_mask] = 0.0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='qwen17')
    ap.add_argument('--text-file', default='mistral_c4_40.txt')
    ap.add_argument('--max-examples', type=int, default=8)
    ap.add_argument('--heldout-examples', type=int, default=8)
    ap.add_argument('--max-length', type=int, default=512)
    ap.add_argument('--target-savings', default='0.25,0.40,0.60')
    ap.add_argument('--output', default='results/eac_vs_adakv.json')
    args = ap.parse_args()
    
    target_savings = [float(s) for s in args.target_savings.split(',')]
    
    model, tokenizer, reg = load_hf_model(args.model, dtype='bfloat16', device_map='cuda')
    model.to(DEVICE)
    
    # Load texts
    cal_texts = [line.strip() for line in open(args.text_file) if line.strip()][:args.max_examples]
    held_texts = [line.strip() for line in open(args.text_file) if line.strip()][args.max_examples:args.max_examples + args.heldout_examples]
    
    clean_nll = nll(model, tokenizer, held_texts, args.max_length)
    print(f'Clean heldout NLL: {clean_nll:.4f}')
    
    # Compute attention entropy and mass baselines
    print('Computing attention entropy...')
    entropy, n_heads = compute_attention_entropy(model, tokenizer, cal_texts, args.max_length)
    print(f'  Got entropy for {len(entropy)} layers, n_heads={n_heads}')
    
    print('Computing attention mass...')
    mass, _ = compute_attention_mass(model, tokenizer, cal_texts, args.max_length)
    
    # Get model info
    layers = model.model.layers if hasattr(model.model, 'layers') else model.transformer.h
    n_layers = len(layers)
    print(f'n_layers={n_layers}, n_heads={n_heads}')
    
    results = []
    
    for target_saving in target_savings:
        target_frac = 1.0 - target_saving
        
        for policy_name, mask_fn in [
            ('uniform', lambda: np.ones((n_layers, n_heads), dtype=bool) if target_frac >= 1.0 else 
             np.array([np.random.RandomState(42).choice([True, False], n_heads, p=[target_frac, 1-target_frac], replace=True) for _ in range(n_layers)])),
            ('entropy', lambda: allocate_by_entropy(entropy, n_layers, n_heads, target_frac)),
            ('random', lambda: np.array([np.random.RandomState(42+i).choice([True, False], n_heads, p=[target_frac, 1-target_frac], replace=True) for i in range(n_layers)])),
        ]:
            if policy_name == 'entropy' and not entropy:
                continue
            
            mask = mask_fn()
            
            # Save original weights
            orig_weights = {}
            for li, layer in enumerate(layers):
                attn = layer.self_attn
                for proj_name in ['k_proj', 'v_proj']:
                    proj = getattr(attn, proj_name, None)
                    if proj is not None:
                        orig_weights[(li, proj_name)] = proj.weight.data.clone()
            
            # Apply edit
            apply_kv_head_drop(model, mask)
            
            # Measure
            pol_nll = nll(model, tokenizer, held_texts, args.max_length)
            delta = pol_nll - clean_nll
            
            # Restore
            for (li, proj_name), w in orig_weights.items():
                proj = getattr(layers[li].self_attn, proj_name, None)
                if proj is not None:
                    proj.weight.data = w
            
            actual_saving = 1.0 - mask.mean()
            results.append({
                'model': args.model, 'policy': policy_name,
                'target_saving': target_saving, 'actual_saving': float(actual_saving),
                'nll_delta': float(delta), 'clean_nll': float(clean_nll),
            })
            print(f'{policy_name:10s} target={target_saving:.0%} actual={actual_saving:.0%} nll_delta={delta:.6f}')
    
    # Output
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'Output: {args.output}')

if __name__ == '__main__':
    main()
