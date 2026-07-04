#!/usr/bin/env python3
"""
A2: Production Model GQA Utilization Diagnostic
================================================
Parameter-level SharedNoise on W_k, W_v weights of production LLMs.
Measures whether GQA's shared KV heads are functionally utilized.

Key metric: Per-layer KV perturbation sensitivity.
  s_l = ||Δh_l|| / (σ * ||h_l_clean|| * ||W_kv||_F)
  normalized representation change when KV weights are perturbed.

Comparison: GQA models vs MHA controls.
  If GQA is functionally utilized: GQA models show higher s_l.
  If GQA is not utilized: GQA and MHA show similar s_l.

Also computes: CKA as L1 baseline for same-layer comparisons.

Models tested (from cache + downloadable):
  GPT-2-124M      MHA (1:1)  - control
  Qwen2.5-0.5B    GQA (7:1)  - extreme ratio
  Qwen3-1.7B      GQA (2:1)  - mild ratio, cached
  SmolLM3-3B      GQA (4:1)  - medium, cached
  Qwen3-8B        GQA (4:1)  - large, cached

Usage: python a2_gqa_diagnosis.py [--models MODEL1 MODEL2...] [--sigma 0.05]
Output: $RESULT_DIR/a2_gqa_diagnosis.json
"""
from __future__ import annotations

import os, sys, time, json, argparse
import torch, torch.nn.functional as F
import numpy as np

# Use offline mode to avoid network timeouts
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RESULT_DIR = os.environ.get('RESULT_DIR', './results')
os.makedirs(RESULT_DIR, exist_ok=True)

# Model registry: (model_id, display_name, is_gqa, n_q_heads, n_kv_heads, n_layers)
MODEL_REGISTRY = {
    "gpt2": {
        "id": "openai-community/gpt2",
        "name": "GPT-2-124M",
        "gqa_ratio": 1,
        "attn_type": "mha",
    },
    "qwen05": {
        "id": "Qwen/Qwen2.5-0.5B",
        "name": "Qwen2.5-0.5B",
        "gqa_ratio": 7,
        "attn_type": "gqa",
    },
    "qwen17": {
        "id": "Qwen/Qwen3-1.7B",
        "name": "Qwen3-1.7B",
        "gqa_ratio": 2,
        "attn_type": "gqa",
    },
    "smollm3": {
        "id": "HuggingFaceTB/SmolLM3-3B",
        "name": "SmolLM3-3B",
        "gqa_ratio": 4,
        "attn_type": "gqa",
    },
    "qwen8b": {
        "id": "Qwen/Qwen3-8B",
        "name": "Qwen3-8B",
        "gqa_ratio": 4,
        "attn_type": "gqa",
    },
}

# Test texts for evaluation
TEST_TEXTS = [
    "The history of machine learning dates back to the 1950s when researchers first explored whether computers could learn from data.",
    "Climate change poses one of the greatest challenges of our time, requiring coordinated international action across all nations.",
    "Quantum computing leverages the principles of quantum mechanics to process information in fundamentally new ways.",
    "The Renaissance was a period of profound cultural and intellectual transformation in Italy during the 14th century.",
    "Natural language processing has been revolutionized by the transformer architecture using self-attention mechanisms.",
    "Democratic governance depends on informed citizens, a free press, and accountable institutions to function properly.",
    "The theory of evolution by natural selection explains the diversity of life on Earth through gradual adaptation.",
    "Deep learning models have achieved remarkable performance on tasks ranging from image recognition to language translation.",
]


def find_kv_params(model):
    """
    Find W_k and W_v weight tensors per layer for any HuggingFace model.

    Handles multiple architectures:
    - Qwen/Llama/SmolLM3: model.layers.X.self_attn.{k,v}_proj.weight
    - GPT-2: transformer.h.X.attn.c_attn.weight (QKV combined) + c_proj.weight
    - OPT: model.decoder.layers.X.self_attn.{k,v}_proj.weight

    Returns: list of dicts [{'layer_idx': i, 'W_k': tensor, 'W_v': tensor}, ...]
    """
    kv_layers = []
    model_dim = None

    # First pass: try split k_proj / v_proj pattern
    # Build a name→param map for fast lookup
    param_map = {name: param for name, param in model.named_parameters()}

    # Find model dimension for GPT-2 style split
    cfg = model.config
    model_dim = getattr(cfg, 'hidden_size', getattr(cfg, 'n_embd', None))

    for name, param in model.named_parameters():
        # Pattern 1: k_proj.weight (Qwen, Llama, SmolLM3)
        if 'k_proj.weight' in name and param.dim() == 2:
            v_name = name.replace('k_proj', 'v_proj')
            if v_name in param_map:
                layer_idx = _extract_layer_idx(name)
                if layer_idx is not None:
                    kv_layers.append({
                        'layer_idx': layer_idx,
                        'W_k': param,
                        'W_v': param_map[v_name],
                        'name_k': name,
                        'name_v': v_name,
                        'arch': 'split_kv',
                    })

        # Pattern 2: GPT-2 c_attn.weight (combined Q,K,V)
        elif 'c_attn.weight' in name and param.dim() == 2 and model_dim:
            layer_idx = _extract_layer_idx(name)
            if layer_idx is not None:
                d = model_dim
                # GPT-2: shape (d_model, 3*d_model), K is middle third
                if param.shape[1] == 3 * d:
                    W_k = param[:, d:2*d]   # [d_model, d_model]
                    W_v = param[:, 2*d:3*d]  # [d_model, d_model]
                elif param.shape[0] == 3 * d:
                    W_k = param[d:2*d, :]
                    W_v = param[2*d:3*d, :]
                else:
                    continue
                kv_layers.append({
                    'layer_idx': layer_idx,
                    'W_k': W_k,
                    'W_v': W_v,
                    'name_k': f'{name}[K]',
                    'name_v': f'{name}[V]',
                    'arch': 'combined_qkv',
                })

    # Sort by layer index
    kv_layers.sort(key=lambda x: x['layer_idx'])
    return kv_layers


def _extract_layer_idx(name):
    """Extract layer index from parameter name."""
    parts = name.split('.')
    for i, p in enumerate(parts):
        if p in ('layers', 'h') and i + 1 < len(parts):
            try:
                return int(parts[i + 1])
            except ValueError:
                continue
    return None


def get_model_info(model):
    """Extract model architecture info."""
    cfg = model.config
    nl = getattr(cfg, 'num_hidden_layers',
                 getattr(cfg, 'n_layer', None))
    dm = getattr(cfg, 'hidden_size',
                 getattr(cfg, 'n_embd', None))
    nh = getattr(cfg, 'num_attention_heads',
                 getattr(cfg, 'n_head', None))
    n_kv = getattr(cfg, 'num_key_value_heads', nh)
    return {
        'n_layers': nl,
        'd_model': dm,
        'n_heads': nh,
        'n_kv_heads': n_kv,
        'gqa_ratio': nh // n_kv if n_kv > 0 else 1,
        'head_dim': dm // nh if nh > 0 else 0,
    }


@torch.no_grad()
def compute_layer_representations(model, tokenizer, texts):
    """
    Get per-layer representation for each text.
    Returns: reps [N_texts, n_layers, d_model] pooled over sequence.
    """
    model.eval()
    all_reps = []

    for text in texts:
        inputs = tokenizer(text, return_tensors="pt", truncation=True,
                          max_length=128).to(DEVICE)
        outputs = model(**inputs, output_hidden_states=True)
        hs = outputs.hidden_states[1:]  # skip embedding
        # Mean pool over sequence (excluding padding)
        mask = inputs['attention_mask'].unsqueeze(-1).float()
        pooled = []
        for h in hs:
            h_masked = (h * mask).sum(dim=1) / (mask.sum(dim=1) + 1e-8)
            pooled.append(h_masked.squeeze(0))
        all_reps.append(torch.stack(pooled, dim=0))

    return torch.stack(all_reps, dim=0).float()  # [N, nl, d]


@torch.no_grad()
def sn_kv_diagnosis(model, tokenizer, kv_layers, info, texts,
                    sigma=0.05, n_base_seeds=3):
    """
    SharedNoise diagnosis per Plan A2: d_diff = Δ_independent − Δ_shared.

    For each attention layer l:
      1. SHARED noise: perturb ALL KV head rows with SAME noise ε → measure Δ_s
      2. INDEPENDENT noise: perturb each KV head's rows with DIFFERENT noise ε_g
         (separate forward pass per head) → average Δ_i across heads
      3. d_diff[l] = Δ_i − Δ_s
      4. u_l = d_diff / σ  (normalized utilization score)

    Interpretation:
      - MHA: KV not shared → Δ_i ≈ Δ_s → d_diff ≈ 0
      - GQA with functional utilization: shared perturbation compounds through
        multiple Q heads → Δ_s ≠ Δ_i → |d_diff| > 0
    """
    nl = info['n_layers']
    head_dim = info['head_dim']
    n_kv_heads = info['n_kv_heads']
    n_heads = info['n_heads']
    is_gqa = n_kv_heads < n_heads
    gqa_ratio = info['gqa_ratio']

    # Clean representations
    reps_clean = compute_layer_representations(model, tokenizer, texts)  # [N, nl, d]

    d_diff = np.zeros(nl)
    delta_shared = np.zeros(nl)
    delta_indep = np.zeros(nl)
    sn_self_effect = np.zeros(nl)

    for l_idx, kv in enumerate(kv_layers):
        layer_num = kv['layer_idx']
        if layer_num >= nl:
            continue

        W_k = kv['W_k']
        W_v = kv['W_v']
        arch = kv.get('arch', 'split_kv')

        # Determine KV head row/column structure
        if arch == 'combined_qkv':
            # GPT-2: W_k is a slice of c_attn.weight, shape depends on architecture
            # c_attn.weight = (in_features, out_features) for Conv1D = (d, 3*d)
            # W_k = c_attn[:, d:2*d], shape (d, d), columns are per-head K
            # For MHA, each head's K projection = head_dim columns
            pass  # handled below

        # Save originals
        W_k_orig = W_k.data.clone()
        W_v_orig = W_v.data.clone()
        kv_rows_k = W_k_orig.shape[0]
        kv_rows_v = W_v_orig.shape[0]

        # ── SHARED NOISE ──
        shared_deltas = []
        for si in range(n_base_seeds):
            gen_s = torch.Generator(device=DEVICE).manual_seed(l_idx * 200 + si)
            noise_k = torch.randn_like(W_k_orig, generator=gen_s) * sigma
            noise_v = torch.randn_like(W_v_orig, generator=gen_s) * sigma
            W_k.data.add_(noise_k)
            W_v.data.add_(noise_v)

            reps_s = compute_layer_representations(model, tokenizer, texts)
            W_k.data.copy_(W_k_orig)
            W_v.data.copy_(W_v_orig)

            diff_s = torch.norm(
                (reps_s[:, layer_num, :] - reps_clean[:, layer_num, :]).float(),
                dim=-1
            ).mean()
            clean_norm = torch.norm(
                reps_clean[:, layer_num, :].float(), dim=-1
            ).mean() + 1e-8
            shared_deltas.append(float((diff_s / clean_norm).cpu()))

        delta_s = float(np.mean(shared_deltas))

        # ── INDEPENDENT NOISE (per KV head) ──
        indep_deltas_all = []
        for hi in range(n_kv_heads):
            head_deltas = []
            for si in range(max(1, n_base_seeds // 2)):  # fewer seeds per head for efficiency
                gen_i = torch.Generator(device=DEVICE).manual_seed(
                    l_idx * 300 + hi * 50 + si
                )
                noise_k = torch.randn_like(W_k_orig, generator=gen_i) * sigma
                noise_v = torch.randn_like(W_v_orig, generator=gen_i) * sigma

                # Zero out noise for rows NOT belonging to this KV head
                if arch == 'split_kv' and kv_rows_k == n_kv_heads * head_dim:
                    mask_k = torch.zeros_like(noise_k)
                    mask_v = torch.zeros_like(noise_v)
                    mask_k[hi * head_dim : (hi + 1) * head_dim, :] = 1.0
                    mask_v[hi * head_dim : (hi + 1) * head_dim, :] = 1.0
                    noise_k = noise_k * mask_k
                    noise_v = noise_v * mask_v
                # For combined_qkv (GPT-2 MHA), W_k shape (d, d),
                # head h uses columns [h*head_dim:(h+1)*head_dim]
                elif arch == 'combined_qkv' and kv_rows_k == info['d_model']:
                    mask_k = torch.zeros_like(noise_k)
                    mask_k[:, hi * head_dim : (hi + 1) * head_dim] = 1.0
                    noise_k = noise_k * mask_k
                    # For GPT-2, W_v is also a column-slice
                    mask_v = torch.zeros_like(noise_v)
                    mask_v[:, hi * head_dim : (hi + 1) * head_dim] = 1.0
                    noise_v = noise_v * mask_v

                W_k.data.add_(noise_k)
                W_v.data.add_(noise_v)

                reps_i = compute_layer_representations(model, tokenizer, texts)
                W_k.data.copy_(W_k_orig)
                W_v.data.copy_(W_v_orig)

                diff_i = torch.norm(
                    (reps_i[:, layer_num, :] - reps_clean[:, layer_num, :]).float(),
                    dim=-1
                ).mean()
                head_deltas.append(float((diff_i / clean_norm).cpu()))

            if head_deltas:
                indep_deltas_all.append(float(np.mean(head_deltas)))

        delta_i = float(np.mean(indep_deltas_all)) if indep_deltas_all else delta_s

        # Per-plan metric
        d_diff[layer_num] = delta_i - delta_s
        delta_shared[layer_num] = delta_s
        delta_indep[layer_num] = delta_i
        sn_self_effect[layer_num] = delta_s  # backward compat

    # Normalize: u_l = d_diff / σ (plan A2 formula)
    u_l = d_diff / sigma

    # For MHA models, d_diff should be near 0
    # For GQA models, |d_diff| should be > 0
    u_abs = np.abs(u_l)
    u_mean = float(np.mean(u_abs))

    return {
        'd_diff': d_diff.tolist(),
        'delta_shared': delta_shared.tolist(),
        'delta_indep': delta_indep.tolist(),
        'u_l': u_l.tolist(),
        'u_abs_mean': u_mean,
        'u_mean': float(np.mean(u_l)),
        'sn_self_effect': sn_self_effect.tolist(),
        'self_vs_cross_ratio': float(np.mean(delta_shared) / (np.mean(delta_indep) + 1e-8)),
        'is_gqa': is_gqa,
        'gqa_ratio': gqa_ratio,
    }


@torch.no_grad()
def compute_cka_adjacent(model, tokenizer, texts, info):
    """Compute adjacent-layer CKA."""
    reps = compute_layer_representations(model, tokenizer, texts)
    nl = info['n_layers']
    reps_n = F.normalize(reps, dim=-1)  # [N, nl, d]
    cka_adj = np.zeros(nl - 1)
    for l in range(nl - 1):
        K = (reps_n[:, l, :] @ reps_n[:, l + 1, :].T)  # [N, N]
        cka_adj[l] = float((K ** 2).mean().cpu())
    return {
        'cka_adj_mean': float(np.mean(cka_adj)),
        'cka_adj_std': float(np.std(cka_adj)),
        'cka_adj': cka_adj.tolist(),
    }


def diagnose_model(model_id, name, attn_type, gqa_ratio):
    """Run full SN + CKA diagnosis on one model."""
    print(f"\n{'=' * 60}")
    print(f"Diagnosing: {name} ({attn_type.upper()}, GQA={gqa_ratio}:1)")
    print(f"{'=' * 60}")
    sys.stdout.flush()

    try:
        # Load model
        t0 = time.time()
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )
        model.eval()
        load_time = time.time() - t0

        info = get_model_info(model)
        print(f"  Layers={info['n_layers']} d={info['d_model']} "
              f"heads={info['n_heads']} KV={info['n_kv_heads']} "
              f"head_dim={info['head_dim']}")
        print(f"  Loaded in {load_time:.0f}s, "
              f"VRAM: {torch.cuda.memory_allocated()/1e9:.1f}GB")
        sys.stdout.flush()

        # Find KV parameters
        kv_layers = find_kv_params(model)
        print(f"  Found {len(kv_layers)} KV layers")
        if len(kv_layers) == 0:
            print(f"  WARNING: No KV params found, listing all param names:")
            for n, _ in model.named_parameters():
                if 'k' in n.lower() or 'v' in n.lower():
                    print(f"    {n}")
            return None

        # Run SN diagnosis (with multiple sigma values)
        sigma_results = {}
        for sigma in [0.01, 0.05, 0.10]:
            t1 = time.time()
            sn_result = sn_kv_diagnosis(
                model, tokenizer, kv_layers, info, TEST_TEXTS[:4],
                sigma=sigma, n_base_seeds=3
            )
            sigma_results[str(sigma)] = sn_result
            print(f"  σ={sigma:.2f}: |d_diff|={sn_result['u_abs_mean']:.5f} "
                  f"Δ_s/Δ_i={sn_result['self_vs_cross_ratio']:.2f} "
                  f"({time.time()-t1:.0f}s)")
            sys.stdout.flush()

        # CKA baseline
        t1 = time.time()
        cka_result = compute_cka_adjacent(model, tokenizer, TEST_TEXTS[:4], info)
        print(f"  CKA adj_mean={cka_result['cka_adj_mean']:.4f} "
              f"({time.time()-t1:.0f}s)")
        sys.stdout.flush()

        # Cleanup
        del model
        torch.cuda.empty_cache()

        return {
            'name': name,
            'model_id': model_id,
            'attn_type': attn_type,
            'gqa_ratio': gqa_ratio,
            'info': info,
            'sn_sigma_results': sigma_results,
            'cka': cka_result,
            'load_time': load_time,
        }

    except Exception as e:
        print(f"  FAILED: {e}")
        import traceback
        traceback.print_exc()
        torch.cuda.empty_cache()
        return {'name': name, 'error': str(e)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--models', nargs='+', default=None,
                       help='Model keys to test (default: all)')
    parser.add_argument('--sigma', type=float, default=0.05,
                       help='Default noise magnitude')
    args = parser.parse_args()

    model_keys = args.models or list(MODEL_REGISTRY.keys())

    print("=" * 70)
    print("A2: PRODUCTION MODEL GQA UTILIZATION DIAGNOSTIC")
    print(f"Models: {model_keys}")
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0)})")
    print(f"VRAM available: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB")
    print("=" * 70)
    sys.stdout.flush()

    results = []
    for key in model_keys:
        if key not in MODEL_REGISTRY:
            print(f"Skipping unknown model: {key}")
            continue
        reg = MODEL_REGISTRY[key]
        r = diagnose_model(reg['id'], reg['name'], reg['attn_type'], reg['gqa_ratio'])
        if r:
            results.append(r)

    # ── Comparative Analysis ──────────────────────────────────
    gqa_models = [r for r in results if r.get('attn_type') == 'gqa' and 'error' not in r]
    mha_models = [r for r in results if r.get('attn_type') == 'mha' and 'error' not in r]
    all_ok = gqa_models + mha_models

    print(f"\n{'=' * 70}")
    print("COMPARATIVE ANALYSIS")
    print(f"{'=' * 70}")

    sigma_default = str(args.sigma)
    for r in all_ok:
        sn = r.get('sn_sigma_results', {}).get(sigma_default, {})
        cka = r.get('cka', {})
        print(f"\n{r['name']} ({r['attn_type'].upper()}, GQA={r['gqa_ratio']}:1):")
        print(f"  d_diff mean  = {sn.get('u_mean', 'N/A')}")
        print(f"  |d_diff| mean = {sn.get('u_abs_mean', 'N/A')}")
        print(f"  Δ_s/Δ_i ratio = {sn.get('self_vs_cross_ratio', 'N/A')}")
        print(f"  CKA adj      = {cka.get('cka_adj_mean', 'N/A')}")
        u_l = sn.get('u_l', [])
        if u_l:
            u_arr = np.abs(np.array(u_l))
            print(f"  |u_l| range  = [{u_arr.min():.4f}, {u_arr.max():.4f}]")
            print(f"  |u_l| mean±std = {u_arr.mean():.4f}±{u_arr.std():.4f}")

    # GQA vs MHA comparison
    if gqa_models and mha_models:
        gqa_u = []
        for r in gqa_models:
            sn = r.get('sn_sigma_results', {}).get(sigma_default, {})
            u = sn.get('u_abs_mean', None)
            if u is not None and u > 0:
                gqa_u.append(u)
        mha_u = []
        for r in mha_models:
            sn = r.get('sn_sigma_results', {}).get(sigma_default, {})
            u = sn.get('u_abs_mean', None)
            if u is not None and u > 0:
                mha_u.append(u)

        if gqa_u and mha_u:
            print(f"\nGQA |d_diff| mean: {np.mean(gqa_u):.5f} ± {np.std(gqa_u):.5f}")
            print(f"MHA |d_diff| mean: {np.mean(mha_u):.5f} ± {np.std(mha_u):.5f}")
            ratio = np.mean(gqa_u) / (np.mean(mha_u) + 1e-8)
            print(f"GQA/MHA ratio: {ratio:.2f}x")

    # GQA internal: correlation with GQA ratio
    if len(gqa_models) >= 2:
        ratios = [r['gqa_ratio'] for r in gqa_models]
        u_means = []
        for r in gqa_models:
            sn = r.get('sn_sigma_results', {}).get(sigma_default, {})
            u = sn.get('u_mean', 0)
            u_means.append(u if u else 0)
        if len(ratios) == len(u_means) and len(set(ratios)) > 1:
            from scipy import stats as scipy_stats
            rho, p = scipy_stats.spearmanr(ratios, u_means)
            print(f"\nGQA ratio vs u_mean: Spearman ρ={rho:.3f}, p={p:.3f}")

    # Save
    output_path = f"{RESULT_DIR}/a2_gqa_diagnosis.json"
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSaved to {output_path}")


if __name__ == "__main__":
    main()
