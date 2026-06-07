"""SharedNoise core diagnostic functions.

Usage:
    from diagnose import sn_layer_sharing, sn_gqa_heads
    
    # Detect layer sharing structure
    adj_sn, adj_cka = sn_layer_sharing(model, dataloader)
    
    # Detect GQA KV-head coupling  
    result = sn_gqa_heads(model, tokenizer, texts)
    print(f"AUC: {result['auc']:.3f}, Repair needed: {result['guidance']}")
"""

import torch
import torch.nn.functional as F
import numpy as np
from scipy import stats


@torch.no_grad()
def sn_layer_sharing(model, dataloader, sigma=2.0, n_batches=8):
    """Detect layer-sharing structure through parameter-level SN.
    
    Args:
        model: PyTorch model with .blocks attribute
        dataloader: DataLoader yielding (x, _) batches
        sigma: perturbation magnitude
        n_batches: number of batches to evaluate
    
    Returns:
        adj_sn: adjacent-pair d_diff values (shape: n_layers-1)
        adj_cka: adjacent-pair CKA values (shape: n_layers-1)
        
    Interpretation:
        High variance in adj_sn → block structure exists.
        adj_sn discontinuity at boundaries → weight sharing detected.
        CKA uniform high values → blind to structure.
    """
    device = next(model.parameters()).device
    model.eval()
    nl = len(model.blocks)
    adj_sn = np.zeros(nl - 1)
    adj_cka = np.zeros(nl - 1)
    count = 0

    for x, _ in dataloader:
        if count >= n_batches:
            break
        x = x.to(device)
        S = min(x.shape[1], 128)
        x = x[:, :S]
        B = x.shape[0]

        h0 = model.embed(x) + model.pos(
            torch.arange(S, device=device).unsqueeze(0))

        # Clean forward for CKA
        h_c = h0.clone()
        reps_c = []
        for blk in model.blocks:
            h_c = blk(h_c)
            reps_c.append(h_c.reshape(B, -1))
        st_c = torch.stack(reps_c, dim=1)
        for l in range(nl - 1):
            adj_cka[l] += float(F.cosine_similarity(
                st_c[:, l, :].float(), st_c[:, l+1, :].float(), dim=-1
            ).mean().cpu())

        # Save original weights
        orig_w = [{n: p.data.clone() for n, p in blk.named_parameters()}
                  for blk in model.blocks]

        # Shared noise
        g_s = torch.Generator(device=device).manual_seed(42)
        for blk in model.blocks:
            for n, p in blk.named_parameters():
                p.data.add_(torch.randn_like(p, generator=g_s) * sigma)

        h_s = h0.clone()
        reps_s = []
        for blk in model.blocks:
            h_s = blk(h_s)
            reps_s.append(h_s.reshape(B, -1))

        # Restore
        for bi, blk in enumerate(model.blocks):
            for n, p in blk.named_parameters():
                p.data.copy_(orig_w[bi][n])

        # Control noise (different per block)
        for bi, blk in enumerate(model.blocks):
            g_c = torch.Generator(device=device).manual_seed(42 + bi * 1000)
            for n, p in blk.named_parameters():
                p.data.add_(torch.randn_like(p, generator=g_c) * sigma)

        h_ct = h0.clone()
        reps_ct = []
        for blk in model.blocks:
            h_ct = blk(h_ct)
            reps_ct.append(h_ct.reshape(B, -1))

        # Restore
        for bi, blk in enumerate(model.blocks):
            for n, p in blk.named_parameters():
                p.data.copy_(orig_w[bi][n])

        # Compute d_diff per adjacent pair
        for l in range(nl - 1):
            cos_s = float(F.cosine_similarity(
                reps_s[l].float(), reps_s[l+1].float(), dim=-1
            ).mean().cpu())
            cos_c = float(F.cosine_similarity(
                reps_ct[l].float(), reps_ct[l+1].float(), dim=-1
            ).mean().cpu())
            adj_sn[l] += (cos_c - cos_s)

        count += 1

    adj_sn /= count
    adj_cka /= count
    return adj_sn, adj_cka


@torch.no_grad()
def sn_gqa_heads(model, tokenizer, texts, sigma=0.05):
    """Detect GQA KV-head coupling on a HuggingFace model.
    
    Args:
        model: HuggingFace CausalLM model (SmolLM3, Qwen3, etc.)
        tokenizer: model's tokenizer
        texts: list of evaluation texts (4-8 recommended)
        sigma: perturbation magnitude for K/V weights
    
    Returns:
        dict with keys:
            auc: ROC AUC for KV-group detection (>0.8 = significant coupling)
            p_value: t-test p-value
            within_mean, across_mean: mean d_diff differences
            guidance: string recommendation
            detected: bool
    """
    device = next(model.parameters()).device
    model.eval()

    cfg = model.config
    nl = cfg.num_hidden_layers
    nh = cfg.num_attention_heads
    n_kv = cfg.num_key_value_heads
    nr = nh // n_kv if n_kv > 0 else 1
    dm = cfg.hidden_size
    hd = dm // nh

    all_head_dd = np.full((nl, nh), np.nan)

    for li in range(nl):
        try:
            layer = model.model.layers[li]
            attn = layer.self_attn
            k_proj = attn.k_proj
            v_proj = attn.v_proj
            q_proj = attn.q_proj
            orig_k = k_proj.weight.data.clone()
            orig_v = v_proj.weight.data.clone()

            clean_outs = []
            shared_outs = []
            control_outs = []

            for text in texts[:4]:
                batch = tokenizer(text, return_tensors='pt',
                                  truncation=True, max_length=64)
                batch = {k: v.to(device) for k, v in batch.items()}
                B = batch['input_ids'].shape[0]
                S = batch['input_ids'].shape[1]

                out = model(**batch, output_hidden_states=True)
                hs = out.hidden_states[li]

                # Clean
                q = q_proj(hs).view(B, S, nh, hd).transpose(1, 2)
                k = k_proj(hs).view(B, S, n_kv, hd).transpose(1, 2)
                v = v_proj(hs).view(B, S, n_kv, hd).transpose(1, 2)
                if nr > 1:
                    k = k.repeat_interleave(nr, dim=1)
                    v = v.repeat_interleave(nr, dim=1)
                a = F.softmax(q @ k.transpose(-2, -1) / hd**0.5, dim=-1)
                clean_outs.append((a @ v).mean(dim=2).cpu())

                # Shared noise
                k_proj.weight.data = orig_k + \
                    torch.randn_like(orig_k) * sigma
                v_proj.weight.data = orig_v + \
                    torch.randn_like(orig_v) * sigma
                ks = k_proj(hs).view(B, S, n_kv, hd).transpose(1, 2)
                vs = v_proj(hs).view(B, S, n_kv, hd).transpose(1, 2)
                if nr > 1:
                    ks = ks.repeat_interleave(nr, dim=1)
                    vs = vs.repeat_interleave(nr, dim=1)
                as_ = F.softmax(
                    q @ ks.transpose(-2, -1) / hd**0.5, dim=-1)
                shared_outs.append((as_ @ vs).mean(dim=2).cpu())
                k_proj.weight.data = orig_k
                v_proj.weight.data = orig_v

                # Control noise (per-KV-head)
                k_noise_c = torch.zeros_like(orig_k)
                v_noise_c = torch.zeros_like(orig_v)
                for kv_i in range(n_kv):
                    ks_e = kv_i * hd
                    ke_e = (kv_i + 1) * hd
                    k_noise_c[ks_e:ke_e] = torch.randn(
                        hd, dm, device=device) * sigma
                    v_noise_c[ks_e:ke_e] = torch.randn(
                        hd, dm, device=device) * sigma
                k_proj.weight.data = orig_k + k_noise_c
                v_proj.weight.data = orig_v + v_noise_c
                kc = k_proj(hs).view(B, S, n_kv, hd).transpose(1, 2)
                vc = v_proj(hs).view(B, S, n_kv, hd).transpose(1, 2)
                if nr > 1:
                    kc = kc.repeat_interleave(nr, dim=1)
                    vc = vc.repeat_interleave(nr, dim=1)
                ac = F.softmax(
                    q @ kc.transpose(-2, -1) / hd**0.5, dim=-1)
                control_outs.append((ac @ vc).mean(dim=2).cpu())
                k_proj.weight.data = orig_k
                v_proj.weight.data = orig_v

            clean = torch.cat(clean_outs, dim=0).to(device)
            shared = torch.cat(shared_outs, dim=0).to(device)
            control = torch.cat(control_outs, dim=0).to(device)

            xn_s = F.normalize(shared.float(), dim=-1)
            xn_c = F.normalize(control.float(), dim=-1)
            sim_s = xn_s @ xn_s.transpose(-2, -1)
            sim_c = xn_c @ xn_c.transpose(-2, -1)
            eye = torch.eye(nh, device=device)

            for h in range(nh):
                mask = 1.0 - eye[h]
                val = float(((sim_c[:, h, :] - sim_s[:, h, :])
                            * mask).sum() / max(mask.sum() * clean.shape[0], 1))
                if not np.isnan(val):
                    all_head_dd[li, h] = val
        except Exception:
            pass

    # KV-group analysis
    head_to_kv = {h: h // nr for h in range(nh)}
    within_dd = []
    across_dd = []
    for li in range(nl):
        for h1 in range(nh):
            for h2 in range(h1 + 1, nh):
                dd1, dd2 = all_head_dd[li, h1], all_head_dd[li, h2]
                if np.isnan(dd1) or np.isnan(dd2):
                    continue
                diff = abs(dd1 - dd2)
                if head_to_kv[h1] == head_to_kv[h2]:
                    within_dd.append(diff)
                else:
                    across_dd.append(diff)

    within_dd = np.array(within_dd)
    across_dd = np.array(across_dd)
    t, p = stats.ttest_ind(within_dd, across_dd)

    from sklearn.metrics import roc_auc_score
    labels = np.concatenate(
        [np.zeros(len(within_dd)), np.ones(len(across_dd))])
    scores = np.concatenate([within_dd, across_dd])
    auc = roc_auc_score(labels, scores)

    detected = bool(within_dd.mean() < across_dd.mean() and p < 0.05)

    if detected and auc > 0.9:
        guidance = "REPAIR RECOMMENDED: Strong GQA coupling detected. Consider KV head expansion."
    elif detected:
        guidance = "MODERATE COUPLING: Targeted KV expansion may help at high-coupling layers."
    elif auc < 0.55:
        guidance = "NO REPAIR NEEDED: GQA is a free lunch for this model."
    else:
        guidance = "INCONCLUSIVE: Run with more evaluation texts."

    return {
        'auc': float(auc),
        'p_value': float(p),
        'within_mean': float(within_dd.mean()),
        'across_mean': float(across_dd.mean()),
        'within_std': float(within_dd.std()),
        'across_std': float(across_dd.std()),
        'n_within': len(within_dd),
        'n_across': len(across_dd),
        'detected': detected,
        'guidance': guidance,
    }
