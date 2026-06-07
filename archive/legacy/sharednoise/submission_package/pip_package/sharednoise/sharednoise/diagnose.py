"""SharedNoise core diagnostic functions."""
import torch, torch.nn.functional as F, numpy as np
from scipy import stats

@torch.no_grad()
def diagnose_layer_sharing(model, dataloader, sigma=2.0, n_batches=8):
    """Detect layer-sharing structure through parameter-level SN.
    Returns: adjacent-pair d_diff and CKA values.
    High d_diff variance across pairs → block structure exists.
    Uniform d_diff → no weight sharing or fully shared.
    """
    device = next(model.parameters()).device
    model.eval()
    nl = len(model.blocks)
    adj_sn = np.zeros(nl - 1)
    adj_cka = np.zeros(nl - 1)
    count = 0

    for x, _ in dataloader:
        if count >= n_batches: break
        x = x.to(device)
        S = min(x.shape[1], 128); x = x[:, :S]
        B = x.shape[0]
        h0 = model.embed(x) + model.pos(torch.arange(S, device=device).unsqueeze(0))

        # Clean → CKA
        h_c = h0.clone(); reps_c = []
        for blk in model.blocks: h_c = blk(h_c); reps_c.append(h_c.reshape(B, -1))
        st_c = torch.stack(reps_c, dim=1)
        for l in range(nl - 1):
            adj_cka[l] += float(F.cosine_similarity(
                st_c[:, l, :].float(), st_c[:, l+1, :].float(), dim=-1).mean().cpu())

        # SN
        orig_w = [{n: p.data.clone() for n, p in blk.named_parameters()} for blk in model.blocks]
        g_s = torch.Generator(device=device).manual_seed(42)
        for blk in model.blocks:
            for n, p in blk.named_parameters():
                p.data.add_(torch.randn_like(p, generator=g_s) * sigma)
        h_s = h0.clone(); reps_s = []
        for blk in model.blocks: h_s = blk(h_s); reps_s.append(h_s.reshape(B, -1))
        for bi, blk in enumerate(model.blocks):
            for n, p in blk.named_parameters(): p.data.copy_(orig_w[bi][n])
        for bi, blk in enumerate(model.blocks):
            g_c = torch.Generator(device=device).manual_seed(42 + bi * 1000)
            for n, p in blk.named_parameters():
                p.data.add_(torch.randn_like(p, generator=g_c) * sigma)
        h_ct = h0.clone(); reps_ct = []
        for blk in model.blocks: h_ct = blk(h_ct); reps_ct.append(h_ct.reshape(B, -1))
        for bi, blk in enumerate(model.blocks):
            for n, p in blk.named_parameters(): p.data.copy_(orig_w[bi][n])
        for l in range(nl - 1):
            cos_s = float(F.cosine_similarity(
                reps_s[l].float(), reps_s[l+1].float(), dim=-1).mean().cpu())
            cos_c = float(F.cosine_similarity(
                reps_ct[l].float(), reps_ct[l+1].float(), dim=-1).mean().cpu())
            adj_sn[l] += (cos_c - cos_s)
        count += 1

    return adj_sn / count, adj_cka / count

@torch.no_grad()
def diagnose_gqa_heads(model, tokenizer, texts, sigma=0.05):
    """Detect GQA KV-head coupling through parameter-level SN.
    Returns per-head d_diff for each layer, KV-group statistics.
    AUC > 0.8 → significant GQA coupling detected.
    AUC ≈ 0.5 → GQA heads are functionally independent.
    """
    device = next(model.parameters()).device
    model.eval()
    cfg = model.config
    nl = cfg.num_hidden_layers
    nh = cfg.num_attention_heads
    n_kv = cfg.num_key_value_heads
    nr = nh // n_kv
    dm = cfg.hidden_size
    hd = dm // nh

    all_head_dd = np.full((nl, nh), np.nan)
    head_to_kv = {h: h // nr for h in range(nh)}

    for li in range(nl):
        try:
            layer = model.model.layers[li]
            attn = layer.self_attn
            k_proj = attn.k_proj; v_proj = attn.v_proj; q_proj = attn.q_proj
            orig_k = k_proj.weight.data.clone()
            orig_v = v_proj.weight.data.clone()

            clean_outs = []; shared_outs = []; control_outs = []
            for text in texts[:4]:
                batch = tokenizer(text, return_tensors='pt', truncation=True, max_length=64)
                batch = {k: v.to(device) for k, v in batch.items()}
                B = batch['input_ids'].shape[0]; S = batch['input_ids'].shape[1]
                out = model(**batch, output_hidden_states=True)
                hs = out.hidden_states[li]

                q = q_proj(hs).view(B, S, nh, hd).transpose(1, 2)
                k = k_proj(hs).view(B, S, n_kv, hd).transpose(1, 2)
                v = v_proj(hs).view(B, S, n_kv, hd).transpose(1, 2)
                if nr > 1: k = k.repeat_interleave(nr, dim=1); v = v.repeat_interleave(nr, dim=1)
                a = F.softmax(q @ k.transpose(-2, -1) / hd**0.5, dim=-1)
                clean_outs.append((a @ v).mean(dim=2).cpu())

                k_proj.weight.data = orig_k + torch.randn_like(orig_k) * sigma
                v_proj.weight.data = orig_v + torch.randn_like(orig_v) * sigma
                k_s = k_proj(hs).view(B, S, n_kv, hd).transpose(1, 2)
                v_s = v_proj(hs).view(B, S, n_kv, hd).transpose(1, 2)
                if nr > 1: k_s = k_s.repeat_interleave(nr, dim=1); v_s = v_s.repeat_interleave(nr, dim=1)
                a_s = F.softmax(q @ k_s.transpose(-2, -1) / hd**0.5, dim=-1)
                shared_outs.append((a_s @ v_s).mean(dim=2).cpu())
                k_proj.weight.data = orig_k; v_proj.weight.data = orig_v

                k_noise_c = torch.zeros_like(orig_k); v_noise_c = torch.zeros_like(orig_v)
                for kv_i in range(n_kv):
                    ks = kv_i * hd; ke = (kv_i + 1) * hd
                    k_noise_c[ks:ke] = torch.randn(hd, dm, device=device) * sigma
                    v_noise_c[ks:ke] = torch.randn(hd, dm, device=device) * sigma
                k_proj.weight.data = orig_k + k_noise_c
                v_proj.weight.data = orig_v + v_noise_c
                k_c = k_proj(hs).view(B, S, n_kv, hd).transpose(1, 2)
                v_c = v_proj(hs).view(B, S, n_kv, hd).transpose(1, 2)
                if nr > 1: k_c = k_c.repeat_interleave(nr, dim=1); v_c = v_c.repeat_interleave(nr, dim=1)
                a_c = F.softmax(q @ k_c.transpose(-2, -1) / hd**0.5, dim=-1)
                control_outs.append((a_c @ v_c).mean(dim=2).cpu())
                k_proj.weight.data = orig_k; v_proj.weight.data = orig_v

            clean = torch.cat(clean_outs, dim=0).to(device)
            shared = torch.cat(shared_outs, dim=0).to(device)
            control = torch.cat(control_outs, dim=0).to(device)
            N_s = clean.shape[0]

            xn_s = F.normalize(shared.float(), dim=-1)
            xn_c = F.normalize(control.float(), dim=-1)
            sim_s = xn_s @ xn_s.transpose(-2, -1)
            sim_c = xn_c @ xn_c.transpose(-2, -1)
            eye = torch.eye(nh, device=device)

            for h in range(nh):
                mask = 1.0 - eye[h]
                val = float(((sim_c[:, h, :] - sim_s[:, h, :]) * mask).sum() / max(mask.sum() * N_s, 1))
                if not np.isnan(val): all_head_dd[li, h] = val
        except Exception:
            pass

    # KV-group analysis
    within_dd = []; across_dd = []
    for li in range(nl):
        for h1 in range(nh):
            for h2 in range(h1+1, nh):
                dd1, dd2 = all_head_dd[li, h1], all_head_dd[li, h2]
                if np.isnan(dd1) or np.isnan(dd2): continue
                diff = abs(dd1 - dd2)
                if head_to_kv[h1] == head_to_kv[h2]: within_dd.append(diff)
                else: across_dd.append(diff)

    within_dd = np.array(within_dd); across_dd = np.array(across_dd)
    t, p = stats.ttest_ind(within_dd, across_dd)
    from sklearn.metrics import roc_auc_score
    labels = np.concatenate([np.zeros(len(within_dd)), np.ones(len(across_dd))])
    scores = np.concatenate([within_dd, across_dd])
    auc = roc_auc_score(labels, scores)

    return {
        'auc': float(auc), 'p_value': float(p),
        'within_mean': float(within_dd.mean()), 'across_mean': float(across_dd.mean()),
        'within_std': float(within_dd.std()), 'across_std': float(across_dd.std()),
        'n_within': len(within_dd), 'n_across': len(across_dd),
        'head_dd': all_head_dd,
        'detected': bool(within_dd.mean() < across_dd.mean()) and p < 0.05,
        'guidance': 'REPAIR RECOMMENDED: GQA coupling detected' if (within_dd.mean() < across_dd.mean() and p < 0.05)
                    else 'NO REPAIR NEEDED: GQA is a free lunch',
    }
