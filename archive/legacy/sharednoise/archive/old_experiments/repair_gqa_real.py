"""DEFINITIVE REPAIR: KV head expansion on real GQA models.
Tests the core claim: SN-guided repair > CKA-guided repair.

PREDICTION:
- Qwen3-1.7B (SN AUC=1.00): KV expansion at SN-top layers HELPS
- Qwen2.5-0.5B (SN AUC=0.49): KV expansion DOES NOT HELP (SN correctly says "free lunch")
- SN-guided expansion > CKA-guided expansion on Qwen3-1.7B

RATIONALE:
SN measures causal coupling. High coupling → sharing constrains model → expansion helps.
CKA measures output similarity. High similarity ≠ coupling → expansion may not help.
"""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, json, os, copy
from transformers import AutoModelForCausalLM, AutoTokenizer
from scipy import stats

DEVICE = "cuda"; os.makedirs("/root/results", exist_ok=True)

TEXTS = [
    "The history of machine learning dates back to the 1950s when researchers explored whether computers could learn.",
    "Climate change requires coordinated international action to reduce greenhouse gas emissions globally.",
    "Quantum computing leverages quantum mechanics to process information in fundamentally new ways.",
    "The Renaissance was a period of cultural transformation in Italy during the 14th century.",
]

@torch.no_grad()
def compute_ppl(model, tok, texts):
    model.eval(); total_loss = 0.0; total_tokens = 0
    for text in texts:
        batch = tok(text, return_tensors="pt", truncation=True, max_length=256)
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        out = model(**batch, labels=batch["input_ids"])
        total_loss += out.loss.item() * batch["input_ids"].numel()
        total_tokens += batch["input_ids"].numel()
    return float(np.exp(total_loss / max(total_tokens, 1)))

@torch.no_grad()
def sn_gqa_rank(model, tok, texts, nl, nh, n_kv, nr, dm, sigma=0.05):
    """Per-layer GQA coupling score. Returns ranked list of (layer, score)."""
    hd = dm // nh
    layer_scores = np.zeros(nl)
    sample_layers = list(range(0, nl, max(1, nl//6)))

    for li in sample_layers:
        try:
            layer = model.model.layers[li]; attn = layer.self_attn
            k_proj = attn.k_proj; v_proj = attn.v_proj; q_proj = attn.q_proj
            orig_k = k_proj.weight.data.clone(); orig_v = v_proj.weight.data.clone()
            clean_outs = []; shared_outs = []; control_outs = []
            for text in texts[:3]:
                batch = tok(text, return_tensors="pt", truncation=True, max_length=64)
                batch = {k: v.to(DEVICE) for k, v in batch.items()}
                B = batch["input_ids"].shape[0]; S = batch["input_ids"].shape[1]
                out = model(**batch, output_hidden_states=True); hs = out.hidden_states[li]
                q = q_proj(hs).view(B, S, nh, hd).transpose(1, 2)
                k = k_proj(hs).view(B, S, n_kv, hd).transpose(1, 2)
                v = v_proj(hs).view(B, S, n_kv, hd).transpose(1, 2)
                if nr > 1: k = k.repeat_interleave(nr, dim=1); v = v.repeat_interleave(nr, dim=1)
                a = F.softmax(q @ k.transpose(-2, -1) / hd**0.5, dim=-1)
                clean_outs.append((a @ v).mean(dim=2).cpu())
                k_proj.weight.data = orig_k + torch.randn_like(orig_k) * sigma
                v_proj.weight.data = orig_v + torch.randn_like(orig_v) * sigma
                ks = k_proj(hs).view(B, S, n_kv, hd).transpose(1, 2)
                vs = v_proj(hs).view(B, S, n_kv, hd).transpose(1, 2)
                if nr > 1: ks = ks.repeat_interleave(nr, dim=1); vs = vs.repeat_interleave(nr, dim=1)
                as_ = F.softmax(q @ ks.transpose(-2, -1) / hd**0.5, dim=-1)
                shared_outs.append((as_ @ vs).mean(dim=2).cpu())
                k_proj.weight.data = orig_k; v_proj.weight.data = orig_v
                knc = torch.zeros_like(orig_k); vnc = torch.zeros_like(orig_v)
                for kvi in range(n_kv):
                    ks_e = kvi * hd; ke_e = (kvi + 1) * hd
                    knc[ks_e:ke_e] = torch.randn(hd, dm, device=DEVICE) * sigma
                    vnc[ks_e:ke_e] = torch.randn(hd, dm, device=DEVICE) * sigma
                k_proj.weight.data = orig_k + knc; v_proj.weight.data = orig_v + vnc
                kc = k_proj(hs).view(B, S, n_kv, hd).transpose(1, 2)
                vc = v_proj(hs).view(B, S, n_kv, hd).transpose(1, 2)
                if nr > 1: kc = kc.repeat_interleave(nr, dim=1); vc = vc.repeat_interleave(nr, dim=1)
                ac = F.softmax(q @ kc.transpose(-2, -1) / hd**0.5, dim=-1)
                control_outs.append((ac @ vc).mean(dim=2).cpu())
                k_proj.weight.data = orig_k; v_proj.weight.data = orig_v
            clean = torch.cat(clean_outs, dim=0).to(DEVICE)
            shared = torch.cat(shared_outs, dim=0).to(DEVICE)
            control = torch.cat(control_outs, dim=0).to(DEVICE)
            xn_s = F.normalize(shared.float(), dim=-1)
            xn_c = F.normalize(control.float(), dim=-1)
            sim_s = xn_s @ xn_s.transpose(-2, -1); sim_c = xn_c @ xn_c.transpose(-2, -1)
            eye = torch.eye(nh, device=DEVICE)
            head_dd = np.zeros(nh)
            for h in range(nh):
                mask = 1.0 - eye[h]
                val = float(((sim_c[:, h, :] - sim_s[:, h, :]) * mask).sum() / max(mask.sum() * clean.shape[0], 1))
                if not np.isnan(val): head_dd[h] = val
            # Layer score: within-KV vs across-KV d_diff separation
            head_to_kv = {h: h // nr for h in range(nh)}
            within = []; across = []
            for h1 in range(nh):
                for h2 in range(h1+1, nh):
                    diff = abs(head_dd[h1] - head_dd[h2])
                    if head_to_kv[h1] == head_to_kv[h2]: within.append(diff)
                    else: across.append(diff)
            if within and across:
                layer_scores[li] = float(np.mean(across) - np.mean(within))
        except Exception as e:
            if li == 0: print(f"  Skip L{li}: {e}", flush=True)

    ranked = sorted([(li, layer_scores[li]) for li in sample_layers if layer_scores[li] > 0],
                    key=lambda x: x[1], reverse=True)
    return ranked, layer_scores

@torch.no_grad()
def cka_gqa_rank(model, tok, texts, nl, nh, n_kv, nr, dm):
    """Per-layer CKA-based ranking."""
    hd = dm // nh
    layer_scores = np.zeros(nl)
    sample_layers = list(range(0, nl, max(1, nl//6)))

    for li in sample_layers:
        try:
            layer = model.model.layers[li]; attn = layer.self_attn
            q_proj = attn.q_proj; k_proj = attn.k_proj; v_proj = attn.v_proj
            head_reps = []
            for text in texts[:4]:
                batch = tok(text, return_tensors="pt", truncation=True, max_length=64)
                batch = {k: v.to(DEVICE) for k, v in batch.items()}
                out = model(**batch, output_hidden_states=True)
                hs = out.hidden_states[li]
                q = q_proj(hs).view(-1, nh, hd).transpose(0, 1)
                k = k_proj(hs).view(-1, n_kv, hd).transpose(0, 1)
                v = v_proj(hs).view(-1, n_kv, hd).transpose(0, 1)
                if nr > 1: k = k.repeat_interleave(nr, dim=1); v = v.repeat_interleave(nr, dim=1)
                a = F.softmax(q @ k.transpose(-2, -1) / hd**0.5, dim=-1)
                head_out = (a @ v).mean(dim=2)
                head_reps.append(head_out.cpu())
            all_hr = torch.cat(head_reps, dim=0).float()
            # Pairwise CKA between heads
            cka_mat = np.zeros((nh, nh))
            for h1 in range(nh):
                for h2 in range(h1+1, nh):
                    X = all_hr[h1]; Y = all_hr[h2]
                    X = X - X.mean(0, keepdim=True); Y = Y - Y.mean(0, keepdim=True)
                    K = X @ X.T; L = Y @ Y.T
                    n = K.shape[0]; H = torch.eye(n) - 1.0/n
                    Kc = H @ K @ H; Lc = H @ L @ H
                    c = float(torch.trace(Kc @ Lc) / max((torch.trace(Kc@Kc) * torch.trace(Lc@Lc)).sqrt(), 1e-12))
                    cka_mat[h1, h2] = c; cka_mat[h2, h1] = c
            # Layer score: separation between within-KV and across-KV CKA
            head_to_kv = {h: h // nr for h in range(nh)}
            within = []; across = []
            for h1 in range(nh):
                for h2 in range(h1+1, nh):
                    if head_to_kv[h1] == head_to_kv[h2]: within.append(cka_mat[h1, h2])
                    else: across.append(cka_mat[h1, h2])
            if within and across:
                layer_scores[li] = float(np.mean(across) - np.mean(within))
        except Exception as e:
            if li == 0: print(f"  Skip CKA L{li}: {e}", flush=True)

    ranked = sorted([(li, layer_scores[li]) for li in sample_layers if layer_scores[li] > 0],
                    key=lambda x: x[1], reverse=True)
    return ranked, layer_scores

def expand_kv_heads(model, layer_idx, nh, n_kv, nr, dm):
    """Expand KV heads for ONE layer: add 1 KV head per group, initialized from existing."""
    hd = dm // nh
    new_n_kv = n_kv * 2  # Double KV heads
    new_nr = nh // new_n_kv if new_n_kv > 0 else 1
    if new_nr < 1: return model  # Can't expand further

    layer = model.model.layers[layer_idx]
    attn = layer.self_attn
    old_k = attn.k_proj.weight.data  # (n_kv*hd, dm)
    old_v = attn.v_proj.weight.data
    old_o = attn.o_proj.weight.data  # (dm, nh*hd)

    # Create new K, V with duplicated KV heads
    new_k = torch.zeros(new_n_kv * hd, dm, device=old_k.device, dtype=old_k.dtype)
    new_v = torch.zeros(new_n_kv * hd, dm, device=old_v.device, dtype=old_v.dtype)
    for i in range(n_kv):
        new_k[i*hd:(i+1)*hd] = old_k[i*hd:(i+1)*hd]
        new_v[i*hd:(i+1)*hd] = old_v[i*hd:(i+1)*hd]
        # Duplicate with small noise
        new_k[(n_kv+i)*hd:(n_kv+i+1)*hd] = old_k[i*hd:(i+1)*hd] + torch.randn(hd, dm, device=old_k.device) * 0.01
        new_v[(n_kv+i)*hd:(n_kv+i+1)*hd] = old_v[i*hd:(i+1)*hd] + torch.randn(hd, dm, device=old_v.device) * 0.01

    attn.k_proj = nn.Linear(dm, new_n_kv * hd, bias=False).to(old_k.device, dtype=old_k.dtype)
    attn.k_proj.weight.data = new_k
    attn.v_proj = nn.Linear(dm, new_n_kv * hd, bias=False).to(old_v.device, dtype=old_v.dtype)
    attn.v_proj.weight.data = new_v
    attn.num_key_value_heads = new_n_kv
    attn.num_key_value_groups = nh // new_n_kv

    return model

# ─── MAIN ───
results = {}

for model_id, name in [("Qwen/Qwen3-1.7B", "Qwen3-1.7B"), ("Qwen/Qwen2.5-0.5B", "Qwen2.5-0.5B")]:
    print(f"\n{'='*60}")
    print(f"REPAIR EXPERIMENT: {name}")
    print(f"{'='*60}")

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, local_files_only=True)
    if tok.pad_token is None: tok.pad_token = tok.eos_token

    # Load base model
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.float16, device_map="auto",
        attn_implementation="eager", trust_remote_code=True, local_files_only=True)
    model.eval()
    cfg = model.config
    nl = cfg.num_hidden_layers; nh = cfg.num_attention_heads
    n_kv = cfg.num_key_value_heads; nr = nh // n_kv
    dm = cfg.hidden_size

    # WikiText PPL texts
    with open("/root/rivermind-data/wikitext/train.txt") as f: wiki = f.read()
    eval_texts = [wiki[i:i+500] for i in range(8000000, 8500000, 500) if len(wiki[i:i+500].strip()) > 100][:20]

    base_ppl = compute_ppl(model, tok, eval_texts)
    print(f"Base PPL: {base_ppl:.2f}", flush=True)

    # SN and CKA ranking
    print("SN ranking...", flush=True)
    sn_ranked, sn_scores = sn_gqa_rank(model, tok, TEXTS, nl, nh, n_kv, nr, dm)
    print("CKA ranking...", flush=True)
    cka_ranked, cka_scores = cka_gqa_rank(model, tok, TEXTS, nl, nh, n_kv, nr, dm)

    top_sn = [l for l, s in sn_ranked[:2]] if sn_ranked else [0, nl//2]
    top_cka = [l for l, s in cka_ranked[:2]] if cka_ranked else [0, nl//2]
    print(f"SN top layers: {top_sn} (scores: {[f'{sn_scores[l]:.4f}' for l in top_sn]})")
    print(f"CKA top layers: {top_cka} (scores: {[f'{cka_scores[l]:.4f}' for l in top_cka]})")

    del model; torch.cuda.empty_cache()

    # Test each repair strategy
    strategies = {"SN": top_sn, "CKA": top_cka, "Random": [nl//4, 3*nl//4]}
    for strat_name, layers in strategies.items():
        print(f"\n  [{strat_name}] Expanding KV at layers {layers}...", flush=True)
        r_model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.float16, device_map="auto",
            attn_implementation="eager", trust_remote_code=True, local_files_only=True)
        for l in layers:
            r_model = expand_kv_heads(r_model, l, nh, n_kv, nr, dm)
        r_model.to(DEVICE)

        # Fine-tune
        opt = torch.optim.AdamW(r_model.parameters(), lr=1e-5)
        for step in range(200):
            r_model.train()
            text = TEXTS[step % len(TEXTS)]
            batch = tok(text, return_tensors="pt", truncation=True, max_length=128)
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            out = r_model(**batch, labels=batch["input_ids"])
            opt.zero_grad(); out.loss.backward(); opt.step()

        ppl = compute_ppl(r_model, tok, eval_texts)
        delta = base_ppl - ppl
        n_params = sum(p.numel() for p in r_model.parameters())
        print(f"    PPL={ppl:.4f} Δ={delta:+.4f} params={n_params/1e9:.2f}B", flush=True)

        if name not in results: results[name] = {"base_ppl": base_ppl}
        results[name][strat_name] = {"ppl": ppl, "delta": delta, "layers": layers}
        del r_model; torch.cuda.empty_cache()

# ─── FINAL SUMMARY ───
print(f"\n{'='*70}")
print(f"DEFINITIVE REPAIR RESULTS")
print(f"{'='*70}")

for name in results:
    r = results[name]
    print(f"\n{name} (base PPL={r['base_ppl']:.2f}):")
    for strat in ["SN", "CKA", "Random"]:
        if strat in r:
            print(f"  {strat}: ΔPPL={r[strat]['delta']:+.4f} (layers {r[strat]['layers']})")

    sn_d = r.get("SN", {}).get("delta", 0)
    cka_d = r.get("CKA", {}).get("delta", 0)
    rand_d = r.get("Random", {}).get("delta", 0)
    print(f"  SN > CKA: {sn_d > cka_d} | SN > Random: {sn_d > rand_d}")

with open("/root/results/repair_gqa_real.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved to /root/results/repair_gqa_real.json")
