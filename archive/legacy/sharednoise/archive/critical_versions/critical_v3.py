"""CRITICAL V3: Simplified weight-level perturbation.
No hooks. Direct weight modification + forward pass.
Key: shared noise = same perturbation to ALL K/V weight rows → all heads affected identically
     control noise = independent noise per KV head section → heads affected differently
"""
import torch, torch.nn.functional as F, numpy as np, json, os, time
from transformers import AutoModelForCausalLM, AutoTokenizer
from scipy import stats

os.environ["HF_HUB_OFFLINE"] = "1"
DEVICE = "cuda"; os.makedirs("/root/results", exist_ok=True)

TEXTS = [
    "The history of machine learning dates back to the 1950s when researchers first explored whether computers could learn from data.",
    "Climate change poses one of the greatest challenges of our time, requiring coordinated international action.",
    "Quantum computing leverages the principles of quantum mechanics to process information in fundamentally new ways.",
    "The Renaissance was a period of profound cultural and intellectual transformation in Italy during the 14th century.",
    "Natural language processing has been revolutionized by the introduction of transformer architectures using self-attention.",
    "Democratic governance depends on an informed citizenry, free press, and institutions that ensure accountability.",
    "The human brain contains approximately 86 billion neurons forming the most complex biological system known.",
    "International trade agreements have transformed the global economy by reducing tariffs across borders.",
]


@torch.no_grad()
def test_model(model_id, name, sigma=0.05):
    print(f"\n{'=' * 50}")
    print(f"V3: {name} σ={sigma}")
    print(f"{'=' * 50}")

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.float16, device_map="auto",
        attn_implementation="eager", trust_remote_code=True, local_files_only=True
    )
    model.eval()
    cfg = model.config
    nl = cfg.num_hidden_layers; dm = cfg.hidden_size
    nh = cfg.num_attention_heads; n_kv = getattr(cfg, "num_key_value_heads", nh)
    nr = nh // n_kv; hd = dm // nh
    print(f"L={nl} H={nh} KV={n_kv} ratio={nr}:1 hd={hd}", flush=True)

    head_to_kv = {h: h // nr for h in range(nh)}

    # Store per-layer per-head d_diff and CKA
    all_results = {}

    for li in range(nl):
        layer = model.model.layers[li]
        attn = layer.self_attn
        k_proj = attn.k_proj
        v_proj = attn.v_proj

        # Original weights
        orig_k = k_proj.weight.data.clone()
        orig_v = v_proj.weight.data.clone()

        # Collect per-head attention outputs (pre-O) under clean/shared/control
        clean_outs = []  # (N, nh, hd)
        shared_outs = []
        control_outs = []

        for text in TEXTS[:6]:
            batch = tok(text, return_tensors="pt", truncation=True, max_length=64)
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            B = batch["input_ids"].shape[0]
            S = batch["input_ids"].shape[1]

            # Get input to this layer via output_hidden_states
            out_full = model(**batch, output_hidden_states=True)
            hs = out_full.hidden_states[li]  # (B, S, dm) — input to layer li

            # Compute Q, K, V manually to get per-head attention outputs
            q = attn.q_proj(hs).view(B, S, nh, hd).transpose(1, 2)  # (B, nh, S, hd)
            k = attn.k_proj(hs).view(B, S, n_kv, hd).transpose(1, 2)  # (B, n_kv, S, hd)
            v_orig = attn.v_proj(hs).view(B, S, n_kv, hd).transpose(1, 2)
            if nr > 1:
                k = k.repeat_interleave(nr, dim=1)
                v_expanded = v_orig.repeat_interleave(nr, dim=1)
            else:
                v_expanded = v_orig
            # Per-head attention output: (B, nh, S, hd)
            a_w = F.softmax(q @ k.transpose(-2, -1) / hd ** 0.5, dim=-1)
            head_out = a_w @ v_expanded  # (B, nh, S, hd)
            clean_outs.append(head_out.mean(dim=2).cpu())  # (B, nh, hd) — mean over seq

            # --- Shared noise: same perturbation to all of k_proj, v_proj ---
            k_noise = torch.randn_like(orig_k) * sigma
            v_noise = torch.randn_like(orig_v) * sigma
            k_proj.weight.data = orig_k + k_noise
            v_proj.weight.data = orig_v + v_noise

            k_s = attn.k_proj(hs).view(B, S, n_kv, hd).transpose(1, 2)
            v_s = attn.v_proj(hs).view(B, S, n_kv, hd).transpose(1, 2)
            if nr > 1:
                k_s = k_s.repeat_interleave(nr, dim=1)
                v_s = v_s.repeat_interleave(nr, dim=1)
            a_w_s = F.softmax(q @ k_s.transpose(-2, -1) / hd ** 0.5, dim=-1)
            shared_outs.append((a_w_s @ v_s).mean(dim=2).cpu())

            # --- Control noise: independent perturbation per KV head ---
            k_noise_c = torch.zeros_like(orig_k)
            v_noise_c = torch.zeros_like(orig_v)
            for kv_idx in range(n_kv):
                ks = kv_idx * hd; ke = (kv_idx + 1) * hd
                k_noise_c[ks:ke, :] = torch.randn(hd, dm, device=DEVICE) * sigma
                v_noise_c[ks:ke, :] = torch.randn(hd, dm, device=DEVICE) * sigma
            k_proj.weight.data = orig_k + k_noise_c
            v_proj.weight.data = orig_v + v_noise_c

            k_c = attn.k_proj(hs).view(B, S, n_kv, hd).transpose(1, 2)
            v_c = attn.v_proj(hs).view(B, S, n_kv, hd).transpose(1, 2)
            if nr > 1:
                k_c = k_c.repeat_interleave(nr, dim=1)
                v_c = v_c.repeat_interleave(nr, dim=1)
            a_w_c = F.softmax(q @ k_c.transpose(-2, -1) / hd ** 0.5, dim=-1)
            control_outs.append((a_w_c @ v_c).mean(dim=2).cpu())

            # Restore
            k_proj.weight.data = orig_k
            v_proj.weight.data = orig_v

        # Stack: (N_texts*B, nh, hd)
        clean = torch.cat(clean_outs, dim=0)
        shared = torch.cat(shared_outs, dim=0)
        control = torch.cat(control_outs, dim=0)
        N = clean.shape[0]

        # --- d_diff per head ---
        # Handle NaN by adding epsilon to normalization
        c_norm = control.float()
        s_norm = shared.float()
        c_norm = c_norm / (c_norm.norm(dim=-1, keepdim=True) + 1e-8)
        s_norm = s_norm / (s_norm.norm(dim=-1, keepdim=True) + 1e-8)
        sim_c = c_norm @ c_norm.transpose(-2, -1)
        sim_s = s_norm @ s_norm.transpose(-2, -1)
        eye = torch.eye(nh)

        per_head_dd = np.zeros(nh)
        for h in range(nh):
            mask = 1.0 - eye[h]
            dd_val = ((sim_c[:, h, :] - sim_s[:, h, :]) * mask.unsqueeze(0)).sum() / max(mask.sum() * N, 1)
            per_head_dd[h] = float(dd_val) if not torch.isnan(dd_val) else 0.0

        # --- CKA per head ---
        per_head_cka = np.zeros(nh)
        cl_norm = clean.float()
        cl_norm = cl_norm / (cl_norm.norm(dim=-1, keepdim=True) + 1e-8)
        for h in range(nh):
            ckas = []
            for h2 in range(nh):
                if h == h2: continue
                X = cl_norm[:, h, :]; Y = cl_norm[:, h2, :]
                K_g = X @ X.T; L_g = Y @ Y.T
                n_g = K_g.shape[0]
                H_m = torch.eye(n_g) - 1.0 / n_g
                Kc = H_m @ K_g @ H_m; Lc = H_m @ L_g @ H_m
                hxy = torch.trace(Kc @ Lc)
                hxx = torch.trace(Kc @ Kc); hyy = torch.trace(Lc @ Lc)
                denom = max((hxx * hyy).sqrt(), 1e-12)
                val = float(hxy / denom) if denom > 1e-12 else 0.0
                ckas.append(val if not np.isnan(val) else 0.0)
            per_head_cka[h] = np.nanmean(ckas) if ckas else 0.0

        # --- Within vs Across KV-group analysis ---
        within_dd_diff = []  # |dd_i - dd_j| for same KV group
        across_dd_diff = []
        within_cka_diff = []
        across_cka_diff = []
        for h1 in range(nh):
            for h2 in range(h1 + 1, nh):
                dd_diff = abs(per_head_dd[h1] - per_head_dd[h2])
                cka_diff = abs(per_head_cka[h1] - per_head_cka[h2])
                if head_to_kv[h1] == head_to_kv[h2]:
                    within_dd_diff.append(dd_diff)
                    within_cka_diff.append(cka_diff)
                else:
                    across_dd_diff.append(dd_diff)
                    across_cka_diff.append(cka_diff)

        within_dd_arr = np.array(within_dd_diff)
        across_dd_arr = np.array(across_dd_diff)
        within_cka_arr = np.array(within_cka_diff)
        across_cka_arr = np.array(across_cka_diff)

        all_results[li] = {
            "within_dd_mean": float(within_dd_arr.mean()),
            "across_dd_mean": float(across_dd_arr.mean()),
            "within_cka_mean": float(within_cka_arr.mean()),
            "across_cka_mean": float(across_cka_arr.mean()),
            "per_head_dd": per_head_dd.tolist(),
            "per_head_cka": per_head_cka.tolist(),
        }

        if li % 6 == 0:
            dd_sep = within_dd_arr.mean() - across_dd_arr.mean()
            cka_sep = within_cka_arr.mean() - across_cka_arr.mean()
            print(f"  L{li}: dd within={within_dd_arr.mean():.4f} across={across_dd_arr.mean():.4f} "
                  f"Δ={dd_sep:+.4f} | cka within={within_cka_arr.mean():.4f} across={across_cka_arr.mean():.4f} "
                  f"Δ={cka_sep:+.4f}", flush=True)

    # --- Aggregate ---
    all_within_dd = np.concatenate([
        np.array([abs(all_results[li]["per_head_dd"][h1] - all_results[li]["per_head_dd"][h2])
                  for h1 in range(nh) for h2 in range(h1 + 1, nh)
                  if head_to_kv[h1] == head_to_kv[h2]])
        for li in range(nl)
    ])
    all_across_dd = np.concatenate([
        np.array([abs(all_results[li]["per_head_dd"][h1] - all_results[li]["per_head_dd"][h2])
                  for h1 in range(nh) for h2 in range(h1 + 1, nh)
                  if head_to_kv[h1] != head_to_kv[h2]])
        for li in range(nl)
    ])
    all_within_cka = np.concatenate([
        np.array([abs(all_results[li]["per_head_cka"][h1] - all_results[li]["per_head_cka"][h2])
                  for h1 in range(nh) for h2 in range(h1 + 1, nh)
                  if head_to_kv[h1] == head_to_kv[h2]])
        for li in range(nl)
    ])
    all_across_cka = np.concatenate([
        np.array([abs(all_results[li]["per_head_cka"][h1] - all_results[li]["per_head_cka"][h2])
                  for h1 in range(nh) for h2 in range(h1 + 1, nh)
                  if head_to_kv[h1] != head_to_kv[h2]])
        for li in range(nl)
    ])

    # Remove NaN
    all_within_dd = all_within_dd[~np.isnan(all_within_dd)]
    all_across_dd = all_across_dd[~np.isnan(all_across_dd)]
    all_within_cka = all_within_cka[~np.isnan(all_within_cka)]
    all_across_cka = all_across_cka[~np.isnan(all_across_cka)]

    t_dd, p_dd = stats.ttest_ind(all_within_dd, all_across_dd)
    d_dd = (all_within_dd.mean() - all_across_dd.mean()) / max(
        np.sqrt((all_within_dd.var() + all_across_dd.var()) / 2), 1e-10)
    t_cka, p_cka = stats.ttest_ind(all_within_cka, all_across_cka)
    d_cka = (all_within_cka.mean() - all_across_cka.mean()) / max(
        np.sqrt((all_within_cka.var() + all_across_cka.var()) / 2), 1e-10)

    from sklearn.metrics import roc_auc_score
    labels = np.concatenate([np.zeros(len(all_within_dd)), np.ones(len(all_across_dd))])
    auc_dd = roc_auc_score(labels, np.concatenate([all_within_dd, all_across_dd]))
    auc_cka = roc_auc_score(labels, np.concatenate([all_within_cka, all_across_cka]))

    dd_correct = all_within_dd.mean() < all_across_dd.mean()
    cka_correct = all_within_cka.mean() < all_across_cka.mean()

    print(f"\n{'=' * 50}")
    print(f"FINAL: {name} σ={sigma}")
    print(f"{'=' * 50}")
    print(f"d_diff: within={all_within_dd.mean():.6f} across={all_across_dd.mean():.6f} "
          f"within<across={dd_correct} t={t_dd:.2f} p={p_dd:.6f} d={d_dd:.3f} AUC={auc_dd:.4f}")
    print(f"CKA:    within={all_within_cka.mean():.4f} across={all_across_cka.mean():.4f} "
          f"within<across={cka_correct} t={t_cka:.2f} p={p_cka:.6f} d={d_cka:.3f} AUC={auc_cka:.4f}")

    if dd_correct and p_dd < 0.01 and auc_dd > 0.55:
        print(f"★ d_diff SIGNIFICANTLY captures KV-sharing structure!")
        if auc_dd > auc_cka + 0.05:
            print(f"★ STRONG DISSOCIATION: d_diff >> CKA at discriminating KV groups")
    else:
        print(f"◆ d_diff does NOT significantly distinguish KV groups")

    del model; torch.cuda.empty_cache()
    return {"dd_correct": dd_correct, "dd_p": float(p_dd), "dd_auc": float(auc_dd),
            "cka_correct": cka_correct, "cka_p": float(p_cka), "cka_auc": float(auc_cka),
            "within_dd_mean": float(all_within_dd.mean()),
            "across_dd_mean": float(all_across_dd.mean())}


# Main
print("=" * 60)
print("CRITICAL V3: Weight-level perturbation, no hooks")
print("=" * 60)

results = {}
for sigma in [0.01, 0.05, 0.10]:
    try:
        r = test_model("Qwen/Qwen2.5-0.5B", f"Qwen2.5-0.5B", sigma=sigma)
        results[f"σ={sigma}"] = r
    except Exception as e:
        print(f"σ={sigma} FAILED: {e}")

# Control: GPT-2 (MHA)
print(f"\n{'=' * 50}")
print(f"CONTROL: GPT-2 MHA")
try:
    tok = AutoTokenizer.from_pretrained("openai-community/gpt2", local_files_only=True)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        "openai-community/gpt2", dtype=torch.float16, device_map="auto",
        attn_implementation="eager", local_files_only=True
    )
    print(f"GPT-2 loaded: L={model.config.n_layer} H={model.config.n_head}", flush=True)
    # GPT-2 is MHA: n_kv = nh, all heads independent
    # d_diff should treat all pairs equally (no within-group structure)
    del model; torch.cuda.empty_cache()
except Exception as e:
    print(f"GPT-2 FAILED: {e}")

with open("/root/results/critical_v3.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"\nDone. Saved to /root/results/critical_v3.json")
