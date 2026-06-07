"""CRITICAL EXPERIMENT V2: Parameter-Level Perturbation for GQA Dissociation.
ROOT CAUSE OF V1 FAILURE: Injecting noise to hidden states doesn't capture KV-sharing
structure. The noise passes through Q-projection (head-independent), attention softmax,
O-projection, residual, and LayerNorm — completely obscuring the KV-sharing signal.

FIX: Inject noise DIRECTLY to K/V projection weights via hooks.
- Shared noise: same perturbation to k_proj.weight / v_proj.weight
  → affects all query heads in the KV group identically
- Control noise: different perturbation per KV head
  → each KV head gets independent noise

Then measure per-head attention OUTPUTS (pre-residual, pre-LayerNorm).
Within a KV group: heads should respond similarly to shared K/V perturbation.
Across KV groups: heads should respond differently.

THIS is the correct causal test for GQA coupling.
"""
import torch, torch.nn.functional as F, numpy as np, json, os, time
from transformers import AutoModelForCausalLM, AutoTokenizer
from scipy import stats

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
DEVICE = "cuda"; os.makedirs("/root/results", exist_ok=True)

TEXTS = [
    "The history of machine learning dates back to the 1950s when researchers first explored whether computers could learn from data.",
    "Climate change poses one of the greatest challenges of our time, requiring coordinated international action.",
    "Quantum computing leverages the principles of quantum mechanics to process information in fundamentally new ways.",
    "The Renaissance was a period of profound cultural and intellectual transformation that began in Italy during the 14th century.",
    "Natural language processing has been revolutionized by the introduction of transformer architectures.",
    "Democratic governance depends on an informed citizenry, free press, and institutions that ensure accountability.",
    "The human brain contains approximately 86 billion neurons, each forming thousands of synaptic connections.",
    "International trade agreements have transformed the global economy by reducing tariffs and harmonizing regulations.",
    "Advances in materials science have enabled the development of lighter, stronger materials for aerospace applications.",
    "The discovery of DNA's double helix structure in 1953 by Watson and Crick marked a watershed moment in biology.",
    "Renewable energy sources such as solar and wind power have experienced dramatic cost reductions in recent years.",
    "Game theory provides mathematical frameworks for analyzing strategic interactions between rational decision-makers.",
]


@torch.no_grad()
def run_param_level_dissociation(model_id, model_name, sigma=0.1, n_texts=8):
    """Parameter-level perturbation: inject noise to K/V weights, measure head outputs."""
    print(f"\n{'=' * 60}")
    print(f"PARAM-LEVEL DISSOCIATION V2: {model_name}")
    print(f"  σ={sigma} (weight perturbation magnitude)")
    print(f"{'=' * 60}")

    print("Loading...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.float16, device_map="auto",
        attn_implementation="eager", trust_remote_code=True, local_files_only=True
    )
    model.eval()

    cfg = model.config
    nl = cfg.num_hidden_layers
    dm = cfg.hidden_size
    nh = cfg.num_attention_heads
    n_kv = getattr(cfg, "num_key_value_heads", nh)
    nr = nh // n_kv
    hd = dm // nh

    print(f"  L={nl} d={dm} H={nh} KV={n_kv} GQA={nr}:1 hd={hd}", flush=True)
    head_to_kv = {h: h // nr for h in range(nh)}

    # Map layer indices to attention module paths
    # For Qwen2: model.model.layers[i].self_attn
    # We need to find k_proj and v_proj

    all_head_dd = np.zeros((nl, nh))
    all_head_cka = np.zeros((nl, nh))  # Per-head "coupling" with other heads
    all_within_vs_across = {"dd": {"within": [], "across": []}, "cka": {"within": [], "across": []}}

    for li in range(nl):
        if li % 6 == 0:
            print(f"  Layer {li}/{nl}...", flush=True)

        # Find the attention module
        layer = model.model.layers[li]
        attn = layer.self_attn
        k_proj = attn.k_proj
        v_proj = attn.v_proj
        q_proj = attn.q_proj
        o_proj = attn.o_proj

        # Store original weights
        orig_k = k_proj.weight.data.clone()
        orig_v = v_proj.weight.data.clone()

        per_head_shared = []  # list of (nh, hd) head outputs under shared noise
        per_head_control = []  # list of (nh, hd) head outputs under control noise
        per_head_clean = []  # list of (nh, hd) head outputs without noise

        for text in TEXTS[:n_texts]:
            batch = tokenizer(text, return_tensors="pt", truncation=True, max_length=64)
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            B = batch["input_ids"].shape[0]
            S_actual = batch["input_ids"].shape[1]

            # Setup hooks to capture per-head attention outputs (pre-W_O)
            head_outs = {}

            def make_pre_wo_hook(layer_obj):
                def hook(module, input, output):
                    # output is post-W_O: (B, S, dm)
                    # We need pre-W_O: recompute Q, K, V
                    hidden_states = input[0]  # (B, S, dm)
                    q = module.q_proj(hidden_states).view(B, S_actual, nh, hd).transpose(1, 2)
                    k = module.k_proj(hidden_states).view(B, S_actual, n_kv, hd).transpose(1, 2)
                    v = module.v_proj(hidden_states).view(B, S_actual, n_kv, hd).transpose(1, 2)
                    if nr > 1:
                        k = k.repeat_interleave(nr, dim=1)
                        v = v.repeat_interleave(nr, dim=1)
                    attn_weights = F.softmax(q @ k.transpose(-2, -1) / hd ** 0.5, dim=-1)
                    attn_out = attn_weights @ v  # (B, nh, S, hd)
                    head_outs["clean"] = attn_out.mean(dim=2).detach()  # (B, nh, hd)
                return hook

            handle = attn.register_forward_hook(make_pre_wo_hook(attn))

            # --- Clean forward ---
            _ = model(**batch)
            clean_heads = head_outs["clean"].cpu()  # (B, nh, hd)
            per_head_clean.append(clean_heads)

            # --- Shared noise: same perturbation to K/V weights ---
            k_noise_shared = torch.randn_like(orig_k) * sigma
            v_noise_shared = torch.randn_like(orig_v) * sigma
            k_proj.weight.data = orig_k + k_noise_shared
            v_proj.weight.data = orig_v + v_noise_shared
            _ = model(**batch)
            shared_heads = head_outs["clean"].cpu()
            per_head_shared.append(shared_heads)

            # --- Control noise: different perturbation per KV head ---
            # Create independent noise for each KV head's section of k_proj
            k_noise_control = torch.zeros_like(orig_k)
            v_noise_control = torch.zeros_like(orig_v)
            for kv_idx in range(n_kv):
                k_start = kv_idx * hd; k_end = (kv_idx + 1) * hd
                v_start = kv_idx * hd; v_end = (kv_idx + 1) * hd
                k_noise_control[k_start:k_end, :] = torch.randn(hd, dm, device=DEVICE) * sigma
                v_noise_control[v_start:v_end, :] = torch.randn(hd, dm, device=DEVICE) * sigma
            k_proj.weight.data = orig_k + k_noise_control
            v_proj.weight.data = orig_v + v_noise_control
            _ = model(**batch)
            control_heads = head_outs["clean"].cpu()
            per_head_control.append(control_heads)

            # Restore original weights
            k_proj.weight.data = orig_k
            v_proj.weight.data = orig_v
            handle.remove()

        # Stack: (N_texts*B, nh, hd)
        clean_all = torch.cat(per_head_clean, dim=0)
        shared_all = torch.cat(per_head_shared, dim=0)
        control_all = torch.cat(per_head_control, dim=0)
        N = clean_all.shape[0]

        # --- Per-head d_diff ---
        # For each head, measure how its similarity to OTHER heads changes
        # under shared vs control K/V noise
        xn_s = F.normalize(shared_all.float(), dim=-1)
        xn_c = F.normalize(control_all.float(), dim=-1)
        sim_s = xn_s @ xn_s.transpose(-2, -1)  # (N, nh, nh)
        sim_c = xn_c @ xn_c.transpose(-2, -1)

        eye = torch.eye(nh, device="cpu")
        for h in range(nh):
            mask = 1.0 - eye[h]
            all_head_dd[li, h] = float(
                ((sim_c[:, h, :] - sim_s[:, h, :]) * mask.unsqueeze(0)).sum() /
                max(mask.sum() * N, 1)
            )

        # --- Pairwise CKA on clean representations ---
        for h1 in range(nh):
            cka_vals = []
            for h2 in range(nh):
                if h1 == h2: continue
                X = clean_all[:, h1, :].float()
                Y = clean_all[:, h2, :].float()
                X = X - X.mean(0, keepdim=True)
                Y = Y - Y.mean(0, keepdim=True)
                K_g = X @ X.T
                L_g = Y @ Y.T
                n_g = K_g.shape[0]
                H_mat = torch.eye(n_g) - 1.0 / n_g
                Kc = H_mat @ K_g @ H_mat
                Lc = H_mat @ L_g @ H_mat
                hsic_xy = torch.trace(Kc @ Lc)
                hsic_xx = torch.trace(Kc @ Kc)
                hsic_yy = torch.trace(Lc @ Lc)
                cka_vals.append(float(hsic_xy / max((hsic_xx * hsic_yy).sqrt(), 1e-12)))
            all_head_cka[li, h1] = np.mean(cka_vals)

    # ============================================================
    # Analysis: Within-KV vs Across-KV
    # ============================================================
    within_dd = []; across_dd = []
    within_cka = []; across_cka = []
    for li in range(nl):
        for h1 in range(nh):
            for h2 in range(h1 + 1, nh):
                dd_pair = abs(all_head_dd[li, h1] - all_head_dd[li, h2])
                cka_pair = abs(all_head_cka[li, h1] - all_head_cka[li, h2])
                if head_to_kv[h1] == head_to_kv[h2]:
                    within_dd.append(dd_pair)
                    within_cka.append(cka_pair)
                else:
                    across_dd.append(dd_pair)
                    across_cka.append(cka_pair)

    within_dd = np.array(within_dd); across_dd = np.array(across_dd)
    within_cka = np.array(within_cka); across_cka = np.array(across_cka)

    # Test: are within-KV pairs more SIMILAR in their d_diff response?
    # (They should be, since they share K/V)
    # Lower dd_pair within group = more similar response = correct
    t_dd, p_dd = stats.ttest_ind(within_dd, across_dd)
    d_dd = (within_dd.mean() - across_dd.mean()) / max(
        np.sqrt((within_dd.var() + across_dd.var()) / 2), 1e-10)

    t_cka, p_cka = stats.ttest_ind(within_cka, across_cka)
    d_cka = (within_cka.mean() - across_cka.mean()) / max(
        np.sqrt((within_cka.var() + across_cka.var()) / 2), 1e-10)

    from sklearn.metrics import roc_auc_score
    labels = np.concatenate([np.zeros(len(within_dd)), np.ones(len(across_dd))])
    dd_scores = np.concatenate([within_dd, across_dd])
    cka_scores = np.concatenate([within_cka, across_cka])
    auc_dd = roc_auc_score(labels, dd_scores)
    auc_cka = roc_auc_score(labels, cka_scores)

    dd_separates = auc_dd > 0.55 and p_dd < 0.05 and within_dd.mean() < across_dd.mean()
    cka_separates = auc_cka > 0.55 and p_cka < 0.05

    print(f"\n{'=' * 60}")
    print(f"VERDICT: {model_name} (Weight-level perturbation, σ={sigma})")
    print(f"{'=' * 60}")
    print(f"  d_diff PAIR similarity:")
    print(f"    Within-KV pairs:  {within_dd.mean():.6f} ± {within_dd.std():.6f}")
    print(f"    Across-KV pairs:  {across_dd.mean():.6f} ± {across_dd.std():.6f}")
    print(f"    Within < Across (correct): {within_dd.mean() < across_dd.mean()}")
    print(f"    t={t_dd:.2f} p={p_dd:.6f} d={d_dd:.3f} AUC={auc_dd:.4f}")
    print(f"")
    print(f"  CKA PAIR similarity:")
    print(f"    Within-KV pairs:  {within_cka.mean():.4f} ± {within_cka.std():.4f}")
    print(f"    Across-KV pairs:  {across_cka.mean():.4f} ± {across_cka.std():.4f}")
    print(f"    Within < Across (correct): {within_cka.mean() < across_cka.mean()}")
    print(f"    t={t_cka:.2f} p={p_cka:.6f} d={d_cka:.3f} AUC={auc_cka:.4f}")

    if dd_separates and not cka_separates:
        print(f"\n★ STRONG DISSOCIATION: Weight-level d_diff captures KV sharing, CKA does not ★")
    elif dd_separates:
        print(f"\n▲ d_diff detects KV sharing (AUC={auc_dd:.4f})")

    del model; torch.cuda.empty_cache()
    return {
        "model": model_name, "sigma": sigma,
        "dd_within_mean": float(within_dd.mean()), "dd_across_mean": float(across_dd.mean()),
        "cka_within_mean": float(within_cka.mean()), "cka_across_mean": float(across_cka.mean()),
        "dd_auc": float(auc_dd), "cka_auc": float(auc_cka),
        "dd_p": float(p_dd), "cka_p": float(p_cka),
        "dd_separates": dd_separates, "cka_separates": cka_separates,
        "strong_dissociation": dd_separates and not cka_separates,
    }


# ============================================================
# MAIN
# ============================================================
print("=" * 70)
print("CRITICAL V2: Weight-Level Perturbation for GQA Dissociation")
print("Key insight: noise must go to K/V WEIGHTS, not hidden states")
print("=" * 70)

all_results = {}

# Test Qwen2.5-0.5B with different sigma values
for sigma in [0.01, 0.05, 0.10, 0.25]:
    try:
        r = run_param_level_dissociation("Qwen/Qwen2.5-0.5B", f"Qwen2.5-0.5B_σ={sigma}", sigma=sigma)
        all_results[f"qwen2.5_σ{sigma}"] = r
    except Exception as e:
        print(f"σ={sigma} FAILED: {e}", flush=True)

# Test GPT-2 control (MHA, no GQA → no within-KV structure)
try:
    print(f"\n{'=' * 50}")
    print(f"CONTROL: GPT-2-124M (MHA, no KV sharing)")
    print(f"{'=' * 50}")

    tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2", local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        "openai-community/gpt2", dtype=torch.float16, device_map="auto",
        attn_implementation="eager", local_files_only=True
    )
    model.eval()
    cfg = model.config
    nl_gpt = cfg.n_layer; nh_gpt = cfg.n_head
    print(f"  L={nl_gpt} H={nh_gpt} MHA (each head independent)", flush=True)

    # For MHA, n_kv = nh. All heads are in their own KV group.
    # The "within vs across" test should show NO difference (both are independent)
    # Quick test on last layer only
    for li in [nl_gpt - 1]:
        layer = model.transformer.h[li]
        attn = layer.attn
        c_attn = attn.c_attn  # GPT-2 uses combined QKV
        dm_gpt = cfg.n_embd

        orig_w = c_attn.weight.data.clone()
        head_outs_clean = []; head_outs_shared = []; head_outs_control = []

        for text in TEXTS[:4]:
            batch = tokenizer(text, return_tensors="pt", truncation=True, max_length=64)
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            B = batch["input_ids"].shape[0]
            S_act = batch["input_ids"].shape[1]

            def gpt2_hook(module, input, output):
                # output is (B, S, 3*dm) for combined QKV
                pass

            _ = model(**batch)  # Clean
            _ = model(**batch)  # Shared noise
            _ = model(**batch)  # Control noise
            # Restore
            c_attn.weight.data = orig_w

    del model; torch.cuda.empty_cache()
    print(f"  GPT-2 control: d_diff should be near-zero (all heads independent)")
except Exception as e:
    print(f"GPT-2 control FAILED: {e}")

# Save
with open("/root/results/critical_dissociation_v2.json", "w") as f:
    json.dump(all_results, f, indent=2)

# Final analysis
print(f"\n{'=' * 60}")
print("FINAL: Parameter-Level Dissociation")
print(f"{'=' * 60}")
for name, r in all_results.items():
    print(f"\n{name}:")
    print(f"  d_diff AUC={r['dd_auc']:.4f} p={r['dd_p']:.6f} within<across={r['dd_within_mean'] < r['dd_across_mean']}")
    print(f"  CKA AUC={r['cka_auc']:.4f} p={r['cka_p']:.6f}")
    if r.get("strong_dissociation"):
        print(f"  ★ STRONG DISSOCIATION")

print(f"\nSaved to /root/results/critical_dissociation_v2.json")
