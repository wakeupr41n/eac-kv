"""CRITICAL EXPERIMENT: GQA Internal Dissociation Test.
FUNDAMENTAL QUESTION: Does d_diff capture KV-sharing structure that CKA misses?

In a GQA model (e.g., nh=12, n_kv=3 → 4:1 ratio):
- Heads 0,1,2,3 share KV head 0 → SAME KV GROUP → high causal coupling expected
- Heads 4,5,6,7 share KV head 1
- Heads 8,9,10,11 share KV head 2
- Head 0 vs Head 4 → DIFFERENT KV groups → low causal coupling expected

PREDICTION:
- d_diff should be HIGHER within KV groups than across KV groups
- CKA may NOT show this distinction (heads process similar inputs regardless of KV sharing)
- → d_diff captures causal structure (KV sharing) that CKA (pure observational similarity) misses

If this prediction FAILS (d_diff can't distinguish within vs across KV groups),
then d_diff is NOT measuring causal coupling and the method is invalid.

MODELS TO TEST: Qwen2.5-0.5B (GQA 4:1), Qwen3-1.7B (GQA 2:1), SmolLM3-3B (GQA 4:1)
"""
import torch, torch.nn.functional as F, numpy as np, json, os, time
from transformers import AutoModelForCausalLM, AutoTokenizer
from scipy import stats
from collections import defaultdict

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
DEVICE = "cuda"; os.makedirs("/root/results", exist_ok=True)

# Real text passages (diverse enough to get meaningful head representations)
TEXTS = [
    "The history of machine learning dates back to the 1950s when researchers first explored whether computers could learn from data.",
    "Climate change poses one of the greatest challenges of our time, requiring coordinated international action to reduce emissions.",
    "Quantum computing leverages the principles of quantum mechanics to process information in fundamentally new ways that classical computers cannot.",
    "The Renaissance was a period of profound cultural and intellectual transformation that began in Italy during the 14th century.",
    "Natural language processing has been revolutionized by transformer architectures using self-attention mechanisms.",
    "Democratic governance depends on an informed citizenry, free press, and institutions that ensure accountability and rule of law.",
    "The human brain contains approximately 86 billion neurons, each forming thousands of synaptic connections.",
    "International trade agreements have transformed the global economy by reducing tariffs and harmonizing regulations across borders.",
    "Advances in materials science have enabled lighter, stronger materials for applications from aerospace to medicine.",
    "The discovery of DNA's double helix structure in 1953 marked a watershed moment in biology.",
    "Renewable energy sources such as solar and wind have experienced dramatic cost reductions in recent years.",
    "Game theory provides mathematical frameworks for analyzing strategic interactions between rational decision-makers.",
    "The development of the internet has fundamentally altered how people communicate and access information globally.",
    "Ancient Greek philosophy laid intellectual foundations for Western thought with figures like Socrates, Plato, and Aristotle.",
    "Cryptography ensures secure communication through mathematical techniques protecting data confidentiality and integrity.",
    "Urbanization continues to accelerate worldwide with more than half the global population now living in cities.",
    "The theory of evolution by natural selection provides the unifying framework for understanding life's diversity on Earth.",
    "Artificial neural networks draw inspiration from biological neurons using interconnected nodes to learn complex patterns.",
    "Space exploration has expanded our understanding from the first satellite Sputnik to the James Webb Space Telescope.",
    "Financial markets play a crucial role in allocating capital across the economy though boom-bust cycles pose challenges.",
]


@torch.no_grad()
def run_gqa_dissociation_test(model_id, model_name, nsamples=16):
    """THE critical experiment. Returns whether d_diff captures KV-sharing structure."""
    print(f"\n{'=' * 60}")
    print(f"GQA DISSOCIATION TEST: {model_name}")
    print(f"  Model: {model_id}")
    print(f"{'=' * 60}")

    # Load (use local_files_only to avoid network timeout on servers)
    print("Loading...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float16, device_map="auto",
        attn_implementation="eager", trust_remote_code=True, local_files_only=True
    )
    model.eval()

    cfg = model.config
    nl = cfg.num_hidden_layers
    dm = cfg.hidden_size
    nh = cfg.num_attention_heads
    n_kv = getattr(cfg, "num_key_value_heads", nh)
    nr = nh // n_kv  # heads per KV group
    hd = dm // nh

    print(f"  L={nl} d={dm} H={nh} KV={n_kv} GQA={nr}:1", flush=True)

    # Map each query head to its KV group
    head_to_kv = {h: h // nr for h in range(nh)}
    print(f"  KV groups: {[f'H{h}→KV{kv}' for h, kv in sorted(head_to_kv.items())]}", flush=True)

    # ============================================================
    # Collect per-head representations
    # ============================================================
    # For each text, extract hidden states and decompose into per-head
    all_head_reps = {li: [] for li in range(nl)}
    sample_count = 0

    for text in TEXTS[:nsamples]:
        batch = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        B = batch["input_ids"].shape[0]

        # Need per-head attention outputs
        # Strategy: register hooks to capture Q, K, V per head
        out = model(**batch, output_hidden_states=True)
        hs = out.hidden_states[1:]  # skip embedding

        for li in range(nl):
            layer_h = hs[li]  # (B, S, dm)
            S = layer_h.shape[1]
            # Decompose into heads: (B, S, nh, hd)
            head_chunks = layer_h.reshape(B, S, nh, hd)
            # Mean-pool over sequence → (B, nh, hd)
            head_vecs = head_chunks.mean(dim=1)
            all_head_reps[li].append(head_vecs.cpu())
        sample_count += B

    # Stack: {li: (total_samples, nh, hd)}
    for li in range(nl):
        all_head_reps[li] = torch.cat(all_head_reps[li], dim=0)
    N = all_head_reps[0].shape[0]
    print(f"  Collected: {N} samples × {nl} layers × {nh} heads", flush=True)

    # ============================================================
    # Compute head-level metrics for all layers
    # ============================================================
    all_cka = np.zeros((nl, nh, nh))
    all_dd = np.zeros((nl, nh, nh))
    all_cos = np.zeros((nl, nh, nh))

    print("Computing head-level CKA and d_diff...", flush=True)
    for li in range(nl):
        if li % 4 == 0:
            print(f"  Layer {li}/{nl}...", flush=True)
        reps = all_head_reps[li].to(DEVICE)  # (N, nh, hd)

        # --- Pairwise CKA ---
        for h1 in range(nh):
            for h2 in range(h1 + 1, nh):
                X = reps[:, h1, :].float()
                Y = reps[:, h2, :].float()
                X = X - X.mean(0, keepdim=True)
                Y = Y - Y.mean(0, keepdim=True)
                K = X @ X.T
                L = Y @ Y.T
                n = K.shape[0]
                H_mat = torch.eye(n, device=DEVICE) - 1.0 / n
                Kc = H_mat @ K @ H_mat
                Lc = H_mat @ L @ H_mat
                hsic_xy = torch.trace(Kc @ Lc)
                hsic_xx = torch.trace(Kc @ Kc)
                hsic_yy = torch.trace(Lc @ Lc)
                cka_val = float(hsic_xy / max((hsic_xx * hsic_yy).sqrt(), 1e-12))
                all_cka[li, h1, h2] = cka_val
                all_cka[li, h2, h1] = cka_val

        # --- Pairwise d_diff ---
        sigma = 2.0
        sn = torch.randn(1, hd, device=DEVICE).repeat(nh, 1) * sigma
        cn = torch.randn(nh, hd, device=DEVICE) * sigma

        reps_s = reps.float() + sn.unsqueeze(0)  # (N, nh, hd) + shared noise
        reps_c = reps.float() + cn.unsqueeze(0)  # (N, nh, hd) + control noise

        # Normalize
        xn_s = F.normalize(reps_s, dim=-1)
        xn_c = F.normalize(reps_c, dim=-1)

        # Cosine similarity matrices: (N, nh, nh)
        sim_s = xn_s @ xn_s.transpose(-2, -1)
        sim_c = xn_c @ xn_c.transpose(-2, -1)

        # Per-pair d_diff: the difference in cosine similarity
        for h1 in range(nh):
            for h2 in range(h1 + 1, nh):
                # d_diff for pair (h1, h2): how the similarity between h1 and h2
                # changes under shared vs control noise
                dd_val = float((sim_c[:, h1, h2] - sim_s[:, h1, h2]).mean().cpu())
                all_dd[li, h1, h2] = dd_val
                all_dd[li, h2, h1] = dd_val

                # Cosine similarity baseline
                xn_b = F.normalize(reps.float(), dim=-1)
                cos_val = float((xn_b[:, h1, :] * xn_b[:, h2, :]).sum(dim=-1).mean().cpu())
                all_cos[li, h1, h2] = cos_val
                all_cos[li, h2, h1] = cos_val

    del model; torch.cuda.empty_cache()

    # ============================================================
    # THE CRITICAL ANALYSIS: Within-KV-group vs Across-KV-group
    # ============================================================
    within_kv_cka = []
    across_kv_cka = []
    within_kv_dd = []
    across_kv_dd = []
    within_kv_cos = []
    across_kv_cos = []

    for li in range(nl):
        for h1 in range(nh):
            for h2 in range(h1 + 1, nh):
                same_group = head_to_kv[h1] == head_to_kv[h2]
                if same_group:
                    within_kv_cka.append(all_cka[li, h1, h2])
                    within_kv_dd.append(all_dd[li, h1, h2])
                    within_kv_cos.append(all_cos[li, h1, h2])
                else:
                    across_kv_cka.append(all_cka[li, h1, h2])
                    across_kv_dd.append(all_dd[li, h1, h2])
                    across_kv_cos.append(all_cos[li, h1, h2])

    within_kv_cka = np.array(within_kv_cka)
    across_kv_cka = np.array(across_kv_cka)
    within_kv_dd = np.array(within_kv_dd)
    across_kv_dd = np.array(across_kv_dd)

    # ============================================================
    # Statistical tests
    # ============================================================
    # Test 1: Can d_diff distinguish within-KV from across-KV?
    t_dd, p_dd = stats.ttest_ind(within_kv_dd, across_kv_dd)
    d_dd = (within_kv_dd.mean() - across_kv_dd.mean()) / max(
        np.sqrt((within_kv_dd.var() + across_kv_dd.var()) / 2), 1e-10)

    # Test 2: Can CKA distinguish within-KV from across-KV?
    t_cka, p_cka = stats.ttest_ind(within_kv_cka, across_kv_cka)
    d_cka = (within_kv_cka.mean() - across_kv_cka.mean()) / max(
        np.sqrt((within_kv_cka.var() + across_kv_cka.var()) / 2), 1e-10)

    # Test 3: Which metric is better at discriminating?
    # Use AUC: can metric A separate within vs across better than metric B?
    from sklearn.metrics import roc_auc_score
    labels = np.concatenate([np.ones(len(within_kv_dd)), np.zeros(len(across_kv_dd))])

    dd_scores = np.concatenate([within_kv_dd, across_kv_dd])
    cka_scores = np.concatenate([within_kv_cka, across_kv_cka])

    auc_dd = roc_auc_score(labels, dd_scores)
    auc_cka = roc_auc_score(labels, cka_scores)

    # ============================================================
    # Per-layer breakdown
    # ============================================================
    per_layer_results = []
    for li in range(nl):
        li_within_dd = []
        li_across_dd = []
        li_within_cka = []
        li_across_cka = []
        for h1 in range(nh):
            for h2 in range(h1 + 1, nh):
                if head_to_kv[h1] == head_to_kv[h2]:
                    li_within_dd.append(all_dd[li, h1, h2])
                    li_within_cka.append(all_cka[li, h1, h2])
                else:
                    li_across_dd.append(all_dd[li, h1, h2])
                    li_across_cka.append(all_cka[li, h1, h2])
        per_layer_results.append({
            "layer": li,
            "within_dd_mean": float(np.mean(li_within_dd)),
            "across_dd_mean": float(np.mean(li_across_dd)),
            "within_cka_mean": float(np.mean(li_within_cka)),
            "across_cka_mean": float(np.mean(li_across_cka)),
            "dd_separation": float(np.mean(li_within_dd) - np.mean(li_across_dd)),
            "cka_separation": float(np.mean(li_within_cka) - np.mean(li_across_cka)),
        })

    # ============================================================
    # VERDICT
    # ============================================================
    dd_separates = auc_dd > 0.55 and p_dd < 0.05
    cka_separates = auc_cka > 0.55 and p_cka < 0.05
    dd_better = auc_dd > auc_cka

    print(f"\n{'=' * 60}")
    print(f"VERDICT: {model_name}")
    print(f"{'=' * 60}")
    print(f"  n_samples: {N}, n_layers: {nl}, n_heads: {nh}, GQA ratio: {nr}:1")
    print(f"")
    print(f"  d_diff:")
    print(f"    Within-KV:  {within_kv_dd.mean():.6f} ± {within_kv_dd.std():.6f}")
    print(f"    Across-KV:  {across_kv_dd.mean():.6f} ± {across_kv_dd.std():.6f}")
    print(f"    Separation: {within_kv_dd.mean() - across_kv_dd.mean():.6f}")
    print(f"    t={t_dd:.2f} p={p_dd:.6f} d={d_dd:.3f} AUC={auc_dd:.4f}")
    print(f"    → d_diff {'SEPARATES' if dd_separates else 'does NOT separate'} KV groups")
    print(f"")
    print(f"  CKA:")
    print(f"    Within-KV:  {within_kv_cka.mean():.4f} ± {within_kv_cka.std():.4f}")
    print(f"    Across-KV:  {across_kv_cka.mean():.4f} ± {across_kv_cka.std():.4f}")
    print(f"    Separation: {within_kv_cka.mean() - across_kv_cka.mean():.4f}")
    print(f"    t={t_cka:.2f} p={p_cka:.6f} d={d_cka:.3f} AUC={auc_cka:.4f}")
    print(f"    → CKA {'SEPARATES' if cka_separates else 'does NOT separate'} KV groups")
    print(f"")
    print(f"  DISSOCIATION: d_diff AUC={auc_dd:.4f} vs CKA AUC={auc_cka:.4f}")
    print(f"  d_diff {'>' if dd_better else '<='} CKA at discriminating KV-sharing structure")
    print(f"")

    if dd_separates and not cka_separates:
        print(f"  ★★★ STRONG DISSOCIATION: d_diff captures KV-sharing structure that CKA completely misses ★★★")
        print(f"  This is the FUNDAMENTAL EVIDENCE that L2 (causal) ≠ L1 (observational)")
        print(f"  For the same CKA value (~{across_kv_cka.mean():.3f}), d_diff can be")
        print(f"  {within_kv_dd.mean():.4f} (shared KV) or {across_kv_dd.mean():.4f} (independent KV)")
        print(f"  → SN tells you which heads to fix; CKA cannot.")
    elif dd_separates and cka_separates:
        print(f"  ▲ Both metrics separate KV groups, but d_diff {'better' if dd_better else 'worse'} (AUC diff: {auc_dd - auc_cka:.4f})")
    elif not dd_separates and cka_separates:
        print(f"  ▼ CKA separates better than d_diff — this is BAD for our claim")
    else:
        print(f"  ◆ Neither metric cleanly separates KV groups — need larger σ or more samples")

    return {
        "model": model_name, "model_id": model_id,
        "nl": nl, "nh": nh, "n_kv": n_kv, "gqa_ratio": nr,
        "n_samples": N,
        "within_kv": {
            "cka_mean": float(within_kv_cka.mean()), "cka_std": float(within_kv_cka.std()),
            "dd_mean": float(within_kv_dd.mean()), "dd_std": float(within_kv_dd.std()),
        },
        "across_kv": {
            "cka_mean": float(across_kv_cka.mean()), "cka_std": float(across_kv_cka.std()),
            "dd_mean": float(across_kv_dd.mean()), "dd_std": float(across_kv_dd.std()),
        },
        "dd_test": {"t_stat": float(t_dd), "p_value": float(p_dd), "cohens_d": float(d_dd),
                    "auc": float(auc_dd)},
        "cka_test": {"t_stat": float(t_cka), "p_value": float(p_cka), "cohens_d": float(d_cka),
                     "auc": float(auc_cka)},
        "dd_better_than_cka": dd_better,
        "strong_dissociation": dd_separates and not cka_separates,
        "per_layer": per_layer_results,
    }


# ============================================================
# MAIN
# ============================================================
print("=" * 70)
print("CRITICAL EXPERIMENT: GQA Internal Dissociation")
print("=" * 70)
print("Hypothesis: d_diff distinguishes within-KV-group from across-KV-group head pairs")
print("           CKA cannot (or is much worse at it)")
print("           → d_diff captures causal structure CKA misses")
print("=" * 70)

all_results = {}

# Model 1: Qwen2.5-0.5B (GQA 4:1, small enough for 4090)
try:
    r1 = run_gqa_dissociation_test("Qwen/Qwen2.5-0.5B", "Qwen2.5-0.5B", nsamples=16)
    all_results["qwen2.5-0.5b"] = r1
except Exception as e:
    print(f"Qwen2.5-0.5B FAILED: {e}")

# Model 2: Qwen3-1.7B (GQA 2:1)
try:
    r2 = run_gqa_dissociation_test("Qwen/Qwen3-1.7B", "Qwen3-1.7B", nsamples=16)
    all_results["qwen3-1.7b"] = r2
except Exception as e:
    print(f"Qwen3-1.7B FAILED: {e}")

# Control: GPT-2 (MHA, no KV sharing, all heads independent)
try:
    print(f"\n{'=' * 60}")
    print(f"CONTROL: GPT-2-124M (MHA, no GQA)")
    print(f"{'=' * 60}")
    # For MHA: n_kv = nh, so each head is its own KV group
    # Prediction: d_diff should NOT separate "within vs across" because all are independent

    tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        "openai-community/gpt2", torch_dtype=torch.float16, device_map="auto",
        attn_implementation="eager"
    )
    model.eval()
    cfg = model.config
    nl_gpt = cfg.n_layer
    dm_gpt = cfg.n_embd
    nh_gpt = cfg.n_head
    hd_gpt = dm_gpt // nh_gpt
    print(f"  L={nl_gpt} d={dm_gpt} H={nh_gpt} (MHA: each head independent)", flush=True)

    # Collect head reps
    gpt_head_reps = {li: [] for li in range(nl_gpt)}
    for text in TEXTS[:12]:
        batch = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        out = model(**batch, output_hidden_states=True)
        hs = out.hidden_states[1:]
        for li in range(nl_gpt):
            layer_h = hs[li]
            B_gpt, S_gpt, _ = layer_h.shape
            head_chunks = layer_h.reshape(B_gpt, S_gpt, nh_gpt, hd_gpt)
            head_vecs = head_chunks.mean(dim=1)
            gpt_head_reps[li].append(head_vecs.cpu())

    # Compute d_diff for GPT-2 heads (all independent)
    gpt_dd_vals = []
    for li in range(0, nl_gpt, 3):  # Sample layers for speed
        reps = torch.cat(gpt_head_reps[li], dim=0).to(DEVICE)  # (N, nh, hd)
        sigma = 2.0
        sn = torch.randn(1, hd_gpt, device=DEVICE).repeat(nh_gpt, 1) * sigma
        cn = torch.randn(nh_gpt, hd_gpt, device=DEVICE) * sigma
        xn_s = F.normalize(reps.float() + sn.unsqueeze(0), dim=-1)
        xn_c = F.normalize(reps.float() + cn.unsqueeze(0), dim=-1)
        sim_s = xn_s @ xn_s.transpose(-2, -1)
        sim_c = xn_c @ xn_c.transpose(-2, -1)
        for h1 in range(nh_gpt):
            for h2 in range(h1 + 1, nh_gpt):
                gpt_dd_vals.append(float((sim_c[:, h1, h2] - sim_s[:, h1, h2]).mean().cpu()))

    gpt_dd_mean = np.mean(gpt_dd_vals)
    gpt_dd_std = np.std(gpt_dd_vals)
    print(f"  GPT-2 (MHA) d_diff: {gpt_dd_mean:.6f} ± {gpt_dd_std:.6f}")
    print(f"  → d_diff should be NEAR ZERO (all heads independent)")
    all_results["gpt2-mha-control"] = {"dd_mean": float(gpt_dd_mean), "dd_std": float(gpt_dd_std)}
    del model; torch.cuda.empty_cache()

except Exception as e:
    print(f"GPT-2 control FAILED: {e}")

# ============================================================
# FINAL VERDICT
# ============================================================
print("\n" + "=" * 70)
print("FINAL VERDICT: Does SharedNoise Have Unique Value?")
print("=" * 70)

for name, r in all_results.items():
    if "strong_dissociation" in r:
        print(f"\n{name}:")
        print(f"  d_diff AUC: {r['dd_test']['auc']:.4f} (p={r['dd_test']['p_value']:.6f})")
        print(f"  CKA AUC:    {r['cka_test']['auc']:.4f} (p={r['cka_test']['p_value']:.6f})")
        if r["strong_dissociation"]:
            print(f"  ★ STRONG DISSOCIATION: d_diff captures KV structure, CKA does not")
        elif r["dd_better_than_cka"]:
            print(f"  ▲ d_diff better than CKA at KV group discrimination")
        else:
            print(f"  ▼ CKA equal or better — d_diff does NOT provide unique information")
    else:
        print(f"\n{name}: d_diff={r.get('dd_mean', 0):.6f}")

# Save
with open("/root/results/critical_dissociation.json", "w") as f:
    json.dump(all_results, f, indent=2)
print(f"\nSaved to /root/results/critical_dissociation.json")
