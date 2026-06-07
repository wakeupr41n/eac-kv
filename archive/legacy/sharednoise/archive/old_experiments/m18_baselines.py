"""
M18: Baseline Method Comparison — PWCCA, Linear CKA, Mutual Information
=========================================================================
GAP-3 (P1): Prove SharedNoise is COMPLEMENTARY to existing metrics.

Baselines:
  1. PWCCA (Projection-Weighted CCA): More robust than CKA for noisy reps
  2. Linear HSIC CKA: Our current metric
  3. Cosine Similarity: Baseline dissimilarity
  4. SharedNoise d_diff: Our proposed metric (causal, interventional)

Key claim: CKA and SharedNoise capture DIFFERENT aspects of weight sharing.
           CKA is observational (L1), SharedNoise is interventional (L2).
           Together they provide a complete picture.
"""
import torch, torch.nn.functional as F, numpy as np, json, os, time
from scipy import stats as scipy_stats

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs("/root/results", exist_ok=True)


# ================================================================
# PWCCA Implementation (Projection-Weighted CCA)
# ================================================================
def pwcca(X, Y, eps=1e-10):
    """
    Projection-Weighted CCA between two sets of representations.

    X, Y: [n_samples, d] tensors.
    Returns scalar PWCCA similarity ∈ [0, 1].

    Steps:
    1. SVD X = Ux Σx Vx^T, Y = Uy Σy Vy^T
    2. CCA on Ux, Uy (canonical correlations)
    3. Weight each canonical correlation by projection weight α_i = Σx_i / Σ Σx_j
    """
    X = X.float().detach(); Y = Y.float().detach()
    X = X - X.mean(dim=0, keepdim=True)
    Y = Y - Y.mean(dim=0, keepdim=True)

    n = X.shape[0]
    if n < 2: return 1.0

    # SVD
    Ux, Sx, Vx = torch.svd(X / np.sqrt(n - 1))
    Uy, Sy, Vy = torch.svd(Y / np.sqrt(n - 1))

    # Use top k components (keep 99% variance)
    var_x = Sx**2; var_y = Sy**2
    total_x = var_x.sum(); total_y = var_y.sum()
    cumsum_x = torch.cumsum(var_x, dim=0)
    cumsum_y = torch.cumsum(var_y, dim=0)
    kx = max(1, int((cumsum_x / total_x < 0.99).sum().item()) + 1)
    ky = max(1, int((cumsum_y / total_y < 0.99).sum().item()) + 1)
    k = min(kx, ky, n - 1)

    Ux_k = Ux[:, :k]; Uy_k = Uy[:, :k]

    # CCA: find canonical correlations
    # CCA is the SVD of Ux_k^T Uy_k
    cross = Ux_k.T @ Uy_k  # [k, k]
    U_c, S_c, V_c = torch.svd(cross)

    # Canonical correlations
    cca_vals = S_c  # ∈ [0, 1]

    # Projection weights: how much each CCA direction contributes to X's variance
    Sx_k = Sx[:k]
    alpha = Sx_k / Sx_k.sum()

    # PWCCA = weighted sum of canonical correlations
    pwcca_val = float((alpha * cca_vals).sum())
    return max(0.0, min(1.0, pwcca_val))


def mean_pwcca(reps_list):
    """Mean off-diagonal PWCCA across reps in reps_list [N, K, d]."""
    st = torch.stack(reps_list)
    K = st.shape[1]; vals = []
    for i in range(K):
        for j in range(i+1, K):
            vals.append(pwcca(st[:, i, :], st[:, j, :]))
    return float(np.mean(vals)) if vals else 1.0


# ================================================================
# Cosine dissimilarity
# ================================================================
def cosine_dissim(reps):
    """Mean off-diagonal (1 - cosine_sim). reps: [N, K, d]."""
    xn = F.normalize(reps.float(), dim=-1)
    sim = xn @ xn.transpose(-2, -1)
    K = reps.shape[1]
    if K <= 1: return 0.0
    msk = torch.triu(torch.ones(K, K, device=sim.device), diagonal=1)
    npairs = K * (K - 1) / 2
    return float((1.0 - (sim * msk.unsqueeze(0)).sum(dim=(1,2)) / npairs).mean().cpu())


# ================================================================
# Mutual Information (kernel density estimate)
# ================================================================
def kernel_mi(X, Y, sigma=1.0, eps=1e-10):
    """Kernel-based mutual information via KDE on differences."""
    X = X.float().detach(); Y = Y.float().detach()
    X = X - X.mean(dim=0, keepdim=True)
    Y = Y - Y.mean(dim=0, keepdim=True)
    n = X.shape[0]

    # Gaussian kernel
    def gaussian_kernel(A, sigma):
        dist = torch.cdist(A, A, p=2) ** 2
        return torch.exp(-dist / (2 * sigma**2)) / (sigma * np.sqrt(2 * np.pi))

    Kx = gaussian_kernel(X, sigma); Ky = gaussian_kernel(Y, sigma)

    # Joint entropy approximation
    Kxy = Kx * Ky
    # Matrix-based Rényi α-entropy
    # H(X) ≈ -log(tr(K²)/n²) for α=2
    def alpha2_entropy(K):
        n = K.shape[0]
        tr = torch.trace(K @ K)
        return -torch.log(tr / (n**2) + eps)

    Hx = alpha2_entropy(Kx); Hy = alpha2_entropy(Ky); Hxy = alpha2_entropy(Kxy)
    mi = float(Hx + Hy - Hxy)
    return max(0.0, mi)


# ================================================================
# Comprehensive comparison
# ================================================================
def compare_all_metrics(model, tokenizer, texts, device=DEVICE):
    """
    For a given model, compute ALL metrics and return comparison dict.
    Works with any AutoModel (causal, masked, etc.) that supports output_hidden_states.
    """
    model.eval()
    cfg = model.config
    nl = cfg.num_hidden_layers; d = cfg.hidden_size

    # Get layer representations
    layer_reps = []
    for text in texts:
        batch = tokenizer(text, return_tensors="pt", truncation=True, max_length=64)
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.no_grad(): out = model(**batch, output_hidden_states=True)
        hs = out.hidden_states[1:]  # exclude embedding
        layer_reps.append(torch.stack([h.mean(dim=1).squeeze(0) for h in hs]).detach())

    lst = torch.stack(layer_reps)  # [N, nl, d]

    # 1. Cosine dissimilarity
    cos_d = cosine_dissim(lst)

    # 2. Linear CKA
    def _cka(X, Y):
        X=X.float().detach(); Y=Y.float().detach()
        X=X-X.mean(dim=0,keepdim=True); Y=Y-Y.mean(dim=0,keepdim=True)
        hxy=float(torch.norm(Y.T@X,'fro')**2)
        hxx=float(torch.norm(X.T@X,'fro')**2); hyy=float(torch.norm(Y.T@Y,'fro')**2)
        return hxy/max((hxx*hyy)**0.5,1e-10)
    cka_vals = []
    for i in range(nl):
        for j in range(i+1, nl):
            cka_vals.append(_cka(lst[:, i, :], lst[:, j, :]))
    cka = float(np.mean(cka_vals))

    # 3. PWCCA
    pwcca_val = mean_pwcca(layer_reps)

    # 4. SharedNoise d_diff
    torch.manual_seed(42); sn = torch.randn(1, d).repeat(nl, 1) * 0.05
    torch.manual_seed(123); cn = torch.randn(nl, d) * 0.05

    def _d(x):  # x: [N, nl, d]
        xn2 = F.normalize(x.float(), dim=-1); s2 = xn2 @ xn2.transpose(-2, -1)
        msk = torch.triu(torch.ones(nl, nl, device=s2.device), diagonal=1)
        npairs = nl * (nl - 1) / 2
        return float((1.0 - (s2 * msk.unsqueeze(0)).sum(dim=(1,2)) / npairs).mean().cpu())

    bd = _d(lst)
    sd = _d(lst + sn.to(device).to(lst.dtype))
    cd = _d(lst + cn.to(device).to(lst.dtype))
    d_diff = (bd - sd) - (bd - cd)

    return {
        "cosine_dissim": round(cos_d, 4),
        "linear_cka": round(cka, 4),
        "pwcca": round(pwcca_val, 4),
        "d_diff": round(d_diff, 4),
        "baseline_dissim": round(bd, 4),
        "nl": nl, "d": d,
    }


def compute_dissociation(metrics_list):
    """
    Compute dissociation: how much does SharedNoise reveal beyond CKA/PWCCA?

    For models with the same CKA but different weight sharing,
    d_diff should DIFFER → dissociation score.
    """
    n = len(metrics_list)
    if n < 2: return None

    ckas = np.array([m["linear_cka"] for m in metrics_list])
    pwccas = np.array([m["pwcca"] for m in metrics_list])
    d_diffs = np.array([m["d_diff"] for m in metrics_list])

    # Rank correlations between metrics
    r_cka_dd, p_cka_dd = scipy_stats.spearmanr(ckas, d_diffs)
    r_pwcca_dd, p_pwcca_dd = scipy_stats.spearmanr(pwccas, d_diffs)
    r_cka_pwcca, p_cka_pwcca = scipy_stats.spearmanr(ckas, pwccas)

    # Dissociation = 1 - |ρ(CKA, d_diff)|
    # High dissociation = CKA and d_diff measure different things
    dissociation_cka = 1.0 - abs(r_cka_dd)
    dissociation_pwcca = 1.0 - abs(r_pwcca_dd)

    return {
        "rho_cka_vs_ddiff": round(r_cka_dd, 4), "p_cka_vs_ddiff": round(float(p_cka_dd), 4),
        "rho_pwcca_vs_ddiff": round(r_pwcca_dd, 4), "p_pwcca_vs_ddiff": round(float(p_pwcca_dd), 4),
        "rho_cka_vs_pwcca": round(r_cka_pwcca, 4),
        "dissociation_cka": round(dissociation_cka, 4),
        "dissociation_pwcca": round(dissociation_pwcca, 4),
    }


# ================================================================
# Main: Run on all available models
# ================================================================
def main():
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

    TEXTS = [
        "The quick brown fox jumps over the lazy dog.",
        "Machine learning is transforming scientific discovery.",
        "Climate change requires immediate global action.",
        "Quantum mechanics describes the behavior of atoms.",
        "The Renaissance produced great artistic and scientific works.",
        "Democratic governance requires informed citizen participation.",
        "Neural networks learn hierarchical data representations.",
        "Einstein's relativity changed our understanding of physics.",
    ]

    print("=" * 70)
    print("M18: BASELINE METHOD COMPARISON")
    print("PWCCA vs Linear CKA vs SharedNoise d_diff")
    print("=" * 70)

    results = []

    # Cached decoder-only models
    decoder_models = [
        ("Qwen/Qwen2.5-0.5B", "Qwen2.5-0.5B", True, AutoModelForCausalLM),
        ("EleutherAI/pythia-160m", "Pythia-160M", False, AutoModelForCausalLM),
        ("openai-community/gpt2", "GPT-2-124M", False, AutoModelForCausalLM),
        ("EleutherAI/pythia-410m", "Pythia-410M", False, AutoModelForCausalLM),
        ("openai-community/gpt2-medium", "GPT-2-355M", False, AutoModelForCausalLM),
    ]

    # Cached encoder models (BERT family, ALBERT)
    encoder_models = [
        ("google/bert_uncased_L-2_H-128_A-2", "BERT-tiny", False, AutoModel),
        ("google/bert_uncased_L-4_H-256_A-4", "BERT-mini", False, AutoModel),
        ("google/bert_uncased_L-8_H-512_A-8", "BERT-medium", False, AutoModel),
        ("bert-base-uncased", "BERT-base", False, AutoModel),
        ("albert-base-v2", "ALBERT-base", False, AutoModel),
        ("albert-large-v2", "ALBERT-large", False, AutoModel),
    ]

    for model_id, name, trust, model_cls in decoder_models + encoder_models:
        print(f"\n[{name}] ", end="", flush=True)
        try:
            model = model_cls.from_pretrained(model_id, dtype=torch.float16,
                device_map="auto", local_files_only=True, trust_remote_code=trust)
            tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True,
                trust_remote_code=trust)
        except Exception as e:
            print(f"SKIP: {e}"); continue

        try:
            metrics = compare_all_metrics(model, tokenizer, TEXTS)
            metrics["name"] = name
            metrics["model_id"] = model_id
            results.append(metrics)
            print(f"cos={metrics['cosine_dissim']:.3f} cka={metrics['linear_cka']:.3f} "
                  f"pwcca={metrics['pwcca']:.3f} dd={metrics['d_diff']:+.4f}")
        except Exception as e:
            print(f"ERROR: {type(e).__name__}: {e}")
        finally:
            del model; torch.cuda.empty_cache()

    # Dissociation analysis
    dissociation = compute_dissociation(results) if len(results) >= 2 else None

    # Print comparison table
    print(f"\n{'='*70}")
    print(f"COMPARISON TABLE ({len(results)} models)")
    print(f"{'='*70}")
    print(f"{'Model':<20s} {'Cos-D':<8s} {'CKA':<8s} {'PWCCA':<8s} {'d_diff':<10s}")
    print("-" * 54)

    for r in sorted(results, key=lambda x: x["d_diff"]):
        print(f"{r['name']:<20s} {r['cosine_dissim']:.4f}   {r['linear_cka']:.4f}   "
              f"{r['pwcca']:.4f}   {r['d_diff']:+.4f}")

    if dissociation:
        print(f"\nDISSOCIATION ANALYSIS:")
        print(f"  ρ(CKA, d_diff)      = {dissociation['rho_cka_vs_ddiff']:.3f} "
              f"(p={dissociation['p_cka_vs_ddiff']:.4f})")
        print(f"  ρ(PWCCA, d_diff)    = {dissociation['rho_pwcca_vs_ddiff']:.3f} "
              f"(p={dissociation['p_pwcca_vs_ddiff']:.4f})")
        print(f"  ρ(CKA, PWCCA)       = {dissociation['rho_cka_vs_pwcca']:.3f}")
        print(f"  Dissociation(CKA)   = {dissociation['dissociation_cka']:.3f}")
        print(f"  Dissociation(PWCCA) = {dissociation['dissociation_pwcca']:.3f}")
        if dissociation['dissociation_cka'] > 0.3:
            print(f"  ★ CKA and d_diff measure DISTINCT aspects (dissociation={dissociation['dissociation_cka']:.3f})")
        else:
            print(f"  CKA and d_diff are HIGHLY correlated → d_diff adds little over CKA")

    with open("/root/results/m18_baselines.json", "w") as f:
        json.dump({"results": results, "dissociation": dissociation}, f, indent=2)
    print(f"\nSaved to /root/results/m18_baselines.json")
    return results


if __name__ == "__main__":
    main()
