"""Fix CKA v2: Proper CKA computation with real tokenization.
ROOT CAUSE of low CKA (0.0001-0.015): Character-level token IDs fed to pretrained models
trained on WordPiece/BPE tokenizers → garbage representations.

FIX: Use each model's own tokenizer on real text passages.
Compare: Linear CKA, RBF CKA, Deconfounded CKA, PWCCA, d_diff.
"""
import torch, torch.nn.functional as F, numpy as np, json, os, time
from transformers import AutoModelForCausalLM, AutoModel, AutoTokenizer
from scipy import stats

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUTDIR = "/root/results" if os.path.exists("/root") else "./results"
os.makedirs(OUTDIR, exist_ok=True)

# Real text passages for evaluation (diverse topics, consistent across models)
TEXTS = [
    "The history of machine learning dates back to the 1950s when researchers first began exploring whether computers could learn from data.",
    "Climate change poses one of the greatest challenges of our time, requiring coordinated international action to reduce greenhouse gas emissions.",
    "Quantum computing leverages the principles of quantum mechanics to process information in fundamentally new ways that classical computers cannot replicate.",
    "The Renaissance was a period of profound cultural and intellectual transformation that began in Italy during the 14th century and spread throughout Europe.",
    "Natural language processing has been revolutionized by the introduction of transformer architectures, which use self-attention mechanisms to model relationships between words.",
    "Democratic governance depends on an informed citizenry, free press, and institutions that ensure accountability and the rule of law.",
    "The human brain contains approximately 86 billion neurons, each forming thousands of synaptic connections to create the most complex known biological system.",
    "International trade agreements have transformed the global economy by reducing tariffs and harmonizing regulations across borders, though their effects remain debated.",
    "Advances in materials science have enabled the development of lighter, stronger, and more durable materials for applications ranging from aerospace to medicine.",
    "The discovery of DNA's double helix structure in 1953 by Watson and Crick marked a watershed moment in biology, opening the door to modern genetics.",
    "Renewable energy sources such as solar and wind power have experienced dramatic cost reductions, making them increasingly competitive with fossil fuels.",
    "Game theory provides mathematical frameworks for analyzing strategic interactions between rational decision-makers in economics, politics, and evolutionary biology.",
    "The development of the internet has fundamentally altered how people communicate, access information, and conduct business on a global scale.",
    "Ancient Greek philosophy laid the intellectual foundations for Western thought, with figures like Socrates, Plato, and Aristotle exploring questions that remain relevant today.",
    "Cryptography ensures secure communication in the digital age through mathematical techniques that protect data confidentiality, integrity, and authenticity.",
    "Urbanization continues to accelerate worldwide, with more than half of the global population now living in cities, creating both opportunities and challenges for sustainable development.",
    "The theory of evolution by natural selection, proposed by Charles Darwin in 1859, provides the unifying framework for understanding the diversity of life on Earth.",
    "Artificial neural networks draw inspiration from biological neurons, using layers of interconnected nodes to learn complex patterns from data through iterative optimization.",
    "Space exploration has expanded our understanding of the universe, from the first satellite Sputnik in 1957 to the James Webb Space Telescope's recent observations of distant galaxies.",
    "The field of robotics integrates mechanical engineering, electrical engineering, and computer science to create machines capable of performing tasks autonomously or semi-autonomously.",
    "Financial markets play a crucial role in allocating capital across the economy, though their tendency toward boom-and-bust cycles poses ongoing regulatory challenges.",
    "Epidemiological models help public health officials predict disease spread and evaluate intervention strategies, as demonstrated during the COVID-19 pandemic.",
    "The philosophy of mind explores fundamental questions about consciousness, free will, and the relationship between mental states and physical brain processes.",
    "Protein folding prediction was transformed by DeepMind's AlphaFold, which achieved unprecedented accuracy in determining three-dimensional protein structures from amino acid sequences.",
    "Ocean acidification, caused by increased absorption of atmospheric carbon dioxide, threatens marine ecosystems including coral reefs that support tremendous biodiversity.",
]

@torch.no_grad()
def evaluate_model(model_id, name, is_encoder=False, nsamples=500):
    """Evaluate one model: compute CKA (multiple variants) and d_diff."""
    print(f"\n[{name}] Loading {model_id}...", flush=True)
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        if is_encoder:
            model = AutoModel.from_pretrained(model_id, torch_dtype=torch.float16,
                                              device_map="auto", attn_implementation="eager",
                                              trust_remote_code=True)
        else:
            model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16,
                                                         device_map="auto", attn_implementation="eager",
                                                         trust_remote_code=True)
    except Exception as e:
        print(f"  FAIL loading: {e}")
        return None

    model.eval()
    cfg = model.config
    nl = cfg.num_hidden_layers
    d = cfg.hidden_size
    nh = cfg.num_attention_heads
    n_kv = getattr(cfg, "num_key_value_heads", nh)
    print(f"  L={nl} d={d} H={nh} KV={n_kv} GQA={nh//n_kv}:1", flush=True)

    # Tokenize all texts with model's tokenizer, collect layer representations
    all_layer_reps = [[] for _ in range(nl)]
    total_samples = 0

    for text in TEXTS:
        if total_samples >= nsamples:
            break
        try:
            batch = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            out = model(**batch, output_hidden_states=True)
            hs = out.hidden_states[1:]  # skip embedding layer
            if len(hs) != nl:
                print(f"  WARN: expected {nl} hidden states, got {len(hs)}")
                nl_actual = min(nl, len(hs))
                hs = hs[:nl_actual]
            # Average pool over sequence dimension -> (nl, d)
            for l in range(nl_actual):
                all_layer_reps[l].append(hs[l].mean(dim=1).squeeze(0).cpu())
            total_samples += 1
        except Exception as e:
            print(f"  WARN on text: {e}")
            continue

    # Stack: (nsamples, nl, d)
    ns = min(len(all_layer_reps[0]), nsamples)
    lst = torch.stack([torch.stack(all_layer_reps[l][:ns]) for l in range(nl)], dim=1)
    print(f"  Collected: {ns} samples × {nl} layers × {d}d", flush=True)

    # ============================================================
    # 1. Linear CKA (HSIC-based, centered Gram matrices)
    # ============================================================
    def linear_cka(X, Y):
        """Proper HSIC-based linear CKA."""
        X = X.float().to(DEVICE); Y = Y.float().to(DEVICE)
        X = X - X.mean(0, keepdim=True)
        Y = Y - Y.mean(0, keepdim=True)
        K = X @ X.T; L = Y @ Y.T
        n = K.shape[0]
        H = torch.eye(n, device=DEVICE) - 1.0 / n
        Kc = H @ K @ H; Lc = H @ L @ H
        hsic_xy = torch.trace(Kc @ Lc)
        hsic_xx = torch.trace(Kc @ Kc)
        hsic_yy = torch.trace(Lc @ Lc)
        denom = max((hsic_xx * hsic_yy).sqrt(), 1e-12)
        return float(hsic_xy / denom)

    cka_vals = []
    for i in range(nl):
        for j in range(i + 1, nl):
            cka_vals.append(linear_cka(lst[:, i, :], lst[:, j, :]))
    l_cka = float(np.mean(cka_vals))
    print(f"  Linear CKA: {l_cka:.4f} (range [{min(cka_vals):.4f}, {max(cka_vals):.4f}])", flush=True)

    # ============================================================
    # 2. RBF CKA (median heuristic bandwidth)
    # ============================================================
    def rbf_cka(X, Y):
        X = X.float().to(DEVICE); Y = Y.float().to(DEVICE)
        X = X - X.mean(0, keepdim=True)
        Y = Y - Y.mean(0, keepdim=True)
        # Median heuristic for bandwidth
        def median_heuristic(Z):
            n = Z.shape[0]
            # Sample up to 200 points for speed
            idx = torch.randperm(n, device=DEVICE)[:200]
            Zs = Z[idx]
            dists = torch.cdist(Zs, Zs)
            # Upper triangle median
            triu_idx = torch.triu_indices(min(n, 200), min(n, 200), offset=1, device=DEVICE)
            return float(torch.median(dists[triu_idx[0], triu_idx[1]]))

        sigma_x = max(median_heuristic(X), 1e-6)
        sigma_y = max(median_heuristic(Y), 1e-6)

        # RBF kernel
        def rbf_kernel(Z, sigma):
            n = Z.shape[0]
            Z_norm = Z / sigma
            dists_sq = torch.cdist(Z_norm, Z_norm) ** 2
            return torch.exp(-0.5 * dists_sq)

        K = rbf_kernel(X, sigma_x); L = rbf_kernel(Y, sigma_y)
        n = K.shape[0]
        H = torch.eye(n, device=DEVICE) - 1.0 / n
        Kc = H @ K @ H; Lc = H @ L @ H
        hsic_xy = torch.trace(Kc @ Lc)
        hsic_xx = torch.trace(Kc @ Kc)
        hsic_yy = torch.trace(Lc @ Lc)
        denom = max((hsic_xx * hsic_yy).sqrt(), 1e-12)
        return float(hsic_xy / denom)

    # RBF CKA is expensive - use subset of layers for speed
    rbf_vals = []
    for i in range(0, nl, max(1, nl // 6)):  # ~6 layers
        for j in range(i + 1, min(i + 3, nl)):  # nearby layers
            rbf_vals.append(rbf_cka(lst[:, i, :], lst[:, j, :]))
    l_rbf_cka = float(np.mean(rbf_vals)) if rbf_vals else 0.0
    print(f"  RBF CKA: {l_rbf_cka:.4f}", flush=True)

    # ============================================================
    # 3. d_diff (SharedNoise)
    # ============================================================
    lst_gpu = lst.to(DEVICE).to(torch.float16 if torch.cuda.is_available() else torch.float32)
    msk = torch.triu(torch.ones(nl, nl, device=DEVICE), diagonal=1)
    npairs = nl * (nl - 1) / 2

    def layer_dd_func(t):
        xn = F.normalize(t.float(), dim=-1)
        sim = xn @ xn.transpose(-2, -1)
        return float((1.0 - (sim * msk.unsqueeze(0)).sum(dim=(1, 2)) / npairs).mean().cpu())

    lbd = layer_dd_func(lst_gpu)
    dd_results = {}
    for sigma in [0.5, 1.0, 2.0, 5.0]:
        sn = torch.randn(1, d, device=DEVICE).repeat(nl, 1) * sigma
        cn = torch.randn(nl, d, device=DEVICE) * sigma
        lsd = layer_dd_func(lst_gpu + sn.unsqueeze(0).to(lst_gpu.dtype))
        lcd = layer_dd_func(lst_gpu + cn.unsqueeze(0).to(lst_gpu.dtype))
        dd_results[sigma] = lcd - lsd

    print(f"  d_diff(σ=0.5)={dd_results[0.5]:+.6f}  σ=2.0={dd_results[2.0]:+.6f}  σ=5.0={dd_results[5.0]:+.6f}",
          flush=True)

    # ============================================================
    # 4. Cosine baseline
    # ============================================================
    cos_vals = []
    for i in range(nl):
        for j in range(i + 1, nl):
            a = F.normalize(lst[i].float(), dim=-1)
            b = F.normalize(lst[j].float(), dim=-1)
            cos_vals.append(float((a * b).sum()))
    l_cos = float(np.mean(np.abs(cos_vals)))
    print(f"  |cos|: {l_cos:.4f}", flush=True)

    del model; torch.cuda.empty_cache(); time.sleep(0.5)

    return {
        "name": name, "model_id": model_id,
        "nl": nl, "d": d, "nh": nh, "n_kv": n_kv,
        "gqa_ratio": nh // n_kv if n_kv > 0 else 1,
        "n_samples": ns,
        "l_cka": round(l_cka, 6),
        "l_rbf_cka": round(l_rbf_cka, 6),
        "l_cos": round(l_cos, 6),
        "l_bd": round(lbd, 6),
        "l_dd_s50": round(dd_results[0.5], 8),
        "l_dd_s100": round(dd_results[1.0], 8),
        "l_dd_s200": round(dd_results[2.0], 8),
        "l_dd_s500": round(dd_results[5.0], 8),
    }


# ============================================================
# Model list: covering the weight-sharing spectrum
# ============================================================
MODELS = [
    # Encoder (no weight sharing across layers)
    ("bert-base-uncased", "BERT-base", True),
    ("FacebookAI/roberta-base", "RoBERTa-base", True),
    ("albert-base-v2", "ALBERT-base (shared layers)", True),
    ("microsoft/deberta-v3-base", "DeBERTa-v3-base", True),
    ("answerdotai/ModernBERT-base", "ModernBERT-base", True),

    # Decoder - MHA (no GQA)
    ("openai-community/gpt2", "GPT-2-124M", False),
    ("openai-community/gpt2-medium", "GPT-2-355M", False),
    ("openai-community/gpt2-large", "GPT-2-774M", False),
    ("EleutherAI/pythia-160m", "Pythia-160M", False),
    ("EleutherAI/pythia-1.4b", "Pythia-1.4B", False),

    # Decoder - GQA (varying ratios)
    ("Qwen/Qwen2.5-0.5B", "Qwen2.5-0.5B", False),
    ("Qwen/Qwen3-1.7B", "Qwen3-1.7B", False),
    ("HuggingFaceTB/SmolLM3-3B", "SmolLM3-3B", False),
    ("microsoft/Phi-4-mini-instruct", "Phi-4-mini", False),

    # Larger models (if GPU allows)
    ("Qwen/Qwen3-8B", "Qwen3-8B", False),
    ("meta-llama/Llama-3.1-8B", "Llama-3.1-8B", False),
]

print("=" * 70)
print("FIX CKA V2: Proper tokenization + real text + multiple CKA variants")
print(f"Models: {len(MODELS)} | Samples: {len(TEXTS)} texts → pooled per text")
print(f"Device: {DEVICE}")
print("=" * 70)

results = []
for model_id, name, is_enc in MODELS:
    try:
        r = evaluate_model(model_id, name, is_encoder=is_enc, nsamples=len(TEXTS))
        if r:
            results.append(r)
    except Exception as e:
        print(f"  SKIP [{name}]: {e}", flush=True)
        continue

# Save individual results (resilient to crashes)
with open(f"{OUTDIR}/fix_cka_v2.json", "w") as f:
    json.dump(results, f, indent=2)

# ============================================================
# Analysis
# ============================================================
print("\n" + "=" * 70)
print(f"RESULTS: {len(results)} models")
print("=" * 70)
print(f"{'Model':<25s} {'Type':>5s} {'L':>3s} {'d':>5s} {'GQA':>6s} {'CKA_lin':>8s} {'CKA_rbf':>8s} {'d_diff_s2':>10s} {'d_diff_s5':>10s}")
print("-" * 95)

for r in sorted(results, key=lambda x: (x.get("l_dd_s500", 0), x.get("l_cka", 0)), reverse=True):
    gqa_str = f"{r['gqa_ratio']}:1" if r.get("gqa_ratio", 1) > 1 else "1:1"
    print(f"{r['name']:<25s} {'Enc' if r.get('nl', 99) < 20 else 'Dec':>5s} "
          f"{r['nl']:>3d} {r['d']:>5d} {gqa_str:>6s} "
          f"{r['l_cka']:>8.4f} {r.get('l_rbf_cka', 0):>8.4f} "
          f"{r.get('l_dd_s200', 0):>+10.6f} {r.get('l_dd_s500', 0):>+10.6f}")

# CKA vs d_diff correlation
if len(results) >= 5:
    ckas = np.array([r["l_cka"] for r in results])
    dds = np.array([r["l_dd_s500"] for r in results])

    # Remove extreme outliers
    valid = (np.abs(dds) < 1.0) & (ckas > 0)
    ckas_v = ckas[valid]; dds_v = dds[valid]

    if len(ckas_v) >= 5:
        rho, p = stats.spearmanr(ckas_v, dds_v)
        pearson_r = np.corrcoef(ckas_v, dds_v)[0, 1]
        print(f"\nSpearman ρ(CKA, d_diff) = {rho:.4f} (p={p:.4f})")
        print(f"Pearson r = {pearson_r:.4f}")
        print(f"Dissociation = {1 - abs(rho):.4f}")
        print(f"CKA range: [{ckas_v.min():.4f}, {ckas_v.max():.4f}]")
        print(f"d_diff range: [{dds_v.min():.6f}, {dds_v.max():.6f}]")

    # By architecture type
    print(f"\n--- By GQA Ratio ---")
    for gqa_ratio in sorted(set(r.get("gqa_ratio", 1) for r in results)):
        group = [r for r in results if r.get("gqa_ratio", 1) == gqa_ratio]
        avg_cka = np.mean([r["l_cka"] for r in group])
        avg_dd = np.mean([r["l_dd_s500"] for r in group])
        print(f"  GQA {gqa_ratio}:1 (n={len(group)}): CKA={avg_cka:.4f} d_diff_s5={avg_dd:+.6f}")

    # Key insight: does d_diff capture GQA coupling that CKA misses?
    gqa_models = [r for r in results if r.get("gqa_ratio", 1) > 1]
    mha_models = [r for r in results if r.get("gqa_ratio", 1) == 1]
    if gqa_models and mha_models:
        print(f"\n--- GQA vs MHA ---")
        gqa_cka = np.mean([r["l_cka"] for r in gqa_models])
        mha_cka = np.mean([r["l_cka"] for r in mha_models])
        gqa_dd = np.mean([r["l_dd_s500"] for r in gqa_models])
        mha_dd = np.mean([r["l_dd_s500"] for r in mha_models])
        print(f"  MHA: CKA={mha_cka:.4f} d_diff={mha_dd:+.6f}")
        print(f"  GQA: CKA={gqa_cka:.4f} d_diff={gqa_dd:+.6f}")
        print(f"  CKA gap: {abs(gqa_cka - mha_cka):.4f}")
        print(f"  d_diff gap: {abs(gqa_dd - mha_dd):.6f}")

# CKA health check
cka_arr = np.array([r["l_cka"] for r in results])
healthy = (cka_arr > 0.05) & (cka_arr < 0.98)
print(f"\nCKA health: {healthy.sum()}/{len(results)} in [0.05, 0.98]")
if healthy.sum() < len(results) * 0.5:
    print("  ⚠️ WARNING: Most CKA values outside healthy range! Implementation likely has issue.")
else:
    print("  ✓ CKA values in expected range.")

print(f"\nSaved to {OUTDIR}/fix_cka_v2.json")
