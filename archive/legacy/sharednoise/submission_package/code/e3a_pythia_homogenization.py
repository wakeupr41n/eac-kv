"""E3a: Training Homogenization — Pythia Checkpoints.
Validate the training homogenization discovery on REAL pretrained checkpoints.
Pythia-160M has 144 intermediate checkpoints (step0, step1, step2, ..., step143000).
Measure d_diff, CKA, and effective rank at each checkpoint.
Key prediction: d_diff drops dramatically in early training, plateaus later.
"""
import torch, torch.nn.functional as F, numpy as np, json, os, time
from transformers import GPTNeoXForCausalLM, AutoTokenizer
from scipy import stats

DEVICE = "cuda"; os.makedirs("/root/results", exist_ok=True)

# Use real texts for evaluation (consistent across checkpoints)
TEXTS = [
    "The history of machine learning dates back to the 1950s when researchers first began exploring whether computers could learn from data.",
    "Climate change poses one of the greatest challenges of our time, requiring coordinated international action.",
    "Quantum computing leverages the principles of quantum mechanics to process information in fundamentally new ways.",
    "The Renaissance was a period of profound cultural and intellectual transformation in Italy during the 14th century.",
    "Natural language processing has been revolutionized by the introduction of transformer architectures.",
    "Democratic governance depends on an informed citizenry, free press, and institutions that ensure accountability.",
    "The human brain contains approximately 86 billion neurons forming the most complex known biological system.",
    "International trade agreements have transformed the global economy by reducing tariffs across borders.",
]

# Checkpoints to evaluate: log-spaced to capture early rapid changes
# Pythia checkpoints: step0, step1, step2, step4, step8, step16, ... step143000
CHECKPOINTS = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000,
               2000, 4000, 8000, 16000, 32000, 64000, 143000]

print("=" * 70)
print("E3a: TRAINING HOMOGENIZATION — Pythia-160M Checkpoints")
print(f"{len(CHECKPOINTS)} checkpoints × {len(TEXTS)} texts")
print("=" * 70)


@torch.no_grad()
def evaluate_checkpoint(step, model, tokenizer):
    """Evaluate one checkpoint: compute d_diff, CKA, and effective rank."""
    model.eval()
    nl = model.config.num_hidden_layers
    d = model.config.hidden_size

    # Collect layer representations
    all_layers = [[] for _ in range(nl)]
    for text in TEXTS:
        batch = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        out = model(**batch, output_hidden_states=True)
        hs = out.hidden_states[1:]  # skip embedding
        for l in range(nl):
            all_layers[l].append(hs[l].mean(dim=1).squeeze(0).cpu())

    lst = torch.stack([torch.stack(all_layers[l]) for l in range(nl)], dim=1)  # (N, nl, d)
    N = lst.shape[0]
    lst_gpu = lst.to(DEVICE).half()

    # --- d_diff ---
    msk = torch.triu(torch.ones(nl, nl, device=DEVICE), diagonal=1)
    npairs = nl * (nl - 1) / 2

    def layer_dd(t):
        xn = F.normalize(t.float(), dim=-1)
        sim = xn @ xn.transpose(-2, -1)
        return float((1.0 - (sim * msk.unsqueeze(0)).sum(dim=(1, 2)) / npairs).mean().cpu())

    lbd = layer_dd(lst_gpu)
    dd_vals = {}
    for sigma in [0.5, 1.0, 2.0, 5.0]:
        sn = torch.randn(1, d, device=DEVICE).repeat(nl, 1) * sigma
        cn = torch.randn(nl, d, device=DEVICE) * sigma
        lsd = layer_dd(lst_gpu + sn.unsqueeze(0).to(lst_gpu.dtype))
        lcd = layer_dd(lst_gpu + cn.unsqueeze(0).to(lst_gpu.dtype))
        dd_vals[sigma] = lcd - lsd

    # --- CKA (pairwise between layers) ---
    def linear_cka(X, Y):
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
        return float(hsic_xy / max((hsic_xx * hsic_yy).sqrt(), 1e-12))

    cka_vals = []
    for i in range(0, nl, max(1, nl // 6)):
        for j in range(i + 1, min(i + 3, nl)):
            cka_vals.append(linear_cka(lst[:, i, :], lst[:, j, :]))
    l_cka = float(np.mean(cka_vals))

    # --- Effective rank (stable rank) ---
    def effective_rank(X):
        Xf = X.float().to(DEVICE)
        Xf = Xf - Xf.mean(0, keepdim=True)
        # SVD of stacked representations
        U, S, V = torch.svd_lowrank(Xf.reshape(-1, d), q=min(100, d))
        S_norm = S / (S.sum() + 1e-10)
        entropy = -(S_norm * torch.log(S_norm + 1e-10)).sum()
        return float(torch.exp(entropy).cpu())

    erank = effective_rank(lst_gpu)

    # --- Inter-layer cosine similarity ---
    cos_vals = []
    for i in range(nl):
        for j in range(i + 1, nl):
            a = F.normalize(lst[i].float(), dim=-1)
            b = F.normalize(lst[j].float(), dim=-1)
            cos_vals.append(float((a * b).sum()))
    mean_cos = float(np.mean(np.abs(cos_vals)))

    return {
        "step": step, "l_bd": lbd, "l_cka": l_cka, "erank": erank,
        "mean_abs_cos": mean_cos,
        "dd_s50": dd_vals[0.5], "dd_s100": dd_vals[1.0],
        "dd_s200": dd_vals[2.0], "dd_s500": dd_vals[5.0],
    }


# Load model once, iterate through checkpoints
print("\nLoading Pythia-160M (step0 for architecture)...", flush=True)
tokenizer = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m")
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

results = []
for ci, step in enumerate(CHECKPOINTS):
    t0 = time.time()
    revision = f"step{step}"
    print(f"\n[{ci + 1}/{len(CHECKPOINTS)}] step={step}...", end="", flush=True)
    try:
        model = GPTNeoXForCausalLM.from_pretrained(
            "EleutherAI/pythia-160m", revision=revision,
            torch_dtype=torch.float16, device_map="auto",
            attn_implementation="eager"
        )
        r = evaluate_checkpoint(step, model, tokenizer)
        del model; torch.cuda.empty_cache()
        results.append(r)
        print(f" dd5={r['dd_s500']:+.2e} cka={r['l_cka']:.4f} erank={r['erank']:.1f} "
              f"cos={r['mean_abs_cos']:.4f} ({time.time() - t0:.0f}s)", flush=True)

        # Save incrementally
        with open("/root/results/e3a_checkpoints_partial.json", "w") as f:
            json.dump(results, f, indent=2)
    except Exception as e:
        print(f" FAIL: {e}", flush=True)

# Final save
with open("/root/results/e3a_pythia_checkpoints.json", "w") as f:
    json.dump(results, f, indent=2)

# Analysis
print("\n" + "=" * 70)
print("HOMOGENIZATION ANALYSIS")
print("=" * 70)

steps = np.array([r["step"] + 1 for r in results])  # +1 to avoid log(0)
dds = np.array([r["dd_s500"] for r in results])
ckas = np.array([r["l_cka"] for r in results])
eranks = np.array([r["erank"] for r in results])

# Early vs late comparison
early_mask = np.array([r["step"] for r in results]) <= 100
late_mask = np.array([r["step"] for r in results]) >= 10000

if early_mask.sum() > 0 and late_mask.sum() > 0:
    dd_early = dds[early_mask].mean()
    dd_late = dds[late_mask].mean()
    ratio = dd_early / max(dd_late, 1e-12)
    print(f"Early (<=100): d_diff={dd_early:.2e}")
    print(f"Late (>=10000): d_diff={dd_late:.2e}")
    print(f"Reduction ratio: {ratio:.0f}x")

# Fit power law to d_diff vs steps
from scipy.optimize import curve_fit
valid = dds > 0
if valid.sum() >= 5:
    try:
        def power_law(x, a, b):
            return a * x ** (-b)

        popt, _ = curve_fit(power_law, steps[valid], dds[valid], p0=[dds[valid].max(), 1.0], maxfev=5000)
        predicted = power_law(steps, *popt)
        r2 = 1 - np.sum((dds[valid] - predicted[valid]) ** 2) / np.sum((dds[valid] - dds[valid].mean()) ** 2)
        print(f"Power law fit: d_diff = {popt[0]:.2e} × steps^(-{popt[1]:.3f}), R²={r2:.4f}")
    except:
        print("Power law fit failed")

# CKA evolution
cka_early = ckas[early_mask].mean() if early_mask.sum() > 0 else 0
cka_late = ckas[late_mask].mean() if late_mask.sum() > 0 else 0
print(f"CKA early: {cka_early:.4f} → late: {cka_late:.4f}")

# Effective rank evolution
er_early = eranks[early_mask].mean() if early_mask.sum() > 0 else 0
er_late = eranks[late_mask].mean() if late_mask.sum() > 0 else 0
print(f"EffRank early: {er_early:.1f} → late: {er_late:.1f}")

# Key conclusion
print(f"\n=== KEY FINDING ===")
if dds.max() / max(dds.min(), 1e-12) > 100:
    print(f"✓ Training homogenization confirmed: d_diff drops {dds.max() / max(dds.min(), 1e-12):.0f}x")
else:
    print(f"⚠ Homogenization weaker than expected: only {dds.max() / max(dds.min(), 1e-12):.1f}x reduction")
print(f"Saved to /root/results/e3a_pythia_checkpoints.json")
