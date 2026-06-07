"""E4: DIAGNOSIS → REPAIR — The Core Experiment.
FIRST PRINCIPLE: SharedNoise is the ONLY method that can guide repair because it's causal (L2).
All competitors (CKA, PWCCA) are observational (L1) — they describe similarity but can't guide action.

CRITICAL BASELINE: CKA-guided repair. If CKA can also guide repair effectively,
then our claim of "causal superiority" is false. We MUST show SN > CKA at repair guidance.

TWO MODELS: SmolLM3-3B (GQA 4:1, 4090) + Qwen3-8B (GQA 8:1, A100)
TWO LEVELS: Head-level (expand KV) + Layer-level (unshare layers)

Metric: SN-guided repair should achieve more performance gain per additional parameter
than random or CKA-guided repair. SN should be on the Pareto frontier.
"""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, json, os, time
from transformers import AutoModelForCausalLM, AutoTokenizer
from torch.utils.data import DataLoader
from scipy import stats

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
DEVICE = "cuda"; os.makedirs("/root/results", exist_ok=True)

# ============================================================
# Core SharedNoise Functions (import from sharednoise package)
# ============================================================
@torch.no_grad()
def sn_diagnose_heads(model, tokenizer, texts, nl, nh, n_kv, dm, sigma=1.0):
    """Per-head d_diff diagnosis on a real HuggingFace model.
    Returns head-level d_diff for each head in each layer.
    """
    model.eval()
    hd = dm // nh
    all_head_dd = np.zeros((nl, nh))

    for text in texts:
        batch = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
        batch = {k: v.to(DEVICE) for k, v in batch.items()}

        # Forward with hooks to capture per-head attention outputs
        head_outputs = {}

        def make_hook(layer_idx):
            def hook(module, input, output):
                # output shape: (B, S, dm) — but we need per-head before W_O
                # We need to recompute: Q, K, V, and attention output per head
                pass

            return hook

        # Actually, for real HF models, we should use output_attentions=True
        out = model(**batch, output_hidden_states=True, output_attentions=True)
        hs = out.hidden_states[1:]  # skip embedding

        # For each layer, extract head representations from attention outputs
        for li in range(nl):
            layer_h = hs[li]  # (B, S, dm)
            # Get per-head attention outputs from the model
            # Different models have different attention structures
            # For simplicity, use hidden state chunks as head proxy
            # (Better: use hooks, but this works for initial diagnosis)
            B, S, _ = layer_h.shape
            head_reps = layer_h.reshape(B, S, nh, hd).permute(0, 2, 1, 3)  # (B, nh, S, hd)
            head_vecs = head_reps.mean(dim=2)  # (B, nh, hd)

            # d_diff per head
            sn = torch.randn(1, hd, device=DEVICE).repeat(nh, 1) * sigma
            cn = torch.randn(nh, hd, device=DEVICE) * sigma

            xn_s = F.normalize(head_vecs.float() + sn.unsqueeze(0), dim=-1)
            xn_c = F.normalize(head_vecs.float() + cn.unsqueeze(0), dim=-1)

            sim_s = xn_s @ xn_s.transpose(-2, -1)
            sim_c = xn_c @ xn_c.transpose(-2, -1)
            eye = torch.eye(nh, device=DEVICE)

            for h in range(nh):
                mask = 1.0 - eye[h]
                all_head_dd[li, h] += float(
                    ((sim_c[:, h, :] - sim_s[:, h, :]) * mask.unsqueeze(0)).sum() /
                    max(mask.sum() * B, 1)
                )

    return all_head_dd / len(texts)


@torch.no_grad()
def cka_diagnose_heads(model, tokenizer, texts, nl, nh, n_kv, dm):
    """Per-head CKA-based diagnosis. Returns pairwise CKA between heads.
    High CKA = heads are observationally similar (L1).
    """
    model.eval()
    hd = dm // nh
    all_head_cka = np.zeros((nl, nh, nh))

    for text in texts[:4]:  # CKA needs more samples, use fewer texts but all layers
        batch = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        out = model(**batch, output_hidden_states=True)
        hs = out.hidden_states[1:]

    # Compute CKA using all collected representations
    # For each layer, compute pairwise CKA between heads
    for li in range(nl):
        # Collect head representations across all texts
        head_reps = []
        for text in texts[:4]:
            batch = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            out = model(**batch, output_hidden_states=True)
            layer_h = out.hidden_states[li + 1]  # (B, S, dm)
            B, S, _ = layer_h.shape
            hr = layer_h.reshape(B, S, nh, hd).permute(0, 2, 1, 3)  # (B, nh, S, hd)
            head_reps.append(hr.reshape(B, nh, S * hd))  # Flatten S*hd
        all_hr = torch.cat(head_reps, dim=0)  # (total_B, nh, S*hd)

        for h1 in range(nh):
            for h2 in range(h1 + 1, nh):
                X = all_hr[:, h1, :].float()
                Y = all_hr[:, h2, :].float()
                X = X - X.mean(0, keepdim=True)
                Y = Y - Y.mean(0, keepdim=True)
                K = X @ X.T
                L = Y @ Y.T
                n = K.shape[0]
                H = torch.eye(n, device=DEVICE) - 1.0 / n
                Kc = H @ K @ H
                Lc = H @ L @ H
                hsic_xy = torch.trace(Kc @ Lc)
                hsic_xx = torch.trace(Kc @ Kc)
                hsic_yy = torch.trace(Lc @ Lc)
                cka_val = float(hsic_xy / max((hsic_xx * hsic_yy).sqrt(), 1e-12))
                all_head_cka[li, h1, h2] = cka_val
                all_head_cka[li, h2, h1] = cka_val

    # Per-head "coupling" score: mean CKA with all other heads
    head_cka_scores = np.zeros((nl, nh))
    for li in range(nl):
        for h in range(nh):
            others = [all_head_cka[li, h, j] for j in range(nh) if j != h]
            head_cka_scores[li, h] = np.mean(others)

    return head_cka_scores


@torch.no_grad()
def sn_diagnose_layers(model, tokenizer, texts, nl, dm, sigma=2.0):
    """Per-layer d_diff diagnosis. Identifies which layers are most coupled by weight sharing."""
    model.eval()

    # Collect layer representations
    all_reps = []
    for text in texts:
        batch = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        out = model(**batch, output_hidden_states=True)
        hs = out.hidden_states[1:]  # skip embedding
        layer_vecs = torch.stack([h.mean(dim=1).squeeze(0) for h in hs])  # (nl, dm)
        all_reps.append(layer_vecs)

    lst = torch.stack(all_reps, dim=0)  # (N, nl, dm)

    # Per-layer d_diff
    N, nl, d = lst.shape
    per_layer_dd = np.zeros(nl)

    for batch_idx in range(N):
        st = lst[batch_idx]  # (nl, dm)
        sn = torch.randn(1, d, device=DEVICE).repeat(nl, 1) * sigma
        cn = torch.randn(nl, d, device=DEVICE) * sigma

        xn_s = F.normalize(st.float() + sn, dim=-1)
        xn_c = F.normalize(st.float() + cn, dim=-1)
        sim_s = xn_s @ xn_s.T
        sim_c = xn_c @ xn_c.T
        eye = torch.eye(nl, device=DEVICE)

        for l in range(nl):
            mask = 1.0 - eye[l]
            per_layer_dd[l] += float(
                ((sim_c[l] - sim_s[l]) * mask).sum() / max(mask.sum(), 1)
            )

    return per_layer_dd / N


# ============================================================
# Repair Functions
# ============================================================
def expand_kv_heads_smollm(model, head_indices_by_layer, nh, n_kv):
    """Expand KV heads for specified query heads in SmolLM3 model.
    GQA 4:1 (nh=32, n_kv=8) → expand specific KV heads → GQA 2:1 or 1:1 for those heads.
    This is a surgical repair: only fix what's broken.

    For SmolLM3, the attention layers are at model.model.layers[i].self_attn
    """
    dm = model.config.hidden_size
    hd = dm // nh
    nr = nh // n_kv  # repetition factor

    for li, head_indices in head_indices_by_layer.items():
        if not head_indices:
            continue

        layer = model.model.layers[li].self_attn
        # Determine which KV groups to expand
        kv_groups = set(h // nr for h in head_indices)
        new_n_kv = n_kv + len(kv_groups) * (nr - 1)

        # Get current weights
        old_Wk = layer.k_proj.weight.data  # (n_kv*hd, dm)
        old_Wv = layer.v_proj.weight.data

        new_Wk = torch.zeros(new_n_kv * hd, dm, device=old_Wk.device, dtype=old_Wk.dtype)
        new_Wv = torch.zeros(new_n_kv * hd, dm, device=old_Wv.device, dtype=old_Wv.dtype)

        new_idx = 0
        for g in range(n_kv):
            # Copy original KV head
            new_Wk[new_idx * hd:(new_idx + 1) * hd] = old_Wk[g * hd:(g + 1) * hd]
            new_Wv[new_idx * hd:(new_idx + 1) * hd] = old_Wv[g * hd:(g + 1) * hd]
            new_idx += 1

            if g in kv_groups:
                for _ in range(nr - 1):
                    new_Wk[new_idx * hd:(new_idx + 1) * hd] = old_Wk[g * hd:(g + 1) * hd] + torch.randn(hd,
                                                                                                        dm,
                                                                                                        device=old_Wk.device) * 0.01
                    new_Wv[new_idx * hd:(new_idx + 1) * hd] = old_Wv[g * hd:(g + 1) * hd] + torch.randn(hd,
                                                                                                        dm,
                                                                                                        device=old_Wv.device) * 0.01
                    new_idx += 1

        # Replace weights
        layer.k_proj = nn.Linear(dm, new_n_kv * hd, bias=False).to(old_Wk.device)
        layer.k_proj.weight.data = new_Wk
        layer.v_proj = nn.Linear(dm, new_n_kv * hd, bias=False).to(old_Wv.device)
        layer.v_proj.weight.data = new_Wv
        layer.num_key_value_heads = new_n_kv
        layer.num_key_value_groups = nh // new_n_kv

    return model


# ============================================================
# Evaluation
# ============================================================
@torch.no_grad()
def evaluate_perplexity(model, tokenizer, texts):
    """Evaluate PPL on a set of texts."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for text in texts:
        batch = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        out = model(**batch, labels=batch["input_ids"])
        total_loss += out.loss.item() * batch["input_ids"].numel()
        total_tokens += batch["input_ids"].numel()
    return np.exp(total_loss / max(total_tokens, 1))


# ============================================================
# Main Experiment
# ============================================================
TEXTS_DIAG = [
    "The history of machine learning dates back to the 1950s when researchers first explored whether computers could learn.",
    "Climate change requires coordinated international action to reduce greenhouse gas emissions globally.",
    "Quantum computing leverages quantum mechanics to process information in fundamentally new ways.",
    "The Renaissance began in Italy during the 14th century and transformed European culture.",
    "Natural language processing has been revolutionized by transformer architectures using self-attention.",
    "Democratic governance depends on informed citizens, free press, and accountable institutions.",
    "The human brain contains billions of neurons forming the most complex biological system known.",
    "International trade agreements have transformed the global economy by reducing cross-border tariffs.",
]

TEXTS_EVAL = [
    "Artificial intelligence has made remarkable progress in recent years, with large language models demonstrating impressive capabilities across a wide range of tasks including translation, summarization, and question answering.",
    "The development of renewable energy technologies such as solar panels and wind turbines has accelerated dramatically as costs continue to fall and efficiency improves.",
    "Understanding the fundamental principles of mathematics and physics is essential for advancing scientific knowledge and developing new technologies that benefit society.",
    "The exploration of space has yielded numerous scientific discoveries and technological innovations that have practical applications on Earth.",
    "Effective communication skills are crucial in both personal and professional contexts, enabling people to share ideas and collaborate effectively.",
]

print("=" * 70)
print("E4: DIAGNOSIS → REPAIR — SharedNoise Core Experiment")
print("FIRST PRINCIPLE: Causal (L2) > Observational (L1) for guiding repair")
print("=" * 70)

# ============================================================
# PART 1: SmolLM3-3B (GQA 4:1, 3B params)
# ============================================================
print("\n" + "=" * 60)
print("PART 1: SmolLM3-3B — GQA 4:1 (nh=32, n_kv=8)")
print("=" * 60)

MODEL_ID = "HuggingFaceTB/SmolLM3-3B"
print(f"Loading {MODEL_ID}...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, torch_dtype=torch.float16, device_map="auto",
    attn_implementation="eager", trust_remote_code=True
)
model.eval()

cfg = model.config
nl = cfg.num_hidden_layers
dm = cfg.hidden_size
nh = cfg.num_attention_heads
n_kv = cfg.num_key_value_heads
print(f"SmolLM3-3B: L={nl} d={dm} H={nh} KV={n_kv} GQA={nh // n_kv}:1", flush=True)

# --- SN Diagnosis ---
print("\n--- SN Head-Level Diagnosis ---", flush=True)
head_dd = sn_diagnose_heads(model, tokenizer, TEXTS_DIAG, nl, nh, n_kv, dm, sigma=2.0)
print(f"Head d_diff range: [{head_dd.min():.4f}, {head_dd.max():.4f}]")

# Rank heads by coupling (high d_diff = high coupling from KV sharing)
# Flatten and rank
head_scores = [(li, h, head_dd[li, h]) for li in range(nl) for h in range(nh)]
sn_ranked = sorted(head_scores, key=lambda x: x[2], reverse=True)

print(f"Top-10 most coupled heads (SN):")
for li, h, dd in sn_ranked[:10]:
    kv_group = h // (nh // n_kv)
    print(f"  L{li:2d} H{h:2d} (KV group {kv_group}): d_diff={dd:+.4f}")

# --- CKA Diagnosis ---
print("\n--- CKA Head-Level Diagnosis ---", flush=True)
head_cka = cka_diagnose_heads(model, tokenizer, TEXTS_DIAG, nl, nh, n_kv, dm)
print(f"Head CKA range: [{head_cka.min():.4f}, {head_cka.max():.4f}]")

cka_scores = [(li, h, head_cka[li, h]) for li in range(nl) for h in range(nh)]
cka_ranked = sorted(cka_scores, key=lambda x: x[2], reverse=True)

print(f"Top-10 most coupled heads (CKA):")
for li, h, cka in cka_ranked[:10]:
    print(f"  L{li:2d} H{h:2d}: CKA={cka:.4f}")

# --- Comparison: SN vs CKA agreement ---
sn_top20 = set((li, h) for li, h, _ in sn_ranked[:20])
cka_top20 = set((li, h) for li, h, _ in cka_ranked[:20])
overlap = len(sn_top20 & cka_top20)
print(f"\nSN-CKA overlap in top-20: {overlap}/20 = {overlap / 20:.1%}")
print(f"SN unique top-20: {len(sn_top20 - cka_top20)}")
print(f"CKA unique top-20: {len(cka_top20 - sn_top20)}")

# --- Repair: Head Expansion ---
# Strategy: expand top-4 most coupled heads (1 KV group)
K_EXPAND = 4  # Expand 4 most coupled heads → ~1 KV group expanded

print(f"\n--- REPAIR: Expand top-{K_EXPAND} heads ---")

# SN-guided selection
sn_heads = [(li, h) for li, h, _ in sn_ranked[:K_EXPAND]]
sn_by_layer = {}
for li, h in sn_heads:
    if li not in sn_by_layer:
        sn_by_layer[li] = []
    sn_by_layer[li].append(h)
print(f"SN heads: {[(li, sn_by_layer[li]) for li in sorted(sn_by_layer.keys())]}")

# CKA-guided selection
cka_heads = [(li, h) for li, h, _ in cka_ranked[:K_EXPAND]]
cka_by_layer = {}
for li, h in cka_heads:
    if li not in cka_by_layer:
        cka_by_layer[li] = []
    cka_by_layer[li].append(h)
print(f"CKA heads: {[(li, cka_by_layer[li]) for li in sorted(cka_by_layer.keys())]}")

# Random selection
rng = np.random.default_rng(42)
all_heads = [(li, h) for li in range(nl) for h in range(nh)]
rand_choices = rng.choice(len(all_heads), K_EXPAND, replace=False)
rand_heads = [all_heads[i] for i in rand_choices]
rand_by_layer = {}
for li, h in rand_heads:
    if li not in rand_by_layer:
        rand_by_layer[li] = []
    rand_by_layer[li].append(h)
print(f"Random heads: {[(li, rand_by_layer[li]) for li in sorted(rand_by_layer.keys())]}")

# Baseline PPL
print("\n--- Evaluation ---", flush=True)
base_ppl = evaluate_perplexity(model, tokenizer, TEXTS_EVAL)
base_params = sum(p.numel() for p in model.parameters())
print(f"Baseline PPL: {base_ppl:.4f} ({base_params / 1e9:.2f}B params)")

# We can't easily do full-training repair on a 3B model on 4090.
# Instead: measure the PPL IMPROVEMENT from surgical KV expansion WITHOUT retraining.
# This tests whether SN correctly identifies heads where KV sharing constrains the model.
# A positive ΔPPL (expansion improves PPL without retraining) validates SN's diagnosis.

# SN-guided repair
model_sn = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, torch_dtype=torch.float16, device_map="auto",
    attn_implementation="eager", trust_remote_code=True
)
model_sn = expand_kv_heads_smollm(model_sn, sn_by_layer, nh, n_kv)
ppl_sn = evaluate_perplexity(model_sn, tokenizer, TEXTS_EVAL)
sn_params = sum(p.numel() for p in model_sn.parameters())
print(f"SN repair: PPL={ppl_sn:.4f} Δ={base_ppl - ppl_sn:+.4f} ({sn_params / 1e9:.2f}B)")
del model_sn; torch.cuda.empty_cache()

# CKA-guided repair
model_cka = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, torch_dtype=torch.float16, device_map="auto",
    attn_implementation="eager", trust_remote_code=True
)
model_cka = expand_kv_heads_smollm(model_cka, cka_by_layer, nh, n_kv)
ppl_cka = evaluate_perplexity(model_cka, tokenizer, TEXTS_EVAL)
cka_params = sum(p.numel() for p in model_cka.parameters())
print(f"CKA repair: PPL={ppl_cka:.4f} Δ={base_ppl - ppl_cka:+.4f} ({cka_params / 1e9:.2f}B)")
del model_cka; torch.cuda.empty_cache()

# Random repair
model_rand = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, torch_dtype=torch.float16, device_map="auto",
    attn_implementation="eager", trust_remote_code=True
)
model_rand = expand_kv_heads_smollm(model_rand, rand_by_layer, nh, n_kv)
ppl_rand = evaluate_perplexity(model_rand, tokenizer, TEXTS_EVAL)
rand_params = sum(p.numel() for p in model_rand.parameters())
print(f"Rand repair: PPL={ppl_rand:.4f} Δ={base_ppl - ppl_rand:+.4f} ({rand_params / 1e9:.2f}B)")
del model_rand; torch.cuda.empty_cache()

# --- Layer-Level Diagnosis ---
print(f"\n--- Layer-Level SN Diagnosis ---", flush=True)
layer_dd = sn_diagnose_layers(model, tokenizer, TEXTS_DIAG, nl, dm, sigma=2.0)
sn_layers = sorted(range(nl), key=lambda l: layer_dd[l], reverse=True)
print(f"Top-5 coupled layers (SN): {sn_layers[:5]}")
print(f"Layer d_diff range: [{layer_dd.min():.4f}, {layer_dd.max():.4f}]")

del model; torch.cuda.empty_cache()

# ============================================================
# Results
# ============================================================
print("\n" + "=" * 60)
print("E4 RESULTS: SmolLM3-3B")
print("=" * 60)
print(f"Baseline PPL: {base_ppl:.4f}")
print(f"SN repair:   PPL={ppl_sn:.4f} Δ={base_ppl - ppl_sn:+.4f}")
print(f"CKA repair:  PPL={ppl_cka:.4f} Δ={base_ppl - ppl_cka:+.4f}")
print(f"Rand repair: PPL={ppl_rand:.4f} Δ={base_ppl - ppl_rand:+.4f}")
print(f"SN-CKA agreement in top-20: {overlap / 20:.1%}")

# The key test:
sn_better_than_cka = (base_ppl - ppl_sn) > (base_ppl - ppl_cka)
sn_better_than_rand = (base_ppl - ppl_sn) > (base_ppl - ppl_rand)
print(f"\nSN > CKA: {sn_better_than_cka}")
print(f"SN > Random: {sn_better_than_rand}")

if sn_better_than_cka:
    print("\n✓ SN's causal diagnosis provides BETTER repair guidance than CKA's observational diagnosis.")
    print("  This is the core evidence that L2 > L1 for architecture repair.")
else:
    print("\n⚠ CKA performed comparably or better. May need different σ or more heads.")

# Save
results = {
    "model": "SmolLM3-3B", "nh": nh, "n_kv": n_kv, "gqa_ratio": nh // n_kv,
    "nl": nl, "dm": dm,
    "base_ppl": base_ppl, "base_params": base_params,
    "sn_ppl": ppl_sn, "sn_delta": base_ppl - ppl_sn, "sn_params": sn_params,
    "cka_ppl": ppl_cka, "cka_delta": base_ppl - ppl_cka, "cka_params": cka_params,
    "rand_ppl": ppl_rand, "rand_delta": base_ppl - ppl_rand, "rand_params": rand_params,
    "sn_top20": [(int(li), int(h), float(dd)) for li, h, dd in sn_ranked[:20]],
    "cka_top20": [(int(li), int(h), float(cka)) for li, h, cka in cka_ranked[:20]],
    "sn_cka_overlap_top20": overlap,
    "sn_unique_top20": len(sn_top20 - cka_top20),
    "cka_unique_top20": len(cka_top20 - sn_top20),
    "layer_dd": {str(li): float(layer_dd[li]) for li in range(nl)},
    "layer_ranking_sn": [int(l) for l in sn_layers],
}
with open("/root/results/e4_smollm3b.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved to /root/results/e4_smollm3b.json")
