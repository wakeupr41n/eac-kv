"""ALBERT REPAIR: Parameter-level SN on real shared-weight model.
ALBERT-base shares 1 parameter group across 12 encoder layers.
This is the definitive test: do layers at different depths show different SN sensitivity?
If yes → SN can guide which layers to unshare for maximum benefit.

HYPOTHESIS: Deep layers accumulate perturbation effects → higher SN sensitivity →
unsharing them helps more than unsharing shallow layers.
CKA predicts uniform similarity (all layers share params → outputs are similar).

METRIC: MLM accuracy improvement after unsharing + fine-tuning.
"""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, json, os
from transformers import AutoModelForMaskedLM, AutoTokenizer
from torch.utils.data import DataLoader
from scipy import stats

os.environ["HF_HUB_OFFLINE"] = "1"
DEVICE = "cuda"; os.makedirs("/root/results", exist_ok=True)

MODEL_ID = "albert-base-v2"
print(f"Loading {MODEL_ID}...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
model = AutoModelForMaskedLM.from_pretrained(MODEL_ID, dtype=torch.float16, device_map="auto",
                                              attn_implementation="eager", local_files_only=True)
model.eval()
cfg = model.config
nl = cfg.num_hidden_layers; dm = cfg.hidden_size
nh = cfg.num_attention_heads; ff = cfg.intermediate_size
print(f"ALBERT-base: L={nl} d={dm} H={nh} FF={ff}", flush=True)

# WikiText data for MLM
with open("/root/rivermind-data/wikitext/train.txt") as f: raw = f.read()
sentences = [s.strip() for s in raw.split('.') if len(s.strip()) > 50][:500]
print(f"Sentences: {len(sentences)}")

# ─── Parameter-Level SN Diagnosis ───
@torch.no_grad()
def sn_diagnose_albert(model, sentences, sigma=0.5, nb=20):
    """Parameter-level SN on ALBERT: perturb shared weights, measure per-layer effect.
    ALBERT shares params via albert_layer_groups. We perturb attention.query.weight etc.
    """
    model.to(DEVICE); model.eval()

    # Collect per-layer output norms under clean, shared-noise, control-noise
    clean_norms = np.zeros(nl)
    shared_norms = np.zeros(nl)
    control_norms = np.zeros(nl)
    count = 0

    for sent in sentences[:nb]:
        batch = tokenizer(sent, return_tensors="pt", truncation=True, max_length=128, padding='max_length')
        batch = {k: v.to(DEVICE) for k, v in batch.items()}

        # Clean
        out_c = model(**batch, output_hidden_states=True)
        for l in range(nl):
            clean_norms[l] += float(out_c.hidden_states[l+1].norm(dim=-1).mean().cpu())

        # Shared parameter noise: perturb ALL attention+FFN weights in shared group
        group = model.albert.encoder.albert_layer_groups[0]
        orig_weights = {}
        for name, param in group.named_parameters():
            if param.requires_grad and 'weight' in name:
                orig_weights[name] = param.data.clone()
                param.data.add_(torch.randn_like(param) * sigma)

        out_s = model(**batch, output_hidden_states=True)
        for l in range(nl):
            shared_norms[l] += float(out_s.hidden_states[l+1].norm(dim=-1).mean().cpu())

        # Restore
        for name, param in group.named_parameters():
            if name in orig_weights:
                param.data.copy_(orig_weights[name])

        count += 1

    clean_norms /= count; shared_norms /= count
    return clean_norms, shared_norms

print("\n--- SN Diagnosis ---", flush=True)
clean_norms, shared_norms = sn_diagnose_albert(model, sentences, sigma=0.5, nb=20)

# Per-layer sensitivity: relative change in output norm
sensitivity = np.abs(shared_norms - clean_norms) / (clean_norms + 1e-8)
sn_ranked = np.argsort(sensitivity)[::-1]

print(f"Per-layer output norm (clean): {[f'{x:.1f}' for x in clean_norms]}")
print(f"Per-layer output norm (shared): {[f'{x:.1f}' for x in shared_norms]}")
print(f"Per-layer sensitivity: {[f'{x:.4f}' for x in sensitivity]}")
print(f"SN-ranked layers (most→least sensitive): {list(sn_ranked)}")

# ─── CKA Baseline ───
print("\n--- CKA Baseline ---", flush=True)
all_hs = []
for sent in sentences[:10]:
    batch = tokenizer(sent, return_tensors="pt", truncation=True, max_length=128, padding='max_length')
    batch = {k: v.to(DEVICE) for k, v in batch.items()}
    out = model(**batch, output_hidden_states=True)
    hs = out.hidden_states[1:]  # skip embedding
    lv = torch.stack([h.mean(dim=1).squeeze(0) for h in hs])
    all_hs.append(lv.cpu())
lst = torch.stack(all_hs, dim=0).to(DEVICE).float()
N, nl_a, d = lst.shape

cka_pairwise = np.zeros((nl_a, nl_a))
for l1 in range(nl_a):
    for l2 in range(l1+1, nl_a):
        X = lst[:, l1, :] - lst[:, l1, :].mean(0, keepdim=True)
        Y = lst[:, l2, :] - lst[:, l2, :].mean(0, keepdim=True)
        K = X @ X.T; L = Y @ Y.T
        n = K.shape[0]; H = torch.eye(n, device=DEVICE) - 1.0/n
        Kc = H @ K @ H; Lc = H @ L @ H
        cka = float(torch.trace(Kc @ Lc) / max((torch.trace(Kc@Kc) * torch.trace(Lc@Lc)).sqrt(), 1e-12))
        cka_pairwise[l1, l2] = cka; cka_pairwise[l2, l1] = cka
for l in range(nl_a): cka_pairwise[l, l] = 1.0

per_layer_cka = np.array([np.mean([cka_pairwise[l, j] for j in range(nl_a) if j != l]) for l in range(nl_a)])
cka_ranked = np.argsort(per_layer_cka)[::-1]  # Higher CKA = more similar → more "redundant"

print(f"Per-layer CKA: {[f'{x:.4f}' for x in per_layer_cka]}")
print(f"CKA-ranked layers (most→least similar): {list(cka_ranked)}")

# ─── Repair ───
print("\n--- REPAIR ---", flush=True)
K_UNSHARE = 3
sn_layers = list(sn_ranked[:K_UNSHARE])
cka_layers = list(cka_ranked[:K_UNSHARE])
rng = np.random.RandomState(42)
rand_layers = sorted(rng.choice(nl, K_UNSHARE, replace=False).tolist())

print(f"SN unshare: {sn_layers}")
print(f"CKA unshare: {cka_layers}")
print(f"Random unshare: {rand_layers}")

# MLM evaluation helper
@torch.no_grad()
def evaluate_mlm(model, sentences, nb=50):
    model.eval(); total_loss = 0.0; total_tokens = 0
    for sent in sentences[:nb]:
        batch = tokenizer(sent, return_tensors="pt", truncation=True, max_length=128, padding='max_length')
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        # Randomly mask 15% of tokens
        labels = batch["input_ids"].clone()
        rand = torch.rand(labels.shape, device=DEVICE)
        mask = (rand < 0.15) & (labels != tokenizer.pad_token_id)
        labels[~mask] = -100
        out = model(**batch, labels=labels)
        total_loss += out.loss.item() * mask.sum().item()
        total_tokens += mask.sum().item()
    return float(np.exp(total_loss / max(total_tokens, 1)))

base_ppl = evaluate_mlm(model, sentences, nb=100)
print(f"Base MLM perplexity: {base_ppl:.4f}")

# ALBERT unsharing: create independent copy of shared params for specific layers
def unshare_albert_layers(model, layer_indices):
    """Deep-copy shared parameters for specified layers, making them independent."""
    group = model.albert.encoder.albert_layer_groups[0]
    for l in range(nl):
        if l in layer_indices:
            layer = group.albert_layers[l]
            # Deep copy all parameters
            for name, param in layer.named_parameters():
                if param.requires_grad:
                    param.data = param.data.clone()
    return model

# Fine-tune and evaluate each repair
strategies = {"SN": sn_layers, "CKA": cka_layers, "Random": rand_layers}
results = {}

for name, layers in strategies.items():
    print(f"\n  [{name}] Unsharing layers {layers}...", flush=True)
    repair_model = AutoModelForMaskedLM.from_pretrained(
        MODEL_ID, dtype=torch.float16, device_map="auto",
        attn_implementation="eager", local_files_only=True)
    repair_model = unshare_albert_layers(repair_model, layers)
    repair_model.to(DEVICE)

    # Light fine-tuning
    opt = torch.optim.AdamW(repair_model.parameters(), lr=1e-5)
    for step in range(200):
        repair_model.train()
        sent = sentences[step % len(sentences)]
        batch = tokenizer(sent, return_tensors="pt", truncation=True, max_length=128, padding='max_length')
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        labels = batch["input_ids"].clone()
        rand = torch.rand(labels.shape, device=DEVICE)
        mask = (rand < 0.15) & (labels != tokenizer.pad_token_id)
        labels[~mask] = -100
        out = repair_model(**batch, labels=labels)
        opt.zero_grad(); out.loss.backward(); opt.step()

    ppl = evaluate_mlm(repair_model, sentences, nb=100)
    delta = base_ppl - ppl
    print(f"    PPL={ppl:.4f} Δ={delta:+.4f}", flush=True)
    results[name] = {"layers": layers, "ppl": ppl, "delta": delta}
    del repair_model; torch.cuda.empty_cache()

print(f"\n{'='*50}")
print(f"ALBERT REPAIR RESULTS")
print(f"{'='*50}")
print(f"Base PPL: {base_ppl:.4f}")
for name in ["SN", "CKA", "Random"]:
    print(f"  {name}: PPL={results[name]['ppl']:.4f} Δ={results[name]['delta']:+.4f}")

sn_better_cka = results["SN"]["delta"] > results["CKA"]["delta"]
sn_better_rand = results["SN"]["delta"] > results["Random"]["delta"]
print(f"SN > CKA: {sn_better_cka}")
print(f"SN > Random: {sn_better_rand}")

final = {
    "model": "ALBERT-base-v2", "nl": nl, "dm": dm, "nh": nh,
    "base_ppl": base_ppl,
    "sn_sensitivity": [float(x) for x in sensitivity],
    "sn_ranked": [int(x) for x in sn_ranked],
    "cka_per_layer": [float(x) for x in per_layer_cka],
    "cka_ranked": [int(x) for x in cka_ranked],
    "sn_layers": sn_layers, "cka_layers": cka_layers, "rand_layers": rand_layers,
    "results": {n: {"ppl": r["ppl"], "delta": r["delta"]} for n, r in results.items()},
}
with open("/root/results/repair_albert.json", "w") as f:
    json.dump(final, f, indent=2)
print(f"Saved to /root/results/repair_albert.json")
