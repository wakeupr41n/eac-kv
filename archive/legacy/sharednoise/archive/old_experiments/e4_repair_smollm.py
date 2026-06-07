"""E4: REPAIR — SN-guided layer-specific fine-tuning on SmolLM3-3B.
Core hypothesis: SN identifies layers where GQA coupling is strongest.
Fine-tuning those specific layers should help more than fine-tuning random layers.

Why this is repair: SN tells you WHERE the coupling bottleneck is.
Targeted fine-tuning at the bottleneck = efficient repair.
This avoids KV expansion engineering issues while testing the repair claim.

PREDICTION:
- SN-guided layer fine-tuning > CKA-guided > Random > No fine-tuning
- ΔPPL should correlate with per-layer SN coupling scores
"""
import torch, torch.nn.functional as F, numpy as np, json, os, copy
from transformers import AutoModelForCausalLM, AutoTokenizer
from scipy import stats

DEVICE = "cuda"; os.makedirs("/root/results", exist_ok=True)
MODEL_ID = "HuggingFaceTB/SmolLM3-3B"

TEXTS_DIAG = [
    "The history of machine learning dates back to the 1950s when researchers explored whether computers could learn.",
    "Climate change requires coordinated international action to reduce greenhouse gas emissions globally.",
    "Quantum computing leverages quantum mechanics to process information in fundamentally new ways.",
    "The Renaissance was a period of cultural transformation in Italy during the 14th century.",
]

with open("/root/rivermind-data/wikitext/train.txt") as f:
    wiki = f.read()
eval_texts = [wiki[i:i+500] for i in range(8000000, 8500000, 500) if len(wiki[i:i+500].strip()) > 100][:30]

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
def sn_gqa_per_layer(model, tok, texts, nl, nh, n_kv, nr, dm, sigma=0.05):
    """Per-layer GQA coupling score by sampling ~8 layers."""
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

    return layer_scores

@torch.no_grad()
def cka_per_layer(model, tok, texts, nl, nh, n_kv, nr, dm):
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
                out = model(**batch, output_hidden_states=True); hs = out.hidden_states[li]
                q = q_proj(hs).view(-1, nh, hd).transpose(0, 1)
                k = k_proj(hs).view(-1, n_kv, hd).transpose(0, 1)
                v = v_proj(hs).view(-1, n_kv, hd).transpose(0, 1)
                if nr > 1: k = k.repeat_interleave(nr, dim=1); v = v.repeat_interleave(nr, dim=1)
                a = F.softmax(q @ k.transpose(-2, -1) / hd**0.5, dim=-1)
                head_reps.append((a @ v).mean(dim=2).cpu())
            all_hr = torch.cat(head_reps, dim=0).float()
            cka_mat = np.zeros((nh, nh))
            for h1 in range(nh):
                for h2 in range(h1+1, nh):
                    X = all_hr[h1] - all_hr[h1].mean(0, keepdim=True)
                    Y = all_hr[h2] - all_hr[h2].mean(0, keepdim=True)
                    K = X @ X.T; L = Y @ Y.T; n = K.shape[0]
                    Hmat = torch.eye(n) - 1.0/n
                    Kc = Hmat @ K @ Hmat; Lc = Hmat @ L @ Hmat
                    c = float(torch.trace(Kc @ Lc) / max((torch.trace(Kc@Kc) * torch.trace(Lc@Lc)).sqrt(), 1e-12))
                    cka_mat[h1, h2] = c; cka_mat[h2, h1] = c
            head_to_kv = {h: h // nr for h in range(nh)}
            within = []; across = []
            for h1 in range(nh):
                for h2 in range(h1+1, nh):
                    if head_to_kv[h1] == head_to_kv[h2]: within.append(cka_mat[h1, h2])
                    else: across.append(cka_mat[h1, h2])
            if within and across:
                layer_scores[li] = float(np.mean(across) - np.mean(within))
        except Exception as e:
            pass
    return layer_scores

# ─── MAIN ───
print("=" * 60)
print("E4: SN-GUIDED LAYER FINE-TUNING REPAIR")
print("=" * 60)

tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True, local_files_only=True)
if tok.pad_token is None: tok.pad_token = tok.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, dtype=torch.float16, device_map="auto",
    attn_implementation="eager", trust_remote_code=True, local_files_only=True)
model.eval()
cfg = model.config
nl = cfg.num_hidden_layers; nh = cfg.num_attention_heads
n_kv = cfg.num_key_value_heads; nr = nh // n_kv; dm = cfg.hidden_size
print(f"SmolLM3-3B: L={nl} H={nh} KV={n_kv} GQA={nr}:1")

base_ppl = compute_ppl(model, tok, eval_texts)
print(f"Base PPL: {base_ppl:.2f}")

# SN and CKA per-layer ranking
print("SN per-layer ranking...", flush=True)
sn_scores = sn_gqa_per_layer(model, tok, TEXTS_DIAG, nl, nh, n_kv, nr, dm)
print("CKA per-layer ranking...", flush=True)
cka_scores = cka_per_layer(model, tok, TEXTS_DIAG, nl, nh, n_kv, nr, dm)

# Get rankings from sampled layers
sampled = [l for l in range(0, nl, max(1, nl//6))]
sn_ranked = sorted(sampled, key=lambda l: sn_scores[l], reverse=True)
cka_ranked = sorted(sampled, key=lambda l: cka_scores[l], reverse=True)

K = 3  # Fine-tune top-3 layers
sn_layers = sn_ranked[:K]
cka_layers = cka_ranked[:K]
rng = np.random.RandomState(42); rand_layers = sorted(rng.choice(sampled, K, replace=False).tolist())

print(f"SN top layers:  {sn_layers} (scores: {[f'{sn_scores[l]:.4f}' for l in sn_layers]})")
print(f"CKA top layers: {cka_layers} (scores: {[f'{cka_scores[l]:.4f}' for l in cka_layers]})")
print(f"Random layers:  {rand_layers}")

# Save base weights
base_state = {k: v.clone().cpu() for k, v in model.state_dict().items()}
del model; torch.cuda.empty_cache()

# ─── Execute repairs ───
results = {"base_ppl": base_ppl, "sn_layers": sn_layers, "cka_layers": cka_layers,
           "rand_layers": rand_layers, "sn_scores": {str(l): float(sn_scores[l]) for l in sampled},
           "cka_scores": {str(l): float(cka_scores[l]) for l in sampled}}

for strat_name, target_layers in [("SN", sn_layers), ("CKA", cka_layers), ("Random", rand_layers)]:
    print(f"\n[{strat_name}] Fine-tuning layers {target_layers}...", flush=True)
    repair = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.float16, device_map="auto",
        attn_implementation="eager", trust_remote_code=True, local_files_only=True)
    repair.to(DEVICE)

    # Freeze all layers, unfreeze only target layers' attention params
    for name, param in repair.named_parameters():
        param.requires_grad = False
    for li in target_layers:
        for name, param in repair.model.layers[li].named_parameters():
            if "self_attn" in name or "attention" in name:
                param.requires_grad = True

    n_trainable = sum(p.numel() for p in repair.parameters() if p.requires_grad)
    print(f"  Trainable params: {n_trainable/1e6:.1f}M", flush=True)

    # Fine-tune
    opt = torch.optim.AdamW([p for p in repair.parameters() if p.requires_grad], lr=1e-5)
    for step in range(300):
        repair.train()
        text = TEXTS_DIAG[step % len(TEXTS_DIAG)]
        batch = tok(text, return_tensors="pt", truncation=True, max_length=128)
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        out = repair(**batch, labels=batch["input_ids"])
        opt.zero_grad(); out.loss.backward(); opt.step()

    ppl = compute_ppl(repair, tok, eval_texts)
    delta = base_ppl - ppl
    print(f"  PPL={ppl:.4f} Δ={delta:+.4f}", flush=True)
    results[strat_name] = {"ppl": ppl, "delta": delta, "trainable_params": n_trainable}
    del repair; torch.cuda.empty_cache()

# ─── Summary ───
print(f"\n{'='*60}")
print(f"E4 REPAIR RESULTS")
print(f"{'='*60}")
print(f"Base PPL: {base_ppl:.2f}")
for strat in ["SN", "CKA", "Random"]:
    print(f"  {strat}: PPL={results[strat]['ppl']:.4f} Δ={results[strat]['delta']:+.4f}")
sn_better_cka = results["SN"]["delta"] > results["CKA"]["delta"]
sn_better_rand = results["SN"]["delta"] > results["Random"]["delta"]
print(f"SN > CKA: {sn_better_cka} | SN > Random: {sn_better_rand}")

# Per-layer score vs improvement correlation
with open("/root/results/e4_repair_smollm.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"Saved to /root/results/e4_repair_smollm.json")
