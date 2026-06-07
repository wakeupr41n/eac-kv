"""SmolLM3-3B: Clean GQA Detection (NaN-free).
Fixes NaN issues from v2 by filtering layers with NaN d_diff.
Key: SmolLM3 = 2025 model, GQA 4:1, 3B params, WikiText-2 PPL=26.72.
"""
import torch, torch.nn.functional as F, numpy as np, json, os
from transformers import AutoModelForCausalLM, AutoTokenizer
from scipy import stats

os.environ["HF_HUB_OFFLINE"] = "1"
DEVICE = "cuda"; os.makedirs("/root/results", exist_ok=True)

MODEL_ID = "HuggingFaceTB/SmolLM3-3B"
print(f"Loading {MODEL_ID}...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True, local_files_only=True)
if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, dtype=torch.float16, device_map="auto",
    attn_implementation="eager", trust_remote_code=True, local_files_only=True)
model.eval()
cfg = model.config
nl = cfg.num_hidden_layers; dm = cfg.hidden_size
nh = cfg.num_attention_heads; n_kv = cfg.num_key_value_heads
nr = nh // n_kv; hd = dm // nh
print(f"SmolLM3: L={nl} d={dm} H={nh} KV={n_kv} GQA={nr}:1", flush=True)

TEXTS = [
    "The history of machine learning dates back to the 1950s when researchers explored whether computers could learn.",
    "Climate change requires coordinated international action to reduce greenhouse gas emissions globally.",
    "Quantum computing leverages quantum mechanics to process information in fundamentally new ways.",
    "The Renaissance was a period of cultural transformation in Italy during the 14th century.",
    "Natural language processing has been revolutionized by transformer architectures using self-attention.",
    "Democratic governance depends on informed citizens, free press, and accountable institutions.",
]

# WikiText-2 PPL
with open("/root/rivermind-data/wikitext/train.txt") as f: wiki = f.read()
test_texts = [wiki[i:i+500] for i in range(8000000, 8500000, 500) if len(wiki[i:i+500].strip()) > 100][:30]

@torch.no_grad()
def compute_ppl(model, texts):
    model.eval(); total_loss = 0.0; total_tokens = 0
    for text in texts:
        batch = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        out = model(**batch, labels=batch["input_ids"])
        total_loss += out.loss.item() * batch["input_ids"].numel()
        total_tokens += batch["input_ids"].numel()
    return float(np.exp(total_loss / max(total_tokens, 1)))

base_ppl = compute_ppl(model, test_texts)
print(f"WikiText-2 PPL: {base_ppl:.2f}", flush=True)

# ─── SN Weight-Level Diagnosis (NaN-safe) ───
@torch.no_grad()
def sn_diagnose_safe(model, texts, sigma=0.05):
    """Per-head SN with NaN filtering."""
    model.eval()
    all_head_dd = np.full((nl, nh), np.nan)
    all_head_cka = np.full((nl, nh), np.nan)
    valid_layers = 0

    for li in range(nl):
        try:
            layer = model.model.layers[li]
            attn = layer.self_attn
            k_proj = attn.k_proj; v_proj = attn.v_proj; q_proj = attn.q_proj
            orig_k = k_proj.weight.data.clone(); orig_v = v_proj.weight.data.clone()

            clean_outs = []; shared_outs = []; control_outs = []
            for text in texts[:4]:
                batch = tokenizer(text, return_tensors="pt", truncation=True, max_length=64)
                batch = {k: v.to(DEVICE) for k, v in batch.items()}
                B = batch["input_ids"].shape[0]; S = batch["input_ids"].shape[1]
                out = model(**batch, output_hidden_states=True)
                hs = out.hidden_states[li]

                q = q_proj(hs).view(B, S, nh, hd).transpose(1, 2)
                k = k_proj(hs).view(B, S, n_kv, hd).transpose(1, 2)
                v = v_proj(hs).view(B, S, n_kv, hd).transpose(1, 2)
                if nr > 1: k = k.repeat_interleave(nr, dim=1); v = v.repeat_interleave(nr, dim=1)
                a = F.softmax(q @ k.transpose(-2, -1) / hd**0.5, dim=-1)
                clean_outs.append((a @ v).mean(dim=2).cpu())

                k_noise = torch.randn_like(orig_k) * sigma
                v_noise = torch.randn_like(orig_v) * sigma
                k_proj.weight.data = orig_k + k_noise
                v_proj.weight.data = orig_v + v_noise
                k_s = k_proj(hs).view(B, S, n_kv, hd).transpose(1, 2)
                v_s = v_proj(hs).view(B, S, n_kv, hd).transpose(1, 2)
                if nr > 1: k_s = k_s.repeat_interleave(nr, dim=1); v_s = v_s.repeat_interleave(nr, dim=1)
                a_s = F.softmax(q @ k_s.transpose(-2, -1) / hd**0.5, dim=-1)
                shared_outs.append((a_s @ v_s).mean(dim=2).cpu())
                k_proj.weight.data = orig_k; v_proj.weight.data = orig_v

                k_noise_c = torch.zeros_like(orig_k); v_noise_c = torch.zeros_like(orig_v)
                for kv_i in range(n_kv):
                    ks = kv_i * hd; ke = (kv_i + 1) * hd
                    k_noise_c[ks:ke] = torch.randn(hd, dm, device=DEVICE) * sigma
                    v_noise_c[ks:ke] = torch.randn(hd, dm, device=DEVICE) * sigma
                k_proj.weight.data = orig_k + k_noise_c
                v_proj.weight.data = orig_v + v_noise_c
                k_c = k_proj(hs).view(B, S, n_kv, hd).transpose(1, 2)
                v_c = v_proj(hs).view(B, S, n_kv, hd).transpose(1, 2)
                if nr > 1: k_c = k_c.repeat_interleave(nr, dim=1); v_c = v_c.repeat_interleave(nr, dim=1)
                a_c = F.softmax(q @ k_c.transpose(-2, -1) / hd**0.5, dim=-1)
                control_outs.append((a_c @ v_c).mean(dim=2).cpu())
                k_proj.weight.data = orig_k; v_proj.weight.data = orig_v

            clean = torch.cat(clean_outs, dim=0).to(DEVICE)
            shared = torch.cat(shared_outs, dim=0).to(DEVICE)
            control = torch.cat(control_outs, dim=0).to(DEVICE)
            N_s = clean.shape[0]

            xn_s = F.normalize(shared.float(), dim=-1)
            xn_c = F.normalize(control.float(), dim=-1)
            sim_s = xn_s @ xn_s.transpose(-2, -1)
            sim_c = xn_c @ xn_c.transpose(-2, -1)
            eye = torch.eye(nh, device=DEVICE)

            for h in range(nh):
                mask = 1.0 - eye[h]
                dd_val = float(((sim_c[:, h, :] - sim_s[:, h, :]) * mask).sum() / max(mask.sum() * N_s, 1))
                if not np.isnan(dd_val):
                    all_head_dd[li, h] = dd_val

            xn_clean = F.normalize(clean.float(), dim=-1)
            for h in range(nh):
                ckas = [float((xn_clean[:, h, :] * xn_clean[:, h2, :]).sum(-1).mean().cpu())
                        for h2 in range(nh) if h2 != h]
                all_head_cka[li, h] = np.nanmean(ckas) if ckas else np.nan

            valid_layers += 1
        except Exception as e:
            if li % 8 == 0:
                print(f"  L{li}: SKIPPED ({e})", flush=True)

    print(f"Valid layers: {valid_layers}/{nl}", flush=True)
    return all_head_dd, all_head_cka

print("\n--- SN Diagnosis ---", flush=True)
head_dd, head_cka = sn_diagnose_safe(model, TEXTS, sigma=0.05)

# ─── GQA Analysis (NaN-safe) ───
head_to_kv = {h: h // nr for h in range(nh)}
within_dd = []; across_dd = []; within_cka = []; across_cka = []

for li in range(nl):
    for h1 in range(nh):
        for h2 in range(h1 + 1, nh):
            dd1, dd2 = head_dd[li, h1], head_dd[li, h2]
            ck1, ck2 = head_cka[li, h1], head_cka[li, h2]
            if np.isnan(dd1) or np.isnan(dd2): continue
            dd_diff = abs(dd1 - dd2)
            cka_diff = abs(ck1 - ck2) if not (np.isnan(ck1) or np.isnan(ck2)) else np.nan
            if head_to_kv[h1] == head_to_kv[h2]:
                within_dd.append(dd_diff)
                if not np.isnan(cka_diff): within_cka.append(cka_diff)
            else:
                across_dd.append(dd_diff)
                if not np.isnan(cka_diff): across_cka.append(cka_diff)

within_dd = np.array(within_dd); across_dd = np.array(across_dd)
within_cka = np.array(within_cka); across_cka = np.array(across_cka)

print(f"\n=== GQA Detection ===")
print(f"d_diff: within={within_dd.mean():.6f}±{within_dd.std():.6f} (n={len(within_dd)})")
print(f"        across={across_dd.mean():.6f}±{across_dd.std():.6f} (n={len(across_dd)})")
t_dd, p_dd = stats.ttest_ind(within_dd, across_dd)
from sklearn.metrics import roc_auc_score
labels = np.concatenate([np.zeros(len(within_dd)), np.ones(len(across_dd))])
scores_dd = np.concatenate([within_dd, across_dd])
auc_dd = roc_auc_score(labels, scores_dd)
print(f"  correct={within_dd.mean() < across_dd.mean()} t={t_dd:.2f} p={p_dd:.6f} AUC={auc_dd:.4f}")

print(f"CKA:    within={within_cka.mean():.4f}±{within_cka.std():.4f} (n={len(within_cka)})")
print(f"        across={across_cka.mean():.4f}±{across_cka.std():.4f} (n={len(across_cka)})")
scores_cka = np.concatenate([within_cka, across_cka])
labels_cka = np.concatenate([np.zeros(len(within_cka)), np.ones(len(across_cka))])
auc_cka = roc_auc_score(labels_cka, scores_cka)
print(f"  correct={within_cka.mean() < across_cka.mean()} AUC={auc_cka:.4f}")

# ─── Per-layer stats ───
layer_means = np.nanmean(head_dd, axis=1)
layer_stds = np.nanstd(head_dd, axis=1)
print(f"\nPer-layer d_diff: mean range [{np.nanmin(layer_means):+.4f}, {np.nanmax(layer_means):+.4f}]")
print(f"Per-layer d_diff: std range [{np.nanmin(layer_stds):.4f}, {np.nanmax(layer_stds):.4f}]")

# Detect layers with strongest GQA signal
kv_detection = np.zeros(nl)
for li in range(nl):
    w_dd = []; a_dd = []
    for h1 in range(nh):
        for h2 in range(h1+1, nh):
            if np.isnan(head_dd[li,h1]) or np.isnan(head_dd[li,h2]): continue
            diff = abs(head_dd[li,h1] - head_dd[li,h2])
            if head_to_kv[h1] == head_to_kv[h2]: w_dd.append(diff)
            else: a_dd.append(diff)
    if w_dd and a_dd:
        kv_detection[li] = float(np.mean(a_dd) - np.mean(w_dd))
top_layers = np.argsort(kv_detection)[::-1][:5]
print(f"Top-5 GQA-detecting layers: {list(top_layers)} (scores: {[f'{kv_detection[l]:.4f}' for l in top_layers]})")

# Save
result = {
    "model": "SmolLM3-3B", "year": 2025, "nl": nl, "nh": nh, "n_kv": n_kv, "gqa_ratio": nr,
    "base_ppl": base_ppl,
    "dd_within_mean": float(within_dd.mean()), "dd_within_std": float(within_dd.std()), "dd_within_n": len(within_dd),
    "dd_across_mean": float(across_dd.mean()), "dd_across_std": float(across_dd.std()), "dd_across_n": len(across_dd),
    "dd_auc": float(auc_dd), "dd_p": float(p_dd), "dd_correct": bool(within_dd.mean() < across_dd.mean()),
    "cka_within_mean": float(within_cka.mean()), "cka_across_mean": float(across_cka.mean()),
    "cka_auc": float(auc_cka),
    "layer_dd_mean": [float(x) for x in layer_means],
    "kv_detection_per_layer": [float(x) for x in kv_detection],
}
with open("/root/results/eval_smollm3_clean.json", "w") as f:
    json.dump(result, f, indent=2)

print(f"\n{'='*50}")
print(f"SmolLM3-3B CLEAN RESULTS:")
print(f"  WikiText-2 PPL: {base_ppl:.2f}")
print(f"  GQA Detection: AUC={auc_dd:.4f} p={p_dd:.6f}")
print(f"  CKA Detection: AUC={auc_cka:.4f}")
print(f"  Valid: {np.sum(~np.isnan(head_dd))}/{nl*nh} head values")
print(f"Saved to /root/results/eval_smollm3_clean.json")
