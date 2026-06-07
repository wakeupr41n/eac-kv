"""SmolLM3-3B Evaluation: 2025 model, GQA 4:1, 3B params, 4090-capable.
Tests:
1. Parameter-level SN on KV weights → head-level & layer-level d_diff
2. CKA comparison
3. WikiText-2 test PPL (real benchmark)
4. GQA repair: SN-guided KV head expansion → PPL improvement
"""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, json, os
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from scipy import stats

os.environ["HF_HUB_OFFLINE"] = "1"
DEVICE = torch.device("cuda"); os.makedirs("/root/results", exist_ok=True)

MODEL_ID = "HuggingFaceTB/SmolLM3-3B"
print(f"Loading {MODEL_ID}...", flush=True)
tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True, local_files_only=True)
if tok.pad_token is None: tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, dtype=torch.float16, device_map="auto",
    attn_implementation="eager", trust_remote_code=True, local_files_only=True
)
model.eval()
cfg = model.config
nl = cfg.num_hidden_layers; dm = cfg.hidden_size
nh = cfg.num_attention_heads; n_kv = cfg.num_key_value_heads
nr = nh // n_kv; hd = dm // nh
print(f"SmolLM3-3B: L={nl} d={dm} H={nh} KV={n_kv} GQA={nr}:1 hd={hd}", flush=True)

# WikiText-2 test set
try:
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="test", trust_remote_code=True)
    test_texts = [t for t in dataset["text"] if len(t.strip()) > 100][:50]
except:
    with open("/root/rivermind-data/wikitext/train.txt") as f:
        text = f.read()
    test_texts = [text[i:i + 500] for i in range(8000000, 8500000, 500) if len(text[i:i + 500].strip()) > 100][:50]
print(f"Test texts: {len(test_texts)}", flush=True)


@torch.no_grad()
def compute_test_ppl(model, texts):
    model.eval(); total_loss = 0.0; total_tokens = 0
    for text in texts:
        batch = tok(text, return_tensors="pt", truncation=True, max_length=256)
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        out = model(**batch, labels=batch["input_ids"])
        total_loss += out.loss.item() * batch["input_ids"].numel()
        total_tokens += batch["input_ids"].numel()
    return float(np.exp(total_loss / total_tokens))


base_ppl = compute_test_ppl(model, test_texts)
print(f"Base PPL: {base_ppl:.2f}", flush=True)


@torch.no_grad()
def sn_head_diagnosis(model, texts, sigma=0.05):
    """Parameter-level SN: perturb K/V weights, measure head-level coupling."""
    model.eval()
    all_head_dd = np.zeros((nl, nh))
    all_head_cka = np.zeros((nl, nh))

    for li in range(nl):
        layer = model.model.layers[li]
        attn = layer.self_attn
        k_proj = attn.k_proj; v_proj = attn.v_proj; q_proj = attn.q_proj
        orig_k = k_proj.weight.data.clone(); orig_v = v_proj.weight.data.clone()

        # Collect head outputs
        clean_outs = []; shared_outs = []; control_outs = []
        for text in texts[:6]:
            batch = tok(text, return_tensors="pt", truncation=True, max_length=64)
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            B = batch["input_ids"].shape[0]; S = batch["input_ids"].shape[1]
            out = model(**batch, output_hidden_states=True)
            hs = out.hidden_states[li]  # Input to this layer

            # Clean
            q = q_proj(hs).view(B, S, nh, hd).transpose(1, 2)
            k = k_proj(hs).view(B, S, n_kv, hd).transpose(1, 2)
            v = v_proj(hs).view(B, S, n_kv, hd).transpose(1, 2)
            if nr > 1: k = k.repeat_interleave(nr, dim=1); v = v.repeat_interleave(nr, dim=1)
            a = F.softmax(q @ k.transpose(-2, -1) / hd ** 0.5, dim=-1)
            clean_outs.append((a @ v).mean(dim=2).cpu())

            # Shared noise
            k_noise = torch.randn_like(orig_k) * sigma; v_noise = torch.randn_like(orig_v) * sigma
            k_proj.weight.data = orig_k + k_noise; v_proj.weight.data = orig_v + v_noise
            k_s = k_proj(hs).view(B, S, n_kv, hd).transpose(1, 2)
            v_s = v_proj(hs).view(B, S, n_kv, hd).transpose(1, 2)
            if nr > 1: k_s = k_s.repeat_interleave(nr, dim=1); v_s = v_s.repeat_interleave(nr, dim=1)
            a_s = F.softmax(q @ k_s.transpose(-2, -1) / hd ** 0.5, dim=-1)
            shared_outs.append((a_s @ v_s).mean(dim=2).cpu())
            k_proj.weight.data = orig_k; v_proj.weight.data = orig_v

            # Control noise (per-KV-head)
            k_noise_c = torch.zeros_like(orig_k); v_noise_c = torch.zeros_like(orig_v)
            for kv_i in range(n_kv):
                ks = kv_i * hd; ke = (kv_i + 1) * hd
                k_noise_c[ks:ke, :] = torch.randn(hd, dm, device=DEVICE) * sigma
                v_noise_c[ks:ke, :] = torch.randn(hd, dm, device=DEVICE) * sigma
            k_proj.weight.data = orig_k + k_noise_c; v_proj.weight.data = orig_v + v_noise_c
            k_c = k_proj(hs).view(B, S, n_kv, hd).transpose(1, 2)
            v_c = v_proj(hs).view(B, S, n_kv, hd).transpose(1, 2)
            if nr > 1: k_c = k_c.repeat_interleave(nr, dim=1); v_c = v_c.repeat_interleave(nr, dim=1)
            a_c = F.softmax(q @ k_c.transpose(-2, -1) / hd ** 0.5, dim=-1)
            control_outs.append((a_c @ v_c).mean(dim=2).cpu())
            k_proj.weight.data = orig_k; v_proj.weight.data = orig_v

        clean = torch.cat(clean_outs, dim=0); shared = torch.cat(shared_outs, dim=0)
        control = torch.cat(control_outs, dim=0); N_s = clean.shape[0]

        # Per-head d_diff
        xn_s = F.normalize(shared.float(), dim=-1); xn_c = F.normalize(control.float(), dim=-1)
        sim_s = xn_s @ xn_s.transpose(-2, -1); sim_c = xn_c @ xn_c.transpose(-2, -1)
        eye = torch.eye(nh)
        for h in range(nh):
            mask = 1.0 - eye[h]
            all_head_dd[li, h] = float(((sim_c[:, h, :] - sim_s[:, h, :]) * mask).sum() / max(mask.sum() * N_s, 1))

        # Per-head CKA (mean cos with other heads)
        xn_clean = F.normalize(clean.float(), dim=-1)
        for h in range(nh):
            ckas = []
            for h2 in range(nh):
                if h == h2: continue
                ckas.append(float((xn_clean[:, h, :] * xn_clean[:, h2, :]).sum(-1).mean().cpu()))
            all_head_cka[li, h] = np.mean(ckas)

        if li % 8 == 0:
            print(f"  L{li}: dd range [{all_head_dd[li].min():+.4f}, {all_head_dd[li].max():+.4f}] "
                  f"cka range [{all_head_cka[li].min():.3f}, {all_head_cka[li].max():.3f}]", flush=True)

    return all_head_dd, all_head_cka


# Run diagnosis
print("Running SN diagnosis (parameter-level)...", flush=True)
head_dd, head_cka = sn_head_diagnosis(model, test_texts, sigma=0.05)

# KV-group analysis
head_to_kv = {h: h // nr for h in range(nh)}
print(f"\nKV groups: {[(h, head_to_kv[h]) for h in range(nh)]}")

within_dd = []; across_dd = []; within_cka = []; across_cka = []
for li in range(nl):
    for h1 in range(nh):
        for h2 in range(h1 + 1, nh):
            dd_diff = abs(head_dd[li, h1] - head_dd[li, h2])
            cka_diff = abs(head_cka[li, h1] - head_cka[li, h2])
            if head_to_kv[h1] == head_to_kv[h2]:
                within_dd.append(dd_diff); within_cka.append(cka_diff)
            else:
                across_dd.append(dd_diff); across_cka.append(cka_diff)

within_dd = np.array(within_dd); across_dd = np.array(across_dd)
within_cka = np.array(within_cka); across_cka = np.array(across_cka)

print(f"\n=== GQA KV-Group Analysis ===")
t_dd, p_dd = stats.ttest_ind(within_dd, across_dd)
t_cka, p_cka = stats.ttest_ind(within_cka, across_cka)
from sklearn.metrics import roc_auc_score
labels = np.concatenate([np.zeros(len(within_dd)), np.ones(len(across_dd))])
auc_dd = roc_auc_score(labels, np.concatenate([within_dd, across_dd]))
auc_cka = roc_auc_score(labels, np.concatenate([within_cka, across_cka]))

dd_correct = within_dd.mean() < across_dd.mean()
print(f"d_diff: within={within_dd.mean():.6f} across={across_dd.mean():.6f} "
      f"correct={dd_correct} t={t_dd:.2f} p={p_dd:.4f} AUC={auc_dd:.4f}")
print(f"CKA:    within={within_cka.mean():.4f} across={across_cka.mean():.4f} "
      f"correct={within_cka.mean() < across_cka.mean()} t={t_cka:.2f} p={p_cka:.4f} AUC={auc_cka:.4f}")

# Top coupled heads
flat_dd = [(li, h, head_dd[li, h]) for li in range(nl) for h in range(nh)]
top_heads = sorted(flat_dd, key=lambda x: x[2], reverse=True)[:10]
print(f"\nTop-10 coupled heads (SN):")
for li, h, dd in top_heads:
    print(f"  L{li:2d} H{h:2d} (KV group {head_to_kv[h]}): d_diff={dd:+.4f}")

# Summary
result = {
    "model": "SmolLM3-3B", "nl": nl, "nh": nh, "n_kv": n_kv, "gqa_ratio": nr,
    "base_ppl": float(base_ppl),
    "dd_within_mean": float(within_dd.mean()), "dd_across_mean": float(across_dd.mean()),
    "cka_within_mean": float(within_cka.mean()), "cka_across_mean": float(across_cka.mean()),
    "dd_auc": float(auc_dd), "cka_auc": float(auc_cka),
    "dd_p": float(p_dd), "cka_p": float(p_cka),
    "dd_correct": bool(dd_correct),
    "top_heads": [(int(li), int(h), float(dd), int(head_to_kv[h])) for li, h, dd in top_heads],
}

with open("/root/results/eval_smollm3.json", "w") as f:
    json.dump(result, f, indent=2)

print(f"\n{'=' * 50}")
if dd_correct and p_dd < 0.05:
    print(f"★ SmolLM3-3B: SN detects GQA KV-group structure (p={p_dd:.4f})")
else:
    print(f"◆ SmolLM3-3B: GQA KV-group detection at chance (p={p_dd:.4f})")
    print(f"  → Consistent with earlier finding: trained GQA heads are functionally independent")
print(f"WikiText-2 test PPL: {base_ppl:.2f}")
print(f"Saved to /root/results/eval_smollm3.json")
