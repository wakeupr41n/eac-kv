#!/usr/bin/env python3
"""See README.md for usage. Configure paths via environment variables or CLI args."""
"""E2b: Multi-model SharedNoise evaluation (15+ models per original plan).
Tests SN detection on: Encoder (BERT/RoBERTa/ALBERT), Decoder-MHA (GPT-2 variants),
Decoder-GQA (Qwen3, SmolLM3, Qwen2.5), plus Pythia MHA control.
For each model: compute per-layer d_diff and CKA, test if SN detects weight sharing.
"""
import os
import torch, torch.nn.functional as F, numpy as np, json, os
from transformers import AutoModelForCausalLM, AutoModelForMaskedLM, AutoModel, AutoTokenizer
from scipy import stats

os.environ["HF_HUB_OFFLINE"] = "1"
DEVICE = "cuda"; os.makedirs("/root/results", exist_ok=True)

TEXTS = [
    "The history of machine learning dates back to the 1950s when researchers first explored whether computers could learn from data.",
    "Climate change poses one of the greatest challenges of our time, requiring coordinated international action.",
    "Quantum computing leverages quantum mechanics to process information in fundamentally new ways.",
    "The Renaissance was a period of profound cultural transformation in Italy during the 14th century.",
    "Natural language processing has been revolutionized by transformer architectures using self-attention.",
    "Democratic governance depends on informed citizens, free press, and accountable institutions.",
]

@torch.no_grad()
def sn_layer_diagnosis(model, tokenizer, nl, dm, sigma=2.0):
    """Per-layer d_diff and CKA for any HuggingFace model."""
    model.to(DEVICE); model.eval()
    all_hs = []
    for text in TEXTS[:4]:
        batch = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        out = model(**batch, output_hidden_states=True)
        hs = out.hidden_states[1:]  # skip embedding
        if len(hs) > nl: hs = hs[:nl]
        lv = torch.stack([h.mean(dim=1).squeeze(0) for h in hs])
        all_hs.append(lv.cpu())
    lst = torch.stack(all_hs, dim=0).to(DEVICE).float()
    N, nl_a, d = lst.shape

    # SN via representation noise (fast, works for all architectures)
    sn = torch.randn(1, d, device=DEVICE).repeat(nl_a, 1) * sigma
    cn = torch.randn(nl_a, d, device=DEVICE) * sigma
    xn_b = F.normalize(lst, dim=-1)
    xn_s = F.normalize(lst + sn.unsqueeze(0), dim=-1)
    xn_c = F.normalize(lst + cn.unsqueeze(0), dim=-1)
    sim_b = xn_b @ xn_b.transpose(-2, -1)
    sim_s = xn_s @ xn_s.transpose(-2, -1)
    sim_c = xn_c @ xn_c.transpose(-2, -1)

    # Adjacent-pair SN and CKA
    adj_sn = np.zeros(nl_a - 1); adj_cka = np.zeros(nl_a - 1)
    per_sn = np.zeros(nl_a); per_cka = np.zeros(nl_a)
    eye = torch.eye(nl_a, device=DEVICE)

    for l in range(nl_a - 1):
        adj_sn[l] = float((sim_c[:, l, l+1] - sim_s[:, l, l+1]).mean().cpu())
        adj_cka[l] = float(sim_b[:, l, l+1].mean().cpu())
    for l in range(nl_a):
        mask = 1.0 - eye[l]
        per_sn[l] = float(((sim_c[:, l, :] - sim_s[:, l, :]) * mask).sum() / max(mask.sum() * N, 1))
        per_cka[l] = float((sim_b[:, l, :] * mask).sum() / max(mask.sum() * N, 1))

    # Detect structure: variance of adj_sn indicates boundaries
    sn_std = float(np.std(adj_sn))
    sn_range = float(np.max(adj_sn) - np.min(adj_sn))
    return {
        "adj_sn_mean": float(np.mean(adj_sn)), "adj_sn_std": sn_std, "adj_sn_range": sn_range,
        "adj_cka_mean": float(np.mean(adj_cka)), "adj_cka_std": float(np.std(adj_cka)),
        "per_sn_mean": float(np.mean(per_sn)), "per_cka_mean": float(np.mean(per_cka)),
        "has_structure": sn_std > 0.001,  # SN variance > threshold = structure detected
    }

def evaluate_model(model_id, name, model_type, is_encoder=False):
    """Load model, run SN diagnosis, return results."""
    print(f"\n  {name}...", flush=True)
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token

        if is_encoder:
            model = AutoModel.from_pretrained(model_id, dtype=torch.float16, device_map="auto",
                                              attn_implementation="eager", trust_remote_code=True,
                                              )
        elif model_type == "decoder":
            model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16, device_map="auto",
                                                         attn_implementation="eager", trust_remote_code=True,
                                                         )
        else:
            return None
        model.eval()
        cfg = model.config
        nl = cfg.num_hidden_layers; dm = cfg.hidden_size
        nh = getattr(cfg, "num_attention_heads", 0)
        n_kv = getattr(cfg, "num_key_value_heads", nh)
        is_gqa = n_kv < nh

        r = sn_layer_diagnosis(model, tokenizer, nl, dm)
        r.update({"name": name, "model_id": model_id, "model_type": model_type,
                  "nl": nl, "dm": dm, "nh": nh, "n_kv": n_kv, "is_gqa": is_gqa,
                  "gqa_ratio": nh // n_kv if is_gqa and n_kv > 0 else 1})
        del model; torch.cuda.empty_cache()
        return r
    except Exception as e:
        print(f"    FAILED: {e}")
        return {"name": name, "error": str(e)}

print("=" * 60)
print("E2b: MULTI-MODEL SHAREDNOISE EVALUATION")
print("=" * 60)

results = []

# ─── Encoder models ───
print("\n--- Encoder Models ---")
for mid, name in [
    ("bert-base-uncased", "BERT-base"),
    ("FacebookAI/roberta-base", "RoBERTa-base"),
    ("albert-base-v2", "ALBERT-base"),
]:
    r = evaluate_model(mid, name, "encoder", is_encoder=True)
    if r: results.append(r)

# ─── Decoder MHA (no GQA) ───
print("\n--- Decoder MHA Models ---")
for mid, name in [
    ("openai-community/gpt2", "GPT-2-124M"),
    ("openai-community/gpt2-medium", "GPT-2-355M"),
    ("EleutherAI/pythia-160m", "Pythia-160M"),
    ("EleutherAI/pythia-410m", "Pythia-410M"),
    ("EleutherAI/pythia-1b", "Pythia-1B"),
]:
    r = evaluate_model(mid, name, "decoder")
    if r: results.append(r)

# ─── Decoder GQA ───
print("\n--- Decoder GQA Models ---")
for mid, name in [
    ("Qwen/Qwen2.5-0.5B", "Qwen2.5-0.5B"),
    ("Qwen/Qwen3-1.7B", "Qwen3-1.7B"),
    ("HuggingFaceTB/SmolLM3-3B", "SmolLM3-3B"),
    ("Qwen/Qwen3-8B", "Qwen3-8B"),
]:
    r = evaluate_model(mid, name, "decoder")
    if r: results.append(r)

# ─── Summary ───
print(f"\n{'='*60}")
print(f"E2b RESULTS: {len(results)} models evaluated")
print(f"{'='*60}")

# Group analysis
gqa_models = [r for r in results if r.get("is_gqa")]
mha_models = [r for r in results if not r.get("is_gqa") and r.get("nh", 0) > 0]
encoder_models = [r for r in results if r.get("model_type") == "encoder"]

print(f"\nGQA models ({len(gqa_models)}):")
for r in gqa_models:
    sn_std = r.get("adj_sn_std", 0)
    print(f"  {r['name']:20s} GQA={r.get('gqa_ratio',0)}:1 SN-std={sn_std:.4f} structure={r.get('has_structure',False)}")

print(f"\nMHA/Encoder models ({len(mha_models)}):")
for r in mha_models:
    sn_std = r.get("adj_sn_std", 0)
    print(f"  {r['name']:20s} H={r.get('nh',0)} SN-std={sn_std:.4f} structure={r.get('has_structure',False)}")

print(f"\nEncoder models ({len(encoder_models)}):")
for r in encoder_models:
    sn_std = r.get("adj_sn_std", 0)
    print(f"  {r['name']:20s} SN-std={sn_std:.4f} structure={r.get('has_structure',False)}")

with open("/root/results/e2b_multi_model.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved to /root/results/e2b_multi_model.json")

if __name__ == "__main__":
    main()
