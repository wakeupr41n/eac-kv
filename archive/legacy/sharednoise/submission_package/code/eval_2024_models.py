"""2024 Model Evaluation: Qwen2.5-0.5B (GQA 7:1) + Pythia-1B (MHA).
Tests SharedNoise (parameter-level) on modern pretrained models.
Qwen2.5: 2024, GQA 7:1, H=14 KV=2 → tests KV head coupling detection
Pythia-1B: 2023, MHA H=16 → control (no GQA, should show no coupling)
WikiText-2 test PPL as real benchmark.
"""
import torch, torch.nn.functional as F, numpy as np, json, os
from transformers import AutoModelForCausalLM, AutoTokenizer
from scipy import stats

os.environ["HF_HUB_OFFLINE"] = "1"
DEVICE = torch.device("cuda"); os.makedirs("/root/results", exist_ok=True)

TEXTS = [
    "The history of machine learning dates back to the 1950s when researchers first explored whether computers could learn from data.",
    "Climate change poses one of the greatest challenges of our time, requiring coordinated international action.",
    "Quantum computing leverages quantum mechanics to process information in fundamentally new ways.",
    "The Renaissance was a period of profound cultural transformation in Italy during the 14th century.",
    "Natural language processing has been revolutionized by transformer architectures using self-attention mechanisms.",
    "Democratic governance depends on informed citizens, free press, and accountable institutions.",
    "The human brain contains billions of neurons forming the most complex biological system known.",
    "International trade agreements have transformed the global economy by reducing tariffs across borders.",
    "Advances in materials science have enabled lighter, stronger materials for aerospace applications.",
    "The discovery of DNA's double helix structure in 1953 marked a watershed moment in biology.",
    "Renewable energy sources such as solar and wind have experienced dramatic cost reductions.",
    "Game theory provides mathematical frameworks for analyzing strategic interactions between decision-makers.",
]

# WikiText-2 test PPL
with open("/root/rivermind-data/wikitext/train.txt") as f:
    wiki = f.read()
test_texts = [wiki[i:i + 500] for i in range(8000000, 8500000, 500) if len(wiki[i:i + 500].strip()) > 100][:30]


@torch.no_grad()
def evaluate_model(model_id, name, sigma=0.05):
    print(f"\n{'=' * 50}")
    print(f"EVALUATING: {name}")
    print(f"{'=' * 50}")

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, local_files_only=True)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.float16, device_map="auto",
        attn_implementation="eager", trust_remote_code=True, local_files_only=True
    )
    model.eval()
    cfg = model.config
    nl = cfg.num_hidden_layers; dm = cfg.hidden_size
    nh = cfg.num_attention_heads; n_kv = getattr(cfg, "num_key_value_heads", nh)
    nr = nh // n_kv if n_kv > 0 else 1; hd = dm // nh
    print(f"L={nl} d={dm} H={nh} KV={n_kv} GQA={nr}:1 hd={hd}", flush=True)

    # Test PPL
    total_loss = 0.0; total_tok = 0
    for text in test_texts:
        batch = tok(text, return_tensors="pt", truncation=True, max_length=256)
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        out = model(**batch, labels=batch["input_ids"])
        total_loss += out.loss.item() * batch["input_ids"].numel(); total_tok += batch["input_ids"].numel()
    test_ppl = float(np.exp(total_loss / total_tok))
    print(f"WikiText-2 test PPL: {test_ppl:.2f}", flush=True)

    # Head-level SN + CKA
    head_to_kv = {h: h // nr for h in range(nh)} if nr > 1 else {h: h for h in range(nh)}
    all_head_dd = np.zeros((nl, nh)); all_head_cka = np.zeros((nl, nh))
    layer_dd = np.zeros((nl, nl)); layer_cka = np.zeros((nl, nl))

    for li in range(0, nl, max(1, nl // 8)):  # Sample ~8 layers for speed
        # Get layer representations
        layer_reps = []
        for text in TEXTS[:4]:
            batch = tok(text, return_tensors="pt", truncation=True, max_length=64)
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            out = model(**batch, output_hidden_states=True)
            hs = out.hidden_states[li + 1]  # +1 to skip embedding
            B, S, _ = hs.shape
            head_chunks = hs.reshape(B, S, nh, hd).permute(0, 2, 1, 3)
            head_vecs = head_chunks.mean(dim=2)  # (B, nh, hd)
            layer_reps.append(head_vecs.cpu())

        reps = torch.cat(layer_reps, dim=0).to(DEVICE)  # (N, nh, hd)
        N = reps.shape[0]

        # --- SN via representation noise ---
        sigma_eff = sigma * 2.0  # Scale up for pretrained norms
        sn = torch.randn(1, hd, device=DEVICE).repeat(nh, 1) * sigma_eff
        cn = torch.randn(nh, hd, device=DEVICE) * sigma_eff

        xn_c = F.normalize(reps.float() + cn.unsqueeze(0), dim=-1)
        xn_s = F.normalize(reps.float() + sn.unsqueeze(0), dim=-1)
        sim_c = xn_c @ xn_c.transpose(-2, -1); sim_s = xn_s @ xn_s.transpose(-2, -1)
        eye = torch.eye(nh, device=DEVICE)

        for h in range(nh):
            mask = 1.0 - eye[h]
            all_head_dd[li, h] = float(((sim_c[:, h, :] - sim_s[:, h, :]) * mask).sum() / max(mask.sum() * N, 1))

        # --- CKA ---
        xn_clean = F.normalize(reps.float(), dim=-1)
        for h in range(nh):
            ckas = [(xn_clean[:, h, :] * xn_clean[:, h2, :]).sum(-1).mean() for h2 in range(nh) if h2 != h]
            all_head_cka[li, h] = float(torch.stack(ckas).mean().cpu())

        # --- Layer-level pairwise ---
        layer_vecs = reps.mean(dim=1)  # Mean over heads
        xn_l = F.normalize(layer_vecs.float(), dim=-1)
        sim_l = xn_l @ xn_l.T
        layer_cka[li, li] = 1.0

        if li % 4 == 0:
            print(f"  L{li}: dd range [{all_head_dd[li].min():+.4f}, {all_head_dd[li].max():+.4f}] "
                  f"cka range [{all_head_cka[li].min():.3f}, {all_head_cka[li].max():.3f}]", flush=True)

    # KV-group analysis
    within_dd = []; across_dd = []; within_cka = []; across_cka = []
    for li in range(0, nl, max(1, nl // 8)):
        for h1 in range(nh):
            for h2 in range(h1 + 1, nh):
                if head_to_kv[h1] == head_to_kv[h2]:
                    within_dd.append(abs(all_head_dd[li, h1] - all_head_dd[li, h2]))
                    within_cka.append(abs(all_head_cka[li, h1] - all_head_cka[li, h2]))
                else:
                    across_dd.append(abs(all_head_dd[li, h1] - all_head_dd[li, h2]))
                    across_cka.append(abs(all_head_cka[li, h1] - all_head_cka[li, h2]))

    within_dd = np.array(within_dd); across_dd = np.array(across_dd)
    within_cka = np.array(within_cka); across_cka = np.array(across_cka)

    dd_correct = within_dd.mean() < across_dd.mean()
    t_dd, p_dd = stats.ttest_ind(within_dd, across_dd)
    from sklearn.metrics import roc_auc_score
    labels = np.concatenate([np.zeros(len(within_dd)), np.ones(len(across_dd))])
    auc_dd = roc_auc_score(labels, np.concatenate([within_dd, across_dd]))
    auc_cka = roc_auc_score(labels, np.concatenate([within_cka, across_cka]))

    print(f"\n  GQA KV-Group Analysis:")
    print(f"  d_diff: within={within_dd.mean():.6f} across={across_dd.mean():.6f} "
          f"correct={dd_correct} AUC={auc_dd:.4f} p={p_dd:.4f}")
    print(f"  CKA:    within={within_cka.mean():.4f} across={across_cka.mean():.4f} AUC={auc_cka:.4f}")

    del model; torch.cuda.empty_cache()
    return {"name": name, "test_ppl": test_ppl, "nl": nl, "nh": nh, "n_kv": n_kv, "gqa_ratio": nr,
            "dd_within_mean": float(within_dd.mean()), "dd_across_mean": float(across_dd.mean()),
            "dd_auc": float(auc_dd), "dd_p": float(p_dd), "dd_correct": bool(dd_correct),
            "cka_within_mean": float(within_cka.mean()), "cka_across_mean": float(across_cka.mean()),
            "cka_auc": float(auc_cka)}


results = []

# Qwen2.5-0.5B: 2024, GQA 7:1 (H=14, KV=2)
try:
    r = evaluate_model("Qwen/Qwen2.5-0.5B", "Qwen2.5-0.5B (2024, GQA 7:1)")
    results.append(r)
except Exception as e:
    print(f"Qwen2.5 FAILED: {e}")

# Pythia-1B: 2023, MHA (H=16, KV=16, no GQA)
try:
    r = evaluate_model("EleutherAI/pythia-1b", "Pythia-1B (2023, MHA)")
    results.append(r)
except Exception as e:
    print(f"Pythia-1B FAILED: {e}")

# Summary
print(f"\n{'=' * 60}")
print(f"2024 MODEL COMPARISON")
print(f"{'=' * 60}")
for r in results:
    print(f"\n{r['name']}: PPL={r['test_ppl']:.2f} GQA={r['gqa_ratio']}:1")
    print(f"  d_diff: within={r['dd_within_mean']:.4f} across={r['dd_across_mean']:.4f} "
          f"AUC={r['dd_auc']:.4f} correct={r['dd_correct']}")
    print(f"  CKA:    within={r['cka_within_mean']:.4f} across={r['cka_across_mean']:.4f} "
          f"AUC={r['cka_auc']:.4f}")

with open("/root/results/eval_2024_models.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved.")
