"""CRITICAL V4: Direct pairwise d_diff for GQA dissociation.
V3 issue: "pairwise difference of per-head d_diff" collapses values to ~0.001 range.
V4 fix: Direct pairwise d_diff[h1,h2] = how much cos(h1,h2) changes under shared vs control K/V noise.
Within-KV pairs should show LARGER d_diff (shared K/V noise couples them more).
This gives values in cos_sim change units (~0.01-0.1 range).
"""
import torch, torch.nn.functional as F, numpy as np, json, os
from transformers import AutoModelForCausalLM, AutoTokenizer
from scipy import stats

os.environ["HF_HUB_OFFLINE"] = "1"
DEVICE = "cuda"; os.makedirs("/root/results", exist_ok=True)

TEXTS = [
    "The history of machine learning dates back to the 1950s when researchers first explored whether computers could learn from data.",
    "Climate change poses one of the greatest challenges of our time, requiring coordinated international action.",
    "Quantum computing leverages the principles of quantum mechanics to process information in fundamentally new ways.",
    "The Renaissance was a period of profound cultural and intellectual transformation in Italy during the 14th century.",
    "Natural language processing has been revolutionized by the introduction of transformer architectures using self-attention.",
    "Democratic governance depends on an informed citizenry, free press, and institutions that ensure accountability.",
]


@torch.no_grad()
def test_direct_pairwise(model_id, name, sigmas=[0.05, 0.10, 0.25, 0.50]):
    """Direct pairwise d_diff: for each head pair, measure cos_sim change under shared vs control K/V noise."""
    print(f"\n{'=' * 50}")
    print(f"V4 DIRECT PAIRWISE: {name}")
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
    nr = nh // n_kv; hd = dm // nh
    print(f"L={nl} H={nh} KV={n_kv} ratio={nr}:1 hd={hd}", flush=True)

    head_to_kv = {h: h // nr for h in range(nh)}
    # Ground truth: same KV group or not
    same_group = np.zeros((nh, nh), dtype=bool)
    for h1 in range(nh):
        for h2 in range(nh):
            same_group[h1, h2] = (head_to_kv[h1] == head_to_kv[h2])

    all_results = {}

    for sigma in sigmas:
        print(f"\n--- σ={sigma} ---", flush=True)

        # Per layer: collect pairwise d_diff
        layer_within = []  # d_diff values for same-KV pairs
        layer_across = []  # d_diff values for diff-KV pairs
        layer_cka_within = []
        layer_cka_across = []

        for li in range(nl):
            attn = model.model.layers[li].self_attn
            k_proj = attn.k_proj; v_proj = attn.v_proj; q_proj = attn.q_proj
            orig_k = k_proj.weight.data.clone(); orig_v = v_proj.weight.data.clone()

            for text in TEXTS:
                batch = tok(text, return_tensors="pt", truncation=True, max_length=64)
                batch = {k: v.to(DEVICE) for k, v in batch.items()}
                B = batch["input_ids"].shape[0]; S = batch["input_ids"].shape[1]

                out = model(**batch, output_hidden_states=True)
                hs = out.hidden_states[li]  # input to this layer

                # Q is independent per head (not shared)
                q = q_proj(hs).view(B, S, nh, hd).transpose(1, 2)  # (B, nh, S, hd)

                # --- COMPUTE HEAD OUTPUTS: clean, shared, control ---
                def head_outs(k_w, v_w):
                    k = F.linear(hs, k_w).view(B, S, n_kv, hd).transpose(1, 2)
                    v = F.linear(hs, v_w).view(B, S, n_kv, hd).transpose(1, 2)
                    if nr > 1:
                        k = k.repeat_interleave(nr, dim=1); v = v.repeat_interleave(nr, dim=1)
                    attn_w = F.softmax(q @ k.transpose(-2, -1) / hd**0.5, dim=-1)
                    return (attn_w @ v).mean(dim=2)  # (B, nh, hd), mean over seq

                clean = head_outs(orig_k, orig_v)  # (B, nh, hd)

                # Shared noise: same perturbation to ALL rows of k_proj, v_proj
                k_noise_s = torch.randn_like(orig_k) * sigma
                v_noise_s = torch.randn_like(orig_v) * sigma
                shared = head_outs(orig_k + k_noise_s, orig_v + v_noise_s)

                # Control noise: independent perturbation per KV head
                k_noise_c = torch.zeros_like(orig_k)
                v_noise_c = torch.zeros_like(orig_v)
                for kv_idx in range(n_kv):
                    ks = kv_idx * hd; ke = (kv_idx + 1) * hd
                    k_noise_c[ks:ke, :] = torch.randn(hd, dm, device=DEVICE) * sigma
                    v_noise_c[ks:ke, :] = torch.randn(hd, dm, device=DEVICE) * sigma
                control = head_outs(orig_k + k_noise_c, orig_v + v_noise_c)

                # --- Pairwise d_diff ---
                # For each head pair, compute cos_sim under shared and control
                def pairwise_cos(head_out):
                    xn = F.normalize(head_out.float(), dim=-1)
                    return xn @ xn.transpose(-2, -1)  # (B, nh, nh)

                cos_clean = pairwise_cos(clean)
                cos_shared = pairwise_cos(shared)
                cos_control = pairwise_cos(control)

                # d_diff[h1,h2] = cos_control[h1,h2] - cos_shared[h1,h2]
                # If shared noise makes h1,h2 MORE similar (cos_shared > cos_control), d_diff is negative
                # If shared noise makes h1,h2 LESS similar, d_diff is positive
                # For within-KV pairs: shared K/V noise should make them MORE similar (same perturbed KV)
                # → cos_shared > cos_control → d_diff NEGATIVE
                # For across-KV pairs: shared noise affects them differently → smaller effect
                dd_matrix = cos_control - cos_shared  # (B, nh, nh)

                for h1 in range(nh):
                    for h2 in range(h1 + 1, nh):
                        dd_val = float(dd_matrix[:, h1, h2].mean().cpu())
                        cka_val = float(cos_clean[:, h1, h2].mean().cpu())  # clean cos_sim as proxy
                        if same_group[h1, h2]:
                            layer_within.append(dd_val)
                            layer_cka_within.append(cka_val)
                        else:
                            layer_across.append(dd_val)
                            layer_cka_across.append(cka_val)

            if li % 6 == 0 and len(layer_within) > 0:
                wi = np.array(layer_within[-200:]); ac = np.array(layer_across[-200:])
                print(f"  L{li:2d} σ={sigma}: dd within={wi.mean():+.4f} across={ac.mean():+.4f} "
                      f"Δ={wi.mean()-ac.mean():+.4f} | cos within={np.mean(layer_cka_within[-200:]):.3f} "
                      f"across={np.mean(layer_cka_across[-200:]):.3f}", flush=True)

        within_arr = np.array(layer_within); across_arr = np.array(layer_across)
        cka_within_arr = np.array(layer_cka_within); cka_across_arr = np.array(layer_cka_across)

        # Remove NaN
        within_arr = within_arr[~np.isnan(within_arr)]
        across_arr = across_arr[~np.isnan(across_arr)]

        t_dd, p_dd = stats.ttest_ind(within_arr, across_arr)
        d_dd = (within_arr.mean() - across_arr.mean()) / max(np.sqrt((within_arr.var()+across_arr.var())/2), 1e-10)

        # For d_diff: within-KV pairs should have MORE NEGATIVE d_diff (shared noise couples them more)
        # So within < across is correct (more negative = larger effect of shared coupling)
        dd_correct = within_arr.mean() < across_arr.mean()

        from sklearn.metrics import roc_auc_score
        labels = np.concatenate([np.zeros(len(within_arr)), np.ones(len(across_arr))])
        all_scores = np.concatenate([within_arr, across_arr])
        auc_dd = roc_auc_score(labels, all_scores) if len(np.unique(labels)) > 1 else 0.5

        # For AUC: if within < across (more negative), we need to flip
        if dd_correct:
            auc_dd = 1 - auc_dd  # flip because within values are lower

        print(f"\n  σ={sigma} FINAL:")
        print(f"  d_diff PAIRWISE: within={within_arr.mean():+.6f} across={across_arr.mean():+.6f} "
              f"within<across={dd_correct} t={t_dd:.2f} p={p_dd:.6f} d={d_dd:.3f} AUC={auc_dd:.4f}")
        print(f"  CKA (cos_sim):  within={cka_within_arr.mean():.4f} across={cka_across_arr.mean():.4f}")

        all_results[sigma] = {
            "dd_within_mean": float(within_arr.mean()),
            "dd_across_mean": float(across_arr.mean()),
            "dd_correct": bool(dd_correct),
            "dd_t": float(t_dd), "dd_p": float(p_dd), "dd_d": float(d_dd),
            "dd_auc": float(auc_dd),
            "cos_within": float(cka_within_arr.mean()),
            "cos_across": float(cka_across_arr.mean()),
        }

    del model; torch.cuda.empty_cache()
    return all_results


# Main
print("=" * 60)
print("CRITICAL V4: Direct Pairwise d_diff")
print("=" * 60)

results = {}
for sigma in [0.05, 0.10, 0.25, 0.50, 1.0]:
    try:
        r = test_direct_pairwise("Qwen/Qwen2.5-0.5B", "Qwen2.5-0.5B", sigmas=[sigma])
        results.update(r)
    except Exception as e:
        import traceback
        print(f"σ={sigma} FAILED: {e}\n{traceback.format_exc()}", flush=True)

with open("/root/results/critical_v4.json", "w") as f:
    class NpEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, np.bool_): return bool(obj)
            if isinstance(obj, np.integer): return int(obj)
            if isinstance(obj, np.floating): return float(obj)
            return super().default(obj)

    json.dump(results, f, indent=2, cls=NpEncoder)

print(f"\n=== FINAL SUMMARY ===")
for sigma, r in sorted(results.items()):
    dd_w = r['dd_within_mean']; dd_a = r['dd_across_mean']
    print(f"σ={sigma}: d_diff within={dd_w:+.6f} across={dd_a:+.6f} "
          f"correct={r['dd_correct']} p={r['dd_p']:.4f} AUC={r['dd_auc']:.4f}")
print(f"Saved.")
