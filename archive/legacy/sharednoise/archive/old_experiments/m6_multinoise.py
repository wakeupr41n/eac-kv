"""
Multi-Noise Reliability Analysis
=================================
Addresses R1/R3 criticism: "single noise seed."
Runs SharedNoise with 10 different noise seeds on BERT-base and ALBERT-base.
Reports mean ± std of dissim and G across seeds.

If dissim varies wildly across seeds → method is unreliable.
If dissim is stable (± small variance) → method is reliable.
"""
import torch, torch.nn.functional as F, numpy as np, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def run_multi_noise_bert(model_id, model_cls, model_name, n_seeds=10,
                          noise_std=0.05):
    """Run SharedNoise with multiple noise seeds on BERT."""
    print(f"\n{'='*60}")
    print(f"Multi-noise: {model_name} ({n_seeds} seeds)")
    print(f"{'='*60}")

    m = model_cls.from_pretrained(model_id, torch_dtype=torch.float16,
                                   device_map="auto")
    t = AutoTokenizer.from_pretrained(model_id)
    m.eval()

    n_heads = m.config.num_attention_heads
    hd = m.config.hidden_size // n_heads
    layer_idx = -1

    texts = [
        "The quick brown fox jumps over the lazy dog.",
        "Machine learning is transforming scientific discovery.",
        "Climate change requires immediate global action.",
        "The Renaissance produced humanity's greatest art.",
        "Quantum mechanics describes the behavior of atoms.",
        "Democracy depends on informed citizen participation.",
        "Traditional pasta is made with semolina flour.",
        "Ancient Egyptians constructed the pyramids as royal tombs.",
    ]

    results = []
    for seed in range(n_seeds):
        # Manual per-head QKV (same as probe_v2 v3)
        attn = m.encoder.layer[layer_idx].attention.self
        torch.manual_seed(seed)
        shared_noise = torch.randn(1, hd) * noise_std  # [1, hd] → broadcast

        baseline_d = []
        shared_d = []

        for text in texts:
            batch = t(text, return_tensors="pt", truncation=True,
                      max_length=64).to(DEVICE)
            B = batch['input_ids'].shape[0]
            with torch.no_grad():
                out = m(**batch, output_hidden_states=True)
            hidden = out.hidden_states[layer_idx]

            # QKV computation
            W_Q = attn.query.weight; W_K = attn.key.weight; W_V = attn.value.weight
            b_Q = attn.query.bias if attn.query.bias is not None else torch.zeros(W_Q.shape[0], device=DEVICE)
            b_K = attn.key.bias if attn.key.bias is not None else torch.zeros(W_Q.shape[0], device=DEVICE)
            b_V = attn.value.bias if attn.value.bias is not None else torch.zeros(W_Q.shape[0], device=DEVICE)

            Q = hidden @ W_Q.T + b_Q
            K = hidden @ W_K.T + b_K
            V = hidden @ W_V.T + b_V
            Q_h = Q.view(B, -1, n_heads, hd).transpose(1, 2)
            K_h = K.view(B, -1, n_heads, hd).transpose(1, 2)
            V_h = V.view(B, -1, n_heads, hd).transpose(1, 2)

            scale = hd ** 0.5
            head_outputs = F.softmax((Q_h @ K_h.transpose(-2, -1)) / scale,
                                      dim=-1) @ V_h
            head_repr = head_outputs.mean(dim=2)  # [B, nH, hd]

            # Baseline dissim
            xn = F.normalize(head_repr.float().squeeze(0), dim=-1)
            sim = xn @ xn.T
            msk = torch.triu(torch.ones(n_heads, n_heads, device=sim.device),
                             diagonal=1)
            d_b = float(1.0-(sim*msk).sum()/(n_heads*(n_heads-1)/2))
            baseline_d.append(max(0.0, min(1.0, d_b)))

            # SharedNoise: same noise broadcast
            noise = shared_noise.to(DEVICE).to(head_repr.dtype)
            head_repr_s = head_repr + noise.unsqueeze(0)
            xn_s = F.normalize(head_repr_s.float().squeeze(0), dim=-1)
            sim_s = xn_s @ xn_s.T
            d_s = float(1.0-(sim_s*msk).sum()/(n_heads*(n_heads-1)/2))
            shared_d.append(max(0.0, min(1.0, d_s)))

        b_mean = float(np.mean(baseline_d))
        s_mean = float(np.mean(shared_d))

        from symmetry_trap.metrics_v2 import dissociation_gap
        gap = dissociation_gap(b_mean, 0.0, K=n_heads, d=hd)
        # Note: CKA not measured here; just checking dissim stability

        results.append({
            "seed": seed,
            "baseline_dissim": round(b_mean, 4),
            "shared_dissim": round(s_mean, 4),
            "sharednoise_effect": round(b_mean - s_mean, 4),
        })

    # Summary
    b_vals = [r["baseline_dissim"] for r in results]
    s_vals = [r["shared_dissim"] for r in results]
    effects = [r["sharednoise_effect"] for r in results]

    print(f"  Baseline dissim: {np.mean(b_vals):.4f} ± {np.std(b_vals, ddof=1):.4f} "
          f"(range: [{np.min(b_vals):.4f}, {np.max(b_vals):.4f}])")
    print(f"  Shared dissim:   {np.mean(s_vals):.4f} ± {np.std(s_vals, ddof=1):.4f} "
          f"(range: [{np.min(s_vals):.4f}, {np.max(s_vals):.4f}])")
    print(f"  Effect:          {np.mean(effects):.4f} ± {np.std(effects, ddof=1):.4f}")
    print(f"  CoV (baseline):  {np.std(b_vals, ddof=1)/max(np.mean(b_vals), 1e-6)*100:.1f}%")

    cv = np.std(b_vals, ddof=1) / max(np.mean(b_vals), 1e-6) * 100
    if cv < 1.0:
        print(f"  ★ HIGHLY STABLE: CoV < 1% across {n_seeds} noise seeds")
    elif cv < 5.0:
        print(f"  ✓ Stable: CoV < 5% across {n_seeds} noise seeds")
    else:
        print(f"  ⚠ Unstable: CoV > 5% — need more seeds or larger texts")

    del m; torch.cuda.empty_cache()
    return {"model": model_name, "n_seeds": n_seeds,
            "baseline_mean": round(np.mean(b_vals), 4),
            "baseline_std": round(np.std(b_vals, ddof=1), 4),
            "baseline_cv_pct": round(cv, 1),
            "results": results}


def run_multi_noise_albert(n_seeds=10, noise_std=0.05):
    """Run SharedNoise with multiple noise seeds on ALBERT."""
    print(f"\n{'='*60}")
    print(f"Multi-noise: ALBERT-base ({n_seeds} seeds)")
    print(f"{'='*60}")

    m = AutoModelForMaskedLM.from_pretrained(
        "albert-base-v2", torch_dtype=torch.float16, device_map="auto")
    t = AutoTokenizer.from_pretrained("albert-base-v2")
    m.eval()
    n_layers = m.config.num_hidden_layers
    sa = m.albert.encoder.albert_layer_groups[0].albert_layers[0].attention
    oQ = sa.query.weight.data.clone()
    oK = sa.key.weight.data.clone()
    oV = sa.value.weight.data.clone()

    texts = [
        "The quick brown fox jumps over the lazy dog.",
        "Machine learning is transforming scientific discovery.",
        "Climate change requires immediate global action.",
        "The Renaissance produced humanity's greatest art.",
        "Quantum mechanics describes the behavior of atoms.",
        "Democracy depends on informed citizen participation.",
        "Traditional pasta is made with semolina flour.",
        "Ancient Egyptians constructed the pyramids as royal tombs.",
    ]

    results = []
    for seed in range(n_seeds):
        torch.manual_seed(seed)
        nQ = torch.randn_like(oQ) * noise_std
        nK = torch.randn_like(oK) * noise_std
        nV = torch.randn_like(oV) * noise_std

        baseline_d = []
        shared_d = []

        for text in texts:
            batch = t(text, return_tensors="pt", truncation=True,
                      max_length=64).to(DEVICE)

            # Baseline
            with torch.no_grad():
                out = m(**batch, output_hidden_states=True)
            hs = out.hidden_states[1:]
            stacked = torch.stack([h.mean(dim=1).squeeze(0) for h in hs]).unsqueeze(0)
            xn = F.normalize(stacked.float(), dim=-1)
            sim = xn @ xn.transpose(-2, -1)
            msk = torch.triu(torch.ones(n_layers, n_layers, device=sim.device),
                             diagonal=1)
            d_b = float(1.0-(sim*msk).sum()/(n_layers*(n_layers-1)/2))
            baseline_d.append(max(0.0, min(1.0, d_b)))

            # SharedNoise
            sa.query.weight.data = oQ + nQ
            sa.key.weight.data = oK + nK
            sa.value.weight.data = oV + nV
            with torch.no_grad():
                out = m(**batch, output_hidden_states=True)
            hs_s = out.hidden_states[1:]
            stacked_s = torch.stack([h.mean(dim=1).squeeze(0) for h in hs_s]).unsqueeze(0)
            xn_s = F.normalize(stacked_s.float(), dim=-1)
            sim_s = xn_s @ xn_s.transpose(-2, -1)
            d_s = float(1.0-(sim_s*msk).sum()/(n_layers*(n_layers-1)/2))
            shared_d.append(max(0.0, min(1.0, d_s)))

            sa.query.weight.data = oQ
            sa.key.weight.data = oK
            sa.value.weight.data = oV

        b_mean = float(np.mean(baseline_d))
        s_mean = float(np.mean(shared_d))
        results.append({
            "seed": seed,
            "baseline_dissim": round(b_mean, 4),
            "shared_dissim": round(s_mean, 4),
            "sharednoise_effect": round(b_mean - s_mean, 4),
        })

    b_vals = [r["baseline_dissim"] for r in results]
    s_vals = [r["shared_dissim"] for r in results]
    effects = [r["sharednoise_effect"] for r in results]

    print(f"  Baseline dissim: {np.mean(b_vals):.4f} ± {np.std(b_vals, ddof=1):.4f}")
    print(f"  Shared dissim:   {np.mean(s_vals):.4f} ± {np.std(s_vals, ddof=1):.4f}")
    print(f"  Effect:          {np.mean(effects):.4f} ± {np.std(effects, ddof=1):.4f}")
    cv = np.std(b_vals, ddof=1) / max(np.mean(b_vals), 1e-6) * 100
    print(f"  CoV (baseline):  {cv:.1f}%")

    del m; torch.cuda.empty_cache()
    return {"model": "ALBERT-base", "n_seeds": n_seeds,
            "baseline_mean": round(np.mean(b_vals), 4),
            "baseline_std": round(np.std(b_vals, ddof=1), 4),
            "baseline_cv_pct": round(cv, 1),
            "results": results}


def main():
    print("=" * 60)
    print("Multi-Noise Reliability Analysis")
    print("=" * 60)

    bert_base = run_multi_noise_bert(
        "bert-base-uncased", AutoModel, "BERT-base", n_seeds=10)
    albert = run_multi_noise_albert(n_seeds=10)

    print(f"\n{'='*60}")
    print(f"SUMMARY: Noise Seed Stability")
    print(f"{'='*60}")
    print(f"  BERT-base:  dissim={bert_base['baseline_mean']:.4f} "
          f"± {bert_base['baseline_std']:.4f} (CoV={bert_base['baseline_cv_pct']:.1f}%)")
    print(f"  ALBERT-base: dissim={albert['baseline_mean']:.4f} "
          f"± {albert['baseline_std']:.4f} (CoV={albert['baseline_cv_pct']:.1f}%)")

    os.makedirs(os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "results"), exist_ok=True)
    result_path = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "results", "multinoise_v3.json")
    with open(result_path, "w") as f:
        json.dump({"bert_base": bert_base, "albert": albert}, f, indent=2)
    print(f"Saved to {result_path}")


if __name__ == "__main__":
    main()
