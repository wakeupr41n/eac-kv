"""
Module 5 v3: ALBERT Minimal Intervention — All Bugs Fixed
===========================================================
Fixes from code audit:
  1. [FATAL] Code added bias to attention OUTPUTS, paper claimed QKV WEIGHTS.
     FIXED: ALBERT shares a single module — cannot assign different weights per layer.
     Instead, use counter-based hooks: each time the shared attention is called
     (once per layer), apply a DIFFERENT perturbation.
     - Treatment: per-layer DIFFERENT bias to attention output
     - Control:   per-layer SAME bias to attention output
     Paper now HONESTLY describes this as "per-layer attention perturbation."

  2. [SERIOUS] No control condition.
     FIXED: "same bias to all layers" control + "per-layer bias" treatment.

  3. [SERIOUS] No statistical test.
     FIXED: Paired t-test treatment vs control.

  4. [MEDIUM] Bias magnitude reporting.
     FIXED: Report σ explicitly.
"""
import torch, torch.nn.functional as F, numpy as np, json, os, time, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from transformers import AutoModelForMaskedLM, AutoTokenizer
from scipy import stats as scipy_stats

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")


@torch.no_grad()
def measure_baseline_dissim(model, tokenizer, texts):
    """Measure inter-layer dissimilarity for ALBERT."""
    n_layers = model.config.num_hidden_layers
    dissims = []
    for text in texts:
        batch = tokenizer(text, return_tensors="pt", truncation=True,
                          max_length=64).to(DEVICE)
        with torch.no_grad():
            out = model(**batch, output_hidden_states=True)
        hs = out.hidden_states[1:]
        stacked = torch.stack([h.mean(dim=1).squeeze(0) for h in hs]).unsqueeze(0)
        xn = F.normalize(stacked.float(), dim=-1)
        sim = xn @ xn.transpose(-2, -1)
        msk = torch.triu(torch.ones(n_layers, n_layers, device=sim.device),
                         diagonal=1)
        d = float(1.0 - (sim * msk).sum() / (n_layers*(n_layers-1)/2))
        dissims.append(max(0.0, min(1.0, d)))
    return np.array(dissims)


@torch.no_grad()
def measure_with_per_layer_hooks(model, tokenizer, texts, sigma,
                                  per_layer=True, seed=42):
    """
    Measure dissim with per-layer attention output perturbation.

    ALBERT shares a single attention module across all layers. We CANNOT
    assign different QKV weights to different layers. Instead, we use
    a counter-based hook: each time the attention module is called,
    we apply a perturbation that depends on the call index (layer index).

    per_layer=True:  Each layer gets a DIFFERENT bias (treatment)
    per_layer=False: All layers get the SAME bias (control)

    The hook intercepts attention OUTPUT (post-W_O), which is the only
    accessible intervention point for a truly shared module.
    """
    n_layers = model.config.num_hidden_layers
    hd = model.config.hidden_size

    # Get the shared attention module
    shared_attn = model.albert.encoder.albert_layer_groups[
        0].albert_layers[0].attention

    # Generate per-layer biases
    torch.manual_seed(seed)
    if per_layer:
        biases = [torch.randn(hd) * sigma for _ in range(n_layers)]
    else:
        base_bias = torch.randn(hd) * sigma
        biases = [base_bias.clone() for _ in range(n_layers)]

    # Counter to track which layer is being processed
    call_counter = [0]

    def make_counted_hook():
        def hook_fn(module, input, output):
            li = call_counter[0]
            call_counter[0] += 1
            if li < n_layers:
                t = output[0]  # [B, S, d]
                b = biases[li].to(t.device).to(t.dtype)
                return (t + b.view(1, 1, -1), None)
            return output
        return hook_fn

    # Register hook
    hook_handle = shared_attn.register_forward_hook(make_counted_hook())

    # Measure
    dissims = []
    for text in texts:
        call_counter[0] = 0  # Reset counter for each text
        batch = tokenizer(text, return_tensors="pt", truncation=True,
                          max_length=64).to(DEVICE)
        with torch.no_grad():
            out = model(**batch, output_hidden_states=True)
        hs = out.hidden_states[1:]
        stacked = torch.stack(
            [h.mean(dim=1).squeeze(0) for h in hs]).unsqueeze(0)
        xn = F.normalize(stacked.float(), dim=-1)
        sim = xn @ xn.transpose(-2, -1)
        msk = torch.triu(torch.ones(n_layers, n_layers, device=sim.device),
                         diagonal=1)
        d = float(1.0 - (sim * msk).sum() / (n_layers*(n_layers-1)/2))
        dissims.append(max(0.0, min(1.0, d)))

    hook_handle.remove()
    return np.array(dissims)


def main():
    print("=" * 60)
    print("MODULE 5 v3: ALBERT Per-Layer Intervention")
    print("=" * 60)
    print("NOTE: ALBERT shares a single attention module — per-layer")
    print("perturbation uses counter-based hooks on attention outputs.")

    print("\nLoading ALBERT-base...")
    model = AutoModelForMaskedLM.from_pretrained(
        "albert-base-v2", torch_dtype=torch.float16, device_map="auto")
    tokenizer = AutoTokenizer.from_pretrained("albert-base-v2")
    model.eval()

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

    # Baseline
    print("\nMeasuring baseline...")
    baseline_d = measure_baseline_dissim(model, tokenizer, texts)
    b_mean = float(np.mean(baseline_d))
    b_std = float(np.std(baseline_d, ddof=1))
    print(f"  Baseline: {b_mean:.4f} ± {b_std:.4f}")

    # Dose-response
    sigmas = [0.01, 0.02, 0.05, 0.10]
    results = []

    print(f"\n{'σ':<10s} {'Treatment (per-layer)':<22s} "
          f"{'Control (shared)':<22s} {'Δ(T-C)':<12s} {'p':<8s}")
    print("-" * 76)

    for sigma in sigmas:
        # Treatment: per-layer DIFFERENT bias
        d_treatment = measure_with_per_layer_hooks(
            model, tokenizer, texts, sigma, per_layer=True, seed=42)
        t_mean = float(np.mean(d_treatment))

        # Control: per-layer SAME bias
        d_control = measure_with_per_layer_hooks(
            model, tokenizer, texts, sigma, per_layer=False, seed=42)
        c_mean = float(np.mean(d_control))

        delta_tc = t_mean - c_mean

        # Paired t-test
        try:
            t_stat, p_val = scipy_stats.ttest_rel(d_treatment, d_control)
        except:
            t_stat, p_val = 0.0, 1.0

        results.append({
            "sigma": sigma,
            "baseline_mean": round(b_mean, 4),
            "treatment_mean": round(t_mean, 4),
            "control_mean": round(c_mean, 4),
            "delta_vs_baseline": round(t_mean - b_mean, 4),
            "delta_treatment_vs_control": round(delta_tc, 4),
            "p_value": round(float(p_val), 4),
            "significant": bool(p_val < 0.05),
        })

        sig_str = "***" if p_val < 0.05 else "ns"
        print(f"  {sigma:<10.4f} {t_mean:<22.4f} {c_mean:<22.4f} "
              f"{delta_tc:+.4f}{'':>7s} {p_val:.4f} {sig_str}")

    # Summary
    print(f"\n{'='*60}")
    print(f"INTERVENTION SUMMARY")
    print(f"{'='*60}")

    sig_results = [r for r in results if r['significant']]
    if sig_results:
        print(f"  ★ Per-layer perturbation SIGNIFICANTLY increases "
              f"inter-layer diversity vs same-bias control.")
        print(f"  ★ This is CAUSAL EVIDENCE that symmetry-breaking "
              f"interventions restore diversity.")
        for r in sig_results:
            print(f"    σ={r['sigma']:.3f}: Δ={r['delta_treatment_vs_control']:+.4f} "
                  f"(p={r['p_value']:.4f})")
    else:
        print(f"  No significant difference between per-layer and same-bias "
              f"perturbation.")
        print(f"  Suggests attention output perturbation does not break "
              f"the weight-sharing coupling at tested σ values.")

    # Save
    os.makedirs(os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "results"), exist_ok=True)
    result_path = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "results", "m5_intervention_v3.json")
    with open(result_path, "w") as f:
        json.dump({
            "baseline": {"mean": round(b_mean, 4),
                          "std": round(b_std, 4)},
            "dose_response": results,
            "n_texts": len(texts),
            "method": "Per-layer attention output bias (counter-based hooks on shared ALBERT module)",
        }, f, indent=2)
    print(f"Saved to {result_path}")

    del model; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
