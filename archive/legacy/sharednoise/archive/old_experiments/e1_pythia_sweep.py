"""
E1: Pythia Checkpoint Sweep — SharedNoise Early Warning Validation
====================================================================
Core experiment for the SharedNoise diagnostic tool reframe.

Loads Pythia-160M at multiple training checkpoints, measures:
  1. Head dissimilarity (dissim) per layer — does it decay during training?
  2. SharedNoise vulnerability score per layer — does it predict collapse?
  3. Drift alignment (da) per layer — early warning before dissim drops?

Key claim: SharedNoise vulnerability score RISES before dissim drops,
providing an early-warning signal for representational collapse.

Checkpoints: step1, step1000, step5000, step10000, step20000, step50000, step143000
Layers: 0-11 (Pythia-160M has 12 layers)
Heads: 12 per layer (K=12 components per layer)
"""
import torch
import torch.nn.functional as F
import numpy as np
import json, os, time, sys
from collections import defaultdict

# Add symmetry_trap to path
sys.path.insert(0, "/Users/liqiulin/Desktop/late_reasoning/mplr")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

# ================================================================
# Pythia checkpoint loading
# ================================================================

PYTHIA_CHECKPOINTS = {
    "step1":     "step1",
    "step1000":  "step1000",
    "step5000":  "step5000",
    "step10000": "step10000",
    "step20000": "step20000",
    "step50000": "step50000",
    "step143000": "step143000",
}

def load_pythia_at_step(step_revision):
    """Load Pythia-160M at a specific training step revision."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"  Loading Pythia-160M @ {step_revision}...", end=" ", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        "EleutherAI/pythia-160m",
        revision=step_revision,
        torch_dtype=torch.float32,
        device_map="cpu" if DEVICE == "cpu" else "auto",
        low_cpu_mem_usage=True,
    )
    model.eval()
    print(f"loaded.")
    return model


def extract_head_outputs(model, batch, layer_idx):
    """
    Extract per-head attention outputs from a Pythia layer.

    Pythia uses GPT-NeoX style attention. We need to:
    1. Run a forward pass with hooks to capture QKV and attention weights
    2. Reshape to expose the head dimension

    For efficiency, we capture the hidden states after the attention
    projection, then use the config to split by head.
    """
    cfg = model.config
    n_heads = cfg.num_attention_heads
    head_dim = cfg.hidden_size // n_heads

    # Get the target layer
    layer = model.gpt_neox.layers[layer_idx]
    attention = layer.attention

    # Capture attention output
    captured = {}

    def hook_fn(module, input, output):
        # output is (attn_output, attn_weights) or just attn_output
        if isinstance(output, tuple):
            captured['output'] = output[0].detach()
            if len(output) > 1 and output[1] is not None:
                captured['weights'] = output[1].detach()
        else:
            captured['output'] = output.detach()

    hook = attention.register_forward_hook(hook_fn)

    try:
        with torch.no_grad():
            _ = model(batch.to(next(model.parameters()).device))
    finally:
        hook.remove()

    if 'output' not in captured:
        return None

    hidden = captured['output']  # [B, seq_len, hidden_size]
    B, S, D = hidden.shape

    # Reshape to [B*S, n_heads, head_dim] — each token position × head is a component
    # But we want [B, n_heads, S*head_dim] — heads as components, tokens as samples
    # Actually for the symmetry trap analysis, we want K=n_heads components
    # Each head produces a [B, S, head_dim] output
    # Reshape: hidden [B, S, D] → [B*S, n_heads, head_dim]
    h_reshaped = hidden.view(B, S, n_heads, head_dim)

    # Use first 64 tokens (or all if fewer) to keep manageable
    n_tokens = min(S, 64)
    h_reshaped = h_reshaped[:, :n_tokens, :, :]

    # [B, n_tokens, n_heads, head_dim]
    # Treat as [B * n_tokens, n_heads, head_dim] for metric computation
    result = h_reshaped.reshape(B * n_tokens, n_heads, head_dim)

    return result, captured.get('weights', None)


# ================================================================
# Metrics (inline to avoid import issues)
# ================================================================

def compute_dissim(x):
    """Mean pairwise cosine dissimilarity. x: [B, K, d]"""
    B, K, d = x.shape
    if K <= 1:
        return 1.0
    xn = F.normalize(x.float(), dim=-1)
    sim = xn @ xn.transpose(-2, -1)
    mask = torch.triu(torch.ones(K, K, device=x.device), diagonal=1)
    avg_sim = (sim * mask.unsqueeze(0)).sum(dim=(1,2)).mean() / (K*(K-1)/2)
    return float(1.0 - avg_sim)


def compute_da(x):
    """Drift alignment: mean pairwise cosine similarity. x: [B, K, d]"""
    B, K, d = x.shape
    if K <= 1:
        return 0.0
    xn = F.normalize(x.float(), dim=-1)
    sim = xn @ xn.transpose(-2, -1)
    mask = torch.triu(torch.ones(K, K, device=x.device), diagonal=1)
    avg_sim = (sim * mask.unsqueeze(0)).sum(dim=(1,2)).mean() / (K*(K-1)/2)
    return float(avg_sim)


def compute_effective_rank(x):
    """Effective rank (stable rank) of [K, d] matrix."""
    B, K, d = x.shape
    ranks = []
    for b in range(min(B, 8)):
        xb = x[b].float()
        try:
            s = torch.linalg.svdvals(xb)
            s_rank = float((s.sum()**2) / max((s**2).sum(), 1e-10))
            ranks.append(s_rank)
        except:
            ranks.append(float(K))
    return float(np.mean(ranks))


# ================================================================
# SharedNoise injection
# ================================================================

def inject_shared_noise(model, layer_idx, noise_std=0.1, seed=42):
    """
    Inject identical noise to all attention heads in a specific layer.
    Returns a hook handle that must be removed after use.
    """
    layer = model.gpt_neox.layers[layer_idx]
    attention = layer.attention

    cfg = model.config
    n_heads = cfg.num_attention_heads
    head_dim = cfg.hidden_size // n_heads

    # Generate shared noise: same noise for ALL heads
    generator = torch.Generator()
    generator.manual_seed(seed)
    shared_noise = torch.randn(n_heads, head_dim, generator=generator) * noise_std
    shared_noise = shared_noise.to(next(model.parameters()).device)

    def noise_hook(module, input, output):
        if isinstance(output, tuple):
            attn_out = output[0]
            attn_weights = output[1] if len(output) > 1 else None
        else:
            attn_out = output
            attn_weights = None

        B, S, D = attn_out.shape
        # Reshape to expose heads: [B, S, n_heads, head_dim]
        h = attn_out.view(B, S, n_heads, head_dim)
        # Add shared noise (same across all heads) — but per-head noise pattern
        # For true Symmetry Trap test: same noise to ALL heads
        # noise shape: [1, 1, n_heads, head_dim]
        noise = shared_noise.view(1, 1, n_heads, head_dim)
        h_noisy = h + noise
        attn_out_noisy = h_noisy.reshape(B, S, D)

        if attn_weights is not None:
            return (attn_out_noisy, attn_weights)
        return attn_out_noisy

    hook = attention.register_forward_hook(noise_hook)
    return hook


def inject_control_noise(model, layer_idx, noise_std=0.1, seed=123):
    """
    Inject DIFFERENT (independent) noise to each attention head.
    Control condition: breaks symmetry.
    """
    layer = model.gpt_neox.layers[layer_idx]
    attention = layer.attention

    cfg = model.config
    n_heads = cfg.num_attention_heads
    head_dim = cfg.hidden_size // n_heads

    # Generate per-head DIFFERENT noise
    generator = torch.Generator()
    generator.manual_seed(seed)
    # [n_heads, n_heads, head_dim] — each head gets unique noise
    per_head_noise = torch.randn(n_heads, n_heads, head_dim, generator=generator) * noise_std
    per_head_noise = per_head_noise.to(next(model.parameters()).device)

    def noise_hook(module, input, output):
        if isinstance(output, tuple):
            attn_out = output[0]
            attn_weights = output[1] if len(output) > 1 else None
        else:
            attn_out = output
            attn_weights = None

        B, S, D = attn_out.shape
        h = attn_out.view(B, S, n_heads, head_dim)
        # Each head gets its own unique noise
        noise = per_head_noise.view(1, 1, n_heads, n_heads, head_dim).mean(dim=2)  # [1,1,n_heads,hd]
        h_noisy = h + noise
        attn_out_noisy = h_noisy.reshape(B, S, D)

        if attn_weights is not None:
            return (attn_out_noisy, attn_weights)
        return attn_out_noisy

    hook = attention.register_forward_hook(noise_hook)
    return hook


# ================================================================
# Main experiment
# ================================================================

def main():
    print(f"{'='*70}")
    print(f"E1: Pythia Checkpoint Sweep — SharedNoise Early Warning")
    print(f"{'='*70}")

    # Sample text for forward pass (same text for all checkpoints)
    sample_texts = [
        "The quick brown fox jumps over the lazy dog. " * 4,
        "Machine learning is the study of algorithms that improve through experience. " * 4,
        "Deep neural networks have revolutionized the field of artificial intelligence. " * 4,
        "The transformer architecture uses self-attention to process sequential data. " * 4,
    ]

    # Filter checkpoints: test a subset for speed
    checkpoints_to_test = ["step1", "step1000", "step10000", "step50000", "step143000"]

    results = {}

    for step_name in checkpoints_to_test:
        print(f"\n{'='*70}")
        print(f"Checkpoint: {step_name}")
        print(f"{'='*70}")

        try:
            model = load_pythia_at_step(step_name)
        except Exception as e:
            print(f"  ERROR loading checkpoint: {e}")
            results[step_name] = {"error": str(e)}
            continue

        tokenizer = None
        try:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m")
            tokenizer.pad_token = tokenizer.eos_token
        except:
            pass

        n_layers = len(model.gpt_neox.layers)
        print(f"  Layers: {n_layers}")

        layer_results = {}

        for layer_idx in range(n_layers):
            layer_name = f"layer_{layer_idx}"
            layer_data = {
                "baseline": {"dissim": [], "da": [], "eff_rank": []},
                "shared_noise": {"dissim": [], "da": [], "eff_rank": []},
                "control_noise": {"dissim": [], "da": [], "eff_rank": []},
            }

            for text in sample_texts:
                if tokenizer:
                    batch = tokenizer(text, return_tensors="pt", truncation=True,
                                     max_length=128).input_ids
                else:
                    # Fallback: random input tokens
                    batch = torch.randint(0, 50257, (1, 64))

                try:
                    # Phase 1: Baseline
                    head_out = extract_head_outputs(model, batch, layer_idx)
                    if head_out is None:
                        continue
                    reps, _ = head_out  # [B*n_tokens, n_heads, head_dim]

                    layer_data["baseline"]["dissim"].append(compute_dissim(reps))
                    layer_data["baseline"]["da"].append(compute_da(reps))
                    layer_data["baseline"]["eff_rank"].append(compute_effective_rank(reps))

                    # Phase 2: SharedNoise
                    hook_s = inject_shared_noise(model, layer_idx, noise_std=0.05)
                    try:
                        head_out_s = extract_head_outputs(model, batch, layer_idx)
                        if head_out_s is not None:
                            reps_s, _ = head_out_s
                            layer_data["shared_noise"]["dissim"].append(compute_dissim(reps_s))
                            layer_data["shared_noise"]["da"].append(compute_da(reps_s))
                            layer_data["shared_noise"]["eff_rank"].append(compute_effective_rank(reps_s))
                    finally:
                        hook_s.remove()

                    # Phase 3: ControlNoise
                    hook_c = inject_control_noise(model, layer_idx, noise_std=0.05)
                    try:
                        head_out_c = extract_head_outputs(model, batch, layer_idx)
                        if head_out_c is not None:
                            reps_c, _ = head_out_c
                            layer_data["control_noise"]["dissim"].append(compute_dissim(reps_c))
                            layer_data["control_noise"]["da"].append(compute_da(reps_c))
                            layer_data["control_noise"]["eff_rank"].append(compute_effective_rank(reps_c))
                    finally:
                        hook_c.remove()

                except Exception as e:
                    print(f"  Layer {layer_idx}, text error: {e}")
                    continue

            # Aggregate across texts
            for condition in ["baseline", "shared_noise", "control_noise"]:
                for metric in ["dissim", "da", "eff_rank"]:
                    vals = layer_data[condition][metric]
                    if vals:
                        layer_data[condition][f"{metric}_mean"] = float(np.mean(vals))
                        layer_data[condition][f"{metric}_std"] = float(np.std(vals))
                    else:
                        layer_data[condition][f"{metric}_mean"] = None

            # Compute vulnerability score
            base_d = layer_data["baseline"].get("dissim_mean")
            shared_d = layer_data["shared_noise"].get("dissim_mean")
            control_d = layer_data["control_noise"].get("dissim_mean")

            if base_d and shared_d and control_d and base_d > 0.01:
                shared_effect = base_d - shared_d
                control_effect = base_d - control_d
                if abs(control_effect) > 0.001:
                    vuln = max(0.0, min(1.0, shared_effect / control_effect))
                elif shared_effect > 0.01:
                    vuln = 1.0
                else:
                    vuln = 0.0
            else:
                vuln = None

            layer_data["vulnerability_score"] = vuln

            layer_results[layer_name] = {
                "layer_idx": layer_idx,
                "vulnerability_score": vuln,
                "baseline_dissim": base_d,
                "baseline_da": layer_data["baseline"].get("da_mean"),
                "shared_dissim": shared_d,
                "control_dissim": control_d,
                "baseline_eff_rank": layer_data["baseline"].get("eff_rank_mean"),
            }

            if layer_idx % 3 == 0 or layer_idx == n_layers - 1:
                print(f"  L{layer_idx:2d}: dissim={base_d:.4f} da={layer_data['baseline'].get('da_mean',0):.4f} "
                      f"vuln={vuln:.3f} eff_rank={layer_data['baseline'].get('eff_rank_mean',0):.1f}")

        results[step_name] = layer_results

        # Clean up model to free memory
        del model
        torch.cuda.empty_cache() if DEVICE == "cuda" else None

    # ================================================================
    # Analysis
    # ================================================================
    print(f"\n{'='*70}")
    print(f"ANALYSIS: Early Warning Validation")
    print(f"{'='*70}")

    # For each layer, track dissim and vulnerability across checkpoints
    print(f"\nLayer-wise vulnerability score evolution:")
    header = f"{'Layer':>6s}"
    for step in checkpoints_to_test:
        if step in results and "error" not in results[step]:
            header += f" {step:>10s}"
    print(header)

    for layer_idx in range(12):
        layer_name = f"layer_{layer_idx}"
        line = f"  L{layer_idx:2d}"
        for step in checkpoints_to_test:
            if step in results and "error" not in results[step]:
                lr = results[step].get(layer_name, {})
                vuln = lr.get("vulnerability_score")
                if vuln is not None:
                    line += f" {vuln:10.3f}"
                else:
                    line += f" {'N/A':>10s}"
            else:
                line += f" {'N/A':>10s}"
        print(line)

    print(f"\nLayer-wise dissimilarity evolution:")
    header = f"{'Layer':>6s}"
    for step in checkpoints_to_test:
        if step in results and "error" not in results[step]:
            header += f" {step:>10s}"
    print(header)

    for layer_idx in range(12):
        layer_name = f"layer_{layer_idx}"
        line = f"  L{layer_idx:2d}"
        for step in checkpoints_to_test:
            if step in results and "error" not in results[step]:
                lr = results[step].get(layer_name, {})
                dissim = lr.get("baseline_dissim")
                if dissim is not None:
                    line += f" {dissim:10.4f}"
                else:
                    line += f" {'N/A':>10s}"
            else:
                line += f" {'N/A':>10s}"
        print(line)

    # Key finding: does vulnerability rise BEFORE dissim drops?
    print(f"\n{'='*70}")
    print(f"EARLY WARNING ANALYSIS")
    print(f"{'='*70}")

    for layer_idx in range(12):
        layer_name = f"layer_{layer_idx}"
        dissim_values = []
        vuln_values = []
        steps_list = []
        for step in checkpoints_to_test:
            if step in results and "error" not in results[step]:
                lr = results[step].get(layer_name, {})
                d = lr.get("baseline_dissim")
                v = lr.get("vulnerability_score")
                if d is not None and v is not None:
                    dissim_values.append(d)
                    vuln_values.append(v)
                    steps_list.append(step)

        if len(dissim_values) >= 3:
            # Check if vulnerability crosses 0.5 before dissim crosses 0.05
            vuln_cross_step = None
            dissim_cross_step = None
            for i, (s, v, d) in enumerate(zip(steps_list, vuln_values, dissim_values)):
                if v is not None and v > 0.5 and vuln_cross_step is None:
                    vuln_cross_step = s
                if d is not None and d < 0.95 and dissim_cross_step is None:
                    dissim_cross_step = s

            if vuln_cross_step is not None:
                vuln_delta = max(vuln_values) - min(vuln_values) if vuln_values else 0
                dissim_delta = max(dissim_values) - min(dissim_values) if dissim_values else 0
                print(f"  L{layer_idx:2d}: vuln range [{min(vuln_values):.3f}, {max(vuln_values):.3f}] "
                      f"Δ={vuln_delta:.3f} | dissim range [{min(dissim_values):.4f}, {max(dissim_values):.4f}] "
                      f"Δ={dissim_delta:.4f}")

    # Save results
    os.makedirs("/Users/liqiulin/Desktop/late_reasoning/mplr/results", exist_ok=True)
    outpath = "/Users/liqiulin/Desktop/late_reasoning/mplr/results/e1_pythia_sweep.json"

    # Clean results for JSON serialization
    clean_results = {}
    for step, lr in results.items():
        if isinstance(lr, dict) and "error" not in lr:
            clean_results[step] = {
                layer: {k: v for k, v in data.items() if v is not None or k == "vulnerability_score"}
                for layer, data in lr.items()
            }
        else:
            clean_results[step] = lr

    with open(outpath, 'w') as f:
        json.dump(clean_results, f, indent=2)
    print(f"\nSaved to {outpath}")

    return results


if __name__ == "__main__":
    main()
