"""
E3: ALBERT SharedNoise — True Weight-Sharing Collapse Detection
==================================================================
ALBERT-base-v2: 12 transformer layers sharing the SAME weights.
This is the POSITIVE control for SharedNoise diagnostic tool.

Unlike Pythia (each layer has independent weights → zero vulnerability),
ALBERT's layers share ALL parameters — the perfect testbed for detecting
symmetry-induced collapse.

Prediction: SharedNoise (identical noise to all layers) → significant
inter-layer representation collapse. ControlNoise (per-layer independent
noise) → maintains natural layer diversity.
"""
import torch, torch.nn.functional as F, numpy as np, json, os, time
from transformers import AutoModelForMaskedLM, AutoTokenizer

DEVICE = "cuda"
NOISE_STD = 0.05
TEXTS = [
    "The quick brown fox jumps over the lazy dog. " * 4,
    "Machine learning is the study of algorithms improving through experience. " * 4,
    "Deep neural networks have revolutionized artificial intelligence research. " * 4,
    "The transformer architecture uses self-attention for processing sequences. " * 4,
]

def compute_dissim(reps, mask):
    """reps: [B, K, d]. Returns mean pairwise cosine dissimilarity."""
    B, K, d = reps.shape
    xn = F.normalize(reps.float(), dim=-1)
    sim = xn @ xn.transpose(-2, -1)
    n_pairs = K * (K - 1) / 2
    return float(1.0 - (sim * mask.unsqueeze(0)).sum(dim=(1,2)).mean() / n_pairs)


def main():
    print("="*60)
    print("E3: ALBERT SharedNoise — True Weight-Sharing Detection")
    print("="*60)

    print("Loading ALBERT-base-v2...", flush=True)
    model = AutoModelForMaskedLM.from_pretrained(
        "albert-base-v2", torch_dtype=torch.float16, device_map="auto")
    tokenizer = AutoTokenizer.from_pretrained("albert-base-v2")
    tokenizer.pad_token = tokenizer.eos_token
    model.eval()

    # ALBERT architecture
    n_layers = model.config.num_hidden_layers  # 12
    hidden_dim = model.config.hidden_size  # 768
    # ALBERT groups: typically 1 group of 12 layers sharing weights
    n_groups = model.config.num_hidden_groups  # 1

    print(f"Layers={n_layers}, Hidden={hidden_dim}, Groups={n_groups}")
    print(f"All {n_layers} layers share the SAME weights (1 group)")

    # Create pairwise mask for K=12 (layers)
    K = n_layers
    mask = torch.triu(torch.ones(K, K, device=DEVICE), diagonal=1)
    n_pairs = K * (K - 1) / 2

    # Tokenize
    batches = []
    for text in TEXTS:
        batches.append(tokenizer(text, return_tensors="pt",
                       truncation=True, max_length=128).to(DEVICE))

    # ================================================================
    # Phase 1: Baseline — natural inter-layer diversity
    # ================================================================
    print(f"\nPhase 1: Baseline", flush=True)
    t0 = time.time()

    all_layer_outputs = {li: [] for li in range(n_layers)}

    for batch in batches:
        # Capture each layer's output
        captured = {}
        hooks = []

        for li in range(n_layers):
            layer = model.albert.encoder.albert_layer_groups[0].albert_layers[li]

            def make_hook(layer_idx):
                def hook_fn(m, i, o):
                    captured[layer_idx] = o[0].detach()  # hidden states
                return hook_fn

            h = layer.register_forward_hook(make_hook(li))
            hooks.append(h)

        with torch.no_grad():
            model(**batch)

        for h in hooks:
            h.remove()

        for li in range(n_layers):
            if li in captured:
                # [B, S, D] → avg over sequence → [B, D]
                hidden = captured[li].mean(dim=1)  # [B, D]
                all_layer_outputs[li].append(hidden)

    # Stack all layers: [n_layers, n_batches, D]
    baseline_reps = []
    for li in range(n_layers):
        stacked = torch.stack(all_layer_outputs[li])  # [n_batches, D]
        baseline_reps.append(stacked)
    # [n_layers, n_batches, D] → [n_batches, n_layers, D]
    baseline_tensor = torch.stack(baseline_reps).transpose(0, 1)  # [B, K=12, D]

    baseline_dissim = compute_dissim(baseline_tensor, mask)
    print(f"  Inter-layer dissim: {baseline_dissim:.4f}")
    print(f"  Time: {time.time()-t0:.1f}s", flush=True)

    # ================================================================
    # Phase 2: SharedNoise — same noise added to ALL layers
    # ================================================================
    print(f"\nPhase 2: SharedNoise (identical noise to all 12 layers)", flush=True)
    t0 = time.time()

    torch.manual_seed(42)
    shared_noise = torch.randn(hidden_dim, device=DEVICE, dtype=torch.float16) * NOISE_STD

    shared_outputs = {li: [] for li in range(n_layers)}

    for batch in batches:
        captured_s = {}
        hooks_s = []

        for li in range(n_layers):
            layer = model.albert.encoder.albert_layer_groups[0].albert_layers[li]

            def make_noise_hook(layer_idx):
                def noise_fn(m, i, o):
                    ao = o[0] if isinstance(o, tuple) else o
                    # Add shared noise to hidden states
                    return (ao + shared_noise.view(1, 1, -1),)
                return noise_fn

            def make_capture_hook(layer_idx):
                def hook_fn(m, i, o):
                    captured_s[layer_idx] = o[0].detach()
                return hook_fn

            h1 = layer.register_forward_hook(make_noise_hook(li))
            h2 = layer.register_forward_hook(make_capture_hook(li))
            hooks_s.extend([h1, h2])

        with torch.no_grad():
            model(**batch)

        for h in hooks_s:
            h.remove()

        for li in range(n_layers):
            if li in captured_s:
                shared_outputs[li].append(captured_s[li].mean(dim=1))

    shared_reps = []
    for li in range(n_layers):
        shared_reps.append(torch.stack(shared_outputs[li]))
    shared_tensor = torch.stack(shared_reps).transpose(0, 1)  # [B, K=12, D]
    shared_dissim = compute_dissim(shared_tensor, mask)

    # SharedNoise effect
    shared_effect = baseline_dissim - shared_dissim
    print(f"  SharedNoise dissim: {shared_dissim:.4f}")
    print(f"  SharedNoise effect:  {shared_effect:+.4f}")

    # Per-layer-pair analysis
    print(f"\n  Per-layer dissim change (SharedNoise - Baseline):", flush=True)
    for li in [0, 3, 6, 9, 11]:
        # Compute per-layer vs all others
        base_li = F.normalize(baseline_tensor[0], dim=-1)
        shared_li = F.normalize(shared_tensor[0], dim=-1)
        # Mean cosine sim of layer li with all other layers
        cos_base = (base_li[li] @ base_li.T).mean().item()
        cos_shared = (shared_li[li] @ shared_li.T).mean().item()
        print(f"    L{li:2d}: cos={cos_base:.4f} → {cos_shared:.4f} (Δ={cos_shared-cos_base:+.4f})", flush=True)

    print(f"  Time: {time.time()-t0:.1f}s", flush=True)

    # ================================================================
    # Phase 3: ControlNoise — DIFFERENT noise per layer
    # ================================================================
    print(f"\nPhase 3: ControlNoise (different noise per layer)", flush=True)
    t0 = time.time()

    torch.manual_seed(123)
    ctrl_noise = torch.randn(n_layers, hidden_dim, device=DEVICE, dtype=torch.float16) * NOISE_STD

    ctrl_outputs = {li: [] for li in range(n_layers)}

    for batch in batches:
        captured_c = {}
        hooks_c = []

        for li in range(n_layers):
            layer = model.albert.encoder.albert_layer_groups[0].albert_layers[li]

            def make_ctrl_hook(layer_idx):
                noise_li = ctrl_noise[layer_idx]
                def ctrl_fn(m, i, o):
                    ao = o[0] if isinstance(o, tuple) else o
                    return (ao + noise_li.view(1, 1, -1),)
                return ctrl_fn

            def make_cap_hook(layer_idx):
                def hook_fn(m, i, o):
                    captured_c[layer_idx] = o[0].detach()
                return hook_fn

            h1 = layer.register_forward_hook(make_ctrl_hook(li))
            h2 = layer.register_forward_hook(make_cap_hook(li))
            hooks_c.extend([h1, h2])

        with torch.no_grad():
            model(**batch)

        for h in hooks_c:
            h.remove()

        for li in range(n_layers):
            if li in captured_c:
                ctrl_outputs[li].append(captured_c[li].mean(dim=1))

    ctrl_reps = []
    for li in range(n_layers):
        ctrl_reps.append(torch.stack(ctrl_outputs[li]))
    ctrl_tensor = torch.stack(ctrl_reps).transpose(0, 1)  # [B, K=12, D]
    ctrl_dissim = compute_dissim(ctrl_tensor, mask)

    ctrl_effect = baseline_dissim - ctrl_dissim
    print(f"  ControlNoise dissim: {ctrl_dissim:.4f}")
    print(f"  ControlNoise effect:  {ctrl_effect:+.4f}")
    print(f"  Time: {time.time()-t0:.1f}s", flush=True)

    # ================================================================
    # Phase 4: Vulnerability Score
    # ================================================================
    print(f"\n{'='*60}")
    print(f"VULNERABILITY DIAGNOSIS")
    print(f"{'='*60}")

    se = shared_effect
    ce = ctrl_effect

    if abs(ce) > 0.001:
        vuln = max(0.0, min(1.0, se / ce))
    elif abs(se) > 0.001:
        vuln = 1.0
    else:
        vuln = 0.0

    level = ("CRITICAL" if vuln > 0.8 else
             "HIGH" if vuln > 0.5 else
             "MEDIUM" if vuln > 0.2 else "LOW")

    print(f"  Baseline dissim:     {baseline_dissim:.4f}")
    print(f"  SharedNoise dissim:  {shared_dissim:.4f} (effect: {se:+.4f})")
    print(f"  ControlNoise dissim: {ctrl_dissim:.4f} (effect: {ce:+.4f})")
    print(f"  Vulnerability:       {vuln:.4f} → {level}")

    # ================================================================
    # Phase 5: Comparison with Pythia
    # ================================================================
    print(f"\n{'='*60}")
    print(f"PYTHIA vs ALBERT COMPARISON")
    print(f"{'='*60}")
    print(f"  {'Architecture':<20s} {'Weight Sharing':<20s} {'Vuln':<8s} {'Status':<15s}")
    print(f"  {'-'*20} {'-'*20} {'-'*8} {'-'*15}")
    print(f"  {'Pythia-160M':<20s} {'Independent heads':<20s} {'~0.0':<8s} {'IMMUNE':<15s}")
    print(f"  {'ALBERT-base-v2':<20s} {'12 layers / 1 group':<20s} {vuln:<8.4f} {level:<15s}")

    # ================================================================
    # Save results
    # ================================================================
    os.makedirs("/root/work/results", exist_ok=True)
    results = {
        "architecture": "ALBERT-base-v2",
        "config": {
            "n_layers": n_layers,
            "hidden_dim": hidden_dim,
            "n_groups": n_groups,
            "noise_std": NOISE_STD,
            "n_texts": len(TEXTS),
        },
        "baseline": {"dissim": round(baseline_dissim, 6)},
        "shared_noise": {"dissim": round(shared_dissim, 6), "effect": round(se, 6)},
        "control_noise": {"dissim": round(ctrl_dissim, 6), "effect": round(ce, 6)},
        "vulnerability_score": round(vuln, 4),
        "vulnerability_level": level,
        "pythia_comparison": {
            "pythia_vuln": "~0.0 (IMMUNE - independent weights per head)",
            "albert_vuln": f"{vuln:.4f} ({level} - shared weights across layers)",
        },
    }
    with open("/root/work/results/e3_albert.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved to /root/work/results/e3_albert.json")
    return results


if __name__ == "__main__":
    main()
