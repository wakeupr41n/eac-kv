"""
E1: Pythia Checkpoint Sweep — SharedNoise Early Warning Validation
====================================================================
Runs on cloud GPU. Tests 5 checkpoints × 12 layers = 60 layer-checkpoint pairs.
Measures baseline dissim, SharedNoise dissim, ControlNoise dissim, and vulnerability.
"""
import torch, torch.nn.functional as F, numpy as np, json, os, time
from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = "cuda"
CHECKPOINTS = ["step1", "step1000", "step10000", "step50000", "step143000"]
NOISE_STD = 0.05
N_TEXTS = 4

TEXTS = [
    "The quick brown fox jumps over the lazy dog. " * 8,
    "Machine learning is the study of algorithms that improve through experience. " * 8,
    "Deep neural networks have revolutionized the field of artificial intelligence. " * 8,
    "The transformer architecture uses self-attention to process sequential data. " * 8,
]

def compute_metrics(reps):
    """reps: [B, K, d]. Returns dissim, da, eff_rank."""
    B, K, d = reps.shape
    xn = F.normalize(reps.float(), dim=-1)
    sim = xn @ xn.transpose(-2, -1)  # [B, K, K]
    mask = torch.triu(torch.ones(K, K, device=sim.device), diagonal=1)
    # Average pairwise (excluding diagonal)
    n_pairs = K * (K - 1) / 2
    avg_cos_sim = (sim * mask.unsqueeze(0)).sum(dim=(1,2)).mean() / n_pairs
    dissim = float(1.0 - avg_cos_sim)

    # Effective rank via SVD on first batch
    try:
        s = torch.linalg.svdvals(reps[0].float())
        eff_rank = float((s.sum()**2) / max((s**2).sum(), 1e-10))
    except:
        eff_rank = float(K)

    return dissim, float(avg_cos_sim), eff_rank


def test_layer(model, tokenizer, layer_idx, n_heads, head_dim):
    """Test one layer: baseline, SharedNoise, ControlNoise."""
    layer = model.gpt_neox.layers[layer_idx]
    attn = layer.attention

    results = {"baseline": [], "shared_noise": [], "control_noise": []}

    for text in TEXTS[:N_TEXTS]:
        batch = tokenizer(text, return_tensors="pt", truncation=True,
                         max_length=128).to(model.device)

        # Baseline
        captured = {}
        def hook_b(m, i, o):
            captured['o'] = o[0].detach() if isinstance(o, tuple) else o.detach()
        hb = attn.register_forward_hook(hook_b)
        with torch.no_grad():
            model(**batch)
        hb.remove()

        hidden = captured['o']
        B, S, D = hidden.shape
        reps = hidden.view(B, S, n_heads, head_dim)[:, :64, :, :].reshape(-1, n_heads, head_dim)
        results["baseline"].append(compute_metrics(reps))

        # SharedNoise: same noise to ALL heads
        torch.manual_seed(42)
        shared_noise = torch.randn(n_heads, head_dim, device=model.device, dtype=hidden.dtype) * NOISE_STD

        def noise_shared(m, i, o):
            ao = o[0] if isinstance(o, tuple) else o
            B2, S2, D2 = ao.shape
            h2 = ao.view(B2, S2, n_heads, head_dim)
            h2 = h2 + shared_noise.view(1, 1, n_heads, head_dim)
            return (h2.reshape(B2, S2, D2), o[1]) if isinstance(o, tuple) and len(o) > 1 and o[1] is not None else h2.reshape(B2, S2, D2)

        captured_s = {}
        def hook_s(m, i, o):
            captured_s['o'] = o[0].detach() if isinstance(o, tuple) else o.detach()

        h1 = attn.register_forward_hook(noise_shared)
        h2 = attn.register_forward_hook(hook_s)
        with torch.no_grad():
            model(**batch)
        h1.remove(); h2.remove()

        hidden_s = captured_s['o']
        reps_s = hidden_s.view(B, S, n_heads, head_dim)[:, :64, :, :].reshape(-1, n_heads, head_dim)
        results["shared_noise"].append(compute_metrics(reps_s))

        # ControlNoise: DIFFERENT noise per head
        torch.manual_seed(123)
        ctrl_noise = torch.randn(n_heads, head_dim, device=model.device, dtype=hidden.dtype) * NOISE_STD

        def noise_ctrl(m, i, o):
            ao = o[0] if isinstance(o, tuple) else o
            B2, S2, D2 = ao.shape
            h2 = ao.view(B2, S2, n_heads, head_dim)
            h2 = h2 + ctrl_noise.view(1, 1, n_heads, head_dim)
            return (h2.reshape(B2, S2, D2), o[1]) if isinstance(o, tuple) and len(o) > 1 and o[1] is not None else h2.reshape(B2, S2, D2)

        captured_c = {}
        def hook_c(m, i, o):
            captured_c['o'] = o[0].detach() if isinstance(o, tuple) else o.detach()

        h3 = attn.register_forward_hook(noise_ctrl)
        h4 = attn.register_forward_hook(hook_c)
        with torch.no_grad():
            model(**batch)
        h3.remove(); h4.remove()

        hidden_c = captured_c['o']
        reps_c = hidden_c.view(B, S, n_heads, head_dim)[:, :64, :, :].reshape(-1, n_heads, head_dim)
        results["control_noise"].append(compute_metrics(reps_c))

    # Aggregate
    def mean_std(vals, idx):
        vs = [v[idx] for v in vals]
        return float(np.mean(vs)), float(np.std(vs))

    out = {}
    for cond in ["baseline", "shared_noise", "control_noise"]:
        vals = results[cond]
        out[f"{cond}_dissim"], out[f"{cond}_dissim_std"] = mean_std(vals, 0)
        out[f"{cond}_da"], _ = mean_std(vals, 1)
        out[f"{cond}_eff_rank"], _ = mean_std(vals, 2)

    # Vulnerability score
    bd = out["baseline_dissim"]
    sd = out["shared_noise_dissim"]
    cd = out["control_noise_dissim"]
    se = bd - sd
    ce = bd - cd
    if abs(ce) > 0.001:
        vuln = max(0.0, min(1.0, se / ce))
    elif abs(se) > 0.001:
        vuln = 1.0
    else:
        vuln = 0.0
    out["vulnerability_score"] = round(vuln, 4)

    return out


def main():
    print(f"{'='*60}")
    print(f"E1: Pythia SharedNoise Sweep")
    print(f"{'='*60}")

    all_results = {}

    for step_name in CHECKPOINTS:
        print(f"\n--- {step_name} ---")
        try:
            model = AutoModelForCausalLM.from_pretrained(
                "EleutherAI/pythia-160m", revision=step_name,
                torch_dtype=torch.float16, device_map="auto"
            )
            tokenizer = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m")
            tokenizer.pad_token = tokenizer.eos_token
            model.eval()
        except Exception as e:
            print(f"  ERROR: {e}")
            all_results[step_name] = {"error": str(e)}
            continue

        n_layers = len(model.gpt_neox.layers)
        n_heads = model.config.num_attention_heads
        head_dim = model.config.hidden_size // n_heads
        print(f"  {n_layers} layers, {n_heads} heads, head_dim={head_dim}")

        layer_results = {}
        for li in range(n_layers):
            try:
                lr = test_layer(model, tokenizer, li, n_heads, head_dim)
                layer_results[f"layer_{li}"] = {"layer_idx": li, **lr}
            except Exception as e:
                print(f"  L{li} ERROR: {e}")
                layer_results[f"layer_{li}"] = {"layer_idx": li, "error": str(e)}

            # Print every 3 layers
            if li % 3 == 0 or li == n_layers - 1:
                lr = layer_results[f"layer_{li}"]
                if "error" not in lr:
                    print(f"  L{li:2d} dissim={lr['baseline_dissim']:.4f} "
                          f"da={lr['baseline_da']:.4f} "
                          f"vuln={lr['vulnerability_score']:.3f} "
                          f"eff_rank={lr['baseline_eff_rank']:.1f}")

        all_results[step_name] = layer_results
        del model; torch.cuda.empty_cache()

    # ================================================================
    # Summary analysis
    # ================================================================
    print(f"\n{'='*60}")
    print(f"SUMMARY: Vulnerability Score Evolution")
    print(f"{'='*60}")

    header = f"{'Layer':>6s}"
    for s in CHECKPOINTS:
        header += f" {s:>12s}"
    print(header)

    for li in range(12):
        line = f"  L{li:2d}"
        for s in CHECKPOINTS:
            if s in all_results and "error" not in all_results[s]:
                lr = all_results[s].get(f"layer_{li}", {})
                v = lr.get("vulnerability_score", None)
                line += f" {v:12.4f}" if v is not None else f" {'N/A':>12s}"
            else:
                line += f" {'N/A':>12s}"
        print(line)

    print(f"\nDissim Evolution:")
    header = f"{'Layer':>6s}"
    for s in CHECKPOINTS:
        header += f" {s:>12s}"
    print(header)

    for li in range(12):
        line = f"  L{li:2d}"
        for s in CHECKPOINTS:
            if s in all_results and "error" not in all_results[s]:
                lr = all_results[s].get(f"layer_{li}", {})
                d = lr.get("baseline_dissim", None)
                line += f" {d:12.4f}" if d is not None else f" {'N/A':>12s}"
            else:
                line += f" {'N/A':>12s}"
        print(line)

    # Key findings
    print(f"\n{'='*60}")
    print(f"KEY FINDINGS")
    print(f"{'='*60}")

    for li in range(12):
        vulns = []
        dissims = []
        for s in CHECKPOINTS:
            if s in all_results and "error" not in all_results[s]:
                lr = all_results[s].get(f"layer_{li}", {})
                if lr.get("vulnerability_score") is not None:
                    vulns.append(lr["vulnerability_score"])
                if lr.get("baseline_dissim") is not None:
                    dissims.append(lr["baseline_dissim"])

        if len(vulns) >= 3:
            vuln_rise = max(vulns) - min(vulns)
            dissim_drop = max(dissims) - min(dissims)
            if vuln_rise > 0.1 or dissim_drop > 0.05:
                print(f"  L{li}: vuln Δ={vuln_rise:.3f} dissim Δ={dissim_drop:.4f} ***")

    # Save
    os.makedirs("/root/work/results", exist_ok=True)
    with open("/root/work/results/e1_pythia_sweep.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved to /root/work/results/e1_pythia_sweep.json")


if __name__ == "__main__":
    main()
