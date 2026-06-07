"""
E1: Pythia SharedNoise Sweep — Multi-Checkpoint Validation
============================================================
Tests: 5 checkpoints × 12 layers × 3 conditions × 4 texts
Measures: dissim, da, SharedNoise effect, ControlNoise effect, vulnerability score
"""
import torch, torch.nn.functional as F, numpy as np, json, os, time
from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = "cuda"
CHECKPOINTS = ["step1", "step1000", "step10000", "step50000", "step143000"]
NOISE_STD = 0.05

TEXTS = [
    "The quick brown fox jumps over the lazy dog. " * 4,
    "Machine learning is the study of algorithms improving through experience. " * 4,
    "Deep neural networks have revolutionized artificial intelligence research. " * 4,
    "The transformer architecture uses self-attention for processing sequences. " * 4,
]

def run_sweep():
    tokenizer = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m")
    tokenizer.pad_token = tokenizer.eos_token

    all_results = {}
    mask_global = None  # will create per-checkpoint

    for step_name in CHECKPOINTS:
        print(f"\n{'='*50}")
        print(f"Checkpoint: {step_name}")
        print(f"{'='*50}")

        t0 = time.time()
        try:
            model = AutoModelForCausalLM.from_pretrained(
                "EleutherAI/pythia-160m", revision=step_name,
                torch_dtype=torch.float16, device_map="auto")
            model.eval()
        except Exception as e:
            print(f"  ERROR loading: {e}")
            all_results[step_name] = {"error": str(e)}
            continue

        n_layers = len(model.gpt_neox.layers)
        n_heads = model.config.num_attention_heads
        head_dim = model.config.hidden_size // n_heads

        # Create pairwise mask
        mask = torch.triu(torch.ones(n_heads, n_heads, device=DEVICE), diagonal=1)
        n_pairs = n_heads * (n_heads - 1) / 2

        # Pre-tokenize texts
        batches = []
        for text in TEXTS:
            b = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
            batches.append(b.to(DEVICE))

        layer_results = {}

        for li in range(n_layers):
            layer = model.gpt_neox.layers[li]
            attn = layer.attention

            # Accumulate metrics across texts
            b_d, b_da, s_d, s_da, c_d, c_da = [], [], [], [], [], []

            for batch in batches:
                # --- Baseline ---
                cap_b = {}
                def hb(m,i,o):
                    cap_b['o'] = o[0].detach() if isinstance(o, tuple) else o.detach()
                h = attn.register_forward_hook(hb)
                with torch.no_grad():
                    model(**batch)
                h.remove()
                reps = cap_b['o'].view(1, -1, n_heads, head_dim)[:, :64, :, :].reshape(-1, n_heads, head_dim)
                xn = F.normalize(reps.float(), dim=-1)
                sim = xn @ xn.transpose(-2, -1)
                b_d.append(1.0 - float((sim*mask.unsqueeze(0)).sum(dim=(1,2)).mean()/n_pairs))
                da = float((sim*mask.unsqueeze(0)).sum(dim=(1,2)).mean()/n_pairs)
                b_da.append(da)

                # --- SharedNoise ---
                torch.manual_seed(42)
                noise = torch.randn(n_heads, head_dim, device=DEVICE, dtype=torch.float16)*NOISE_STD
                cap_s = {}
                def noise_fn(m,i,o):
                    ao = o[0] if isinstance(o, tuple) else o
                    aw = o[1] if isinstance(o, tuple) and len(o)>1 else None
                    B2,S2,D2 = ao.shape
                    h2 = ao.view(B2,S2,n_heads,head_dim)+noise.view(1,1,n_heads,head_dim)
                    return (h2.reshape(B2,S2,D2), aw)
                def hs(m,i,o):
                    cap_s['o'] = o[0].detach() if isinstance(o, tuple) else o.detach()
                h1=attn.register_forward_hook(noise_fn)
                h2s=attn.register_forward_hook(hs)
                with torch.no_grad():
                    model(**batch)
                h1.remove(); h2s.remove()
                reps_s = cap_s['o'].view(1,-1,n_heads,head_dim)[:,:64,:,:].reshape(-1,n_heads,head_dim)
                xn_s = F.normalize(reps_s.float(), dim=-1)
                sim_s = xn_s @ xn_s.transpose(-2,-1)
                s_d.append(1.0-float((sim_s*mask.unsqueeze(0)).sum(dim=(1,2)).mean()/n_pairs))
                s_da.append(float((sim_s*mask.unsqueeze(0)).sum(dim=(1,2)).mean()/n_pairs))

                # --- ControlNoise ---
                torch.manual_seed(123)
                cnoise = torch.randn(n_heads, head_dim, device=DEVICE, dtype=torch.float16)*NOISE_STD
                cap_c = {}
                def ctrl_fn(m,i,o):
                    ao = o[0] if isinstance(o, tuple) else o
                    aw = o[1] if isinstance(o, tuple) and len(o)>1 else None
                    B2,S2,D2 = ao.shape
                    h2 = ao.view(B2,S2,n_heads,head_dim)+cnoise.view(1,1,n_heads,head_dim)
                    return (h2.reshape(B2,S2,D2), aw)
                def hc(m,i,o):
                    cap_c['o'] = o[0].detach() if isinstance(o, tuple) else o.detach()
                h3=attn.register_forward_hook(ctrl_fn)
                h4=attn.register_forward_hook(hc)
                with torch.no_grad():
                    model(**batch)
                h3.remove(); h4.remove()
                reps_c = cap_c['o'].view(1,-1,n_heads,head_dim)[:,:64,:,:].reshape(-1,n_heads,head_dim)
                xn_c = F.normalize(reps_c.float(), dim=-1)
                sim_c = xn_c @ xn_c.transpose(-2,-1)
                c_d.append(1.0-float((sim_c*mask.unsqueeze(0)).sum(dim=(1,2)).mean()/n_pairs))
                c_da.append(float((sim_c*mask.unsqueeze(0)).sum(dim=(1,2)).mean()/n_pairs))

            # Aggregate
            bdm, bds = np.mean(b_d), np.std(b_d)
            sdm, sds = np.mean(s_d), np.std(s_d)
            cdm, cds = np.mean(c_d), np.std(c_d)

            se = bdm - sdm
            ce = bdm - cdm
            if abs(ce) > 0.001:
                vuln = max(0.0, min(1.0, se/ce))
            elif abs(se) > 0.001:
                vuln = 1.0
            else:
                vuln = 0.0

            layer_results[f"layer_{li}"] = {
                "layer_idx": li,
                "baseline_dissim": round(bdm, 6),
                "baseline_dissim_std": round(bds, 6),
                "baseline_da": round(np.mean(b_da), 6),
                "shared_dissim": round(sdm, 6),
                "shared_da": round(np.mean(s_da), 6),
                "control_dissim": round(cdm, 6),
                "control_da": round(np.mean(c_da), 6),
                "shared_effect": round(se, 6),
                "control_effect": round(ce, 6),
                "vulnerability_score": round(vuln, 4),
            }

            if li % 3 == 0 or li == n_layers - 1:
                print(f"  L{li:2d} b={bdm:.4f} s={sdm:.4f} c={cdm:.4f} "
                      f"se={se:.4f} ce={ce:.4f} vuln={vuln:.3f}")

        all_results[step_name] = layer_results
        elapsed = time.time() - t0
        print(f"  Time: {elapsed:.1f}s")
        del model; torch.cuda.empty_cache()

    # ================================================================
    # Summary: vulnerability score evolution
    # ================================================================
    print(f"\n{'='*60}")
    print(f"VULNERABILITY SCORE MATRIX")
    print(f"{'='*60}")
    header = f"{'Layer':>6s}"
    for s in CHECKPOINTS:
        header += f" {s:>10s}"
    print(header)

    vuln_matrix = []
    for li in range(12):
        ln = f"layer_{li}"
        row = []
        line = f"  L{li:2d}"
        for s in CHECKPOINTS:
            if s in all_results and "error" not in all_results[s]:
                lr = all_results[s].get(ln, {})
                v = lr.get("vulnerability_score", None)
                row.append(v)
                line += f" {v:10.4f}" if v is not None else "       N/A"
            else:
                row.append(None)
                line += "       N/A"
        vuln_matrix.append(row)
        print(line)

    # Dissim matrix
    print(f"\nDISSIMILARITY MATRIX")
    header = f"{'Layer':>6s}"
    for s in CHECKPOINTS:
        header += f" {s:>10s}"
    print(header)
    for li in range(12):
        ln = f"layer_{li}"
        line = f"  L{li:2d}"
        for s in CHECKPOINTS:
            if s in all_results and "error" not in all_results[s]:
                lr = all_results[s].get(ln, {})
                d = lr.get("baseline_dissim", None)
                line += f" {d:10.4f}" if d is not None else "       N/A"
            else:
                line += "       N/A"
        print(line)

    # Key findings
    print(f"\n{'='*60}")
    print(f"KEY FINDINGS")
    print(f"{'='*60}")
    for li in range(12):
        vulns = [v for v in vuln_matrix[li] if v is not None]
        if len(vulns) >= 2:
            vuln_max, vuln_min = max(vulns), min(vulns)
            delta = vuln_max - vuln_min
            if delta > 0.05:
                is_early = vulns[0] < 0.2 and vulns[-1] > 0.3
                print(f"  L{li:2d}: vuln Δ={delta:.3f} [{vuln_min:.3f}→{vuln_max:.3f}] "
                      f"{'*** EARLY WARNING ***' if is_early else ''}")

    # Save
    os.makedirs("/root/work/results", exist_ok=True)
    with open("/root/work/results/e1_pythia_final.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved to /root/work/results/e1_pythia_final.json")
    return all_results


if __name__ == "__main__":
    run_sweep()
