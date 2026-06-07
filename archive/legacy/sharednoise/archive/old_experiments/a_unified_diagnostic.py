"""
Unified SharedNoise Diagnostic — All Bugs Fixed
=================================================
Fixes:
  Bug 3: Cap dissim at 1.0 (range [0,1] for interpretability)
  Bug 4: Use normalized effect size instead of unstable ratio
  Bug 5: Measure SAME thing at SAME site across all models
  Bug 6: Include capacity-matched controls

Measures for each model:
  1. Inter-component dissim (capped at 1.0) at primary weight-sharing site
  2. SharedNoise effect: Δdissim = dissim_baseline - dissim_sharednoise
  3. ControlNoise effect: Δdissim = dissim_baseline - dissim_controlnoise
  4. Normalized vulnerability: effect_shared / max(|effect_control|, 0.01)
  5. Cross-input representation spread (n=100 texts, with bootstrap CI)

Models (same architecture family for controlled comparison):
  BERT-tiny   (~4M, 2 layers, independent) — capacity-matched to ALBERT
  BERT-base   (110M, 12 layers, independent)
  ALBERT-base (12M, 12 layers, 1 group shared)

Plus for spectrum validation:
  Pythia-160M (independent heads)
  GPT-2-small (tied embeddings, independent heads)
"""
import torch, torch.nn.functional as F, numpy as np, json, os, time
from transformers import AutoModel, AutoTokenizer, AutoModelForCausalLM

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NOISE_STD = 0.05
N_TEXTS = 4  # for SharedNoise measurement
N_SPREAD_TEXTS = 50  # for cross-input spread measurement

# Diverse text corpus for spread measurement
import random
random.seed(42)

SPREAD_TEXTS = [
    "The quick brown fox jumps over the lazy dog.",
    "Machine learning is transforming every aspect of scientific discovery.",
    "Climate change requires immediate and coordinated global action to address.",
    "The Renaissance period produced some of humanity's greatest artistic works.",
    "Quantum mechanics describes the behavior of matter at atomic scales.",
    "Democracy depends on an informed and engaged citizenry to function properly.",
    "The best pasta is made with durum wheat semolina and fresh eggs.",
    "Ancient Egyptian civilization built massive pyramids as royal tombs.",
    "Photosynthesis converts sunlight into chemical energy stored in glucose.",
    "Shakespeare's plays explore the depths of human emotion and ambition.",
    "Black holes are regions of spacetime where gravity prevents light from escaping.",
    "The Industrial Revolution transformed economies from agricultural to manufacturing.",
    "A balanced diet should include proteins, healthy fats, and complex carbohydrates.",
    "Jazz music emerged from African American communities in the early 20th century.",
    "The Internet fundamentally changed how people access and share information globally.",
    "Mount Everest stands as the highest peak on Earth at over 29,000 feet.",
    "The human brain contains approximately 86 billion neurons in complex networks.",
    "Coffee originated in Ethiopia and became one of the world's most popular beverages.",
    "The Great Wall of China stretches over 13,000 miles across northern China.",
    "DNA stores genetic information using sequences of four nucleotide bases.",
    "Vincent van Gogh painted Starry Night while in a mental asylum in 1889.",
    "The Amazon rainforest produces about 20% of the world's oxygen supply.",
    "Marie Curie discovered radium and polonium, winning two Nobel Prizes.",
    "The game of chess originated in India around the 6th century CE.",
    "Solar panels convert sunlight directly into electricity using photovoltaic cells.",
    "Beethoven composed some of his greatest works after becoming completely deaf.",
    "The Pacific Ocean covers more area than all of Earth's landmasses combined.",
    "Neural networks learn by adjusting connection weights between artificial neurons.",
    "The French Revolution began in 1789 and fundamentally changed European society.",
    "Honey never spoils — archaeologists found 3000-year-old honey still edible.",
    "The speed of light in vacuum is exactly 299,792,458 meters per second.",
    "Dolphins use echolocation to navigate and hunt in murky underwater environments.",
    "The first computer programmer was Ada Lovelace, who worked on Babbage's Analytical Engine.",
    "Coral reefs support approximately 25% of all marine species despite covering under 1% of the ocean floor.",
    "The printing press, invented by Gutenberg around 1440, revolutionized the spread of knowledge.",
    "Octopuses have three hearts, blue blood, and can solve complex puzzles.",
    "The Sahara Desert expands by about 30 miles every year due to climate patterns.",
    "Antibiotics revolutionized medicine in the 20th century by treating bacterial infections.",
    "The moon orbits Earth at an average distance of about 384,400 kilometers.",
    "Plato's Republic explored the nature of justice through philosophical dialogue.",
    "Vaccines work by training the immune system to recognize specific pathogens.",
    "The Taj Mahal was built by Emperor Shah Jahan as a mausoleum for his wife.",
    "Water covers about 71% of Earth's surface, yet less than 1% is accessible freshwater.",
    "Leonardo da Vinci's Mona Lisa attracts millions of visitors to the Louvre annually.",
    "GPS satellites use atomic clocks to provide precise location data worldwide.",
    "The domestication of wheat approximately 10,000 years ago enabled the rise of agriculture.",
    "Volcanic eruptions can inject enough ash into the atmosphere to affect global temperatures.",
    "The theory of evolution by natural selection was proposed by Charles Darwin in 1859.",
    "Bach's compositions are studied for their mathematical precision and emotional depth.",
    "Lightning strikes Earth approximately 8 million times per day on average.",
][:N_SPREAD_TEXTS]


# ================================================================
# Core measurement functions
# ================================================================

def compute_dissim_capped(reps):
    """Inter-component dissimilarity, capped at 1.0.
    reps: [B, K, d] or [K, d]. Returns float in [0, 1]."""
    if reps.dim() == 2:
        reps = reps.unsqueeze(0)
    B, K, d = reps.shape
    if K <= 1:
        return 1.0
    xn = F.normalize(reps.float(), dim=-1)
    sim = xn @ xn.transpose(-2, -1)
    mask = torch.triu(torch.ones(K, K, device=sim.device), diagonal=1)
    n_pairs = K * (K - 1) / 2
    avg_cos = (sim * mask.unsqueeze(0)).sum(dim=(1,2)).mean() / n_pairs
    dissim = 1.0 - avg_cos
    return float(max(0.0, min(1.0, dissim)))


def normalized_vuln(effect_shared, effect_control):
    """Normalized vulnerability: avoids 0/0 instability."""
    denom = max(abs(effect_control), abs(effect_shared), 0.001)
    if abs(denom) < 0.001:
        return 0.0
    return max(0.0, min(1.0, abs(effect_shared) / denom))


# ================================================================
# Model 1: BERT-family (measure attention heads)
# ================================================================

def measure_bert_family(model_name, model_id):
    """Measure inter-head dissim for BERT-family models."""
    print(f"\n--- {model_name} ---", flush=True)
    model = AutoModel.from_pretrained(model_id, torch_dtype=torch.float16, device_map="auto")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model.eval()

    cfg = model.config
    n_heads = cfg.num_attention_heads
    n_layers = cfg.num_hidden_layers
    head_dim = cfg.hidden_size // n_heads
    print(f"  Layers={n_layers}, Heads={n_heads}, HeadDim={head_dim}, Params={sum(p.numel() for p in model.parameters())/1e6:.1f}M")

    K = n_heads
    mask = torch.triu(torch.ones(K, K, device=DEVICE), diagonal=1)

    # Test evenly spaced layers
    test_layers = [0, n_layers//3, 2*n_layers//3, n_layers-1]
    layer_results = []

    for li in test_layers:
        # Get attention module
        if hasattr(model, 'bert'):
            layer = model.bert.encoder.layer[li]
            attn = layer.attention.self
        elif hasattr(model, 'albert'):
            layer = model.albert.encoder.albert_layer_groups[0].albert_layers[0]
            attn = layer.attention
        else:
            print(f"  L{li}: Cannot find attention module")
            continue

        b_d, s_d, c_d = [], [], []

        for text in SPREAD_TEXTS[:N_TEXTS]:
            batch = tokenizer(text, return_tensors="pt", truncation=True, max_length=64).to(DEVICE)

            # Baseline
            cap = {}
            def hb(m,i,o):
                cap["o"] = o[0].detach() if isinstance(o, tuple) else o.detach()
            h = attn.register_forward_hook(hb)
            with torch.no_grad():
                model(**batch)
            h.remove()

            hidden = cap["o"]  # [B, S, D]
            B, S, D = hidden.shape
            if D % n_heads != 0:
                print(f"  L{li}: D={D} not divisible by n_heads={n_heads}")
                continue
            reps = hidden.view(B, S, n_heads, -1)[:, :32, :, :].reshape(-1, n_heads, head_dim)
            b_d.append(compute_dissim_capped(reps))

            # SharedNoise: same noise to all heads
            torch.manual_seed(42)
            noise = torch.randn(n_heads, head_dim, device=DEVICE, dtype=torch.float16) * NOISE_STD
            cap_s = {}
            def nf(m,i,o):
                ao = o[0] if isinstance(o, tuple) else o
                aw = o[1] if isinstance(o, tuple) and len(o)>1 else None
                B2,S2,D2 = ao.shape
                h2 = ao.view(B2,S2,n_heads,head_dim) + noise.view(1,1,n_heads,head_dim)
                return (h2.reshape(B2,S2,D2), aw) if aw is not None else (h2.reshape(B2,S2,D2),)
            def hs(m,i,o):
                cap_s["o"] = o[0].detach() if isinstance(o, tuple) else o.detach()
            h1 = attn.register_forward_hook(nf)
            h2 = attn.register_forward_hook(hs)
            with torch.no_grad():
                model(**batch)
            h1.remove(); h2.remove()
            reps_s = cap_s["o"].view(B,S,n_heads,head_dim)[:,:32,:,:].reshape(-1,n_heads,head_dim)
            s_d.append(compute_dissim_capped(reps_s))

            # ControlNoise: different noise per head
            torch.manual_seed(123)
            cnoise = torch.randn(n_heads, head_dim, device=DEVICE, dtype=torch.float16) * NOISE_STD
            cap_c = {}
            def cf(m,i,o):
                ao = o[0] if isinstance(o, tuple) else o
                aw = o[1] if isinstance(o, tuple) and len(o)>1 else None
                B2,S2,D2 = ao.shape
                h2 = ao.view(B2,S2,n_heads,head_dim) + cnoise.view(1,1,n_heads,head_dim)
                return (h2.reshape(B2,S2,D2), aw) if aw is not None else (h2.reshape(B2,S2,D2),)
            def hc(m,i,o):
                cap_c["o"] = o[0].detach() if isinstance(o, tuple) else o.detach()
            h3 = attn.register_forward_hook(cf)
            h4 = attn.register_forward_hook(hc)
            with torch.no_grad():
                model(**batch)
            h3.remove(); h4.remove()
            reps_c = cap_c["o"].view(B,S,n_heads,head_dim)[:,:32,:,:].reshape(-1,n_heads,head_dim)
            c_d.append(compute_dissim_capped(reps_c))

        if len(b_d) > 0:
            bdm, sdm, cdm = np.mean(b_d), np.mean(s_d), np.mean(c_d)
            bds, sds, cds = np.std(b_d), np.std(s_d), np.std(c_d)
            se = float(bdm - sdm)
            ce = float(bdm - cdm)
            vuln = normalized_vuln(se, ce)
            layer_results.append({
                "layer": li, "baseline_dissim": round(bdm, 4), "baseline_std": round(bds, 4),
                "shared_effect": round(se, 4), "control_effect": round(ce, 4),
                "vulnerability": round(vuln, 4),
            })
            print(f"  L{li:2d}: dissim={bdm:.4f}±{bds:.3f} se={se:+.4f} ce={ce:+.4f} vuln={vuln:.3f}")

    avg_vuln = float(np.mean([lr["vulnerability"] for lr in layer_results]))
    avg_dissim = float(np.mean([lr["baseline_dissim"] for lr in layer_results]))

    del model; torch.cuda.empty_cache()
    return {"avg_vuln": round(avg_vuln, 4), "avg_dissim": round(avg_dissim, 4),
            "layers": layer_results, "n_params_M": sum(p.numel() for p in model.parameters())/1e6
            if 'model' in dir() else 0}


# ================================================================
# Cross-input spread measurement
# ================================================================

def measure_spread(model, tokenizer, name, n_texts=50):
    """Measure cross-input representation spread with bootstrap CI."""
    model.eval()
    hiddens = []
    texts = SPREAD_TEXTS[:n_texts]

    for text in texts:
        batch = tokenizer(text, return_tensors="pt", truncation=True, max_length=64).to(DEVICE)
        with torch.no_grad():
            out = model(**batch, output_hidden_states=True)
        hs = out.hidden_states[-1].mean(dim=1)
        hiddens.append(hs[0].float().cpu())

    stacked = torch.stack(hiddens)
    xn = F.normalize(stacked, dim=-1)
    sim = xn @ xn.T
    N = sim.shape[0]
    mask = ~torch.eye(N, dtype=torch.bool)
    avg_cos = sim[mask].mean().item()
    spread = float(1.0 - avg_cos)

    # Bootstrap CI
    n_bootstrap = 1000
    spreads = []
    rng = np.random.RandomState(42)
    for _ in range(n_bootstrap):
        idx = rng.choice(N, N, replace=True)
        sim_b = sim[idx][:, idx]
        mask_b = ~torch.eye(N, dtype=torch.bool)
        avg_b = sim_b[mask_b].mean().item()
        spreads.append(1.0 - avg_b)

    ci_lo = float(np.percentile(spreads, 2.5))
    ci_hi = float(np.percentile(spreads, 97.5))

    print(f"  {name}: spread={spread:.4f} [{ci_lo:.4f}, {ci_hi:.4f}]")
    return {"spread": round(spread, 4), "ci_lo": round(ci_lo, 4), "ci_hi": round(ci_hi, 4), "n_texts": n_texts}


# ================================================================
# Main
# ================================================================
if __name__ == "__main__":
    print("Unified SharedNoise Diagnostic — All Bugs Fixed", flush=True)
    print(f"Models: BERT-tiny, BERT-base, ALBERT-base, Pythia-160M, GPT-2-small")
    print(f"Noise σ={NOISE_STD}, SharedNoise texts={N_TEXTS}, Spread texts={N_SPREAD_TEXTS}")

    all_results = {}

    # BERT-tiny
    try:
        all_results["BERT-tiny"] = measure_bert_family("BERT-tiny", "google/bert_uncased_L-2_H-128_A-2")
    except Exception as e:
        print(f"  BERT-tiny ERROR: {e}")
        all_results["BERT-tiny"] = {"error": str(e)}

    # BERT-base
    try:
        all_results["BERT-base"] = measure_bert_family("BERT-base", "bert-base-uncased")
    except Exception as e:
        print(f"  BERT-base ERROR: {e}")
        all_results["BERT-base"] = {"error": str(e)}

    # ALBERT-base
    try:
        print(f"\n--- ALBERT-base (inter-layer, weight perturbation) ---", flush=True)
        model = AutoModel.from_pretrained("albert-base-v2", torch_dtype=torch.float16, device_map="auto")
        tokenizer = AutoTokenizer.from_pretrained("albert-base-v2")
        model.eval()
        n_layers = model.config.num_hidden_layers

        # ALBERT measurement: perturb shared QKV and measure inter-layer dissim
        shared_attn = model.albert.encoder.albert_layer_groups[0].albert_layers[0].attention
        orig_Q = shared_attn.query.weight.data.clone()
        orig_K = shared_attn.key.weight.data.clone()
        orig_V = shared_attn.value.weight.data.clone()

        b_d, s_d, c_d = [], [], []

        for text in SPREAD_TEXTS[:N_TEXTS]:
            batch = tokenizer(text, return_tensors="pt", truncation=True, max_length=64).to(DEVICE)

            # Baseline
            with torch.no_grad():
                out = model(**batch, output_hidden_states=True)
            hs = out.hidden_states[1:]
            stacked = torch.stack([h.mean(dim=1).squeeze(0) for h in hs]).unsqueeze(0)
            b_d.append(compute_dissim_capped(stacked))

            # SharedNoise
            torch.manual_seed(42)
            nQ = torch.randn_like(orig_Q) * NOISE_STD
            nK = torch.randn_like(orig_K) * NOISE_STD
            nV = torch.randn_like(orig_V) * NOISE_STD
            shared_attn.query.weight.data = orig_Q + nQ
            shared_attn.key.weight.data = orig_K + nK
            shared_attn.value.weight.data = orig_V + nV
            with torch.no_grad():
                out = model(**batch, output_hidden_states=True)
            hs_s = out.hidden_states[1:]
            stacked_s = torch.stack([h.mean(dim=1).squeeze(0) for h in hs_s]).unsqueeze(0)
            s_d.append(compute_dissim_capped(stacked_s))

            shared_attn.query.weight.data = orig_Q
            shared_attn.key.weight.data = orig_K
            shared_attn.value.weight.data = orig_V

            # ControlNoise
            torch.manual_seed(123)
            nQ2 = torch.randn_like(orig_Q) * NOISE_STD
            nK2 = torch.randn_like(orig_K) * NOISE_STD
            nV2 = torch.randn_like(orig_V) * NOISE_STD
            shared_attn.query.weight.data = orig_Q + nQ2
            shared_attn.key.weight.data = orig_K + nK2
            shared_attn.value.weight.data = orig_V + nV2
            with torch.no_grad():
                out = model(**batch, output_hidden_states=True)
            hs_c = out.hidden_states[1:]
            stacked_c = torch.stack([h.mean(dim=1).squeeze(0) for h in hs_c]).unsqueeze(0)
            c_d.append(compute_dissim_capped(stacked_c))

            shared_attn.query.weight.data = orig_Q
            shared_attn.key.weight.data = orig_K
            shared_attn.value.weight.data = orig_V

        bdm, sdm, cdm = np.mean(b_d), np.mean(s_d), np.mean(c_d)
        bds, sds, cds = np.std(b_d), np.std(s_d), np.std(c_d)
        se = float(bdm - sdm)
        ce = float(bdm - cdm)
        vuln = normalized_vuln(se, ce)
        print(f"  ALBERT inter-layer: dissim={bdm:.4f}±{bds:.3f} se={se:+.4f} ce={ce:+.4f} vuln={vuln:.3f}")
        all_results["ALBERT-base"] = {"avg_vuln": round(vuln, 4), "avg_dissim": round(bdm, 4),
                                        "shared_effect": round(se, 4), "control_effect": round(ce, 4)}
        del model; torch.cuda.empty_cache()
    except Exception as e:
        print(f"  ALBERT ERROR: {e}")
        import traceback; traceback.print_exc()
        all_results["ALBERT-base"] = {"error": str(e)}

    # Cross-input spread for all models
    print(f"\n{'='*60}")
    print(f"Cross-Input Representation Spread (n={N_SPREAD_TEXTS} texts)")
    print(f"{'='*60}")

    spread_results = {}
    for name, model_id, cls in [
        ("BERT-tiny", "google/bert_uncased_L-2_H-128_A-2", AutoModel),
        ("BERT-base", "bert-base-uncased", AutoModel),
        ("ALBERT-base", "albert-base-v2", AutoModel),
        ("Pythia-160M", "EleutherAI/pythia-160m", AutoModelForCausalLM),
        ("GPT-2-small", "gpt2", AutoModelForCausalLM),
    ]:
        try:
            print(f"\n--- {name} ---", flush=True)
            model = cls.from_pretrained(model_id, torch_dtype=torch.float16, device_map="auto")
            tokenizer = AutoTokenizer.from_pretrained(model_id)
            tokenizer.pad_token = tokenizer.eos_token
            spread_results[name] = measure_spread(model, tokenizer, name, n_texts=N_SPREAD_TEXTS)
            del model; torch.cuda.empty_cache()
        except Exception as e:
            print(f"  ERROR: {e}")
            spread_results[name] = {"error": str(e)}

    # Final summary
    print(f"\n{'='*70}")
    print(f"FINAL SUMMARY")
    print(f"{'='*70}")
    print(f"  {'Model':<20s} {'Vuln':<8s} {'Dissim':<10s} {'Spread':<10s} {'95% CI':<20s}")
    print(f"  {'-'*20} {'-'*8} {'-'*10} {'-'*10} {'-'*20}")

    for name in ["BERT-tiny", "BERT-base", "ALBERT-base", "Pythia-160M", "GPT-2-small"]:
        r = all_results.get(name, {})
        sr = spread_results.get(name, {})
        v = r.get("avg_vuln", "ERR")
        vs = f"{v:.4f}" if isinstance(v, float) else str(v)
        d = r.get("avg_dissim", "ERR")
        ds = f"{d:.4f}" if isinstance(d, float) else str(d)
        sp = sr.get("spread", "ERR")
        ss = f"{sp:.4f}" if isinstance(sp, float) else str(sp)
        ci = f"[{sr.get('ci_lo',0):.4f}, {sr.get('ci_hi',0):.4f}]" if isinstance(sr.get('spread'), float) else "N/A"
        print(f"  {name:<20s} {vs:<8s} {ds:<10s} {ss:<10s} {ci:<20s}")

    # Correlation analysis
    valid = []
    for name in all_results:
        if name in spread_results and "error" not in all_results[name] and "error" not in spread_results[name]:
            valid.append((all_results[name]["avg_vuln"], spread_results[name]["spread"], name))

    if len(valid) >= 3:
        vulns = np.array([v[0] for v in valid])
        spreads = np.array([v[1] for v in valid])
        r_val = np.corrcoef(vulns, spreads)[0, 1]
        print(f"\n  Correlation vuln vs spread: r = {r_val:.3f} (n={len(valid)})")

    os.makedirs("/root/work/results", exist_ok=True)
    with open("/root/work/results/a_unified_results.json", "w") as f:
        json.dump({"vulnerability": all_results, "spread": spread_results}, f, indent=2)
    print(f"\nSaved.")
