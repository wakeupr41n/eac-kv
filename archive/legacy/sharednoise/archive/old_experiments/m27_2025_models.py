"""M27: SharedNoise evaluation on 2025 frontier models.
Models: SmolLM3-3B, Qwen3-1.7B, Phi-4-mini
Covers GQA 4:1, 2:1, 3:1 — head-level d_diff for KV coupling detection.
"""
import torch, torch.nn.functional as F, numpy as np, json, os, time

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
DEVICE = "cuda"; os.makedirs("/root/results", exist_ok=True)
CACHE = "/root/autodl-tmp/hf_cache"

TEXTS = [
    "The quick brown fox jumps over the lazy dog near the river bank yesterday.",
    "Machine learning is transforming scientific discovery across multiple disciplines today.",
    "Climate change requires immediate and coordinated global action from all nations worldwide.",
    "Quantum mechanics describes the behavior of matter and energy at atomic and subatomic scales.",
    "The Renaissance period produced some of humanity's greatest artistic and scientific achievements.",
    "Democratic governance depends on informed and engaged citizen participation in free elections.",
    "Neural networks have revolutionized natural language processing and computer vision tasks.",
    "Global supply chains face unprecedented challenges from geopolitical tensions and trade disputes.",
    "CRISPR gene editing technology opens new frontiers in personalized medicine and agriculture.",
    "Dark matter and dark energy constitute most of the universe yet remain poorly understood.",
    "The Industrial Revolution transformed agrarian societies into industrial powerhouses rapidly.",
    "Blockchain technology promises decentralized trust but faces scalability and energy challenges.",
]

MODELS = [
    {
        "id": "HuggingFaceTB/SmolLM3-3B",
        "name": "SmolLM3-3B",
        "snapshot": CACHE + "/models--HuggingFaceTB--SmolLM3-3B/snapshots/a07cc9a04f16550a088caea529712d1d335b0ac1",
        "local": True, "trust": False,
        "year": "2025-Q2", "gqa_ratio": "4:1",
    },
    {
        "id": "Qwen/Qwen3-1.7B",
        "name": "Qwen3-1.7B",
        "snapshot": CACHE + "/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        "local": True, "trust": False,
        "year": "2025-Q2", "gqa_ratio": "2:1",
    },
    {
        "id": "microsoft/Phi-4-mini-instruct",
        "name": "Phi-4-mini",
        "snapshot": CACHE + "/models--microsoft--Phi-4-mini-instruct/snapshots/cfbefacb99257ffa30c83adab238a50856ac3083",
        "local": True, "trust": False,
        "year": "2025-Q1", "gqa_ratio": "3:1",
    },
]


@torch.no_grad()
def evaluate_model(info):
    """Full SharedNoise evaluation on one model."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    name = info["name"]
    print(f"\n{'='*60}")
    print(f"[{name}] ({info['year']}, GQA {info['gqa_ratio']})")
    print(f"{'='*60}")

    # Load
    t0 = time.time()
    try:
        if info["local"]:
            model = AutoModelForCausalLM.from_pretrained(
                info["snapshot"], torch_dtype=torch.float16,
                device_map="auto", local_files_only=True,
                attn_implementation="eager")
            tokenizer = AutoTokenizer.from_pretrained(
                info["snapshot"], local_files_only=True)
        else:
            model = AutoModelForCausalLM.from_pretrained(
                info["id"], torch_dtype=torch.float16,
                device_map="auto", attn_implementation="eager")
            tokenizer = AutoTokenizer.from_pretrained(info["id"])
    except Exception as e:
        print(f"  LOAD FAILED: {e}")
        return None

    model.eval()
    cfg = model.config
    nl = cfg.num_hidden_layers
    d = cfg.hidden_size
    nh = cfg.num_attention_heads
    n_kv = getattr(cfg, "num_key_value_heads", nh)
    gqa = n_kv < nh
    hd = getattr(cfg, "head_dim", d // nh)
    ratio_str = f"{nh//n_kv}:1" if gqa else "1:1"

    params_M = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  Arch: L={nl} H={nh} KV={n_kv} d={d} hd={hd} GQA={ratio_str}")
    print(f"  Params: {params_M:.0f}M, Load time: {time.time()-t0:.0f}s")

    # Find transformer layers
    layers = None
    for attr in ["model.layers", "transformer.h", "model.decoder.layers",
                 "language_model.model.layers", "model.model.layers"]:
        obj = model
        try:
            for p in attr.split("."): obj = getattr(obj, p)
            if isinstance(obj, (list, torch.nn.ModuleList)) and len(obj) > 0:
                layers = obj; break
        except: pass

    if layers is None:
        print("  NO LAYERS FOUND")
        del model; torch.cuda.empty_cache(); return None

    # === 1. Layer-level SharedNoise ===
    print("  Layer-level d_diff...", end=" ", flush=True)
    NOISE_LEVELS = [0.25, 0.50, 1.00, 2.00]
    lbd_list = {f"s{s}": [] for s in NOISE_LEVELS}
    lsd_list = {f"s{s}": [] for s in NOISE_LEVELS}
    lcd_list = {f"s{s}": [] for s in NOISE_LEVELS}

    for text in TEXTS:
        batch = tokenizer(text, return_tensors="pt", truncation=True, max_length=64)
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        out = model(**batch, output_hidden_states=True)
        hs = out.hidden_states[1:]  # skip embedding layer
        lr = torch.stack([h.mean(dim=1).squeeze(0) for h in hs])  # (nl, d)

        msk = torch.triu(torch.ones(nl, nl, device=DEVICE), diagonal=1)
        npairs = nl * (nl - 1) / 2

        def layer_dd(tensor):
            xn = F.normalize(tensor.float(), dim=-1)
            sim = xn @ xn.T  # (nl, nl)
            return float(1.0 - (sim * msk).sum() / npairs)

        for sigma in NOISE_LEVELS:
            sn = torch.randn(1, d, device=DEVICE).repeat(nl, 1) * sigma
            cn = torch.randn(nl, d, device=DEVICE) * sigma
            lbd_list[f"s{sigma}"].append(layer_dd(lr))
            lsd_list[f"s{sigma}"].append(layer_dd(lr + sn))
            lcd_list[f"s{sigma}"].append(layer_dd(lr + cn))

    layer_results = {}
    for sigma in NOISE_LEVELS:
        key = f"s{sigma}"
        ba = np.array(lbd_list[key]); sa = np.array(lsd_list[key]); ca = np.array(lcd_list[key])
        diff = ca - sa
        layer_results[f"σ={sigma}"] = {
            "raw_dd": float(np.mean(diff)),
            "std_dd": float(np.mean(diff) / max(np.std(diff, ddof=1), 1e-10)),
            "bd_dissim": float(np.mean(ba)),
        }
        print(f"σ{sigma}:{np.mean(diff):+.2e}", end=" ", flush=True)

    # === 2. Head-level SharedNoise (last layer) ===
    print("| Head-level...", end=" ", flush=True)
    li = nl - 1
    attn = None
    for a in ["self_attn", "attention", "attn"]:
        if hasattr(layers[li], a): attn = getattr(layers[li], a); break

    attn_type = type(attn).__name__ if attn else "unknown"
    head_results = {"h_dd": {}, "h_cka": float("nan")}

    if attn:
        try:
            hr_list = []
            for text in TEXTS[:6]:  # fewer texts for head analysis (memory)
                batch = tokenizer(text, return_tensors="pt", truncation=True, max_length=64)
                batch = {k: v.to(DEVICE) for k, v in batch.items()}
                B = batch["input_ids"].shape[0]
                out = model(**batch, output_hidden_states=True)
                hidden = out.hidden_states[li]

                # Extract Q, K, V based on architecture
                Qh, Kh, Vh = None, None, None
                if hasattr(attn, "q_proj") and hasattr(attn, "k_proj"):
                    WQ = attn.q_proj.weight; WK = attn.k_proj.weight; WV = attn.v_proj.weight
                    bQ = attn.q_proj.bias if attn.q_proj.bias is not None else torch.zeros(WQ.shape[0], device=DEVICE)
                    bK = attn.k_proj.bias if attn.k_proj.bias is not None else torch.zeros(WK.shape[0], device=DEVICE)
                    bV = attn.v_proj.bias if attn.v_proj.bias is not None else torch.zeros(WV.shape[0], device=DEVICE)
                    Q = hidden @ WQ.T + bQ; K = hidden @ WK.T + bK; V = hidden @ WV.T + bV
                    Qh = Q.view(B, -1, nh, hd).transpose(1, 2)
                    Kh = K.view(B, -1, n_kv, hd).transpose(1, 2)
                    Vh = V.view(B, -1, n_kv, hd).transpose(1, 2)
                elif hasattr(attn, "qkv_proj"):
                    W = attn.qkv_proj.weight
                    b = attn.qkv_proj.bias if attn.qkv_proj.bias is not None else torch.zeros(W.shape[0], device=DEVICE)
                    qkv = hidden @ W.T + b
                    q_size = nh * hd; kv_size = n_kv * hd
                    Q = qkv[..., :q_size]; K = qkv[..., q_size:q_size+kv_size]; V = qkv[..., q_size+kv_size:q_size+2*kv_size]
                    Qh = Q.view(B, -1, nh, hd).transpose(1, 2)
                    Kh = K.view(B, -1, n_kv, hd).transpose(1, 2)
                    Vh = V.view(B, -1, n_kv, hd).transpose(1, 2)

                if Qh is not None and gqa:
                    nr = nh // n_kv
                    Kh = Kh.repeat_interleave(nr, dim=1)
                    Vh = Vh.repeat_interleave(nr, dim=1)

                if Qh is not None:
                    head_out = (F.softmax(Qh @ Kh.transpose(-2, -1) / hd**0.5, dim=-1) @ Vh).mean(dim=2).detach()
                    hr_list.append(head_out.squeeze(0))  # (nh, d)

            if hr_list:
                hst = torch.stack(hr_list)  # (N, nh, d)
                msk_h = torch.triu(torch.ones(nh, nh, device=DEVICE), diagonal=1)
                np_h = nh * (nh - 1) / 2

                def head_dd(tensor):
                    xn = F.normalize(tensor.float(), dim=-1)
                    sim = xn @ xn.transpose(-2, -1)
                    return float((1.0 - (sim * msk_h).sum() / np_h))

                hbd = head_dd(hst)
                hsigma = 0.50
                sn_h = torch.randn(1, hd, device=DEVICE).repeat(nh, 1) * hsigma
                cn_h = torch.randn(nh, hd, device=DEVICE) * hsigma
                hsd = head_dd(hst + sn_h.unsqueeze(0))
                hcd = head_dd(hst + cn_h.unsqueeze(0))
                hdd = hcd - hsd

                # CKA between heads
                def _cka(X, Y):
                    X=X.float()-X.mean(0,keepdim=True); Y=Y.float()-Y.mean(0,keepdim=True)
                    return float((torch.norm(Y.T@X,'fro')**2)/max((torch.norm(X.T@X,'fro')**2)*(torch.norm(Y.T@Y,'fro')**2)**0.5,1e-10))

                hcka_vals = [_cka(hst[:,i,:], hst[:,j,:]) for i in range(nh) for j in range(i+1,nh)]
                hcka = float(np.mean(hcka_vals))

                head_results = {
                    "h_dd": {"σ=0.50": round(hdd, 6)},
                    "h_bd": round(hbd, 6),
                    "h_cka": round(hcka, 4),
                }
                print(f"h_dd={hdd:+.2e} h_cka={hcka:.3f}", end=" ", flush=True)
        except Exception as e:
            print(f"(head_err:{type(e).__name__}:{e})", end=" ", flush=True)

    print(f"| {time.time()-t0:.0f}s")

    del model; torch.cuda.empty_cache(); time.sleep(2)
    return {
        "name": name, "year": info["year"], "gqa_ratio": info["gqa_ratio"],
        "nl": nl, "nh": nh, "n_kv": n_kv, "d": d, "hd": hd,
        "params_M": round(params_M, 0),
        "attn_type": attn_type,
        "layer_dd": layer_results,
        "head": head_results,
    }


print("=" * 70)
print("M27: SHAREDNOISE ON 2025 FRONTIER MODELS")
print("=" * 70)
print(f"Models: {len(MODELS)} | Noise: {[0.25, 0.50, 1.00, 2.00]}")
print(f"Head noise: σ=0.50")

results = []
for info in MODELS:
    r = evaluate_model(info)
    if r: results.append(r)

print(f"\n{'='*70}")
print(f"FINAL RESULTS ({len(results)}/{len(MODELS)} models)")
print(f"{'='*70}")

# Summary table
print(f"\n{'Model':<18s} {'Year':<8s} {'GQA':<6s} {'L':>3s} {'d':>5s} {'H':>3s} {'KV':>3s} "
      f"{'L-dd(σ0.5)':>12s} {'H-dd':>10s} {'H-CKA':>8s} {'AttnType':<16s}")
print("-" * 110)

for r in results:
    ldd = r["layer_dd"].get("σ=0.5", {}).get("raw_dd", float("nan"))
    hdd = r["head"].get("h_dd", {}).get("σ=0.50", float("nan"))
    hcka = r["head"].get("h_cka", float("nan"))
    ldd_str = f"{ldd:+.2e}" if isinstance(ldd, float) else str(ldd)
    hdd_str = f"{hdd:+.2e}" if isinstance(hdd, float) else str(hdd)
    hcka_str = f"{hcka:.3f}" if isinstance(hcka, float) else str(hcka)
    print(f"{r['name']:<18s} {r['year']:<8s} {r['gqa_ratio']:<6s} {r['nl']:>3d} {r['d']:>5d} "
          f"{r['nh']:>3d} {r['n_kv']:>3d} {ldd_str:>12s} {hdd_str:>10s} {hcka_str:>8s} "
          f"{r['attn_type']:<16s}")

# GQA analysis
gqa_models = [r for r in results if r.get("n_kv", 0) < r.get("nh", 0)]
if gqa_models:
    print(f"\n--- GQA Head-Level Analysis ---")
    for r in gqa_models:
        hdd = r["head"].get("h_dd", {}).get("σ=0.50", float("nan"))
        hbd = r["head"].get("h_bd", float("nan"))
        hcka = r["head"].get("h_cka", float("nan"))
        print(f"  {r['name']} ({r['gqa_ratio']}): h_dd={hdd:+.2e} h_bd={hbd:.4f} h_cka={hcka:.4f}")

# Layer d_diff vs noise level
print(f"\n--- Layer d_diff vs σ ---")
print(f"{'Model':<18s}", end="")
for s in [0.25, 0.50, 1.00, 2.00]:
    print(f" {'σ='+str(s):>14s}", end="")
print()
for r in results:
    print(f"{r['name']:<18s}", end="")
    for s in [0.25, 0.50, 1.00, 2.00]:
        ldd = r["layer_dd"].get(f"σ={s}", {}).get("raw_dd", float("nan"))
        print(f" {ldd:>+14.2e}", end="")
    print()

with open("/root/results/m27_2025_models.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved to /root/results/m27_2025_models.json")
