"""M15 New: Evaluate downloaded 2025-2026 models from local paths."""
import torch, torch.nn.functional as F, numpy as np, json, os, time
DEVICE = "cuda"
os.makedirs("/root/results", exist_ok=True)

TEXTS = [
    "The quick brown fox jumps over the lazy dog.",
    "Machine learning is transforming scientific discovery.",
    "Climate change requires immediate global action.",
    "Quantum mechanics describes the behavior of atoms.",
    "The Renaissance produced great artistic and scientific works.",
    "Democratic governance requires informed citizen participation.",
]

def _cka(X, Y):
    X=X.float().detach(); Y=Y.float().detach()
    X=X-X.mean(dim=0,keepdim=True); Y=Y-Y.mean(dim=0,keepdim=True)
    hxy=float(torch.norm(Y.T@X,'fro')**2)
    hxx=float(torch.norm(X.T@X,'fro')**2); hyy=float(torch.norm(Y.T@Y,'fro')**2)
    return hxy/max((hxx*hyy)**0.5,1e-10)

def eval_model(model_path, name, model_cls, trust=True):
    print("[{}] ".format(name), end="", flush=True)
    try:
        os.environ["HF_HUB_OFFLINE"] = "1"
        m = model_cls.from_pretrained(model_path, dtype=torch.float16, device_map="auto",
            local_files_only=True, trust_remote_code=trust)
        from transformers import AutoTokenizer
        t = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=trust)
    except Exception as e:
        print("SKIP: {}".format(e)); return None

    m.eval(); cfg = m.config
    nl = cfg.num_hidden_layers; d = cfg.hidden_size
    nh = cfg.num_attention_heads; n_kv = getattr(cfg, "num_key_value_heads", nh)
    gqa = n_kv < nh; tied = getattr(cfg, "tie_word_embeddings", False)
    hd = getattr(cfg, "head_dim", d // nh)
    print("L={} H={} KV={} d={} GQA={}".format(nl, nh, n_kv, d, gqa), end=" ", flush=True)

    # Find layers
    layers = None
    for attr in ["model.layers", "transformer.h", "model.decoder.layers", "language_model.model.layers"]:
        obj = m
        try:
            for p in attr.split("."): obj = getattr(obj, p)
            layers = obj; break
        except: pass
    if layers is None:
        print("NOLAYERS"); del m; torch.cuda.empty_cache(); return None

    # Inter-layer
    lr = []
    for text in TEXTS:
        batch = t(text, return_tensors="pt", truncation=True, max_length=64)
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        with torch.no_grad(): out = m(**batch, output_hidden_states=True)
        hs = out.hidden_states[1:]
        lr.append(torch.stack([h.mean(dim=1).squeeze(0) for h in hs]).detach())
    lst = torch.stack(lr); xn = F.normalize(lst.float(), dim=-1); sim = xn @ xn.transpose(-2, -1)
    msk = torch.triu(torch.ones(nl, nl, device=sim.device), diagonal=1); npairs = nl*(nl-1)/2
    lbd = float((1.0-(sim*msk.unsqueeze(0)).sum(dim=(1,2))/npairs).mean().cpu())
    lcka = float(np.mean([_cka(lst[:,i,:], lst[:,j,:]) for i in range(nl) for j in range(i+1, nl)]))
    torch.manual_seed(42); sn = torch.randn(1, d).repeat(nl, 1)*0.05
    torch.manual_seed(123); cn = torch.randn(nl, d)*0.05
    def _d(x):
        xn2 = F.normalize(x.float(), dim=-1); s2 = xn2 @ xn2.transpose(-2, -1)
        return float((1.0-(s2*msk.unsqueeze(0)).sum(dim=(1,2))/npairs).mean().cpu())
    lsd = _d(lst + sn.to(DEVICE).to(lst.dtype))
    lcd = _d(lst + cn.to(DEVICE).to(lst.dtype))
    ldd = (lbd - lsd) - (lbd - lcd)

    # Intra-head
    def get_attn(layer):
        for attr_name in ["self_attn", "attention", "attn"]:
            if hasattr(layer, attr_name): return getattr(layer, attr_name)
        return None

    li = nl - 1; attn = get_attn(layers[li])
    if attn and hasattr(attn, "q_proj"):
        WQ = attn.q_proj.weight; WK = attn.k_proj.weight; WV = attn.v_proj.weight
        bQ = attn.q_proj.bias if attn.q_proj.bias is not None else torch.zeros(WQ.shape[0], device=DEVICE)
        bK = attn.k_proj.bias if attn.k_proj.bias is not None else torch.zeros(WK.shape[0], device=DEVICE)
        bV = attn.v_proj.bias if attn.v_proj.bias is not None else torch.zeros(WV.shape[0], device=DEVICE)
        hr = []
        for text in TEXTS:
            batch = t(text, return_tensors="pt", truncation=True, max_length=64)
            batch = {k: v.to(DEVICE) for k, v in batch.items()}; B = batch["input_ids"].shape[0]
            with torch.no_grad(): out = m(**batch, output_hidden_states=True)
            hidden = out.hidden_states[li]
            Q = hidden @ WQ.T + bQ; K = hidden @ WK.T + bK; V = hidden @ WV.T + bV
            kv_dim = WK.shape[0] // n_kv
            Qh = Q.view(B, -1, nh, hd).transpose(1, 2)
            Kh = K.view(B, -1, n_kv, kv_dim).transpose(1, 2)
            Vh = V.view(B, -1, n_kv, kv_dim).transpose(1, 2)
            if gqa:
                nr = nh // n_kv; Kh = Kh.repeat_interleave(nr, dim=1); Vh = Vh.repeat_interleave(nr, dim=1)
            scale = hd ** 0.5
            hds = (F.softmax((Qh @ Kh.transpose(-2, -1)) / scale, dim=-1) @ Vh).mean(dim=2).detach()
            hr.append(hds.squeeze(0))
        hst = torch.stack(hr); xn_h = F.normalize(hst.float(), dim=-1); sim_h = xn_h @ xn_h.transpose(-2, -1)
        msk_h = torch.triu(torch.ones(nh, nh, device=sim_h.device), diagonal=1); np_h = nh*(nh-1)/2
        hbd = float((1.0-(sim_h*msk_h.unsqueeze(0)).sum(dim=(1,2))/np_h).mean().cpu())
        hcka = float(np.mean([_cka(hst[:,i,:], hst[:,j,:]) for i in range(nh) for j in range(i+1, nh)]))
        torch.manual_seed(42); sn_h = torch.randn(1, hd)*0.05
        torch.manual_seed(123); cn_h = torch.randn(nh, hd)*0.05
        def _dh(x):
            xn2 = F.normalize(x.float(), dim=-1); s2 = xn2 @ xn2.transpose(-2, -1)
            return float((1.0-(s2*msk_h.unsqueeze(0)).sum(dim=(1,2))/np_h).mean().cpu())
        hsd = _dh(hst + sn_h.unsqueeze(0).to(DEVICE).to(hst.dtype))
        hcd = _dh(hst + cn_h.unsqueeze(0).to(DEVICE).to(hst.dtype))
        hdd = (hbd - hsd) - (hbd - hcd)
    else:
        hbd = hcka = hdd = float("nan")

    print("| L:bd={:.4f} dd={:+.4f} ck={:.3f} | H:bd={:.4f} dd={:+.4f} ck={:.3f}".format(
        lbd, ldd, lcka, hbd, hdd, hcka))
    del m; torch.cuda.empty_cache()
    return dict(name=name, nl=nl, nh=nh, n_kv=n_kv, gqa=gqa, tied=tied,
                l_bd=round(lbd,4), l_dd=round(ldd,4), l_ck=round(lcka,3),
                h_bd=round(hbd,4) if not np.isnan(hbd) else "N/A",
                h_dd=round(hdd,4) if not np.isnan(hdd) else "N/A",
                h_ck=round(hcka,3) if not np.isnan(hcka) else "N/A")

from transformers import AutoModelForCausalLM

CACHE = "/root/autodl-tmp/hf_cache"
NEW_MODELS = [
    (CACHE + "/models--microsoft--Phi-4-mini-instruct/snapshots/cfbefacb99257ffa30c83adab238a50856ac3083",
     "Phi-4-mini"),
    (CACHE + "/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
     "Qwen3-1.7B"),
]

# Also add cached models for comparison
CACHED_MODELS = [
    ("Qwen/Qwen2.5-0.5B", "Qwen2.5-0.5B", True),
    ("openai-community/gpt2", "GPT-2-124M", False),
    ("EleutherAI/pythia-410m", "Pythia-410M", False),
]

print("=" * 65)
print("2025-2026 MODERN MODEL EVALUATION")
print("=" * 65)
results = []

# New models from local path
for path, name in NEW_MODELS:
    r = eval_model(path, name, AutoModelForCausalLM)
    if r: results.append(r)

# Cached models
for mid, name, trust in CACHED_MODELS:
    r = eval_model(mid, name, AutoModelForCausalLM)
    if r: results.append(r)

print("\n" + "=" * 65)
print("RESULTS ({})".format(len(results)))
print("=" * 65)
print("{:<20s} {:>4s} {:>4s} {:>4s} {:>5s} {:>10s} {:>10s} {:>10s} {:>10s}".format(
    "Model", "L", "H", "KV", "GQA", "L-dd", "L-bd", "H-dd", "H-bd"))
print("-" * 82)
for r in sorted(results, key=lambda x: (not x["gqa"], x["nl"])):
    hdd = "{:+.4f}".format(r["h_dd"]) if r["h_dd"] != "N/A" else "N/A"
    hbd = "{:.4f}".format(r["h_bd"]) if r["h_bd"] != "N/A" else "N/A"
    print("{:<20s} {:>4d} {:>4d} {:>4d} {:>5s} {:>+10.4f} {:>10.4f} {:>10s} {:>10s}".format(
        r["name"], r["nl"], r["nh"], r["n_kv"], str(r["gqa"]), r["l_dd"], r["l_bd"], hdd, hbd))

with open("/root/results/m15_new.json", "w") as f:
    json.dump(results, f, indent=2)
print("\nSaved to /root/results/m15_new.json")
print("DONE")
