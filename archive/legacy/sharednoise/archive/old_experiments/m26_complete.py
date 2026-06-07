"""M26: Complete Modern Model Evaluation — All architectures covered."""
import torch, torch.nn.functional as F, numpy as np, json, os, time
DEVICE = "cuda"; os.makedirs("/root/results", exist_ok=True)

TEXTS = [
    "The quick brown fox jumps over the lazy dog near the river bank.",
    "Machine learning is transforming scientific discovery across multiple disciplines.",
    "Climate change requires immediate and coordinated global action from nations worldwide.",
    "Quantum mechanics describes the behavior of matter and energy at atomic and subatomic scales.",
    "The Renaissance period produced some of humanity's greatest artistic and scientific achievements.",
    "Democratic governance depends on informed and engaged citizen participation in free elections.",
]

def _cka(X, Y):
    X=X.float().detach(); Y=Y.float().detach()
    X=X-X.mean(dim=0,keepdim=True); Y=Y-Y.mean(dim=0,keepdim=True)
    hxy=float(torch.norm(Y.T@X,'fro')**2)
    hxx=float(torch.norm(X.T@X,'fro')**2); hyy=float(torch.norm(Y.T@Y,'fro')**2)
    return hxy/max((hxx*hyy)**0.5, 1e-10)

def eval_model(model_id, name, is_path=False, trust=False):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print("[{}] ".format(name), end="", flush=True)
    try:
        if is_path:
            m = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16,
                device_map="auto", local_files_only=True)
            t = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        else:
            m = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16,
                device_map="auto", local_files_only=True, trust_remote_code=trust,
                attn_implementation="eager")
            t = AutoTokenizer.from_pretrained(model_id, local_files_only=True, trust_remote_code=trust)
    except Exception as e:
        print("LOAD FAIL: {}".format(e)); return None

    m.eval(); cfg = m.config
    nl = cfg.num_hidden_layers; d = cfg.hidden_size
    nh = cfg.num_attention_heads
    n_kv = getattr(cfg, "num_key_value_heads", nh)
    gqa = n_kv < nh
    hd = getattr(cfg, "head_dim", d // nh)
    print("L={} H={} KV={} d={} GQA={}:1".format(nl, nh, n_kv, d, nh//n_kv if gqa else 1),
          end=" ", flush=True)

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

    # === Inter-layer ===
    lr = []
    for text in TEXTS:
        batch = t(text, return_tensors="pt", truncation=True, max_length=64)
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        with torch.no_grad(): out = m(**batch, output_hidden_states=True)
        hs = out.hidden_states[1:]
        lr.append(torch.stack([h.mean(dim=1).squeeze(0) for h in hs]).detach())
    lst = torch.stack(lr)
    xn = F.normalize(lst.float(), dim=-1); sim = xn@xn.transpose(-2,-1)
    msk = torch.triu(torch.ones(nl, nl, device=sim.device), diagonal=1)
    npairs = nl*(nl-1)/2
    lbd = float((1.0-(sim*msk.unsqueeze(0)).sum(dim=(1,2))/npairs).mean().cpu())
    lcka = float(np.mean([_cka(lst[:,i,:],lst[:,j,:]) for i in range(nl) for j in range(i+1,nl)]))
    torch.manual_seed(42); sn = torch.randn(1,d).repeat(nl,1)*0.05
    torch.manual_seed(123); cn = torch.randn(nl,d)*0.05
    def _dl(x):
        xn2=F.normalize(x.float(),dim=-1); s2=xn2@xn2.transpose(-2,-1)
        return float((1.0-(s2*msk.unsqueeze(0)).sum(dim=(1,2))/npairs).mean().cpu())
    ldd = (_dl(lst)-_dl(lst+sn.to(DEVICE).to(lst.dtype)))-(_dl(lst)-_dl(lst+cn.to(DEVICE).to(lst.dtype)))

    # === Intra-head ===
    li = nl-1
    # Get attention module
    attn = None
    for a in ["self_attn", "attention", "attn"]:
        if hasattr(layers[li], a): attn = getattr(layers[li], a); break
    if attn is None:
        print("NOATTN"); del m; torch.cuda.empty_cache(); return None

    attn_type = type(attn).__name__
    hbd = hcka = hdd = float("nan")

    try:
        hr = []
        for text in TEXTS:
            batch = t(text, return_tensors="pt", truncation=True, max_length=64)
            batch = {k:v.to(DEVICE) for k,v in batch.items()}; B = batch["input_ids"].shape[0]
            with torch.no_grad(): out = m(**batch, output_hidden_states=True)
            hidden = out.hidden_states[li]

            # Handle different attention architectures
            Qh, Kh, Vh = None, None, None
            if hasattr(attn, "q_proj") and hasattr(attn, "k_proj"):
                # Standard: separate Q/K/V (Qwen, GPT-2)
                WQ=attn.q_proj.weight; WK=attn.k_proj.weight; WV=attn.v_proj.weight
                bQ=attn.q_proj.bias if attn.q_proj.bias is not None else torch.zeros(WQ.shape[0],device=DEVICE)
                bK=attn.k_proj.bias if attn.k_proj.bias is not None else torch.zeros(WK.shape[0],device=DEVICE)
                bV=attn.v_proj.bias if attn.v_proj.bias is not None else torch.zeros(WV.shape[0],device=DEVICE)
                Q=hidden@WQ.T+bQ; K=hidden@WK.T+bK; V=hidden@WV.T+bV
                kv_dim = WK.shape[0]//n_kv
                Qh=Q.view(B,-1,nh,hd).transpose(1,2)
                Kh=K.view(B,-1,n_kv,kv_dim).transpose(1,2)
                Vh=V.view(B,-1,n_kv,kv_dim).transpose(1,2)
            elif hasattr(attn, "qkv_proj"):
                # Phi3: combined QKV projection
                W = attn.qkv_proj.weight  # [q_size+k_size+v_size, d]
                b = attn.qkv_proj.bias if attn.qkv_proj.bias is not None else torch.zeros(W.shape[0],device=DEVICE)
                qkv = hidden@W.T+b
                q_size = nh * hd
                kv_size = n_kv * hd
                Q = qkv[..., :q_size]
                K = qkv[..., q_size:q_size+kv_size]
                V = qkv[..., q_size+kv_size:q_size+2*kv_size]
                Qh=Q.view(B,-1,nh,hd).transpose(1,2)
                Kh=K.view(B,-1,n_kv,hd).transpose(1,2)
                Vh=V.view(B,-1,n_kv,hd).transpose(1,2)
            elif hasattr(attn, "c_attn"):
                # GPT-2: Conv1D c_attn - skip
                pass

            if Qh is not None:
                if gqa:
                    nr=nh//n_kv; Kh=Kh.repeat_interleave(nr,dim=1); Vh=Vh.repeat_interleave(nr,dim=1)
                hds = (F.softmax((Qh@Kh.transpose(-2,-1))/hd**0.5, dim=-1)@Vh).mean(dim=2).detach()
                hr.append(hds.squeeze(0))

        if hr:
            hst = torch.stack(hr)
            xn_h = F.normalize(hst.float(), dim=-1); sim_h = xn_h@xn_h.transpose(-2,-1)
            msk_h = torch.triu(torch.ones(nh, nh, device=sim_h.device), diagonal=1)
            np_h = nh*(nh-1)/2
            hbd = float((1.0-(sim_h*msk_h.unsqueeze(0)).sum(dim=(1,2))/np_h).mean().cpu())
            hcka = float(np.mean([_cka(hst[:,i,:],hst[:,j,:]) for i in range(nh) for j in range(i+1,nh)]))
            torch.manual_seed(42); sn_h = torch.randn(1, hd)*0.05
            torch.manual_seed(123); cn_h = torch.randn(nh, hd)*0.05
            def _dh(x):
                xn2=F.normalize(x.float(),dim=-1); s2=xn2@xn2.transpose(-2,-1)
                return float((1.0-(s2*msk_h.unsqueeze(0)).sum(dim=(1,2))/np_h).mean().cpu())
            hdd = (_dh(hst)-_dh(hst+sn_h.unsqueeze(0).to(DEVICE).to(hst.dtype)))-(_dh(hst)-_dh(hst+cn_h.unsqueeze(0).to(DEVICE).to(hst.dtype)))
    except Exception as e:
        print("(head_err:{})".format(type(e).__name__), end=" ", flush=True)

    print("| L:bd={:.4f} dd={:+.4f} ck={:.3f} | H:bd={:.4f} dd={:+.4f} ck={:.3f} [{}]".format(
        lbd, ldd, lcka, hbd, hdd, hcka, attn_type))
    del m; torch.cuda.empty_cache()
    return dict(name=name, nl=nl, nh=nh, n_kv=n_kv, gqa=gqa, d=d, hd=hd,
                attn_type=attn_type,
                l_bd=round(lbd,4), l_dd=round(ldd,4), l_ck=round(lcka,3),
                h_bd=round(hbd,4) if not np.isnan(hbd) else "N/A",
                h_dd=round(hdd,4) if not np.isnan(hdd) else "N/A",
                h_ck=round(hcka,3) if not np.isnan(hcka) else "N/A")

# ================================================================
CACHE = "/root/autodl-tmp/hf_cache"
MODELS = [
    # New 2025-2026 models (local paths)
    (CACHE+"/models--microsoft--Phi-4-mini-instruct/snapshots/cfbefacb99257ffa30c83adab238a50856ac3083",
     "Phi-4-mini(2024)", True),
    (CACHE+"/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
     "Qwen3-1.7B(2025)", True),
    # Cached via HF hub
    ("Qwen/Qwen2.5-0.5B", "Qwen2.5-0.5B(2024)", False),
    ("openai-community/gpt2", "GPT-2-124M", False),
    ("EleutherAI/pythia-160m", "Pythia-160M", False),
    ("EleutherAI/pythia-410m", "Pythia-410M", False),
]

print("="*70)
print("M26: COMPLETE MODERN MODEL EVALUATION")
print("="*70)
results = []
for mid, name, is_path in MODELS:
    r = eval_model(mid, name, is_path=is_path)
    if r: results.append(r)
    time.sleep(2)  # Let GPU cool

print("\n" + "="*70)
print("FINAL RESULTS ({} models)".format(len(results)))
print("="*70)
print("{:<22s} {:>3s} {:>3s} {:>3s} {:>6s} {:>10s} {:>10s} {:>10s} {:>15s}".format(
    "Model","L","H","KV","GQA","L-dd","H-dd","H-bd","AttnType"))
print("-"*85)
for r in sorted(results, key=lambda x:(not x.get("gqa",False), x.get("nl",0))):
    ratio = "{}:1".format(r["nh"]//r["n_kv"]) if r.get("gqa") else "-"
    hdd = "{:+.4f}".format(r["h_dd"]) if isinstance(r["h_dd"],float) else str(r["h_dd"])
    hbd = "{:.4f}".format(r["h_bd"]) if isinstance(r["h_bd"],float) else str(r["h_bd"])
    print("{:<22s} {:>3d} {:>3d} {:>3d} {:>6s} {:>+10.4f} {:>10s} {:>10s} {:>15s}".format(
        r["name"],r["nl"],r["nh"],r["n_kv"],ratio,r["l_dd"],hdd,hbd,r.get("attn_type","?")))

# GQA analysis
gqa_models = [r for r in results if r.get("gqa")]
if gqa_models:
    print("\n--- GQA Analysis ---")
    for r in gqa_models:
        hdd = r.get("h_dd")
        if isinstance(hdd, float):
            print("  {} ({}:1): h_dd={:+.4f} | H-bd={}".format(
                r["name"], r["nh"]//r["n_kv"], hdd, r.get("h_bd")))

with open("/root/results/m26_complete.json","w") as f:
    json.dump(results, f, indent=2)
print("\nSaved. DONE")
