"""M15 Quick: Evaluate all cached modern models in fp16."""
import torch, torch.nn.functional as F, numpy as np, json
from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = 'cuda'
TEXTS = [
    "The quick brown fox jumps over the lazy dog.",
    "Machine learning is transforming scientific discovery.",
    "Climate change requires immediate global action.",
    "Quantum mechanics describes the behavior of atoms.",
]
def _cka(X, Y):
    X=X.float().detach(); Y=Y.float().detach()
    X=X-X.mean(dim=0,keepdim=True); Y=Y-Y.mean(dim=0,keepdim=True)
    hxy=float(torch.norm(Y.T@X,'fro')**2)
    hxx=float(torch.norm(X.T@X,'fro')**2); hyy=float(torch.norm(Y.T@Y,'fro')**2)
    return hxy/max((hxx*hyy)**0.5,1e-10)

def quick_eval(mid, name, trust=False):
    print(f"[{name}] ", end="", flush=True)
    try:
        m=AutoModelForCausalLM.from_pretrained(mid, dtype=torch.float16, device_map="auto",
            local_files_only=True, trust_remote_code=trust)
        t=AutoTokenizer.from_pretrained(mid, local_files_only=True, trust_remote_code=trust)
    except Exception as e:
        print(f"SKIP: {e}"); return None
    m.eval(); cfg=m.config
    nl=cfg.num_hidden_layers; d=cfg.hidden_size
    nh=cfg.num_attention_heads; n_kv=getattr(cfg,"num_key_value_heads",nh)
    gqa=n_kv<nh; tied=getattr(cfg,"tie_word_embeddings",False)
    hd_actual=getattr(cfg,"head_dim",d//nh)
    print(f"L={nl} H={nh} KV={n_kv} d={d}", end=" ", flush=True)

    # Find layers
    layers=None
    for attr in ["model.layers","transformer.h","gpt_neox.layers","model.decoder.layers"]:
        obj=m
        try:
            for p in attr.split("."): obj=getattr(obj,p)
            layers=obj; break
        except: pass
    if layers is None: print("NOLAYERS"); del m; torch.cuda.empty_cache(); return None

    # Find attention module (varies by architecture)
    def get_attn(layer):
        for attr_name in ["self_attn","attention","attn"]:
            if hasattr(layer, attr_name): return getattr(layer, attr_name)
        return None

    # Inter-layer
    lr=[]
    for text in TEXTS:
        b=t(text,return_tensors="pt",truncation=True,max_length=64)
        b={k:v.to(DEVICE) for k,v in b.items()}
        with torch.no_grad(): o=m(**b,output_hidden_states=True)
        hs=o.hidden_states[1:]
        lr.append(torch.stack([h.mean(dim=1).squeeze(0) for h in hs]).detach())
    lst=torch.stack(lr); xn=F.normalize(lst.float(),dim=-1); sim=xn@xn.transpose(-2,-1)
    msk=torch.triu(torch.ones(nl,nl,device=sim.device),diagonal=1); npairs=nl*(nl-1)/2
    lbd=float((1.0-(sim*msk.unsqueeze(0)).sum(dim=(1,2))/npairs).mean().cpu())
    lcka=float(np.mean([_cka(lst[:,i,:],lst[:,j,:]) for i in range(nl) for j in range(i+1,nl)]))
    torch.manual_seed(42); sn=torch.randn(1,d).repeat(nl,1)*0.05
    torch.manual_seed(123); cn=torch.randn(nl,d)*0.05
    def _d(x):  # dissim from [N, nl, d]
        xn2=F.normalize(x.float(),dim=-1); s2=xn2@xn2.transpose(-2,-1)
        return float((1.0-(s2*msk.unsqueeze(0)).sum(dim=(1,2))/npairs).mean().cpu())
    lsd=_d(lst+sn.to(DEVICE).to(lst.dtype))
    lcd=_d(lst+cn.to(DEVICE).to(lst.dtype))
    les=lbd-lsd; lec=lbd-lcd; ldd=les-lec

    # Intra-head (last layer)
    li=nl-1; attn=get_attn(layers[li])
    if hasattr(attn,"q_proj"):
        WQ=attn.q_proj.weight; WK=attn.k_proj.weight; WV=attn.v_proj.weight
        bQ=attn.q_proj.bias if attn.q_proj.bias is not None else torch.zeros(WQ.shape[0],device=DEVICE)
        bK=attn.k_proj.bias if attn.k_proj.bias is not None else torch.zeros(WK.shape[0],device=DEVICE)
        bV=attn.v_proj.bias if attn.v_proj.bias is not None else torch.zeros(WV.shape[0],device=DEVICE)
        hr=[]
        for text in TEXTS:
            b=t(text,return_tensors="pt",truncation=True,max_length=64)
            b={k:v.to(DEVICE) for k,v in b.items()}; B=b["input_ids"].shape[0]
            with torch.no_grad(): o=m(**b,output_hidden_states=True)
            hidden=o.hidden_states[li]; Q=hidden@WQ.T+bQ; K=hidden@WK.T+bK; V=hidden@WV.T+bV
            kv_dim=WK.shape[0]//n_kv
            Qh=Q.view(B,-1,nh,hd_actual).transpose(1,2)
            Kh=K.view(B,-1,n_kv,kv_dim).transpose(1,2)
            Vh=V.view(B,-1,n_kv,kv_dim).transpose(1,2)
            if gqa:
                nr=nh//n_kv; Kh=Kh.repeat_interleave(nr,dim=1); Vh=Vh.repeat_interleave(nr,dim=1)
            scale=hd_actual**0.5
            hds=(F.softmax((Qh@Kh.transpose(-2,-1))/scale,dim=-1)@Vh).mean(dim=2).detach()
            hr.append(hds.squeeze(0))
        hst=torch.stack(hr); xn_h=F.normalize(hst.float(),dim=-1); sim_h=xn_h@xn_h.transpose(-2,-1)
        msk_h=torch.triu(torch.ones(nh,nh,device=sim_h.device),diagonal=1); np_h=nh*(nh-1)/2
        hbd=float((1.0-(sim_h*msk_h.unsqueeze(0)).sum(dim=(1,2))/np_h).mean().cpu())
        hcka=float(np.mean([_cka(hst[:,i,:],hst[:,j,:]) for i in range(nh) for j in range(i+1,nh)]))
        torch.manual_seed(42); sn_h=torch.randn(1,hd_actual)*0.05
        torch.manual_seed(123); cn_h=torch.randn(nh,hd_actual)*0.05
        def _dh(x):
            xn2=F.normalize(x.float(),dim=-1); s2=xn2@xn2.transpose(-2,-1)
            return float((1.0-(s2*msk_h.unsqueeze(0)).sum(dim=(1,2))/np_h).mean().cpu())
        hsd=_dh(hst+sn_h.unsqueeze(0).to(DEVICE).to(hst.dtype))
        hcd=_dh(hst+cn_h.unsqueeze(0).to(DEVICE).to(hst.dtype))
        hes=hbd-hsd; hec=hbd-hcd; hdd=hes-hec
    else: hbd=hcka=hdd=float("nan")

    print(f"| L:bd={lbd:.4f} dd={ldd:+.3f} ck={lcka:.3f} | H:bd={hbd:.4f} dd={hdd:+.3f} ck={hcka:.3f}")
    del m; torch.cuda.empty_cache()
    return dict(name=name,nl=nl,nh=nh,n_kv=n_kv,gqa=gqa,tied=tied,
                l_bd=round(lbd,4),l_dd=round(ldd,3),l_ck=round(lcka,3),
                h_bd=round(hbd,4) if not np.isnan(hbd) else "N/A",
                h_dd=round(hdd,3) if not np.isnan(hdd) else "N/A",
                h_ck=round(hcka,3) if not np.isnan(hcka) else "N/A")

print("MODERN MODEL SURVEY (cached + fp16)")
print("="*65)
results=[]
for mid,name,trust in [
    ("Qwen/Qwen3-1.7B","Qwen3-1.7B",True),
    ("google/gemma-4-e4b-it","Gemma-4-E4B",True),
    ("microsoft/Phi-4-mini-instruct","Phi-4-mini",True),
    ("HuggingFaceTB/SmolLM3-3B","SmolLM3-3B",True),
    ("google/gemma-3-4b-it","Gemma-3-4B",True),
    ("Qwen/Qwen2.5-0.5B","Qwen2.5-0.5B",True),
    ("EleutherAI/pythia-160m","Pythia-160M",False),
    ("openai-community/gpt2","GPT-2-124M",False),
]:
    r=quick_eval(mid,name,trust)
    if r: results.append(r)

print(f"\n{'Name':<20s} {'GQA':<6s} {'Tied':<6s} {'L-dd':<10s} {'L-bd':<10s} {'H-dd':<10s} {'H-bd':<10s}")
print("-"*72)
for r in sorted(results, key=lambda x: (not x["gqa"], x["nl"])):
    hdd = f"{r['h_dd']:+.3f}" if r["h_dd"] != "N/A" else "N/A"
    hbd = f"{r['h_bd']:.4f}" if r["h_bd"] != "N/A" else "N/A"
    print(f"{r['name']:<20s} {str(r['gqa']):<6s} {str(r['tied']):<6s} {r['l_dd']:+.3f}     {r['l_bd']:.4f}     {hdd:<10s} {hbd:<10s}")

with open("/root/results/m15_quick.json","w") as f: json.dump(results,f,indent=2)
print(f"\n{len(results)} models saved.")
