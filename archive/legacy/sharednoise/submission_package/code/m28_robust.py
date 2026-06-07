"""M28 Robust: CKA vs d_diff on all available models. Saves incrementally."""
import torch, torch.nn.functional as F, numpy as np, json, os, time
DEVICE="cuda";os.makedirs("/root/results",exist_ok=True)
RESULT_PATH="/root/results/m28_robust.json"

TEXTS=["The quick brown fox jumps over the lazy dog near the river bank yesterday.",
       "Machine learning is transforming scientific discovery across multiple disciplines.",
       "Climate change requires immediate and coordinated global action from all nations.",
       "Quantum mechanics describes matter and energy at atomic and subatomic scales precisely.",
       "The Renaissance produced humanity's greatest artistic and scientific achievements.",
       "Democratic governance depends on informed citizen participation in free elections.",
       "Neural networks have revolutionized natural language processing and computer vision.",
       "Global supply chains face unprecedented challenges from geopolitical tensions today."]

def _cka(X,Y):
    X=X.float()-X.mean(0,keepdim=True);Y=Y.float()-Y.mean(0,keepdim=True)
    return float((torch.norm(Y.T@X,'fro')**2)/max((torch.norm(X.T@X,'fro')**2)*(torch.norm(Y.T@Y,'fro')**2)**0.5,1e-10))

def save_results(results):
    with open(RESULT_PATH,"w") as f:json.dump(results,f,indent=2)

@torch.no_grad()
def eval_one(model_id,name,is_local=False,local_path=None,is_encoder=False):
    from transformers import AutoModelForCausalLM,AutoModel,AutoTokenizer
    print(f"\n[{name}]",end=" ",flush=True)
    try:
        if is_local:
            m=(AutoModel if is_encoder else AutoModelForCausalLM).from_pretrained(local_path,torch_dtype=torch.float16,device_map="auto",local_files_only=True,attn_implementation="eager")
            t=AutoTokenizer.from_pretrained(local_path,local_files_only=True)
        else:
            m=(AutoModel if is_encoder else AutoModelForCausalLM).from_pretrained(model_id,torch_dtype=torch.float16,device_map="auto",attn_implementation="eager")
            t=AutoTokenizer.from_pretrained(model_id)
    except Exception as e:print(f"LOAD:{e}");return None

    m.eval();cfg=m.config
    nl=cfg.num_hidden_layers;d=cfg.hidden_size
    nh=cfg.num_attention_heads;n_kv=getattr(cfg,"num_key_value_heads",nh)
    gqa=n_kv<nh;hd=getattr(cfg,"head_dim",d//nh)
    ratio_str=f"{nh//n_kv}:1" if gqa else "1:1"
    print(f"L={nl} H={nh} KV={n_kv} d={d}",end=" ",flush=True)

    # Find layers
    layers=None
    for attr in ["model.layers","transformer.h","model.decoder.layers","language_model.model.layers",
                 "encoder.layer","bert.encoder.layer","roberta.encoder.layer","transformer.encoder.layer",
                 "model.encoder.layers","deberta.encoder.layer","albert.encoder.albert_layer_groups",
                 "encoder.albert_layer_groups"]:
        obj=m
        try:
            for p in attr.split("."):obj=getattr(obj,p)
            if isinstance(obj,(list,torch.nn.ModuleList)) and len(obj)>0:layers=obj;break
        except:pass
    if layers is None:print("NOLAYERS");del m;torch.cuda.empty_cache();return None

    # === Layer-level d_diff + CKA ===
    lr_all=[]
    for text in TEXTS:
        try:
            batch=t(text,return_tensors="pt",truncation=True,max_length=64)
            batch={k:v.to(DEVICE) for k,v in batch.items()}
            out=m(**batch,output_hidden_states=True)
            hs=out.hidden_states[1:]
            lr_all.append(torch.stack([h.mean(dim=1).squeeze(0) for h in hs]))
        except Exception as e:
            if len(lr_all)==0:print(f"FWD:{e}");del m;torch.cuda.empty_cache();return None
            break
    if len(lr_all)==0:print("NODATA");del m;torch.cuda.empty_cache();return None

    lst=torch.stack(lr_all);msk=torch.triu(torch.ones(nl,nl,device=DEVICE),diagonal=1);npairs=nl*(nl-1)/2
    def layer_dd(t):
        xn=F.normalize(t.float(),dim=-1);sim=xn@xn.transpose(-2,-1)
        return float((1.0-(sim*msk.unsqueeze(0)).sum(dim=(1,2))/npairs).mean().cpu())

    lbd=layer_dd(lst)
    lcka=float(np.mean([_cka(lst[:,i,:],lst[:,j,:]) for i in range(nl) for j in range(i+1,nl)]))
    # d_diff at 2 noise levels
    ldd_results={}
    for sigma in [0.5,1.0]:
        sn=torch.randn(1,d,device=DEVICE).repeat(nl,1)*sigma
        cn=torch.randn(nl,d,device=DEVICE)*sigma
        ldd_results[f"s{sigma}"]=layer_dd(lst+cn.unsqueeze(0).to(lst.dtype))-layer_dd(lst+sn.unsqueeze(0).to(lst.dtype))
    print(f"ldd={ldd_results['s0.5']:+.4f} cka={lcka:.4f}",end=" ",flush=True)

    # === Head-level (only for GQA) ===
    li=nl-1;attn=None
    for a in ["self_attn","attention","attn"]:
        if hasattr(layers[li],a):attn=getattr(layers[li],a);break
    attn_type=type(attn).__name__ if attn else "?"
    hbd=hcka=hdd_s50=None

    if attn and gqa:
        try:
            hr_list=[]
            for text in TEXTS[:6]:
                batch=t(text,return_tensors="pt",truncation=True,max_length=64)
                batch={k:v.to(DEVICE) for k,v in batch.items()};B=batch["input_ids"].shape[0]
                out=m(**batch,output_hidden_states=True);hidden=out.hidden_states[li]
                Qh,Kh,Vh=None,None,None
                if hasattr(attn,"q_proj") and hasattr(attn,"k_proj"):
                    WQ,WK,WV=attn.q_proj.weight,attn.k_proj.weight,attn.v_proj.weight
                    bQ=attn.q_proj.bias if attn.q_proj.bias is not None else torch.zeros(WQ.shape[0],device=DEVICE)
                    bK=attn.k_proj.bias if attn.k_proj.bias is not None else torch.zeros(WK.shape[0],device=DEVICE)
                    bV=attn.v_proj.bias if attn.v_proj.bias is not None else torch.zeros(WV.shape[0],device=DEVICE)
                    Q=hidden@WQ.T+bQ;K=hidden@WK.T+bK;V=hidden@WV.T+bV
                    Qh=Q.view(B,-1,nh,hd).transpose(1,2);Kh=K.view(B,-1,n_kv,hd).transpose(1,2);Vh=V.view(B,-1,n_kv,hd).transpose(1,2)
                elif hasattr(attn,"qkv_proj"):
                    W=attn.qkv_proj.weight;b=attn.qkv_proj.bias if attn.qkv_proj.bias is not None else torch.zeros(W.shape[0],device=DEVICE)
                    qkv=hidden@W.T+b;qs,kvs=nh*hd,n_kv*hd
                    Q=qkv[...,:qs];K=qkv[...,qs:qs+kvs];V=qkv[...,qs+kvs:qs+2*kvs]
                    Qh=Q.view(B,-1,nh,hd).transpose(1,2);Kh=K.view(B,-1,n_kv,hd).transpose(1,2);Vh=V.view(B,-1,n_kv,hd).transpose(1,2)
                if Qh is not None:
                    nr=nh//n_kv;Kh=Kh.repeat_interleave(nr,dim=1);Vh=Vh.repeat_interleave(nr,dim=1)
                    ho=(F.softmax(Qh@Kh.transpose(-2,-1)/hd**0.5,dim=-1)@Vh).mean(dim=2).detach()
                    hr_list.append(ho.squeeze(0))
            if hr_list:
                hst=torch.stack(hr_list);msk_h=torch.triu(torch.ones(nh,nh,device=DEVICE),diagonal=1);np_h=nh*(nh-1)/2
                def head_dd(t):
                    xn=F.normalize(t.float(),dim=-1);sim=xn@xn.transpose(-2,-1)
                    return float((1.0-(sim*msk_h.unsqueeze(0)).sum(dim=(1,2))/np_h).mean().cpu())
                hbd=head_dd(hst)
                hcka=float(np.mean([_cka(hst[:,i,:],hst[:,j,:]) for i in range(nh) for j in range(i+1,nh)]))
                sn_h=torch.randn(1,hd,device=DEVICE).repeat(nh,1)*0.50
                cn_h=torch.randn(nh,hd,device=DEVICE)*0.50
                hdd_s50=head_dd(hst+cn_h.unsqueeze(0).to(hst.dtype))-head_dd(hst+sn_h.unsqueeze(0).to(hst.dtype))
                print(f"hdd={hdd_s50:+.4f} hcka={hcka:.4f}",end=" ",flush=True)
        except Exception as e:print(f"(herr:{type(e).__name__})",end=" ",flush=True)

    print(f"[{attn_type}]")
    del m;torch.cuda.empty_cache();time.sleep(1)
    return dict(name=name,nl=nl,nh=nh,n_kv=n_kv,d=d,hd=hd,gqa=gqa,ratio=ratio_str,
                l_bd=round(lbd,6),l_cka=round(lcka,6),l_dd_s50=round(ldd_results['s0.5'],6),l_dd_s100=round(ldd_results['s1.0'],6),
                h_bd=round(hbd,6) if hbd is not None else None,
                h_cka=round(hcka,6) if hcka is not None else None,
                h_dd_s50=round(hdd_s50,6) if hdd_s50 is not None else None,
                attn_type=attn_type)

# ============================================================
CACHE="/root/autodl-tmp/hf_cache"
MODELS=[
    # Encoder
    ("bert-base-uncased","BERT-base",False,None,True),
    ("FacebookAI/roberta-base","RoBERTa-base",False,None,True),
    # Decoder (no GQA)
    ("openai-community/gpt2","GPT-2-124M",False,None,False),
    ("openai-community/gpt2-medium","GPT-2-355M",False,None,False),
    ("EleutherAI/pythia-160m","Pythia-160M",False,None,False),
    ("EleutherAI/pythia-410m","Pythia-410M",False,None,False),
    ("EleutherAI/pythia-1b","Pythia-1B",False,None,False),
    # GQA models
    ("Qwen/Qwen2.5-0.5B","Qwen2.5-0.5B",False,None,False),
    (None,"Qwen3-1.7B",True,CACHE+"/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",False),
    (None,"SmolLM3-3B",True,CACHE+"/models--HuggingFaceTB--SmolLM3-3B/snapshots/a07cc9a04f16550a088caea529712d1d335b0ac1",False),
    # ALBERT (shared layers) — try to download
    ("albert-base-v2","ALBERT-base",False,None,True),
]

print("="*60)
print("M28 Robust: CKA vs SharedNoise")
print(f"Models: {len(MODELS)}")
print("="*60)

# Load existing results
results=[]
if os.path.exists(RESULT_PATH):
    results=json.load(open(RESULT_PATH))
    done_names={r["name"] for r in results}
    print(f"Resuming: {len(results)} already done ({done_names})")

for args in MODELS:
    mid,name,is_local,local_path,is_encoder=args
    if any(r["name"]==name for r in results):
        print(f"\n[{name}] SKIP (already done)",end="",flush=True)
        continue
    r=eval_one(mid,name,is_local=is_local,local_path=local_path,is_encoder=is_encoder)
    if r:results.append(r);save_results(results)

# === Analysis ===
print("\n"+"="*70)
print(f"RESULTS: {len(results)} models")
print("="*70)

if len(results)>=4:
    from scipy import stats
    ldds=np.array([r["l_dd_s50"] for r in results])
    lckas=np.array([r["l_cka"] for r in results])
    rho,_=stats.spearmanr(ldds,lckas)
    dissociation=1.0-abs(rho)
    n_perm=10000;rng=np.random.RandomState(42)
    perm_rhos=[stats.spearmanr(ldds,rng.permutation(lckas))[0] for _ in range(n_perm)]
    p_perm=float((sum(np.abs(perm_rhos)<=abs(rho))+1)/(n_perm+1))

    print(f"ρ(CKA,d_diff)={rho:.4f} | Dissociation={dissociation:.4f} | p_perm={p_perm:.4f}")

    print(f"\n{'Model':<20s} {'Enc':>3s} {'L':>3s} {'d':>5s} {'GQA':>5s} {'l_dd':>10s} {'l_cka':>8s} {'h_dd':>10s}")
    print("-"*85)
    for r in sorted(results,key=lambda x:x.get("nl",0)):
        hdd=f"{r['h_dd_s50']:+.4f}" if r.get("h_dd_s50") is not None else "N/A"
        print(f"{r['name']:<20s} {'Y' if r.get('nl',99)<20 else 'N':>3s} {r['nl']:>3d} {r['d']:>5d} "
              f"{r['ratio']:>5s} {r['l_dd_s50']:>+10.6f} {r['l_cka']:>8.6f} {hdd:>10s}")

    out={"results":results,"spearman_rho":rho,"dissociation":dissociation,"permutation_p":p_perm,"n_models":len(results)}
    save_results(out)

print(f"\nSaved to {RESULT_PATH}")
