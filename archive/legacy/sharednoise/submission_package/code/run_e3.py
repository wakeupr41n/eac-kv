"""E3: SharedNoise on large frontier models (Qwen3-8B, Llama-3.1-8B etc)."""
import torch, torch.nn.functional as F, numpy as np, json, os, time
from transformers import AutoModelForCausalLM, AutoTokenizer
DEVICE="cuda";os.makedirs("/root/results",exist_ok=True)

TEXTS=["The quick brown fox jumps over the lazy dog near the river bank yesterday.",
       "Machine learning is transforming scientific discovery across multiple disciplines.",
       "Climate change requires immediate and coordinated global action from all nations.",
       "Quantum mechanics describes matter and energy at atomic and subatomic scales precisely.",
       "The Renaissance period produced humanity's greatest artistic achievements.",
       "Democratic governance depends on informed citizen participation in free elections.",
       "Neural networks have revolutionized natural language processing and computer vision.",
       "Global supply chains face unprecedented challenges from geopolitical tensions today."]

@torch.no_grad()
def eval_model(model_id,name):
    print(f"\n[{name}] loading...",flush=True)
    m=AutoModelForCausalLM.from_pretrained(model_id,torch_dtype=torch.float16,device_map="auto",attn_implementation="eager")
    t=AutoTokenizer.from_pretrained(model_id)
    m.eval();cfg=m.config
    nl=cfg.num_hidden_layers;d=cfg.hidden_size
    nh=cfg.num_attention_heads;n_kv=getattr(cfg,"num_key_value_heads",nh)
    gqa=nh//n_kv;hd=getattr(cfg,"head_dim",d//nh)
    print(f"L={nl} H={nh} KV={n_kv} d={d} hd={hd} GQA={gqa}:1",flush=True)

    # Layer-level d_diff at 4 noise levels
    lr_all=[]
    for text in TEXTS:
        batch=t(text,return_tensors="pt",truncation=True,max_length=64)
        batch={k:v.to(DEVICE) for k,v in batch.items()}
        out=m(**batch,output_hidden_states=True)
        hs=out.hidden_states[1:];lr_all.append(torch.stack([h.mean(dim=1).squeeze(0) for h in hs]))
    lst=torch.stack(lr_all)
    msk=torch.triu(torch.ones(nl,nl,device=DEVICE),diagonal=1);npairs=nl*(nl-1)/2

    def ldd(t):
        xn=F.normalize(t.float(),dim=-1);sim=xn@xn.transpose(-2,-1)
        return float((1.0-(sim*msk.unsqueeze(0)).sum(dim=(1,2))/npairs).mean().cpu())

    dd_results={}
    for sigma in [0.5,1.0,2.0,5.0]:
        sn=torch.randn(1,d,device=DEVICE).repeat(nl,1)*sigma
        cn=torch.randn(nl,d,device=DEVICE)*sigma
        dd_results[str(sigma)]=ldd(lst+cn.unsqueeze(0).to(lst.dtype))-ldd(lst+sn.unsqueeze(0).to(lst.dtype))
    print(f"L-dd: " + " ".join([f"s{s}={dd_results[str(s)]:+.2e}" for s in [0.5,1.0,2.0,5.0]]),flush=True)

    # Head-level
    layers=None
    for attr in ["model.layers","transformer.h","model.decoder.layers"]:
        obj=m
        try:
            for p in attr.split("."):obj=getattr(obj,p)
            if isinstance(obj,(list,torch.nn.ModuleList)) and len(obj)>0:layers=obj;break
        except:pass
    li=nl-1;attn=None
    for a in ["self_attn","attention","attn"]:
        if hasattr(layers[li],a):attn=getattr(layers[li],a);break
    hdd_val=None
    if attn and hasattr(attn,"q_proj") and n_kv<nh:
        try:
            hr_list=[]
            for text in TEXTS[:6]:
                batch=t(text,return_tensors="pt",truncation=True,max_length=64)
                batch={k:v.to(DEVICE) for k,v in batch.items()};B=batch["input_ids"].shape[0]
                out=m(**batch,output_hidden_states=True);hidden=out.hidden_states[li]
                WQ,WK,WV=attn.q_proj.weight,attn.k_proj.weight,attn.v_proj.weight
                bQ=attn.q_proj.bias if attn.q_proj.bias is not None else torch.zeros(WQ.shape[0],device=DEVICE)
                bK=attn.k_proj.bias if attn.k_proj.bias is not None else torch.zeros(WK.shape[0],device=DEVICE)
                bV=attn.v_proj.bias if attn.v_proj.bias is not None else torch.zeros(WV.shape[0],device=DEVICE)
                Q=hidden@WQ.T+bQ;K=hidden@WK.T+bK;V=hidden@WV.T+bV
                Qh=Q.view(B,-1,nh,hd).transpose(1,2);Kh=K.view(B,-1,n_kv,hd).transpose(1,2);Vh=V.view(B,-1,n_kv,hd).transpose(1,2)
                nr=nh//n_kv;Kh=Kh.repeat_interleave(nr,dim=1);Vh=Vh.repeat_interleave(nr,dim=1)
                ho=(F.softmax(Qh@Kh.transpose(-2,-1)/hd**0.5,dim=-1)@Vh).mean(dim=2).detach()
                hr_list.append(ho.squeeze(0))
            hst=torch.stack(hr_list);msk_h=torch.triu(torch.ones(nh,nh,device=DEVICE),diagonal=1);np_h=nh*(nh-1)/2
            def hdd(t):
                xn=F.normalize(t.float(),dim=-1);sim=xn@xn.transpose(-2,-1)
                return float((1.0-(sim*msk_h.unsqueeze(0)).sum(dim=(1,2))/np_h).mean().cpu())
            sn_h=torch.randn(1,hd,device=DEVICE).repeat(nh,1)*0.5;cn_h=torch.randn(nh,hd,device=DEVICE)*0.5
            hdd_val=hdd(hst+cn_h.unsqueeze(0).to(hst.dtype))-hdd(hst+sn_h.unsqueeze(0).to(hst.dtype))
            print(f"H-dd: {hdd_val:+.2e}",flush=True)
        except Exception as e:print(f"H-err:{e}",flush=True)

    del m;torch.cuda.empty_cache();time.sleep(2)
    return {"name":name,"nl":nl,"nh":nh,"n_kv":n_kv,"d":d,"gqa":gqa,"hd":hd,
            "layer_dd":dd_results,"head_dd":hdd_val}

# ============================================================
MODELS=[("Qwen/Qwen3-8B","Qwen3-8B")]
results=[]
for mid,name in MODELS:
    r=eval_model(mid,name)
    if r:results.append(r)

with open("/root/results/run_e3.json","w") as f:json.dump(results,f,indent=2)
for r in results:
    print(f"\n{r['name']}: GQA={r['gqa']}:1 d={r['d']}")
    for s,dd in r["layer_dd"].items():print(f"  s{s}: {dd:+.4e}")
    print(f"  H-dd: {r['head_dd']}")
print("\nDONE")
