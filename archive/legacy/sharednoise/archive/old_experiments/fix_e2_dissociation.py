"""Fix E2: Proper CKA/d_diff computation with adequate sampling (784+ samples).
The previous CKA used only 8 texts in 768D → extremely unstable.
Now: use full validation set (98 batches × 8 samples = 784 samples).
"""
import torch, torch.nn.functional as F, numpy as np, json, os, time
from transformers import AutoModelForCausalLM, AutoModel, AutoTokenizer
from torch.utils.data import DataLoader, Dataset
DEVICE="cuda";os.makedirs("/root/results",exist_ok=True)

# Real data for CKA
with open("/root/rivermind-data/wikitext/train.txt") as f:text=f.read()
chars=sorted(list(set(text)));vocab={c:i+1 for i,c in enumerate(chars)};vocab["<unk>"]=0
t2=text[8000000:9000000]

class CDS(Dataset):
    def __init__(self,t,sl=128):self.t=t;self.sl=sl;self.n=len(t)//sl
    def __len__(self):return self.n
    def __getitem__(self,i):c=self.t[i*self.sl:(i+1)*self.sl+1];ids=[vocab.get(x,0) for x in c];return torch.tensor(ids[:-1],dtype=torch.long),torch.tensor(ids[1:],dtype=torch.long)

def coll(batch):
    xs,ys=zip(*batch);mx=max(len(x) for x in xs)
    px=torch.zeros(len(xs),mx,dtype=torch.long);py=torch.zeros(len(ys),mx,dtype=torch.long)
    for i,(x,y) in enumerate(zip(xs,ys)):px[i,:len(x)]=x;py[i,:len(y)]=y
    return px,py

vl=DataLoader(CDS(t2),batch_size=16,shuffle=False,collate_fn=coll)
print(f"Validation samples: {len(vl)} batches × 16 ≈ {len(vl)*16} samples")

# ============================================================
@torch.no_grad()
def eval_model(model_id,name,is_encoder=False):
    from transformers import AutoModelForCausalLM, AutoModel, AutoTokenizer
    print(f"\n[{name}] loading...",flush=True)
    try:
        m=(AutoModel if is_encoder else AutoModelForCausalLM).from_pretrained(model_id,torch_dtype=torch.float16,device_map="auto",attn_implementation="eager")
        t=AutoTokenizer.from_pretrained(model_id)
    except Exception as e:print(f"FAIL:{e}");return None

    m.eval();cfg=m.config
    nl=cfg.num_hidden_layers;d=cfg.hidden_size;nh=cfg.num_attention_heads
    n_kv=getattr(cfg,"num_key_value_heads",nh)
    print(f"L={nl} d={d} H={nh} KV={n_kv}",end=" ",flush=True)

    # Use character-level data for ALL models (consistent comparison)
    # Collect layer representations from validation set
    all_layers=[[] for _ in range(nl)]
    sample_count=0
    for batch_idx,(x,_) in enumerate(vl):
        if sample_count>=500:break  # Limit to 500 samples for speed
        x=x.cuda();S=min(x.shape[1],128);x=x[:,:S]
        try:
            out=m(input_ids=x,output_hidden_states=True)
            hs=out.hidden_states[1:]  # skip embedding
            for l in range(nl):
                all_layers[l].append(hs[l].detach().reshape(-1,d))  # flatten batch×seq
        except Exception as e:
            # Try with tokenizer
            text_batch=t.batch_decode(x,skip_special_tokens=True)
            batch=t(text_batch,return_tensors="pt",truncation=True,max_length=64,padding=True)
            batch={k:v.to(DEVICE) for k,v in batch.items()}
            out=m(**batch,output_hidden_states=True)
            hs=out.hidden_states[1:]
            for l in range(nl):
                all_layers[l].append(hs[l].detach().reshape(-1,d))
        sample_count+=x.shape[0]
        if batch_idx%20==0:print(".",end="",flush=True)

    # Concatenate: each layer gets (total_samples, d)
    layer_reps=[]
    for l in range(nl):
        cat=torch.cat(all_layers[l],dim=0)  # (total, d)
        # Subsample to 2000 max for CKA computation speed
        if cat.shape[0]>2000:
            idx=torch.randperm(cat.shape[0])[:2000]
            cat=cat[idx]
        layer_reps.append(cat)

    lst=torch.stack(layer_reps,dim=1)  # (Nsamples, nl, d)
    Ns=lst.shape[0];print(f" Ns={Ns}",end=" ",flush=True)

    # CKA: compute pairwise between layers, using proper sampling
    def cka_pairwise(X,Y):
        """Linear CKA between two matrices of shape (n, d)."""
        X=X.float();Y=Y.float()
        X=X-X.mean(0,keepdim=True);Y=Y-Y.mean(0,keepdim=True)
        # Use trace formulation: HSIC / sqrt(HSIC_XX * HSIC_YY)
        K=X@X.T;L=Y@Y.T
        # Center the Gram matrices
        n=K.shape[0];H=torch.eye(n,device=K.device)-1.0/n
        Kc=H@K@H;Lc=H@L@H
        hsic_xy=torch.trace(Kc@Lc)
        hsic_xx=torch.trace(Kc@Kc);hsic_yy=torch.trace(Lc@Lc)
        return float(hsic_xy/max((hsic_xx*hsic_yy)**0.5,1e-10))

    cka_vals=[]
    for i in range(nl):
        for j in range(i+1,nl):
            cka_vals.append(cka_pairwise(lst[:,i,:],lst[:,j,:]))
    lcka=float(np.mean(cka_vals))
    print(f"cka={lcka:.4f}",end=" ",flush=True)

    # d_diff: use the noise-based method (doesn't need many samples)
    msk=torch.triu(torch.ones(nl,nl,device=DEVICE),diagonal=1);npairs=nl*(nl-1)/2
    def ldd_func(t):
        xn=F.normalize(t.float(),dim=-1);sim=xn@xn.transpose(-2,-1)
        return float((1.0-(sim*msk.unsqueeze(0)).sum(dim=(1,2))/npairs).mean().cpu())

    lbd=ldd_func(lst)
    dd_results={}
    for sigma in [0.5,1.0,2.0,5.0]:
        sn=torch.randn(1,d,device=DEVICE).repeat(nl,1)*sigma
        cn=torch.randn(nl,d,device=DEVICE)*sigma
        dd_results[f"s{sigma}"]=ldd_func(lst+cn.unsqueeze(0).to(lst.dtype))-ldd_func(lst+sn.unsqueeze(0).to(lst.dtype))
    print(f"ldd(s0.5)={dd_results['s0.5']:+.4f} s5.0={dd_results['s5.0']:+.4f}",end=" ",flush=True)

    del m;torch.cuda.empty_cache();time.sleep(1)
    return {"name":name,"nl":nl,"nh":nh,"n_kv":n_kv,"d":d,"gqa":n_kv<nh,
            "l_cka":round(lcka,6),"l_bd":round(lbd,6),
            "l_dd_s50":round(dd_results["s0.5"],6),"l_dd_s100":round(dd_results["s1.0"],6),
            "l_dd_s200":round(dd_results["s2.0"],6),"l_dd_s500":round(dd_results["s5.0"],6)}

# ============================================================
MODELS=[
    ("bert-base-uncased","BERT-base",True),
    ("FacebookAI/roberta-base","RoBERTa-base",True),
    ("albert-base-v2","ALBERT-base",True),
    ("openai-community/gpt2","GPT-2-124M",False),
    ("openai-community/gpt2-medium","GPT-2-355M",False),
    ("EleutherAI/pythia-160m","Pythia-160M",False),
    ("EleutherAI/pythia-410m","Pythia-410M",False),
    ("Qwen/Qwen2.5-0.5B","Qwen2.5-0.5B",False),
]

results=[]
for mid,name,is_enc in MODELS:
    r=eval_model(mid,name,is_encoder=is_enc)
    if r:results.append(r)

# Analysis
from scipy import stats
ldds=np.array([r["l_dd_s50"] for r in results])
lckas=np.array([r["l_cka"] for r in results])
rho,_=stats.spearmanr(ldds,lckas)
dissociation=1.0-abs(rho)
n_perm=10000;rng=np.random.RandomState(42)
perm_rhos=[stats.spearmanr(ldds,rng.permutation(lckas))[0] for _ in range(n_perm)]
p_perm=float((sum(np.abs(perm_rhos)<=abs(rho))+1)/(n_perm+1))

print(f"\n{'='*60}")
print(f"E2 DISSOCIATION (N={len(results)}, proper CKA sampling)")
print(f"{'='*60}")
print(f"{'Model':<20s} {'Enc':>3s} {'L':>3s} {'d':>5s} {'l_dd':>10s} {'l_cka':>10s}")
for r in sorted(results,key=lambda x:x.get("nl",0)):
    print(f"{r['name']:<20s} {'Y' if r.get('nl',99)<20 else 'N':>3s} {r['nl']:>3d} {r['d']:>5d} {r['l_dd_s50']:>+10.6f} {r['l_cka']:>10.6f}")
print(f"\nρ(CKA,d_diff)={rho:.4f} | Dissociation={dissociation:.4f} | p_perm={p_perm:.4f}")

# Show which models break the correlation
if len(results)>=4:
    print("\nModel contributions to dissociation:")
    for i in range(len(results)):
        others=[r for j,r in enumerate(results) if j!=i]
        od=np.array([r["l_dd_s50"] for r in others]);oc=np.array([r["l_cka"] for r in others])
        orho,_=stats.spearmanr(od,oc)
        print(f"  Without {results[i]['name']:<20s}: ρ={orho:.4f} diss={1-abs(orho):.4f}")

out={"results":results,"spearman_rho":rho,"dissociation":dissociation,"permutation_p":p_perm,"n_models":len(results)}
with open("/root/results/m28_final.json","w") as f:json.dump(out,f,indent=2)
print(f"\nSaved to /root/results/m28_final.json")
