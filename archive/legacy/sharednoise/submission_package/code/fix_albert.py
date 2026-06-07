"""Fix ALBERT evaluation for E2 dissociation. ALBERT is critical: its shared layers
create HIGH CKA + HIGH d_diff pattern, creating the dissociation from encoder/decoder models.
"""
import torch, torch.nn.functional as F, numpy as np, json, os, time
from transformers import AutoModel, AutoTokenizer
DEVICE="cuda"

TEXTS=["The quick brown fox jumps over the lazy dog near the river bank yesterday.",
       "Machine learning is transforming scientific discovery across multiple disciplines.",
       "Climate change requires immediate and coordinated global action from all nations.",
       "Quantum mechanics describes matter and energy at atomic and subatomic scales precisely.",
       "The Renaissance period produced humanity's greatest artistic achievements.",
       "Democratic governance depends on informed citizen participation in free elections.",
       "Neural networks have revolutionized natural language processing and computer vision.",
       "Global supply chains face unprecedented challenges from geopolitical tensions today."]

def _cka(X,Y):
    X=X.float()-X.mean(0,keepdim=True);Y=Y.float()-Y.mean(0,keepdim=True)
    return float((torch.norm(Y.T@X,'fro')**2)/max((torch.norm(X.T@X,'fro')**2)*(torch.norm(Y.T@Y,'fro')**2)**0.5,1e-10))

@torch.no_grad()
def eval_albert():
    print("Loading ALBERT-base-v2...",flush=True)
    model=AutoModel.from_pretrained("albert-base-v2",torch_dtype=torch.float16,device_map="auto",attn_implementation="eager")
    tokenizer=AutoTokenizer.from_pretrained("albert-base-v2")
    model.eval()
    cfg=model.config
    nl=cfg.num_hidden_layers;d=cfg.hidden_size;nh=cfg.num_attention_heads
    print(f"ALBERT: L={nl}, d={d}, H={nh}, groups={cfg.num_hidden_groups}",flush=True)

    # ALBERT's layer structure: model.encoder.albert_layer_groups
    # Each group contains inner_albert_layer_groups with shared blocks
    # The hidden_states output gives us per-layer representations regardless
    lr_all=[]
    for text in TEXTS:
        batch=tokenizer(text,return_tensors="pt",truncation=True,max_length=64)
        batch={k:v.to(DEVICE) for k,v in batch.items()}
        out=model(**batch,output_hidden_states=True)
        hs=out.hidden_states[1:]  # skip embedding
        if len(hs)!=nl:print(f"WARN: expected {nl} hidden states, got {len(hs)}")
        lr_all.append(torch.stack([h.mean(dim=1).squeeze(0) for h in hs]))

    lst=torch.stack(lr_all);msk=torch.triu(torch.ones(nl,nl,device=DEVICE),diagonal=1);npairs=nl*(nl-1)/2

    def layer_dd(t):
        xn=F.normalize(t.float(),dim=-1);sim=xn@xn.transpose(-2,-1)
        return float((1.0-(sim*msk.unsqueeze(0)).sum(dim=(1,2))/npairs).mean().cpu())

    # Baseline dissimilarity
    lbd=layer_dd(lst)
    print(f"Baseline dissim: {lbd:.6f}",flush=True)

    # CKA
    lcka=float(np.mean([_cka(lst[:,i,:],lst[:,j,:]) for i in range(nl) for j in range(i+1,nl)]))
    print(f"CKA: {lcka:.6f}",flush=True)

    # d_diff at multiple noise levels
    dd_results={}
    for sigma in [0.5,1.0,2.0,5.0]:
        sn=torch.randn(1,d,device=DEVICE).repeat(nl,1)*sigma
        cn=torch.randn(nl,d,device=DEVICE)*sigma
        lsd=layer_dd(lst+sn.unsqueeze(0).to(lst.dtype))
        lcd=layer_dd(lst+cn.unsqueeze(0).to(lst.dtype))
        dd_results[f"s{sigma}"]=lcd-lsd
        print(f"  σ={sigma}: d_diff={dd_results[f's{sigma}']:+.6f} (sd={lsd:.6f} cd={lcd:.6f})",flush=True)

    del model;torch.cuda.empty_cache()
    return {"name":"ALBERT-base","nl":nl,"nh":nh,"n_kv":nh,"d":d,"gqa":False,"ratio":"1:1",
            "l_bd":round(lbd,6),"l_cka":round(lcka,6),
            "l_dd_s50":round(dd_results["s0.5"],6),"l_dd_s100":round(dd_results["s1.0"],6),
            "attn_type":"AlbertAttention"}

# Run
albert_result=eval_albert()

# Load existing results and add ALBERT
existing_path="/root/results/m28_robust.json"
if os.path.exists(existing_path):
    existing=json.load(open(existing_path))
    if isinstance(existing,dict) and "results" in existing:
        results=existing["results"]
    elif isinstance(existing,list):
        results=existing
    else:
        results=[]
else:
    results=[]

# Replace or add ALBERT
results=[r for r in results if r.get("name")!="ALBERT-base"]
results.append(albert_result)

# Recompute dissociation
from scipy import stats
ldds=np.array([r["l_dd_s50"] for r in results])
lckas=np.array([r["l_cka"] for r in results])
rho,_=stats.spearmanr(ldds,lckas)
dissociation=1.0-abs(rho)
n_perm=100000;rng=np.random.RandomState(42)
perm_rhos=[stats.spearmanr(ldds,rng.permutation(lckas))[0] for _ in range(n_perm)]
p_perm=float((sum(np.abs(perm_rhos)<=abs(rho))+1)/(n_perm+1))

print(f"\n{'='*60}")
print(f"UPDATED DISSOCIATION (N={len(results)})")
print(f"{'='*60}")
for r in sorted(results,key=lambda x:x.get("nl",0)):
    print(f"  {r['name']:<20s} ldd={r['l_dd_s50']:+.4f} cka={r['l_cka']:.4f}")
print(f"\nρ={rho:.4f} | Dissociation={dissociation:.4f} | p_perm={p_perm:.4f}")

# Show ALBERT's impact
without_albert=[r for r in results if r["name"]!="ALBERT-base"]
ldds2=np.array([r["l_dd_s50"] for r in without_albert])
lckas2=np.array([r["l_cka"] for r in without_albert])
rho2,_=stats.spearmanr(ldds2,lckas2)
print(f"Without ALBERT: ρ={rho2:.4f}, dissociation={1-abs(rho2):.4f}")
print(f"ALBERT adds {dissociation-(1-abs(rho2)):.4f} to dissociation")

out={"results":results,"spearman_rho":rho,"dissociation":dissociation,"permutation_p":p_perm,"n_models":len(results)}
with open("/root/results/m28_robust.json","w") as f:json.dump(out,f,indent=2)
print(f"\nSaved with ALBERT. Dissociation={dissociation:.4f}")
