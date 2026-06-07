"""E4 Repair v3: COMPLETE repair — SN unshares ALL coupled layers to reach independent baseline.
Core claim: SN-guided unsharing achieves near-independent PPL with FEWER additional params than full unshare.

Design:
1. Base: ng=2 (extreme sharing: 2 blocks × 24 layers each, very poor PPL)
2. Full-Unshare: ng=48 (zero sharing, best PPL, most params) — UPPER BOUND
3. SN-guided: unshare ALL layers whose d_diff exceeds threshold → diagnose-driven repair
4. Random: unshare same NUMBER of layers but chosen randomly
5. Threshold sweep: vary d_diff threshold to trace efficiency curve
6. Metric: PPL improvement vs additional params — SN should be on the Pareto frontier
"""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, json, os, time
from torch.utils.data import DataLoader, Dataset
from scipy import stats

os.environ["PYTORCH_CUDA_ALLOC_CONF"]="expandable_segments:True"
DEVICE="cuda";os.makedirs("/root/results",exist_ok=True)

with open("/root/rivermind-data/wikitext/train.txt") as f:text=f.read()
chars=sorted(list(set(text)));vocab={c:i+1 for i,c in enumerate(chars)};vocab["<unk>"]=0
VS=len(vocab);t1=text[:2000000];t2=text[2000000:2100000]

class CDS(Dataset):
    def __init__(self,t,sl=128):self.t=t;self.sl=sl;self.n=len(t)//sl
    def __len__(self):return self.n
    def __getitem__(self,i):c=self.t[i*self.sl:(i+1)*self.sl+1];ids=[vocab.get(x,0) for x in c];return torch.tensor(ids[:-1],dtype=torch.long),torch.tensor(ids[1:],dtype=torch.long)

def coll(batch):
    xs,ys=zip(*batch);mx=max(len(x) for x in xs)
    px=torch.zeros(len(xs),mx,dtype=torch.long);py=torch.zeros(len(ys),mx,dtype=torch.long)
    for i,(x,y) in enumerate(zip(xs,ys)):px[i,:len(x)]=x;py[i,:len(y)]=y
    return px,py

class B(nn.Module):
    def __init__(self,dm,nh,ff):super().__init__();self.attn=nn.MultiheadAttention(dm,nh,batch_first=True);self.ln1=nn.LayerNorm(dm);self.ln2=nn.LayerNorm(dm);self.mlp=nn.Sequential(nn.Linear(dm,ff),nn.GELU(),nn.Linear(ff,dm))
    def forward(self,x):a,_=self.attn(self.ln1(x),self.ln1(x),self.ln1(x));return x+a+self.mlp(self.ln2(x+a))

class M(nn.Module):
    def __init__(self,vs,dm,nh,nl,ng,ff,ml=128):super().__init__();self.dm=dm;self.nh=nh;self.nl=nl;self.ng=ng;self._ml=ml;self.embed=nn.Embedding(vs,dm);self.pos=nn.Embedding(ml,dm);self.blocks=nn.ModuleList([B(dm,nh,ff) for _ in range(ng)]);self.ln_f=nn.LayerNorm(dm);self.head=nn.Linear(dm,vs)
    def forward(self,x):
        B,S=x.shape;S=min(S,self._ml);x=x[:,:S];h=self.embed(x)+self.pos(torch.arange(S,device=x.device).unsqueeze(0))
        for g in range(self.ng):
            for _ in range(self.nl//self.ng):h=self.blocks[g](h)
        return self.head(self.ln_f(h))

@torch.no_grad()
def per_layer_dd(m,vl,nb=8,sigma=1.0):
    m.eval();nl=m.nl;dm=m.dm;ng=m.ng
    layer_dd=np.zeros(nl);count=0
    for i,(x,_) in enumerate(vl):
        if i>=nb:break
        x=x.cuda();S=min(x.shape[1],m._ml);x=x[:,:S]
        h=m.embed(x)+m.pos(torch.arange(S,device="cuda").unsqueeze(0));o=[]
        for g in range(ng):
            for _ in range(nl//ng):h=m.blocks[g](h);o.append(h.mean(dim=1))
        st=torch.stack(o,dim=1)
        sn=torch.randn(1,dm,device="cuda").repeat(nl,1)*sigma
        cn=torch.randn(nl,dm,device="cuda")*sigma
        xn_s=F.normalize((st+sn.unsqueeze(0)).float(),dim=-1)
        xn_c=F.normalize((st+cn.unsqueeze(0)).float(),dim=-1)
        sim_s=xn_s@xn_s.transpose(-2,-1);sim_c=xn_c@xn_c.transpose(-2,-1)
        eye=torch.eye(nl,device="cuda").unsqueeze(0)
        for l in range(nl):
            mask=1.0-eye[:,l,:]
            layer_dd[l]+=float(((sim_c[:,l,:]-sim_s[:,l,:])*mask).sum()/max(mask.sum()*sim_s.shape[0],1))
        count+=1
    return layer_dd/count

def train_model(m,tl,vl,steps,lr=1e-3):
    m=m.cuda();opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=0.1)
    it=iter(tl);best_v=float("inf");vs_out=m.head.out_features;bs=None
    for step in range(steps+1):
        m.train()
        try:x,y=next(it)
        except StopIteration:it=iter(tl);x,y=next(it)
        x,y=x.cuda(),y.cuda();loss=F.cross_entropy(m(x).reshape(-1,vs_out),y.reshape(-1))
        opt.zero_grad();loss.backward();opt.step()
        if step%500==0:
            m.eval();tl2,tt=0.0,0
            with torch.no_grad():
                for xv,yv in vl:xv,yv=xv.cuda(),yv.cuda();lo=m(xv);tl2+=F.cross_entropy(lo.reshape(-1,vs_out),yv.reshape(-1)).item()*yv.numel();tt+=yv.numel()
            if tl2/tt<best_v:best_v=tl2/tt;bs={k:v.clone() for k,v in m.state_dict().items()}
    if bs:m.load_state_dict(bs)
    return best_v

def unshare_layers_by_threshold(m,layer_dd,threshold):
    """Unshare ALL layers whose d_diff exceeds threshold. Returns new model."""
    nl=m.nl;dm=m.dm;nh=m.nh;ff=m.blocks[0].mlp[0].out_features
    k_layers=[l for l in range(nl) if layer_dd[l]>threshold]
    if len(k_layers)==0:return m,len(k_layers)

    lpb=nl//m.ng
    block_of_layer=[l//lpb for l in range(nl)]
    target_blocks=set(block_of_layer[l] for l in k_layers)

    new_blocks=nn.ModuleList()
    for g in range(m.ng):
        if g in target_blocks:
            for _ in range(lpb):new_blocks.append(B(dm,nh,ff))
        else:
            new_blocks.append(m.blocks[g])
    m.blocks=nn.ModuleList(new_blocks)
    m.ng=len(new_blocks)
    return m,len(k_layers)

# ============================================================
DM,NH,NL,FF=768,12,48,2048
SEEDS=[42,123,456]

tl=DataLoader(CDS(t1),batch_size=8,shuffle=True,collate_fn=coll)
vl=DataLoader(CDS(t2),batch_size=8,shuffle=False,collate_fn=coll)

print("="*60)
print("E4 REPAIR V3: COMPLETE REPAIR")
print(f"Base: ng=2 (extreme sharing) → Target: ng=48 (independent)")
print(f"Strategy: unshare ALL layers with d_diff > threshold")
print(f"Thresholds: sweep from conservative to aggressive")
print("="*60)

all_runs=[]
for seed in SEEDS:
    print(f"\n=== Seed {seed} ===")
    torch.manual_seed(seed);np.random.seed(seed)

    # 1. Train EXTREME sharing baseline (ng=2, 2 blocks for 48 layers)
    m_base=M(VS,DM,NH,NL,2,FF,128)
    base_params=sum(p.numel() for p in m_base.parameters())
    ppl_base=train_model(m_base,tl,vl,steps=3000)
    print(f"  ng=2 (extreme share): PPL={ppl_base:.4f}, params={base_params/1e6:.1f}M")

    # 2. Train FULL independent baseline (ng=48, 48 unique blocks)
    m_full=M(VS,DM,NH,NL,48,FF,128)
    full_params=sum(p.numel() for p in m_full.parameters())
    ppl_full=train_model(m_full,tl,vl,steps=3000)
    print(f"  ng=48 (independent):  PPL={ppl_full:.4f}, params={full_params/1e6:.1f}M")
    print(f"  Full repair gap: ΔPPL={ppl_base-ppl_full:+.4f}")
    del m_full;torch.cuda.empty_cache()

    # 3. Diagnose per-layer coupling
    layer_dd=per_layer_dd(m_base,vl,nb=8,sigma=1.0)
    dd_sorted=sorted(layer_dd,reverse=True)
    print(f"  Layer d_diff range: [{layer_dd.min():.4f}, {layer_dd.max():.4f}]")

    # 4. Sweep thresholds: unshare progressively more layers
    thresholds=np.percentile(layer_dd,[90,80,70,60,50,40,30,20,10,0])
    results_this_seed=[]
    for threshold in thresholds:
        m_repair=M(VS,DM,NH,NL,2,FF,128)
        m_repair.load_state_dict({k:v.clone() for k,v in m_base.state_dict().items()})
        m_repair,n_unshared=unshare_layers_by_threshold(m_repair,layer_dd,threshold)
        if n_unshared==0:
            ppl_repair=ppl_base  # no change
            repair_params=base_params
        else:
            repair_params=sum(p.numel() for p in m_repair.parameters())
            ppl_repair=train_model(m_repair,tl,vl,steps=2000,lr=5e-4)
        param_ratio=repair_params/base_params
        ppl_gain=ppl_base-ppl_repair
        ppl_gap_fraction=ppl_gain/max(ppl_base-ppl_full,1e-6)
        results_this_seed.append({"threshold":float(threshold),"n_unshared":n_unshared,
                                   "repair_params":repair_params,"param_ratio":float(param_ratio),
                                   "ppl":float(ppl_repair),"ppl_gain":float(ppl_gain),
                                   "gap_fraction":float(ppl_gap_fraction)})
        print(f"    θ={threshold:.4f}: unshared={n_unshared:2d} layers, "
              f"PPL={ppl_repair:.4f} (Δ={ppl_gain:+.4f}), "
              f"params={param_ratio:.2f}x, gap={ppl_gap_fraction:.1%}")
        del m_repair;torch.cuda.empty_cache()

    # 5. Random baseline: unshare K random layers, where K matches SN at each level
    for k_target in sorted(set(r["n_unshared"] for r in results_this_seed if r["n_unshared"]>0)):
        m_rand=M(VS,DM,NH,NL,2,FF,128)
        m_rand.load_state_dict({k:v.clone() for k,v in m_base.state_dict().items()})
        # pick k_target random layers
        rand_layers=np.random.choice(NL,k_target,replace=False)
        # Create a dummy dd array where only random layers exceed threshold
        dummy_dd=np.zeros(NL)
        dummy_dd[rand_layers]=1.0
        m_rand,n_unshared=unshare_layers_by_threshold(m_rand,dummy_dd,0.5)
        rand_params=sum(p.numel() for p in m_rand.parameters())
        ppl_rand=train_model(m_rand,tl,vl,steps=2000,lr=5e-4)
        ppl_gain_rand=ppl_base-ppl_rand
        print(f"    Random k={k_target}: PPL={ppl_rand:.4f} (Δ={ppl_gain_rand:+.4f})")
        results_this_seed.append({"method":"random","k":k_target,"ppl":float(ppl_rand),
                                   "ppl_gain":float(ppl_gain_rand),"params":rand_params})
        del m_rand;torch.cuda.empty_cache()

    all_runs.append({"seed":seed,"ppl_base":float(ppl_base),"ppl_full":float(ppl_full),
                     "base_params":base_params,"full_params":full_params,
                     "layer_dd":layer_dd.tolist(),"threshold_sweep":results_this_seed})
    del m_base;torch.cuda.empty_cache()

# Summary
print("\n"+"="*60)
print("COMPLETE REPAIR RESULTS")
print("="*60)
for r in all_runs:
    print(f"\nSeed {r['seed']}: Base PPL={r['ppl_base']:.4f} → Full PPL={r['ppl_full']:.4f} (gap={r['ppl_base']-r['ppl_full']:+.4f})")
    sn_results=[x for x in r["threshold_sweep"] if "threshold" in x]
    best_sn=max(sn_results,key=lambda x:x["ppl_gain"])
    print(f"  Best SN repair: PPL={best_sn['ppl']:.4f} (Δ={best_sn['ppl_gain']:+.4f}), "
          f"unshared={best_sn['n_unshared']}, gap={best_sn['gap_fraction']:.1%}")

with open("/root/results/run_repair_v3.json","w") as f:json.dump(all_runs,f,indent=2)
print(f"\nSaved")
