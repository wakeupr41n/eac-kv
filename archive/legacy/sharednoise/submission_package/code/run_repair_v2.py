"""E4 Repair v2: SN-guided layer unsharing on trained models.
1. Train ng=4 model for 2000 steps
2. Diagnose per-layer d_diff (which layers are most coupled?)
3. Unshare top-k layers, continue training 500 steps
4. Compare: SN-guided vs Random vs Full-Unshare vs Original (keep sharing)
5 seeds for statistical rigor.
"""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, json, os, time
from torch.utils.data import DataLoader, Dataset
from scipy import stats

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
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
    """Per-layer d_diff profile."""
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

def train_model(m,tl,vl,steps,lr=1e-3,label=""):
    """Train and return best val PPL."""
    m=m.cuda();opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=0.1)
    it=iter(tl);best_v=float("inf");vs_out=m.head.out_features;bs=None;t0=time.time()
    for step in range(steps+1):
        m.train()
        try:x,y=next(it)
        except StopIteration:it=iter(tl);x,y=next(it)
        x,y=x.cuda(),y.cuda();loss=F.cross_entropy(m(x).reshape(-1,vs_out),y.reshape(-1))
        opt.zero_grad();loss.backward();opt.step()
        if step%500==0:
            m.eval();tl2,tt=0.0,0
            with torch.no_grad():
                for xv,yv in vl: xv,yv=xv.cuda(),yv.cuda();lo=m(xv);tl2+=F.cross_entropy(lo.reshape(-1,vs_out),yv.reshape(-1)).item()*yv.numel();tt+=yv.numel()
            ppl=tl2/tt
            if ppl<best_v:best_v=ppl;bs={k:v.clone() for k,v in m.state_dict().items()}
    if bs:m.load_state_dict(bs)
    return best_v

def unshare_layers(m,k_layers):
    """Replace shared blocks at specified layer indices with independent copies."""
    nl=m.nl;ng=m.ng;dm=m.dm;nh=m.nh
    layers_per_block=nl//ng
    # Map layer index to block index
    block_of_layer=[l//layers_per_block for l in range(nl)]
    blocks_to_unshare=set(block_of_layer[l] for l in k_layers)

    new_blocks=nn.ModuleList()
    for g in range(ng):
        if g in blocks_to_unshare:
            # Create independent copy for each layer in this block
            for _ in range(layers_per_block):
                new_blocks.append(B(dm,nh,m.blocks[g].mlp[0].out_features))
        else:
            new_blocks.append(m.blocks[g])
    m.blocks=new_blocks
    m.ng=len(new_blocks)
    return m

# ============================================================
DM,NH,NL,FF=768,12,48,2048
SEEDS=[42,123,456,789,101112]
K_UNSHARE=6  # unshare top-6 most coupled layers

tl=DataLoader(CDS(t1),batch_size=8,shuffle=True,collate_fn=coll)
vl=DataLoader(CDS(t2),batch_size=8,shuffle=False,collate_fn=coll)

print("="*60)
print("E4 REPAIR: SN-guided Layer Unsharing")
print("="*60)
print(f"Base: nl={NL}, ng=4, d={DM} | K_unshare={K_UNSHARE} | {len(SEEDS)} seeds")

all_runs=[]
for seed in SEEDS:
    print(f"\n--- Seed {seed} ---")
    torch.manual_seed(seed);np.random.seed(seed)

    # 1. Train base model
    m_base=M(VS,DM,NH,NL,4,FF,128)
    ppl_base=train_model(m_base,tl,vl,steps=2000,label="base")
    print(f"  Base PPL: {ppl_base:.4f}")

    # 2. Diagnose per-layer coupling
    layer_dd=per_layer_dd(m_base,vl,nb=8,sigma=1.0)
    top_k=np.argsort(layer_dd)[-K_UNSHARE:]  # highest d_diff = most coupled
    random_k=np.random.choice(NL,K_UNSHARE,replace=False)
    print(f"  SN-guided unshare: layers {sorted(top_k)} (dd={layer_dd[top_k].mean():.4f})")
    print(f"  Random unshare:    layers {sorted(random_k)}")

    # 3. SN-guided repair
    m_sn=M(VS,DM,NH,NL,4,FF,128)
    m_sn.load_state_dict({k:v.clone() for k,v in m_base.state_dict().items()})
    m_sn=unshare_layers(m_sn,top_k)
    ppl_sn=train_model(m_sn,tl,vl,steps=500,lr=5e-4,label="sn_repair")
    sn_params=sum(p.numel() for p in m_sn.parameters())
    print(f"  SN repair PPL: {ppl_sn:.4f} (params={sn_params/1e6:.1f}M)")
    del m_sn;torch.cuda.empty_cache()

    # 4. Random repair
    m_random=M(VS,DM,NH,NL,4,FF,128)
    m_random.load_state_dict({k:v.clone() for k,v in m_base.state_dict().items()})
    m_random=unshare_layers(m_random,random_k)
    ppl_random=train_model(m_random,tl,vl,steps=500,lr=5e-4,label="rand_repair")
    print(f"  Random repair PPL: {ppl_random:.4f}")
    del m_random;torch.cuda.empty_cache()

    # 5. Full unshare (upper bound)
    m_full=M(VS,DM,NH,NL,NL,FF,128)  # all layers independent
    ppl_full=train_model(m_full,tl,vl,steps=500,lr=5e-4,label="full_unshare")
    print(f"  Full unshare PPL: {ppl_full:.4f}")
    del m_full;torch.cuda.empty_cache()

    # 6. Original continued (no repair)
    m_orig=M(VS,DM,NH,NL,4,FF,128)
    m_orig.load_state_dict({k:v.clone() for k,v in m_base.state_dict().items()})
    ppl_orig=train_model(m_orig,tl,vl,steps=500,lr=5e-4,label="orig_continue")
    print(f"  Original (no repair) PPL: {ppl_orig:.4f}")
    del m_orig,m_base;torch.cuda.empty_cache()

    all_runs.append({"seed":seed,"ppl_base":ppl_base,"ppl_sn":ppl_sn,"ppl_random":ppl_random,
                     "ppl_full":ppl_full,"ppl_orig":ppl_orig,"sn_params":sn_params,
                     "sn_layers":top_k.tolist(),"random_layers":random_k.tolist(),
                     "layer_dd":layer_dd.tolist()})

    print(f"  delta_SN={ppl_orig-ppl_sn:+.4f} delta_random={ppl_orig-ppl_random:+.4f} delta_full={ppl_orig-ppl_full:+.4f}")

# Summary
print("\n"+"="*60)
print("REPAIR RESULTS")
print("="*60)
deltas_sn=[];deltas_rand=[];deltas_full=[]
for r in all_runs:
    ds=r["ppl_orig"]-r["ppl_sn"];dr=r["ppl_orig"]-r["ppl_random"];df=r["ppl_orig"]-r["ppl_full"]
    deltas_sn.append(ds);deltas_rand.append(dr);deltas_full.append(df)
    print(f"seed={r['seed']}: SN={ds:+.4f} Rand={dr:+.4f} Full={df:+.4f}")

dsn=np.array(deltas_sn);drn=np.array(deltas_rand);dfn=np.array(deltas_full)
print(f"\nMean: SN={dsn.mean():+.4f}±{dsn.std():.4f} | Rand={drn.mean():+.4f}±{drn.std():.4f} | Full={dfn.mean():+.4f}±{dfn.std():.4f}")

# Statistical test: SN vs Random
from scipy import stats as st
t_stat,p_val=st.ttest_rel(dsn,drn)
cohens_d=(dsn.mean()-drn.mean())/max(np.sqrt((dsn.var()+drn.var())/2),1e-10)
print(f"SN vs Random: t={t_stat:.3f} p={p_val:.4f} Cohen_d={cohens_d:.3f}")
print(f"SN/Full ratio: {dsn.mean()/max(dfn.mean(),1e-10):.1%}")

out={"all_runs":all_runs,"summary":{"mean_sn":float(dsn.mean()),"std_sn":float(dsn.std()),
     "mean_random":float(drn.mean()),"std_random":float(drn.std()),
     "mean_full":float(dfn.mean()),"std_full":float(dfn.std()),
     "t_stat":float(t_stat),"p_value":float(p_val),"cohens_d":float(cohens_d),
     "sn_full_ratio":float(dsn.mean()/max(dfn.mean(),1e-10))}}
with open("/root/results/run_repair_v2.json","w") as f:json.dump(out,f,indent=2)
print(f"\nSaved to /root/results/run_repair_v2.json")
