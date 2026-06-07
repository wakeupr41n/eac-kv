"""E4 REAL REPAIR: GQA head expansion guided by SharedNoise.
GQA is THE dominant weight-sharing pattern in 2025-2026 models (Qwen3, Llama3, SmolLM3, Phi-4).

Experiment:
1. Train model with GQA (nh=8 heads, n_kv=2 KV heads → 4:1 sharing)
2. SN head-level diagnosis: which attention heads are most coupled by KV sharing?
3. EXPAND KV for the most coupled heads (give them independent KV)
4. SN identifies heads where KV sharing actually hurts → expansion helps
5. Random expansion of same number of heads → less improvement
"""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, json, os, time
from torch.utils.data import DataLoader, Dataset
from scipy import stats

os.environ["PYTORCH_CUDA_ALLOC_CONF"]="expandable_segments:True"
DEVICE="cuda";os.makedirs("/root/results",exist_ok=True)

with open("/root/rivermind-data/wikitext/train.txt") as f:text=f.read()
chars=sorted(list(set(text)));vocab={c:i+1 for i,c in enumerate(chars)};vocab["<unk>"]=0
VS=len(vocab);t1=text[:8000000];t2=text[8000000:9000000]  # 8M train, 1M val — prevent memorization

class CDS(Dataset):
    def __init__(self,t,sl=128):self.t=t;self.sl=sl;self.n=len(t)//sl
    def __len__(self):return self.n
    def __getitem__(self,i):c=self.t[i*self.sl:(i+1)*self.sl+1];ids=[vocab.get(x,0) for x in c];return torch.tensor(ids[:-1],dtype=torch.long),torch.tensor(ids[1:],dtype=torch.long)

def coll(batch):
    xs,ys=zip(*batch);mx=max(len(x) for x in xs)
    px=torch.zeros(len(xs),mx,dtype=torch.long);py=torch.zeros(len(ys),mx,dtype=torch.long)
    for i,(x,y) in enumerate(zip(xs,ys)):px[i,:len(x)]=x;py[i,:len(y)]=y
    return px,py

# ============================================================
# GQA Model: nh query heads, n_kv KV heads → GQA ratio = nh/n_kv
# ============================================================
class GQAAttention(nn.Module):
    def __init__(self,dm,nh,n_kv):
        super().__init__();self.nh=nh;self.n_kv=n_kv;self.hd=dm//nh;self.n_rep=nh//n_kv
        self.Wq=nn.Linear(dm,nh*self.hd,bias=False)
        self.Wk=nn.Linear(dm,n_kv*self.hd,bias=False)
        self.Wv=nn.Linear(dm,n_kv*self.hd,bias=False)
        self.proj=nn.Linear(dm,dm,bias=False)
    def forward(self,x):
        B,S,E=x.shape;hd=self.hd
        q=self.Wq(x).view(B,S,self.nh,hd).transpose(1,2)
        k=self.Wk(x).view(B,S,self.n_kv,hd).transpose(1,2)
        v=self.Wv(x).view(B,S,self.n_kv,hd).transpose(1,2)
        if self.n_rep>1:k=k.repeat_interleave(self.n_rep,dim=1);v=v.repeat_interleave(self.n_rep,dim=1)
        y=F.scaled_dot_product_attention(q,k,v)
        return self.proj(y.transpose(1,2).reshape(B,S,E))

class GQABlock(nn.Module):
    def __init__(self,dm,nh,n_kv,ff):super().__init__();self.ln1=nn.LayerNorm(dm);self.attn=GQAAttention(dm,nh,n_kv);self.ln2=nn.LayerNorm(dm);self.mlp=nn.Sequential(nn.Linear(dm,ff),nn.GELU(),nn.Linear(ff,dm))
    def forward(self,x):return x+self.mlp(self.ln2(x+self.attn(self.ln1(x))))

class GQAModel(nn.Module):
    def __init__(self,vs,dm,nh,n_kv,nl,ff,ml=128):super().__init__();self.dm=dm;self.nh=nh;self.n_kv=n_kv;self.nl=nl;self._ml=ml;self.embed=nn.Embedding(vs,dm);self.pos=nn.Embedding(ml,dm);self.layers=nn.ModuleList([GQABlock(dm,nh,n_kv,ff) for _ in range(nl)]);self.ln_f=nn.LayerNorm(dm);self.head=nn.Linear(dm,vs)
    def forward(self,x):
        B,S=x.shape;S=min(S,self._ml);x=x[:,:S];h=self.embed(x)+self.pos(torch.arange(S,device=x.device).unsqueeze(0))
        for layer in self.layers:h=layer(h)
        return self.head(self.ln_f(h))

@torch.no_grad()
def head_level_dd(model,vl,nb=8,sigma=0.5):
    """Per-head d_diff: diagnose which attention heads are most coupled by KV sharing."""
    model.eval();nl=model.nl;nh=model.nh;dm=model.dm;hd=dm//nh
    head_dd=np.zeros(nh);count=0
    for i,(x,_) in enumerate(vl):
        if i>=nb:break
        x=x.cuda();S=min(x.shape[1],model._ml);x=x[:,:S];B=x.shape[0]
        h=model.embed(x)+model.pos(torch.arange(S,device="cuda").unsqueeze(0))
        # Get last layer's attention output per head
        for li,layer in enumerate(model.layers):
            ln_x=layer.ln1(h)
            q=layer.attn.Wq(ln_x).view(B,S,nh,hd).transpose(1,2)
            k=layer.attn.Wk(ln_x).view(B,S,model.n_kv,hd).transpose(1,2)
            v=layer.attn.Wv(ln_x).view(B,S,model.n_kv,hd).transpose(1,2)
            if model.nh//model.n_kv>1:k=k.repeat_interleave(model.nh//model.n_kv,dim=1);v=v.repeat_interleave(model.nh//model.n_kv,dim=1)
            head_out=(F.softmax(q@k.transpose(-2,-1)/hd**0.5,dim=-1)@v).mean(dim=2).detach()  # (B, nh, dm)
            h=layer(h)
            if li==nl-1:  # Only diagnose last layer
                break
        # head_out: (B, nh, dm) — per-head outputs
        # Add noise to head outputs and measure pairwise similarity change
        sn=torch.randn(1,hd,device="cuda").repeat(nh,1)*sigma
        cn=torch.randn(nh,hd,device="cuda")*sigma
        # Project head outputs to head_dim for similarity computation
        ho_proj=head_out.reshape(B,nh,dm)  # each head output is dm-dim
        # Use first hd dimensions as proxy for head representation
        ho=ho_proj[:,:,:hd]  # (B, nh, hd)
        xn_s=F.normalize((ho+sn.unsqueeze(0)).float(),dim=-1)
        xn_c=F.normalize((ho+cn.unsqueeze(0)).float(),dim=-1)
        sim_s=xn_s@xn_s.transpose(-2,-1);sim_c=xn_c@xn_c.transpose(-2,-1)
        eye=torch.eye(nh,device="cuda").unsqueeze(0)
        for h_idx in range(nh):
            mask=1.0-eye[:,h_idx,:]
            head_dd[h_idx]+=float(((sim_c[:,h_idx,:]-sim_s[:,h_idx,:])*mask).sum()/max(mask.sum()*sim_s.shape[0],1))
        count+=1
    return head_dd/count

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

def expand_kv_heads(model,head_indices):
    """Expand specific KV heads to full dimension (= give them independent KV).
    head_indices: list of query head indices to expand.
    For each expanded head, we add a new KV head specific to that query head.
    """
    nh=model.nh;n_kv=model.n_kv;dm=model.dm;hd=dm//nh
    nr=nh//n_kv
    # Determine which KV groups to expand
    kv_groups_to_expand=set(h//nr for h in head_indices)
    new_n_kv=n_kv+len(kv_groups_to_expand)*(nr-1)  # each expanded group gets nr-1 more KV heads

    for layer in model.layers:
        old_Wk=layer.attn.Wk.weight.data  # (n_kv*hd, dm)
        old_Wv=layer.attn.Wv.weight.data

        # Create new expanded weights
        new_Wk=torch.zeros(new_n_kv*hd,dm,device=old_Wk.device,dtype=old_Wk.dtype)
        new_Wv=torch.zeros(new_n_kv*hd,dm,device=old_Wv.device,dtype=old_Wv.dtype)

        new_kv_idx=0
        for g in range(n_kv):
            # Copy original KV head
            new_Wk[new_kv_idx*hd:(new_kv_idx+1)*hd]=old_Wk[g*hd:(g+1)*hd]
            new_Wv[new_kv_idx*hd:(new_kv_idx+1)*hd]=old_Wv[g*hd:(g+1)*hd]
            new_kv_idx+=1

            if g in kv_groups_to_expand:
                # Add nr-1 additional independent KV heads for this group
                for _ in range(nr-1):
                    # Initialize as copy of original + small noise
                    new_Wk[new_kv_idx*hd:(new_kv_idx+1)*hd]=old_Wk[g*hd:(g+1)*hd]+torch.randn(hd,dm,device=old_Wk.device)*0.01
                    new_Wv[new_kv_idx*hd:(new_kv_idx+1)*hd]=old_Wv[g*hd:(g+1)*hd]+torch.randn(hd,dm,device=old_Wv.device)*0.01
                    new_kv_idx+=1

        # Replace
        layer.attn.Wk=nn.Linear(dm,new_n_kv*hd,bias=False).to(old_Wk.device)
        layer.attn.Wk.weight.data=new_Wk
        layer.attn.Wv=nn.Linear(dm,new_n_kv*hd,bias=False).to(old_Wv.device)
        layer.attn.Wv.weight.data=new_Wv
        layer.attn.n_kv=new_n_kv
        layer.attn.n_rep=nh//new_n_kv

    model.n_kv=new_n_kv
    return model

# ============================================================
DM,NH,N_KV,NL,FF=768,12,3,12,3072  # Medium GQA: 12 heads, 3 KV → 4:1, nl=12
SEEDS=[42,123,456,789,101112]

tl=DataLoader(CDS(t1),batch_size=8,shuffle=True,collate_fn=coll)
vl=DataLoader(CDS(t2),batch_size=8,shuffle=False,collate_fn=coll)

print("="*60)
print("E4 REAL REPAIR: GQA Head Expansion — 2025 Architecture")
print(f"GQA {NH}:{N_KV} = {NH//N_KV}:1 sharing, DM={DM}, NL={NL}")
print(f"Diagnose which query heads are most coupled → expand KV for them")
print(f"{len(SEEDS)} seeds")
print("="*60)

all_runs=[]
for seed in SEEDS:
    print(f"\n--- Seed {seed} ---")
    torch.manual_seed(seed);np.random.seed(seed)

    # 1. Train GQA baseline
    m_gqa=GQAModel(VS,DM,NH,N_KV,NL,FF,128)
    ppl_gqa=train_model(m_gqa,tl,vl,steps=5000)
    gqa_params=sum(p.numel() for p in m_gqa.parameters())
    print(f"  GQA {NH//N_KV}:1: PPL={ppl_gqa:.4f}, params={gqa_params/1e6:.1f}M")

    # 2. Train FULL MHA baseline (no KV sharing)
    m_mha=GQAModel(VS,DM,NH,NH,NL,FF,128)  # n_kv=nh = full MHA
    ppl_mha=train_model(m_mha,tl,vl,steps=5000)
    mha_params=sum(p.numel() for p in m_mha.parameters())
    print(f"  Full MHA (no sharing): PPL={ppl_mha:.4f}, params={mha_params/1e6:.1f}M")
    print(f"  FULL REPAIR GAP: ΔPPL={ppl_gqa-ppl_mha:+.4f}")
    del m_mha;torch.cuda.empty_cache()

    # 3. SN diagnosis: which heads are most coupled?
    head_dd=head_level_dd(m_gqa,vl,nb=8,sigma=0.5)
    ranked_heads=np.argsort(head_dd)[::-1]
    print(f"  Head d_diff: {[f'{h}:{head_dd[h]:.4f}' for h in ranked_heads]}")

    # 4. SN-guided: expand KV for top-2 most coupled heads
    k_expand=2
    top_heads=ranked_heads[:k_expand]
    m_sn=GQAModel(VS,DM,NH,N_KV,NL,FF,128)
    m_sn.load_state_dict({k:v.clone() for k,v in m_gqa.state_dict().items()})
    m_sn=expand_kv_heads(m_sn,top_heads)
    ppl_sn=train_model(m_sn,tl,vl,steps=2000,lr=5e-4)
    sn_params=sum(p.numel() for p in m_sn.parameters())
    gain_sn=ppl_gqa-ppl_sn
    print(f"  SN expand heads {top_heads}: PPL={ppl_sn:.4f} Δ={gain_sn:+.4f} params={sn_params/1e6:.1f}M")
    del m_sn;torch.cuda.empty_cache()

    # 5. Random: expand KV for 2 random heads
    random_heads=np.random.choice(NH,k_expand,replace=False)
    m_rand=GQAModel(VS,DM,NH,N_KV,NL,FF,128)
    m_rand.load_state_dict({k:v.clone() for k,v in m_gqa.state_dict().items()})
    m_rand=expand_kv_heads(m_rand,random_heads)
    ppl_rand=train_model(m_rand,tl,vl,steps=2000,lr=5e-4)
    gain_rand=ppl_gqa-ppl_rand
    print(f"  Rand expand heads {random_heads}: PPL={ppl_rand:.4f} Δ={gain_rand:+.4f}")
    del m_rand;torch.cuda.empty_cache()

    # 6. Expand ALL KV heads (full MHA conversion)
    all_heads=list(range(NH))
    m_all=GQAModel(VS,DM,NH,N_KV,NL,FF,128)
    m_all.load_state_dict({k:v.clone() for k,v in m_gqa.state_dict().items()})
    m_all=expand_kv_heads(m_all,all_heads)
    ppl_all=train_model(m_all,tl,vl,steps=2000,lr=5e-4)
    gain_all=ppl_gqa-ppl_all
    print(f"  Expand ALL heads: PPL={ppl_all:.4f} Δ={gain_all:+.4f}")
    del m_all;torch.cuda.empty_cache()

    all_runs.append({"seed":seed,"ppl_gqa":ppl_gqa,"ppl_mha":ppl_mha,
                     "head_dd":head_dd.tolist(),"top_heads":top_heads.tolist(),
                     "sn_gain":gain_sn,"rand_gain":gain_rand,"all_gain":gain_all,
                     "sn_heads":k_expand})

    del m_gqa;torch.cuda.empty_cache()

# Summary
print("\n"+"="*60)
print("GQA REPAIR RESULTS")
print("="*60)
gains_sn=[];gains_rand=[];gains_all=[]
for r in all_runs:
    gains_sn.append(r["sn_gain"]);gains_rand.append(r["rand_gain"]);gains_all.append(r["all_gain"])
    print(f"Seed {r['seed']}: SN={r['sn_gain']:+.4f} Rand={r['rand_gain']:+.4f} All={r['all_gain']:+.4f}")

gsn=np.array(gains_sn);grn=np.array(gains_rand);gal=np.array(gains_all)
print(f"\nMean: SN={gsn.mean():+.4f}±{gsn.std():.4f} Rand={grn.mean():+.4f}±{grn.std():.4f} All={gal.mean():+.4f}±{gal.std():.4f}")
t_stat,p=stats.ttest_rel(gsn,grn)
d=(gsn.mean()-grn.mean())/max(np.sqrt((gsn.var()+grn.var())/2),1e-10)
print(f"SN vs Random: t={t_stat:.3f} p={p:.4f} Cohen_d={d:.3f}")
print(f"SN efficiency: {gsn.mean()/max(gal.mean(),1e-6):.1%} of Full-Expand gain using {2}/{NH} heads")

out={"all_runs":all_runs,"summary":{"mean_sn":float(gsn.mean()),"std_sn":float(gsn.std()),
     "mean_rand":float(grn.mean()),"std_rand":float(grn.std()),
     "mean_all":float(gal.mean()),"std_all":float(gal.std()),
     "t_stat":float(t_stat),"p_value":float(p),"cohens_d":float(d)}}
with open("/root/results/run_repair_real.json","w") as f:json.dump(out,f,indent=2)
print("\nSaved")
