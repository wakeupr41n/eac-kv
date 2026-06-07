"""RUN V7: E1b Final Controlled Experiment — Oral Standard.
6 configs, 5 seeds, 5000 steps, d=768, WikiText-2, 6 noise levels.
Ablations: noise type, injection site, sigma sweep, dim sweep, training curve.
"""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, json, os, time
from torch.utils.data import DataLoader, Dataset
from scipy import stats

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
DEVICE = "cuda"; os.makedirs("/root/results", exist_ok=True)

with open("/root/rivermind-data/wikitext/train.txt") as f: text = f.read()
chars = sorted(list(set(text))); vocab = {c: i+1 for i, c in enumerate(chars)}; vocab["<unk>"] = 0
VS = len(vocab); t1 = text[:2000000]; t2 = text[2000000:2100000]

# ============================================================
class CDS(Dataset):
    def __init__(self, t, sl=128): self.t=t; self.sl=sl; self.n=len(t)//sl
    def __len__(self): return self.n
    def __getitem__(self, i): c=self.t[i*self.sl:(i+1)*self.sl+1]; ids=[vocab.get(x,0) for x in c]; return torch.tensor(ids[:-1],dtype=torch.long), torch.tensor(ids[1:],dtype=torch.long)

def coll(batch):
    xs,ys=zip(*batch); mx=max(len(x) for x in xs)
    px=torch.zeros(len(xs),mx,dtype=torch.long); py=torch.zeros(len(ys),mx,dtype=torch.long)
    for i,(x,y) in enumerate(zip(xs,ys)): px[i,:len(x)]=x; py[i,:len(y)]=y
    return px,py

class CLS(Dataset):
    def __init__(self, t, sl=32):
        self.data=[]
        for i in range(0,len(t)-sl-1,sl):
            seg=t[i:i+sl]; fc=seg[0]; label=ord(fc)%10 if (fc.isalpha() or fc.isdigit()) else 0
            ids=[vocab.get(x,0) for x in seg[:sl]]
            self.data.append((torch.tensor(ids,dtype=torch.long),label))
    def __len__(self): return len(self.data)
    def __getitem__(self,i): return self.data[i]

def cls_coll(batch):
    xs,ys=zip(*batch); mx=max(len(x) for x in xs)
    px=torch.zeros(len(xs),mx,dtype=torch.long); py=torch.tensor(ys,dtype=torch.long)
    for i,x in enumerate(xs): px[i,:len(x)]=x
    return px,py

# ============================================================
class B(nn.Module):
    def __init__(self,dm,nh,ff): super().__init__(); self.attn=nn.MultiheadAttention(dm,nh,batch_first=True); self.ln1=nn.LayerNorm(dm); self.ln2=nn.LayerNorm(dm); self.mlp=nn.Sequential(nn.Linear(dm,ff),nn.GELU(),nn.Linear(ff,dm))
    def forward(self,x): a,_=self.attn(self.ln1(x),self.ln1(x),self.ln1(x)); return x+a+self.mlp(self.ln2(x+a))

class M(nn.Module):
    def __init__(self,vs,dm,nh,nl,ng,ff,ml=128): super().__init__(); self.dm=dm;self.nh=nh;self.nl=nl;self.ng=ng;self._ml=ml; self.embed=nn.Embedding(vs,dm);self.pos=nn.Embedding(ml,dm); self.blocks=nn.ModuleList([B(dm,nh,ff) for _ in range(ng)]); self.ln_f=nn.LayerNorm(dm);self.head=nn.Linear(dm,vs)
    def forward(self,x):
        B,S=x.shape;S=min(S,self._ml);x=x[:,:S];h=self.embed(x)+self.pos(torch.arange(S,device=x.device).unsqueeze(0))
        for g in range(self.ng):
            for _ in range(self.nl//self.ng):h=self.blocks[g](h)
        return self.head(self.ln_f(h))

class CF(nn.Module):
    def __init__(self,bb,dm): super().__init__(); self.bb=bb;self.cls=nn.Linear(dm,10)
    def forward(self,x):
        B,S=x.shape;S=min(S,self.bb._ml);x=x[:,:S];h=self.bb.embed(x)+self.bb.pos(torch.arange(S,device=x.device).unsqueeze(0))
        for g in range(self.bb.ng):
            for _ in range(self.bb.nl//self.bb.ng):h=self.bb.blocks[g](h)
        return self.cls(self.bb.ln_f(h).mean(dim=1))

# ============================================================
def ptrain(m,tl,vl,steps=5000,lr=1e-3):
    m=m.cuda(); opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=0.1)
    it=iter(tl); best_v=float("inf"); vs=m.head.out_features; bs=None
    t0=time.time()
    for step in range(steps+1):
        m.train()
        try: x,y=next(it)
        except StopIteration: it=iter(tl);x,y=next(it)
        x,y=x.cuda(),y.cuda(); loss=F.cross_entropy(m(x).reshape(-1,vs),y.reshape(-1))
        opt.zero_grad();loss.backward();opt.step()
        if step%1000==0 and step>0:
            m.eval();tl2,tt=0.0,0
            with torch.no_grad():
                for xv,yv in vl: xv,yv=xv.cuda(),yv.cuda(); lo=m(xv); tl2+=F.cross_entropy(lo.reshape(-1,vs),yv.reshape(-1)).item()*yv.numel();tt+=yv.numel()
            if tl2/tt<best_v: best_v=tl2/tt;bs={k:v.clone() for k,v in m.state_dict().items()}
            print(f"[s{step} v{tl2/tt:.3f}]",end="",flush=True)
    if bs: m.load_state_dict(bs)
    return m,best_v

def ftrain(bb,trd,vld,ep=5,lr=1e-3):
    m=CF(bb,bb.dm).cuda();tl=DataLoader(trd,batch_size=32,shuffle=True,collate_fn=cls_coll);vl=DataLoader(vld,batch_size=32,shuffle=False,collate_fn=cls_coll)
    opt=torch.optim.AdamW(m.parameters(),lr=lr);best_a=0;bs=None
    for _ in range(ep):
        m.train()
        for x,y in tl: x,y=x.cuda(),y.cuda();loss=F.cross_entropy(m(x),y);opt.zero_grad();loss.backward();opt.step()
        m.eval();c,t=0,0
        with torch.no_grad():
            for x,y in vl: x,y=x.cuda(),y.cuda();c+=(m(x).argmax(-1)==y).sum().item();t+=y.size(0)
        if c/t>best_a: best_a=c/t;bs={k:v.clone() for k,v in m.state_dict().items()}
    if bs: m.load_state_dict(bs)
    del m;torch.cuda.empty_cache();return round(best_a,4)

# ============================================================
@torch.no_grad()
def compute_dd(m,vl,nb=12,noise_levels=[0.10,0.25,0.50,1.00,2.00,5.00],noise_type="gaussian"):
    """Core d_diff measurement. noise_type: gaussian, bernoulli, uniform."""
    m.eval();nl=m.nl;dm=m.dm
    results={f"s{s}":{"bd":[],"sd":[],"cd":[]} for s in noise_levels}

    for i,(x,_) in enumerate(vl):
        if i>=nb: break
        x=x.cuda();S=min(x.shape[1],m._ml);x=x[:,:S]
        h=m.embed(x)+m.pos(torch.arange(S,device="cuda").unsqueeze(0));o=[]
        for g in range(m.ng):
            for _ in range(nl//m.ng):h=m.blocks[g](h);o.append(h.mean(dim=1))
        st=torch.stack(o,dim=1)
        msk=torch.triu(torch.ones(nl,nl,device="cuda"),diagonal=1)
        npairs=nl*(nl-1)/2

        def dd(t):
            xn=F.normalize(t.float(),dim=-1);sim=xn@xn.transpose(-2,-1)
            return (1.0-(sim*msk.unsqueeze(0)).sum(dim=(1,2))/npairs).cpu().numpy()

        bd_val=dd(st)

        for sigma in noise_levels:
            if noise_type=="gaussian":
                sn=torch.randn(1,dm,device="cuda").repeat(nl,1)*sigma
                cn=torch.randn(nl,dm,device="cuda")*sigma
            elif noise_type=="bernoulli":
                sn=(torch.rand(1,dm,device="cuda")<sigma).float().repeat(nl,1)
                cn=(torch.rand(nl,dm,device="cuda")<sigma).float()
            elif noise_type=="uniform":
                sn=(torch.rand(1,dm,device="cuda")*2-1).repeat(nl,1)*sigma*1.732
                cn=(torch.rand(nl,dm,device="cuda")*2-1)*sigma*1.732

            sd_val=dd(st+sn.unsqueeze(0))
            cd_val=dd(st+cn.unsqueeze(0))
            results[f"s{sigma}"]["bd"].extend(bd_val)
            results[f"s{sigma}"]["sd"].extend(sd_val)
            results[f"s{sigma}"]["cd"].extend(cd_val)

    output={}
    for sigma in noise_levels:
        key=f"s{sigma}"
        ba=np.array(results[key]["bd"]);sa=np.array(results[key]["sd"]);ca=np.array(results[key]["cd"])
        diff=ca-sa
        output[key]={"raw_dd":float(np.mean(diff)),"std_dd":float(np.mean(diff)/max(np.std(diff,ddof=1),1e-10)),
                      "bd_dissim":float(np.mean(ba)),"sd_dissim":float(np.mean(sa)),"cd_dissim":float(np.mean(ca))}
    return output

@torch.no_grad()
def compute_dd_weight_noise(m,vl,nb=8,noise_std=0.50):
    """Ablation: inject noise to WEIGHTS, not representations."""
    m.eval();nl=m.nl;dm=m.dm;ng=m.ng
    bd_l,sd_l,cd_l=[],[],[]

    for i,(x,_) in enumerate(vl):
        if i>=nb: break
        x=x.cuda();S=min(x.shape[1],m._ml);x=x[:,:S]
        def get_outputs(model):
            h=model.embed(x)+model.pos(torch.arange(S,device="cuda").unsqueeze(0));o=[]
            for g in range(ng):
                for _ in range(nl//ng):h=model.blocks[g](h);o.append(h.mean(dim=1))
            return torch.stack(o,dim=1)

        st_b=get_outputs(m)

        # Shared weight noise: add same noise to all shared block params
        orig_params={}
        noise_params={}
        for blk in m.blocks:
            for n,p in blk.named_parameters():
                orig_params.setdefault(n,[]).append(p.clone())

        # Add shared noise (same random perturbation to all blocks)
        for blk_idx,blk in enumerate(m.blocks):
            for n,p in blk.named_parameters():
                if blk_idx==0:
                    noise_params[n]=torch.randn_like(p)*noise_std
                p.add_(noise_params[n])
        st_s=get_outputs(m)

        # Restore and add control noise (different per block)
        for blk_idx,blk in enumerate(m.blocks):
            for n,p in blk.named_parameters():
                p.copy_(orig_params[n][blk_idx])
                p.add_(torch.randn_like(p)*noise_std)
        st_c=get_outputs(m)

        # Restore
        for blk_idx,blk in enumerate(m.blocks):
            for n,p in blk.named_parameters():
                p.copy_(orig_params[n][blk_idx])

        msk=torch.triu(torch.ones(nl,nl,device="cuda"),diagonal=1)
        npairs=nl*(nl-1)/2
        def dd(t):
            xn=F.normalize(t.float(),dim=-1);sim=xn@xn.transpose(-2,-1)
            return (1.0-(sim*msk.unsqueeze(0)).sum(dim=(1,2))/npairs).cpu().numpy()

        bd_l.extend(dd(st_b));sd_l.extend(dd(st_s));cd_l.extend(dd(st_c))

    ba=np.array(bd_l);sa=np.array(sd_l);ca=np.array(cd_l);diff=ca-sa
    return float(np.mean(diff))

def compute_per_layer_dd(m,vl,nb=8,noise_std=1.00):
    """Per-layer d_diff profile: for each layer l, d_diff_l = E_j[cos_s(l,j) - cos_c(l,j)]."""
    m.eval();nl=m.nl;dm=m.dm
    per_layer_s=np.zeros(nl);per_layer_c=np.zeros(nl);count=0
    for i,(x,_) in enumerate(vl):
        if i>=nb: break
        x=x.cuda();S=min(x.shape[1],m._ml);x=x[:,:S]
        h=m.embed(x)+m.pos(torch.arange(S,device="cuda").unsqueeze(0));o=[]
        for g in range(m.ng):
            for _ in range(nl//m.ng):h=m.blocks[g](h);o.append(h.mean(dim=1))
        st=torch.stack(o,dim=1)  # (bs, nl, dm)

        sn=torch.randn(1,dm,device="cuda").repeat(nl,1)*noise_std
        cn=torch.randn(nl,dm,device="cuda")*noise_std

        xn_b=F.normalize(st.float(),dim=-1)
        xn_s=F.normalize((st+sn.unsqueeze(0)).float(),dim=-1)
        xn_c=F.normalize((st+cn.unsqueeze(0)).float(),dim=-1)

        # Full similarity matrices: (bs, nl, nl)
        sim_s=xn_s@xn_s.transpose(-2,-1)
        sim_c=xn_c@xn_c.transpose(-2,-1)

        # For each layer l, average cos_sim with all other layers
        eye=torch.eye(nl,device="cuda").unsqueeze(0)  # (1, nl, nl)
        for l in range(nl):
            mask_l=1.0-eye[:,l,:]  # (1, nl), 0 at position l
            per_layer_s[l]+=float((sim_s[:,l,:]*mask_l).sum()/max(mask_l.sum()*sim_s.shape[0],1))
            per_layer_c[l]+=float((sim_c[:,l,:]*mask_l).sum()/max(mask_l.sum()*sim_c.shape[0],1))
        count+=1
    per_layer_s/=count;per_layer_c/=count
    return (per_layer_c-per_layer_s).tolist()  # d_diff per layer

# ============================================================
DM,NH,NL=768,12,48
NOISE_LEVELS=[0.10,0.25,0.50,1.00,2.00,5.00]
SEEDS=[42,123,456,789,101112]
CONFIGS=[(ng,2048) for ng in [1,2,4,8,16,32]]
FULL_SIGMA_SWEEP=[round(0.01*(10**(i*0.15)),4) for i in range(48)]  # log-spaced 0.01→10

print(f"RUN V7: E1b Final — Oral Standard")
print(f"Configs: {[c[0] for c in CONFIGS]} × {len(SEEDS)} seeds × {len(NOISE_LEVELS)} noise levels")
print(f"Training: 5000 steps, d={DM}, nl={NL}, WikiText-2")

tl=DataLoader(CDS(t1),batch_size=8,shuffle=True,collate_fn=coll)
vl=DataLoader(CDS(t2),batch_size=8,shuffle=False,collate_fn=coll)
ctr=CLS(t1[:500000]);cvl=CLS(t2[:100000])

all_results={}

# === MAIN EXPERIMENT: All configs × seeds ===
print("\n"+"="*60)
print("MAIN EXPERIMENT")
print("="*60)
main_results=[]
for ng,ff in CONFIGS:
    for seed in SEEDS:
        torch.manual_seed(seed);np.random.seed(seed)
        t0=time.time()
        m=M(VS,DM,NH,NL,ng,ff,128)
        ap=sum(p.numel() for p in m.parameters())

        print(f"\nng={ng:2d} seed={seed}",end="",flush=True)
        try:
            m,ppl=ptrain(m,tl,vl,steps=5000)
            print(f" ppl={ppl:.3f}",end="",flush=True)

            dd_results=compute_dd(m,vl,nb=12,noise_levels=NOISE_LEVELS)
            per_layer=compute_per_layer_dd(m,vl,nb=8,noise_std=1.00)

            acc=ftrain(m,ctr,cvl,ep=5)

            dt=time.time()-t0
            entry={"ng":ng,"ff":ff,"seed":seed,"n_params":ap,"ppl":round(ppl,4),"cls_acc":acc,
                   "min":round(dt/60,1),"dd":dd_results,"per_layer_dd":per_layer}
            main_results.append(entry)

            # Compact print
            dd5=dd_results["s5.0"]["raw_dd"]
            print(f" dd5={dd5:+.2e} acc={acc:.3f} {dt/60:.1f}m",flush=True)
        except Exception as e:
            print(f" ERR:{e}",flush=True)
        finally:
            del m;torch.cuda.empty_cache()

all_results["main"]=main_results

# === ABLATION 1: Noise type comparison (ng=6, seed=42) ===
print("\n"+"="*60)
print("ABLATION 1: Noise Type")
print("="*60)
torch.manual_seed(42)
m=M(VS,DM,NH,NL,6,2048,128)
m,_=ptrain(m,tl,vl,steps=5000)
ablation_noise={}
for ntype in ["gaussian","bernoulli","uniform"]:
    print(f"  {ntype}...",end="",flush=True)
    dd=compute_dd(m,vl,nb=12,noise_levels=[0.50],noise_type=ntype)
    ablation_noise[ntype]=dd["s0.5"]
    print(f" raw_dd={dd['s0.5']['raw_dd']:+.2e}",flush=True)
all_results["ablation_noise_type"]=ablation_noise

# === ABLATION 2: Weight noise (ng=6, seed=42) ===
print("\n"+"="*60)
print("ABLATION 2: Weight Noise")
print("="*60)
print("  weight_noise...",end="",flush=True)
wdd=compute_dd_weight_noise(m,vl,nb=8,noise_std=0.50)
all_results["ablation_weight_noise"]={"raw_dd":wdd}
print(f" raw_dd={wdd:+.2e}",flush=True)

# === ABLATION 3: Full sigma sweep (ng=6, seed=42) ===
print("\n"+"="*60)
print("ABLATION 3: Full Sigma Sweep")
print("="*60)
sigma_sweep=compute_dd(m,vl,nb=8,noise_levels=FULL_SIGMA_SWEEP)
all_results["ablation_sigma_sweep"]={k:{"raw_dd":v["raw_dd"],"std_dd":v["std_dd"]} for k,v in sigma_sweep.items()}
print(f"  Sigma range: {FULL_SIGMA_SWEEP[0]:.3f} → {FULL_SIGMA_SWEEP[-1]:.1f}")
print(f"  d_diff range: {sigma_sweep['s'+str(FULL_SIGMA_SWEEP[0])]['raw_dd']:+.2e} → {sigma_sweep['s'+str(FULL_SIGMA_SWEEP[-1])]['raw_dd']:+.2e}")

# === ABLATION 4: Training curve (ng=6, seed=42, single run) ===
print("\n"+"="*60)
print("ABLATION 4: Training Homogenization Curve")
print("="*60)
torch.manual_seed(42)
m_curve=M(VS,DM,NH,NL,6,2048,128)
homogenization=[]
checkpoints=[0,100,500,1000,2000,5000]
it_curve=iter(tl);opt_curve=torch.optim.AdamW(m_curve.parameters(),lr=1e-3,weight_decay=0.1)
vs_curve=m_curve.head.out_features

for step in range(5001):
    if step in checkpoints:
        m_curve.eval()
        dd_check=compute_dd(m_curve,vl,nb=8,noise_levels=[0.50,1.00,2.00,5.00])
        homogenization.append({"step":step,"dd":dd_check})
        print(f"  step {step}: dd5={dd_check['s5.0']['raw_dd']:+.2e}",flush=True)

    if step>=5000: break
    m_curve.train()
    try: x,y=next(it_curve)
    except StopIteration: it_curve=iter(tl);x,y=next(it_curve)
    x,y=x.cuda(),y.cuda();loss=F.cross_entropy(m_curve(x).reshape(-1,vs_curve),y.reshape(-1))
    opt_curve.zero_grad();loss.backward();opt_curve.step()

all_results["ablation_homogenization"]=homogenization
del m_curve,m;torch.cuda.empty_cache()

# === ABLATION 5: Dimension sweep (ng=6, seed=42) ===
print("\n"+"="*60)
print("ABLATION 5: Dimension Dependence")
print("="*60)
dim_results=[]
for d_dim in [128,256,512,768,1024]:
    torch.manual_seed(42)
    # Adjust heads to be divisible
    nh_dim=max(2,d_dim//64)
    ff_dim=d_dim*4
    m_dim=M(VS,d_dim,nh_dim,NL,6,ff_dim,128).cuda()
    m_dim,_=ptrain(m_dim,tl,vl,steps=2000)  # fewer steps for dim sweep
    dd_dim=compute_dd(m_dim,vl,nb=8,noise_levels=[0.50,1.00,2.00,5.00])
    dim_results.append({"d":d_dim,"nh":nh_dim,"ff":ff_dim,"dd":dd_dim})
    print(f"  d={d_dim}: dd5={dd_dim['s5.0']['raw_dd']:+.2e}",flush=True)
    del m_dim;torch.cuda.empty_cache()
all_results["ablation_dim_sweep"]=dim_results

# === SAVE ===
with open("/root/results/run_v7.json","w") as f:
    json.dump(all_results,f,indent=2)

# === SUMMARY ===
print("\n"+"="*70)
print("RUN V7 COMPLETE")
print("="*70)
print(f"Main: {len(main_results)} runs ({len(CONFIGS)} configs × {len(SEEDS)} seeds)")
print(f"Ablations: noise_type, weight_noise, sigma_sweep, homogenization, dim_sweep")
print(f"Total JSON keys: {list(all_results.keys())}")
