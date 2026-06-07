"""RUN V8: E1c Large-Scale Controlled Experiment — 48GB GPU.
nl=24, d=2048, ffn=8192 → ~1.2B params, 5000 steps, 3 seeds, 6 configs.
This is the large-scale validation demanded by the oral reviewer.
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

class CLS(Dataset):
    def __init__(self,t,sl=32):self.data=[];[self.data.append((torch.tensor([vocab.get(x,0) for x in t[i:i+sl]],dtype=torch.long),ord(t[i])%10 if (t[i].isalpha() or t[i].isdigit()) else 0)) for i in range(0,len(t)-sl-1,sl)]
    def __len__(self):return len(self.data)
    def __getitem__(self,i):return self.data[i]

def cls_coll(batch):
    xs,ys=zip(*batch);mx=max(len(x) for x in xs)
    px=torch.zeros(len(xs),mx,dtype=torch.long);py=torch.tensor(ys,dtype=torch.long)
    for i,x in enumerate(xs):px[i,:len(x)]=x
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

class CF(nn.Module):
    def __init__(self,bb,dm):super().__init__();self.bb=bb;self.cls=nn.Linear(dm,10)
    def forward(self,x):
        B,S=x.shape;S=min(S,self.bb._ml);x=x[:,:S];h=self.bb.embed(x)+self.bb.pos(torch.arange(S,device=x.device).unsqueeze(0))
        for g in range(self.bb.ng):
            for _ in range(self.bb.nl//self.bb.ng):h=self.bb.blocks[g](h)
        return self.cls(self.bb.ln_f(h).mean(dim=1))

def ptrain(m,tl,vl,steps=5000,lr=1e-3):
    m=m.cuda();opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=0.1)
    it=iter(tl);best_v=float("inf");vs=m.head.out_features;bs=None
    for step in range(steps+1):
        m.train()
        try:x,y=next(it)
        except StopIteration:it=iter(tl);x,y=next(it)
        x,y=x.cuda(),y.cuda();loss=F.cross_entropy(m(x).reshape(-1,vs),y.reshape(-1))
        opt.zero_grad();loss.backward();opt.step()
        if step%1000==0 and step>0:
            m.eval();tl2,tt=0.0,0
            with torch.no_grad():
                for xv,yv in vl:xv,yv=xv.cuda(),yv.cuda();lo=m(xv);tl2+=F.cross_entropy(lo.reshape(-1,vs),yv.reshape(-1)).item()*yv.numel();tt+=yv.numel()
            if tl2/tt<best_v:best_v=tl2/tt;bs={k:v.clone() for k,v in m.state_dict().items()}
            print(f"[s{step} v{tl2/tt:.3f}]",end="",flush=True)
    if bs:m.load_state_dict(bs)
    return m,best_v

def ftrain(bb,trd,vld,ep=5,lr=1e-3):
    m=CF(bb,bb.dm).cuda();tl=DataLoader(trd,batch_size=32,shuffle=True,collate_fn=cls_coll);vl=DataLoader(vld,batch_size=32,shuffle=False,collate_fn=cls_coll)
    opt=torch.optim.AdamW(m.parameters(),lr=lr);best_a=0;bs=None
    for _ in range(ep):
        m.train()
        for x,y in tl:x,y=x.cuda(),y.cuda();loss=F.cross_entropy(m(x),y);opt.zero_grad();loss.backward();opt.step()
        m.eval();c,t=0,0
        with torch.no_grad():
            for x,y in vl:x,y=x.cuda(),y.cuda();c+=(m(x).argmax(-1)==y).sum().item();t+=y.size(0)
        if c/t>best_a:best_a=c/t;bs={k:v.clone() for k,v in m.state_dict().items()}
    if bs:m.load_state_dict(bs)
    del m;torch.cuda.empty_cache();return round(best_a,4)

@torch.no_grad()
def compute_dd(m,vl,nb=12,noise_levels=[0.50,1.00,2.00,5.00]):
    m.eval();nl=m.nl;dm=m.dm
    results={f"s{s}":{"bd":[],"sd":[],"cd":[]} for s in noise_levels}
    for i,(x,_) in enumerate(vl):
        if i>=nb:break
        x=x.cuda();S=min(x.shape[1],m._ml);x=x[:,:S]
        h=m.embed(x)+m.pos(torch.arange(S,device="cuda").unsqueeze(0));o=[]
        for g in range(m.ng):
            for _ in range(nl//m.ng):h=m.blocks[g](h);o.append(h.mean(dim=1))
        st=torch.stack(o,dim=1);msk=torch.triu(torch.ones(nl,nl,device="cuda"),diagonal=1);npairs=nl*(nl-1)/2
        def dd(t):
            xn=F.normalize(t.float(),dim=-1);sim=xn@xn.transpose(-2,-1)
            return (1.0-(sim*msk.unsqueeze(0)).sum(dim=(1,2))/npairs).cpu().numpy()
        bd_val=dd(st)
        for sigma in noise_levels:
            sn=torch.randn(1,dm,device="cuda").repeat(nl,1)*sigma;cn=torch.randn(nl,dm,device="cuda")*sigma
            results[f"s{sigma}"]["bd"].extend(bd_val);results[f"s{sigma}"]["sd"].extend(dd(st+sn.unsqueeze(0)));results[f"s{sigma}"]["cd"].extend(dd(st+cn.unsqueeze(0)))
    output={}
    for sigma in noise_levels:
        key=f"s{sigma}";ba=np.array(results[key]["bd"]);sa=np.array(results[key]["sd"]);ca=np.array(results[key]["cd"]);diff=ca-sa
        output[key]={"raw_dd":float(np.mean(diff)),"std_dd":float(np.mean(diff)/max(np.std(diff,ddof=1),1e-10)),"bd_dissim":float(np.mean(ba))}
    return output

# ============================================================
DM,NH,NL,FF=2048,16,24,8192  # ~1.2B params per config
NOISE_LEVELS=[0.50,1.00,2.00,5.00]
SEEDS=[42,123,456]
CONFIGS=[(ng,FF) for ng in [1,2,4,8,12,24]]

print(f"RUN V8 E1c: Large Scale — d={DM}, nl={NL}, ffn={FF}")
print(f"Configs: {[c[0] for c in CONFIGS]} × {len(SEEDS)} seeds × {len(NOISE_LEVELS)} noise")
ref=M(VS,DM,NH,NL,4,FF,128);TGT=sum(p.numel() for p in ref.parameters());del ref
print(f"Target params: {TGT/1e6:.0f}M (ng=4)")

for ng,ff in CONFIGS:
    tm=M(VS,DM,NH,NL,ng,ff,128);ap=sum(p.numel() for p in tm.parameters());del tm
    print(f"  ng={ng:2d}: {ap/1e6:.0f}M params (ratio={ap/TGT:.2f})")

tl=DataLoader(CDS(t1),batch_size=8,shuffle=True,collate_fn=coll)
vl=DataLoader(CDS(t2),batch_size=8,shuffle=False,collate_fn=coll)
ctr=CLS(t1[:500000]);cvl=CLS(t2[:100000])
results=[]

for ng,ff in CONFIGS:
    for seed in SEEDS:
        t0=time.time()
        torch.manual_seed(seed);np.random.seed(seed)
        m=M(VS,DM,NH,NL,ng,ff,128);ap=sum(p.numel() for p in m.parameters())
        print(f"\nng={ng:2d} seed={seed}",end="",flush=True)
        try:
            m,ppl=ptrain(m,tl,vl,steps=5000)
            print(f" ppl={ppl:.3f}",end="",flush=True)
            dd_results=compute_dd(m,vl,nb=12,noise_levels=NOISE_LEVELS)
            acc=ftrain(m,ctr,cvl,ep=5)
            dt=time.time()-t0
            entry={"ng":ng,"ff":ff,"seed":seed,"n_params":ap,"ppl":round(ppl,4),"cls_acc":acc,"min":round(dt/60,1),"dd":dd_results}
            results.append(entry)
            dd5=dd_results["s5.0"]["raw_dd"]
            print(f" dd5={dd5:+.2e} acc={acc:.3f} {dt/60:.1f}m",flush=True)
        except Exception as e:
            print(f" ERR:{e}",flush=True)
        finally:
            del m;torch.cuda.empty_cache()

# Save
print(f"\n{'='*60}")
print(f"RESULTS ({len(results)} runs)")
for r in results:
    print(f"ng={r['ng']:2d} s={r['seed']:3d} ppl={r['ppl']:.4f} dd5={r['dd']['s5.0']['raw_dd']:+.2e}")

# Correlation
if len(results)>=6:
    ngs=np.array([r["ng"] for r in results]);ppls=np.array([r["ppl"] for r in results])
    dds=np.array([r["dd"]["s5.0"]["raw_dd"] for r in results])
    for name,vals in [("dd5",dds)]:
        for tname,tvals in [("PPL",ppls)]:
            if np.std(vals)>1e-10 and np.std(tvals)>1e-10:
                rho,p=stats.spearmanr(vals,tvals)
                print(f"  {name} vs {tname}: rho={rho:.3f} p={p:.4f}")

with open("/root/results/run_v8.json","w") as f:json.dump(results,f,indent=2)
print(f"\nSaved. DONE")
