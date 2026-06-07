"""observe2: Minimal experiment. Do K particles with CrossTalk naturally specialize?

d=64, 500 steps/config, CPU. Runs in ~2 minutes.
"""
import torch, torch.nn as nn, torch.nn.functional as F, random, math, time
from torch.utils.data import DataLoader, Dataset

OPS = [("+", lambda a, b: a + b), ("-", lambda a, b: a - b), ("*", lambda a, b: a * b)]

def gen(N, num, lo, hi):
    out = []
    for _ in range(num):
        x = random.randint(lo, hi); parts = [f"x0={x}"]; steps = []
        for _ in range(N):
            sym, fn = random.choice(OPS)
            v = random.randint(lo, hi); x = fn(x, v); parts.append(f"{sym}{v}"); steps.append("+*-".index(sym))
        out.append((",".join(parts), str(x), steps))
    return out

C2I = {c: i for i, c in enumerate(" 0123456789-=+*,")}; VOCAB = len(C2I)

class DS(Dataset):
    def __init__(self, samples):
        self.d = [(torch.tensor([C2I.get(c,0) for c in a+"|"+b+"|"], dtype=torch.long),
                   torch.tensor(s, dtype=torch.long)) for a,b,s in samples]
    def __len__(s): return len(s.d)
    def __getitem__(s, i): ids, st = s.d[i]; return {"i": ids, "l": ids.clone(), "s": st}

def coll(b, ml=256):
    m = min(max(x["i"].shape[0] for x in b), ml)
    ids = torch.full((len(b),m), 0, dtype=torch.long)
    lbls = torch.full((len(b),m), -100, dtype=torch.long)
    st = torch.stack([x["s"] for x in b])
    for j,x in enumerate(b):
        L=min(x["i"].shape[0],m); ids[j,:L]=x["i"][:L]; lbls[j,:L]=ids[j,:L].clone()
    return {"i":ids,"l":lbls,"s":st}

# ---- Tiny model ----
class RMS(nn.Module):
    def __init__(s,d): super().__init__(); s.w=nn.Parameter(torch.ones(d))
    def forward(s,x): return x*torch.rsqrt(x.pow(2).mean(-1,keepdim=True)+1e-5)*s.w

class Blk(nn.Module):
    def __init__(s,d=64,nh=4,inter=192):
        super().__init__(); s.hd=d//nh
        s.n1=RMS(d); s.qkv=nn.Linear(d,3*nh*s.hd,bias=False); s.p=nn.Linear(d,d,bias=False)
        s.n2=RMS(d); s.m=nn.Sequential(nn.Linear(d,inter,bias=False),nn.GELU(),nn.Linear(inter,d,bias=False))
        s.nh=nh
    def forward(s,x,mask=None):
        B,S,E=x.shape; qkv=s.qkv(s.n1(x)); q,k,v=qkv.chunk(3,dim=-1)
        q=q.view(B,S,s.nh,s.hd).transpose(1,2)
        k=k.view(B,S,s.nh,s.hd).transpose(1,2)
        v=v.view(B,S,s.nh,s.hd).transpose(1,2)
        y=F.scaled_dot_product_attention(q,k,v,attn_mask=mask).transpose(1,2).reshape(B,S,E)
        return x+s.m(s.n2(x+s.p(y)))

class XTalk(nn.Module):
    def __init__(s,d=64,nh=4):
        super().__init__(); s.hd=d//nh; s.nh=nh
        s.n=RMS(d); s.wq=nn.Linear(d,nh*s.hd,bias=False)
        s.wk=nn.Linear(d,nh*s.hd,bias=False); s.wv=nn.Linear(d,nh*s.hd,bias=False)
        s.p=nn.Linear(d,d,bias=False)
    def forward(s,pt):
        B,K,S,d=pt.shape; p=pt.reshape(B*K,S,d)
        q=s.wq(s.n(p)).view(B*K,S,s.nh,s.hd).transpose(0,1)
        k=s.wk(s.n(p)).view(B*K,S,s.nh,s.hd).transpose(0,1)
        v=s.wv(s.n(p)).view(B*K,S,s.nh,s.hd).transpose(0,1)
        y=F.scaled_dot_product_attention(q,k,v).transpose(0,1).reshape(B*K,S,d)
        return pt+s.p(y).view(B,K,S,d)

class LR(nn.Module):
    def __init__(s,d=64,K=5,T=15):
        super().__init__(); s.K=K;s.T=T;s.d=d
        s.e=nn.Embedding(VOCAB,d); s.h=nn.Linear(d,VOCAB,bias=False); s.h.weight=s.e.weight
        s.enc=Blk(d); s.upd=Blk(d); s.xt=XTalk(d); s.dec=Blk(d); s.ln=RMS(d)
    def forward(s,ids,labels=None,ret=False):
        B,S=ids.shape; K,T=s.K,s.T
        m=torch.triu(torch.full((S,S),float("-inf"),device=ids.device),diagonal=1)
        e=s.enc(s.e(ids),m)
        p=e.unsqueeze(1).expand(-1,K,-1,-1)+torch.randn(B,K,S,s.d,device=e.device)*0.02
        for _ in range(T):
            u=p.reshape(B*K,S,s.d); u=s.upd(u,m).reshape(B,K,S,s.d); p=s.xt(p)
        h=p.mean(dim=1); h=s.ln(s.dec(h,m))
        if labels is not None:
            lo=s.h(h); loss=F.cross_entropy(lo.view(-1,VOCAB),labels.view(-1),ignore_index=-100)
            out={"loss":loss,"logits":lo}
        else: out={"loss":None,"logits":s.h(h)}
        if ret: out["p"]=p.detach()
        return out

@torch.no_grad()
def spec(model,ds,dev,N):
    model.eval(); ld=DataLoader(ds,32,collate_fn=coll)
    states,sls=[],[]
    for b in ld:
        o=model(b["i"].to(dev),ret=True)
        states.append(o["p"].mean(dim=2)); sls.append(b["s"].to(dev))
    model.train()
    X=torch.cat(states,dim=0); Y=torch.cat(sls,dim=0)
    NS,K,d=X.shape; pp=[]
    for k in range(K):
        accs=[]
        for si in range(N):
            sp=int(NS*0.8)
            try:
                w=torch.linalg.lstsq(torch.cat([X[:sp,k,:].float(),torch.ones(sp,1)],-1),
                                      F.one_hot(Y[:sp,si],3).float()).solution
                pred=torch.cat([X[sp:,k,:].float(),torch.ones(NS-sp,1)],-1)@w
                accs.append((pred.argmax(-1)==Y[sp:,si]).float().mean().item())
            except: accs.append(0.33)
        pp.append(sum(accs)/len(accs))
    return float(sum(pp)/len(pp)), float(torch.tensor(pp).std().item()) if K>1 else 0.0, pp

if __name__=="__main__":
    random.seed(42); torch.manual_seed(42); dev=torch.device("cpu")
    N=7; train_s=gen(N,4000,1,500); val_s=gen(N,500,501,1000)
    tds=DS(train_s); vds=DS(val_s)
    print(f"Data: {len(train_s)}/{len(val_s)} N={N}")

    for K in [1,3,5,7]:
        t0=time.time()
        m=LR(K=K,T=K*3).to(dev)
        opt=torch.optim.AdamW(m.parameters(),lr=3e-4,betas=(0.9,0.95),weight_decay=0.1)
        ld=DataLoader(tds,128,True,collate_fn=coll); it=iter(ld)
        for s in range(500):
            if s<50: lr=3e-4*s/50
            else: r=(s-50)/450; lr=3e-4*0.5*(1+math.cos(math.pi*r))
            for pg in opt.param_groups: pg["lr"]=lr
            try: b=next(it)
            except: it=iter(ld); b=next(it)
            o=m(b["i"].to(dev),labels=b["l"].to(dev))
            opt.zero_grad(); o["loss"].backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
        av,sv,pp=spec(m,vds,dev,N)
        print(f"K={K}: probe_acc={av:.4f} spec_std={sv:.6f} pp={[f'{x:.3f}' for x in pp]} ({time.time()-t0:.0f}s)")

    # Vary CrossTalk frequency
    print("")
    for cf in [0,1,3,5,15]:
        class LRv(LR):
            def forward(s,ids,labels=None,ret=False):
                B,S=ids.shape; K,T=s.K,s.T
                m=torch.triu(torch.full((S,S),float("-inf"),device=ids.device),diagonal=1)
                e=s.enc(s.e(ids),m)
                p=e.unsqueeze(1).expand(-1,K,-1,-1)+torch.randn(B,K,S,s.d,device=e.device)*0.02
                for t in range(T):
                    u=p.reshape(B*K,S,s.d); u=s.upd(u,m).reshape(B,K,S,s.d)
                    if cf>0 and t%max(T//cf,1)==0: p=s.xt(p)
                h=p.mean(dim=1); h=s.ln(s.dec(h,m))
                if labels is not None:
                    lo=s.h(h); loss=F.cross_entropy(lo.view(-1,VOCAB),labels.view(-1),ignore_index=-100)
                    return{"loss":loss,"logits":lo}
                out={"loss":None,"logits":s.h(h)}
                if ret: out["p"]=p.detach()
                return out
        t0=time.time()
        m=LRv(K=5,T=15).to(dev)
        opt=torch.optim.AdamW(m.parameters(),lr=3e-4,betas=(0.9,0.95),weight_decay=0.1)
        ld=DataLoader(tds,128,True,collate_fn=coll); it=iter(ld)
        for s in range(500):
            if s<50: lr=3e-4*s/50
            else: r=(s-50)/450; lr=3e-4*0.5*(1+math.cos(math.pi*r))
            for pg in opt.param_groups: pg["lr"]=lr
            try: b=next(it)
            except: it=iter(ld); b=next(it)
            o=m(b["i"].to(dev),labels=b["l"].to(dev))
            opt.zero_grad(); o["loss"].backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
        av,sv,pp=spec(m,vds,dev,N)
        print(f"ct_freq={cf}: probe_acc={av:.4f} spec_std={sv:.6f} pp={[f'{x:.3f}' for x in pp]} ({time.time()-t0:.0f}s)")

    print("\nDone.")
