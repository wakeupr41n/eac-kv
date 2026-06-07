#!/usr/bin/env python3
"""Fixed synthetic experiment: N-step arithmetic, more data, per-particle noise."""
import torch, torch.nn as nn, torch.nn.functional as F, json, os, time, numpy as np

class SynthModel(nn.Module):
    def __init__(self, d, K, mode="NoCT", m=2, input_noise=0.01):
        super().__init__()
        self.d=d; self.K=K; self.mode=mode; self.noise=input_noise
        self.enc=nn.Linear(1,d); self.upd=nn.Sequential(nn.Linear(d,d),nn.GELU())
        self.dec=nn.Linear(d,1)
        if mode=="CT":
            self.q=nn.Linear(d,d,0); self.k=nn.Linear(d,d,0)
            self.v=nn.Linear(d,d,0); self.o=nn.Linear(d,d,0)
        elif mode=="BN":
            self.c=nn.Linear(d,m,0); self.e=nn.Linear(m,d,0)
        for mod in self.modules():
            if isinstance(mod,nn.Linear):
                nn.init.normal_(mod.weight,0,0.02)
                if mod.bias is not None: nn.init.zeros_(mod.bias)

    def fwd(self,x,T=10):
        K,d=self.K,self.d
        p=self.enc(x).repeat(K,1)
        # KEY: add noise for particle differentiation
        if self.training and self.noise>0:
            p = p + torch.randn(K,d)*self.noise
        for _ in range(T):
            u=p+self.upd(p)
            if self.mode=="CT":
                q=self.q(u); k=self.k(u); v=self.v(u)
                a=F.softmax(q@k.T/(d**0.5),dim=-1); u=u+self.o(a@v)
            elif self.mode=="BN":
                parts=[u[i:i+1]+self.e(self.c(u[(i-1)%K:(i-1)%K+1])) for i in range(K)]
                u=torch.cat(parts,dim=0)
            p=F.normalize(u,dim=-1)
        return self.dec(p.mean(0).unsqueeze(0)).squeeze(-1),p

def dissim(p):
    K=p.shape[0]; n=F.normalize(p,dim=-1)
    s=[(n[i]*n[j]).sum().item() for i in range(K) for j in range(i+1,K)]
    return 1.0-np.mean(s) if s else 0.0

def generate_arithmetic(n_samples=500, max_ops=5):
    """Generate N-step arithmetic chains."""
    X=[]; Y=[]
    for _ in range(n_samples):
        a=float(np.random.randint(1,10)); expr=[a]
        for _ in range(max_ops):
            op=np.random.choice(["+","-","*"])
            b=float(np.random.randint(1,10))
            if op=="+": a+=b
            elif op=="-": a-=b
            else: a*=b
        X.append(float(np.random.randn())); Y.append(a)
    X=torch.tensor(X,dtype=torch.float32).unsqueeze(-1)
    Y=torch.tensor(Y,dtype=torch.float32)
    return X,Y

def train_synth(d,K,mode,m=2,steps=500,lr=0.005,seeds=[42,123,456,789,1024],n_data=500):
    res=[]
    for seed in seeds:
        torch.manual_seed(seed)
        X,Y=generate_arithmetic(n_data, max_ops=5)
        # Normalize targets
        Y=(Y-Y.mean())/(Y.std()+1e-8)
        model=SynthModel(d,K,mode=mode,m=m,input_noise=0.01)
        opt=torch.optim.Adam(model.parameters(),lr=lr)
        model.train()
        for step in range(steps):
            perm=torch.randperm(n_data)
            for i in range(0,n_data,64):
                idx=perm[i:i+64]; xb,yb=X[idx],Y[idx]
                pred,_=model.fwd(xb[0:1],5)
                loss=F.mse_loss(pred,yb[0:1])
                opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            _,p=model.fwd(X[0:1],5)
            d_val=dissim(p) if K>1 else 0.0
            # Test loss on random subset
            preds=torch.stack([model.fwd(X[i:i+1],5)[0] for i in range(0,100,10)])
            test_loss=F.mse_loss(preds,Y[:100:10]).item()
        res.append({"seed":seed,"loss":float(test_loss),"dissim":float(d_val)})
    return res

if __name__=="__main__":
    os.makedirs("/root/rivermind-data/results/multiparticle",exist_ok=True)
    R={}; t0=time.time()

    print("="*60)
    print("A1: Communication Degrades Performance (5 seeds, N=5 arithmetic)")
    print("="*60)
    for mode,m in [("NoCT",0),("CT",0),("BN",2),("BN",4)]:
        r=train_synth(8,5,mode=mode,m=max(1,m)); R[f"A1_{mode}_m{m}"]=r
        ls=[x["loss"] for x in r]; ds=[x["dissim"] for x in r]
        print(f"  {mode}(m={m}): loss={np.mean(ls):.4f}+-{np.std(ls):.4f}  dissim={np.mean(ds):.4f}+-{np.std(ds):.4f}")

    print("\n"+"="*60)
    print("A3: Bottleneck Sweep (single seed)")
    print("="*60)
    for m_val in [0,1,2,3,4,6,8]:
        if m_val==0: r=train_synth(8,5,"NoCT",m=1,seeds=[42],n_data=300)
        else: r=train_synth(8,5,"BN",m=m_val,seeds=[42],n_data=300)
        print(f"  m={m_val}: loss={r[0]['loss']:.4f} dissim={r[0]['dissim']:.4f}")

    print("\n"+"="*60)
    print("A5: K Scaling (single seed per config)")
    print("="*60)
    for K_val in [1,2,3,5,7]:
        for mode_name,mv in [("NoCT",0),("CT",0),("BN",3)]:
            r=train_synth(12,K_val,mode=mode_name,m=max(1,mv),seeds=[42],n_data=300)
            print(f"  K={K_val} {mode_name}: loss={r[0]['loss']:.4f} dissim={r[0]['dissim']:.4f}")

    R["elapsed"]=time.time()-t0
    with open("/root/rivermind-data/results/multiparticle/synth_fixed.json","w") as f:
        json.dump(R,f,indent=2,default=str)
    print(f"\nDone in {R['elapsed']:.0f}s ({R['elapsed']/60:.1f}min)")
