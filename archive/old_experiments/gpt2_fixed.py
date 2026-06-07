#!/usr/bin/env python3
"""GPT-2 Multi-Particle: FIXED to allow particle divergence via input noise."""
import torch, torch.nn as nn, torch.nn.functional as F
from transformers import GPT2Config, GPT2Model
import numpy as np, json, os, time

class CT(nn.Module):
    def __init__(self, d): super().__init__()
        self.q=nn.Linear(d,d,0); self.k=nn.Linear(d,d,0)
        self.v=nn.Linear(d,d,0); self.o=nn.Linear(d,d,0)
    def forward(self,x):
        B,K,d=x.shape; q=self.q(x); k=self.k(x); v=self.v(x)
        return self.o(F.softmax(q@k.transpose(-2,-1)/d**0.5,dim=-1)@v)

class BN(nn.Module):
    def __init__(self,d,m): super().__init__()
        self.c=nn.Linear(d,m,0); self.e=nn.Linear(m,d,0)
    def forward(self,x):
        B,K,d=x.shape; parts=[x[:,k:k+1,:]+self.e(self.c(x[:,(k-1)%K:(k-1)%K+1,:])) for k in range(K)]
        return torch.cat(parts,dim=1)

class MPGPT2(nn.Module):
    def __init__(self,K=4,mode="NoCT",bn=64,input_noise=0.01):
        super().__init__()
        cfg=GPT2Config.from_pretrained("openai-community/gpt2",local_files_only=True)
        self.d=cfg.n_embd; self.K=K; self.mode=mode; self.noise=input_noise
        self.tf=GPT2Model(cfg); self.lm=nn.Linear(self.d,cfg.vocab_size,0)
        self.lm.weight=self.tf.wte.weight
        if mode=="CT": self.comm=CT(self.d)
        elif mode=="BN": self.comm=BN(self.d,bn)
        else: self.comm=None
    def forward(self,x):
        B,K,L=x.shape; h=self.tf(x.view(B*K,L)).last_hidden_state; h=h.view(B,K,L,self.d)
        # KEY FIX: Add small noise to particle representations so they CAN diverge
        if self.training and self.noise>0:
            h = h + torch.randn_like(h)*self.noise
        if self.comm is not None:
            hn=h.clone()
            for t in range(L): hn[:,:,t,:]=h[:,:,t,:]+self.comm(h[:,:,t,:])
            h=hn
        return self.lm(h),h

def dissim(states):
    B,K,L,d=states.shape; h=states[:,:,-1,:]; s=[]
    for i in range(K):
        for j in range(i+1,K):
            s.append(F.cosine_similarity(h[0,i].unsqueeze(0),h[0,j].unsqueeze(0)).item())
    return 1.0-np.mean(s) if s else 0.0

def run(seed,mode,K=4,bn=64,noise=0.01,steps=2000):
    torch.manual_seed(seed); device=torch.device("cuda")
    tokens=np.load("/root/rivermind-data/wikitext_tokens_gpt2.npy")
    model=MPGPT2(K=K,mode=mode,bn=bn,input_noise=noise).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
    best=float("inf"); bs=4; sl=128; t0=time.time(); hist=[]
    for step in range(steps):
        model.train()
        idx=(step*bs*sl)%(len(tokens)-bs*sl)
        b=torch.tensor(tokens[idx:idx+bs*sl].reshape(bs,sl),dtype=torch.long,device=device)
        inp=b.unsqueeze(1).repeat(1,K,1); logits,_=model(inp); lm=logits.mean(1)
        loss=F.cross_entropy(lm[:,:-1,:].reshape(-1,lm.size(-1)),b[:,1:].reshape(-1))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
        if step%250==0 or step==steps-1:
            with torch.no_grad():
                model.eval()
                vi=torch.randint(0,len(tokens)-sl,(bs,))
                vb=torch.stack([torch.tensor(tokens[i:i+sl],dtype=torch.long) for i in vi]).to(device)
                vin=vb.unsqueeze(1).repeat(1,K,1); vl,_=model(vin); vlm=vl.mean(1)
                vloss=F.cross_entropy(vlm[:,:-1,:].reshape(-1,vlm.size(-1)),vb[:,1:].reshape(-1))
                _,states=model(vin); d=dissim(states)
            hist.append([step,float(vloss),float(d)])
            if vloss<best: best=float(vloss)
            if step%500==0: print(f"  {mode} s{seed} step{step}: loss={vloss:.4f} dissim={d:.4f}")
    return best,hist,time.time()-t0

if __name__=="__main__":
    os.makedirs("/root/rivermind-data/results/multiparticle",exist_ok=True)
    seeds=[42,123,456]; R={}; t0=time.time()
    for mode in ["NoCT","CT","BN"]:
        bests=[]
        for s in seeds:
            b,h,el=run(s,mode); bests.append(b)
            print(f"  {mode} s{s}: best={b:.4f} ({el:.0f}s)")
        R[mode]={"mean":float(np.mean(bests)),"std":float(np.std(bests)),"bests":bests,}
        print(f"  => {mode}: {np.mean(bests):.4f}+-{np.std(bests):.4f}")
    R["elapsed"]=time.time()-t0
    with open("/root/rivermind-data/results/multiparticle/gpt2_fixed.json","w") as f:
        json.dump(R,f,indent=2)
    print(f"\nDone in {R['elapsed']:.0f}s")
    for mode in ["NoCT","CT","BN"]:
        print(f"  {mode}: {R[mode]['mean']:.4f}+-{R[mode]['std']:.4f}")
