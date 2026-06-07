import torch, torch.nn as nn, torch.nn.functional as F
from transformers import GPT2Config, GPT2Model
import numpy as np, json, os, time

class CT(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.Wq=nn.Linear(d,d,bias=False); self.Wk=nn.Linear(d,d,bias=False)
        self.Wv=nn.Linear(d,d,bias=False); self.Wo=nn.Linear(d,d,bias=False)
    def forward(self, x):
        B,K,d=x.shape; q=self.Wq(x); k=self.Wk(x); v=self.Wv(x)
        s=(q@k.transpose(-2,-1))/(d**0.5)
        return self.Wo(F.softmax(s,dim=-1)@v)

class BN(nn.Module):
    def __init__(self, d, m):
        super().__init__()
        self.c=nn.Linear(d,m,bias=False); self.e=nn.Linear(m,d,bias=False)
    def forward(self, x):
        B,K,d=x.shape; o=x.clone()
        for k in range(K): o[:,k,:]=o[:,k,:]+self.e(self.c(x[:,(k-1)%K,:]))
        return o

class MPGPT2(nn.Module):
    def __init__(self, K=4, mode="NoCT", bn=64):
        super().__init__()
        cfg=GPT2Config.from_pretrained("openai-community/gpt2", local_files_only=True)
        self.d=cfg.n_embd; self.K=K; self.mode=mode
        self.transformer=GPT2Model(cfg)
        self.lm_head=nn.Linear(self.d,cfg.vocab_size,bias=False)
        self.lm_head.weight=self.transformer.wte.weight
        if mode=="CT": self.comm=CT(self.d)
        elif mode=="BN": self.comm=BN(self.d,bn)
        else: self.comm=None
    def forward(self, x):
        B,K,L=x.shape
        h=self.transformer(x.view(B*K,L)).last_hidden_state
        h=h.view(B,K,L,self.d)
        if self.comm is not None:
            h_new=h.clone()
            for t in range(L):
                token_states=h[:,:,t,:]
                comm_out=self.comm(token_states)
                h_new[:,:,t,:]=token_states+comm_out
            h=h_new
        return self.lm_head(h), h

def dissim(states):
    B,K,L,d=states.shape; h=states[:,:,-1,:]; s=[]
    for i in range(K):
        for j in range(i+1,K):
            s.append(F.cosine_similarity(h[0,i].unsqueeze(0),h[0,j].unsqueeze(0)).item())
    return 1.0-np.mean(s) if s else 0.0

def run_training(mode, K=4, bn=64, seq_len=128, bs=4, steps=1500):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    tokens=np.load("/root/rivermind-data/wikitext_tokens_gpt2.npy")
    print(f"  {mode} K={K}: {len(tokens)} tokens, device={device}")
    model=MPGPT2(K=K, mode=mode, bn=bn).to(device)
    opt=torch.optim.AdamW(model.parameters(), lr=1e-4)
    metrics={"step":[],"loss":[],"dissim":[]}
    best_loss=float("inf")
    t0=time.time()
    for step in range(steps):
        model.train()
        idx=(step*bs*seq_len)%(len(tokens)-bs*seq_len)
        batch=torch.tensor(tokens[idx:idx+bs*seq_len].reshape(bs,seq_len),dtype=torch.long,device=device)
        inp=batch.unsqueeze(1).repeat(1,K,1)
        logits,_=model(inp)
        lm=logits.mean(1)
        loss=F.cross_entropy(lm[:,:-1,:].reshape(-1,lm.size(-1)),batch[:,1:].reshape(-1))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
        if step%200==0 or step==steps-1:
            with torch.no_grad():
                model.eval()
                _,states=model(inp[:1]); d=dissim(states)
                vi=torch.randint(0,len(tokens)-seq_len,(bs,))
                vb=torch.stack([torch.tensor(tokens[i:i+seq_len],dtype=torch.long) for i in vi]).to(device)
                vi2=vb.unsqueeze(1).repeat(1,K,1); vl,_=model(vi2); vlm=vl.mean(1)
                vloss=F.cross_entropy(vlm[:,:-1,:].reshape(-1,vlm.size(-1)),vb[:,1:].reshape(-1))
            metrics["step"].append(step); metrics["loss"].append(float(vloss)); metrics["dissim"].append(float(d))
            if vloss<best_loss: best_loss=float(vloss)
            elapsed=time.time()-t0
            print(f"  step{step}: loss={vloss:.4f} dissim={d:.4f} ({elapsed:.0f}s)")
    return metrics, best_loss

if __name__=="__main__":
    os.makedirs("/root/results/multiparticle",exist_ok=True)
    all_r={}; t0=time.time()
    for mode in ["NoCT","CT","BN"]:
        bn_vals=[64] if mode=="BN" else [None]
        for bn in bn_vals:
            print(f"\n=== {mode} ===")
            met,best=run_training(mode, K=4, bn=bn or 64, steps=1500)
            key=mode if mode!="BN" else f"BN_m{bn}"
            all_r[key]=met; all_r[key+"_best"]=best
    all_r["elapsed"]=time.time()-t0
    with open("/root/results/multiparticle/gpt2_results.json","w") as f: json.dump(all_r,f,indent=2)
    print(f"\nDone! {all_r['elapsed']:.0f}s")
