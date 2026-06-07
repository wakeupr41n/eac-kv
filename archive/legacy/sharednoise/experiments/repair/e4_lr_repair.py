"""E4 v3: SN-guided learning rate repair.

Simple, clean repair experiment:
1. Train GQA model for 250 steps
2. SN + CKA measure per-layer coupling
3. Top-K layers by SN vs CKA vs Random get 5x higher LR for fine-tuning
4. Compare final PPL after additional training

Hypothesis: SN identifies layers where weight sharing is most constraining.
Giving those layers more plasticity → better adaptation → lower PPL.
"""
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np, json, os
from torch.utils.data import DataLoader, Dataset
from scipy import stats

DEVICE = torch.device("cuda")
RESULT_DIR = "/root/results"; os.makedirs(RESULT_DIR, exist_ok=True)

class PatternDataset(Dataset):
    def __init__(self, seq_len=48, n_samples=2000, vocab=512):
        rng = np.random.RandomState(42)
        patterns = [rng.randint(1, vocab, rng.randint(3,12)) for _ in range(300)]
        data = [];
        while len(data) < seq_len * n_samples:
            data.extend(patterns[rng.randint(0, len(patterns))].tolist())
        self.data = data[:seq_len * n_samples]; self.seq_len = seq_len
        self.n_samples = n_samples; self.vocab = vocab
    def __len__(self): return self.n_samples
    def __getitem__(self, i):
        s = i * self.seq_len
        return (torch.tensor(self.data[s:s+self.seq_len-1], dtype=torch.long),
                torch.tensor(self.data[s+1:s+self.seq_len], dtype=torch.long))

class GQABlock(nn.Module):
    def __init__(self, dm, nh, n_kv):
        super().__init__()
        self.dm, self.nh, self.n_kv = dm, nh, n_kv; self.hd = dm // nh
        self.ln1 = nn.LayerNorm(dm)
        self.W_q = nn.Linear(dm, nh*self.hd, bias=False)
        self.W_k = nn.Linear(dm, n_kv*self.hd, bias=False)
        self.W_v = nn.Linear(dm, n_kv*self.hd, bias=False)
        self.W_o = nn.Linear(nh*self.hd, dm, bias=False)
        self.ln2 = nn.LayerNorm(dm)
        self.mlp = nn.Sequential(nn.Linear(dm, dm*4), nn.GELU(), nn.Linear(dm*4, dm))

    def forward(self, x):
        B,S,D=x.shape; hd=self.hd
        q=self.W_q(self.ln1(x)).view(B,S,self.nh,hd).transpose(1,2)
        k=self.W_k(self.ln1(x)).view(B,S,self.n_kv,hd).transpose(1,2)
        v=self.W_v(self.ln1(x)).view(B,S,self.n_kv,hd).transpose(1,2)
        r=self.nh//self.n_kv
        if r>1: k=k.repeat_interleave(r,dim=1); v=v.repeat_interleave(r,dim=1)
        o=F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(B,S,-1)
        return x+self.W_o(o)+self.mlp(self.ln2(x))

class GQAModel(nn.Module):
    def __init__(self, dm=256, nh=12, n_kv=3, nl=12, vocab=512):
        super().__init__()
        self.dm,self.nh,self.n_kv,self.nl=dm,nh,n_kv,nl
        self.embed=nn.Embedding(vocab,dm); self.pos=nn.Embedding(512,dm)
        self.blocks=nn.ModuleList([GQABlock(dm,nh,n_kv) for _ in range(nl)])
        self.ln_f=nn.LayerNorm(dm); self.head=nn.Linear(dm,vocab)
    def forward(self,x):
        B,S=x.shape
        h=self.embed(x)+self.pos(torch.arange(S,device=x.device).unsqueeze(0))
        for b in self.blocks: h=b(h)
        return self.head(self.ln_f(h))
    @torch.no_grad()
    def get_hs(self,x):
        B,S=x.shape
        h=self.embed(x)+self.pos(torch.arange(S,device=x.device).unsqueeze(0))
        hs=[h.reshape(B,-1)]
        for b in self.blocks: h=b(h); hs.append(h.reshape(B,-1))
        return torch.stack(hs,dim=1)

def train_model(model, dl, steps, lr=3e-4, boost_layers=None, boost_lr=1.5e-3):
    """Train model. If boost_layers specified, those layers get higher LR."""
    model.train()
    if boost_layers:
        # Create parameter groups with different LRs
        boost_params = []
        normal_params = []
        for l, blk in enumerate(model.blocks):
            if l in boost_layers:
                boost_params.extend(blk.parameters())
            else:
                normal_params.extend(blk.parameters())
        # Also include embed, pos, head in normal
        normal_params.extend(model.embed.parameters())
        normal_params.extend(model.pos.parameters())
        normal_params.extend(model.ln_f.parameters())
        normal_params.extend(model.head.parameters())
        opt = torch.optim.AdamW([
            {'params': boost_params, 'lr': boost_lr},
            {'params': normal_params, 'lr': lr},
        ])
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr)

    step=0
    while step<steps:
        for x,y in dl:
            if step>=steps: break
            x,y=x.to(DEVICE),y.to(DEVICE)
            logits=model(x)
            loss=F.cross_entropy(logits.reshape(-1,logits.shape[-1]),y.reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
            step+=1
    return model

@torch.no_grad()
def ppl(model, dl, n_batches=8):
    model.eval(); total,n=0,0
    for x,y in dl:
        if n>=n_batches: break
        x,y=x.to(DEVICE),y.to(DEVICE)
        loss=F.cross_entropy(model(x).reshape(-1,model(x).shape[-1]),y.reshape(-1))
        total+=loss.item(); n+=1
    return float(np.exp(total/n))

@torch.no_grad()
def measure_sn(model, dl, sigma=0.05):
    """Per-layer SN: perturb KV of layer l, measure self-effect."""
    model.eval(); nl=model.nl
    x=next(iter(dl))[0][:8].to(DEVICE)
    hs_clean=model.get_hs(x)
    coupling=np.zeros(nl)
    for l in range(nl):
        blk=model.blocks[l]
        k_o=blk.W_k.weight.data.clone(); v_o=blk.W_v.weight.data.clone()
        g=torch.Generator(device=DEVICE).manual_seed(l*1000)
        blk.W_k.weight.data.add_(torch.randn_like(k_o,generator=g)*sigma)
        blk.W_v.weight.data.add_(torch.randn_like(v_o,generator=g)*sigma)
        hs_p=model.get_hs(x)
        cos=F.cosine_similarity(hs_clean[:,l+1],hs_p[:,l+1],dim=-1)
        coupling[l]=float((1-cos).mean().cpu())
        blk.W_k.weight.data.copy_(k_o); blk.W_v.weight.data.copy_(v_o)
    return coupling

def main():
    dm,nh,n_kv,nl=256,12,3,12; vocab=512
    seeds=[42,123,456]; K=3
    steps_early=250; steps_ft=750; lr=3e-4; boost_lr=1.5e-3

    results={}
    for seed in seeds:
        print(f"\n{'='*40} SEED {seed} {'='*40}")
        torch.manual_seed(seed); np.random.seed(seed)
        ds=PatternDataset(vocab=vocab,n_samples=1500)
        dl=DataLoader(ds,batch_size=32,shuffle=True)

        print("Training base 250 steps...")
        m=GQAModel(dm=dm,nh=nh,n_kv=n_kv,nl=nl,vocab=vocab).to(DEVICE)
        m=train_model(m,dl,steps=steps_early)

        print("Measuring SN + CKA...")
        sn_coupling=measure_sn(m,dl)
        # CKA: clean cosine similarity
        x=next(iter(dl))[0][:8].to(DEVICE)
        hs=m.get_hs(x); hs_n=F.normalize(hs[:,1:].float(),dim=-1)
        cka_mat=(hs_n@hs_n.transpose(1,2)).mean(0).cpu().numpy()
        cka_adj=np.array([cka_mat[i,i+1] for i in range(nl-1)])

        sn_top=np.argsort(sn_coupling)[-K:].tolist()
        cka_top=np.argsort(cka_adj)[-K:].tolist()
        rand_top=np.random.RandomState(seed).choice(nl,K,replace=False).tolist()

        sn_vals = [f"{sn_coupling[i]:.4f}" for i in sorted(sn_top)]
        print(f"SN top-K:  {sorted(sn_top)} (coupling: {sn_vals})")
        print(f"CKA top-K: {sorted(cka_top)}")
        print(f"Rand:      {sorted(rand_top)}")

        # Fine-tune with boosted LR on selected layers
        base_m=train_model(m,dl,steps=steps_ft)  # baseline: no boost
        base_ppl_v=ppl(base_m,dl)

        sn_m=train_model(GQAModel(dm,nh,n_kv,nl,vocab).to(DEVICE),dl,steps=steps_early)
        # Load state from base
        sn_m.load_state_dict(m.state_dict())
        sn_m=train_model(sn_m,dl,steps=steps_ft,boost_layers=sn_top,boost_lr=boost_lr)
        sn_ppl_v=ppl(sn_m,dl)

        cka_m=GQAModel(dm,nh,n_kv,nl,vocab).to(DEVICE)
        cka_m.load_state_dict(m.state_dict())
        cka_m=train_model(cka_m,dl,steps=steps_ft,boost_layers=cka_top,boost_lr=boost_lr)
        cka_ppl_v=ppl(cka_m,dl)

        rand_m=GQAModel(dm,nh,n_kv,nl,vocab).to(DEVICE)
        rand_m.load_state_dict(m.state_dict())
        rand_m=train_model(rand_m,dl,steps=steps_ft,boost_layers=rand_top,boost_lr=boost_lr)
        rand_ppl_v=ppl(rand_m,dl)

        r={'seed':seed,'base_ppl':base_ppl_v,'sn_ppl':sn_ppl_v,
           'cka_ppl':cka_ppl_v,'rand_ppl':rand_ppl_v,
           'sn_delta':base_ppl_v-sn_ppl_v,'cka_delta':base_ppl_v-cka_ppl_v,
           'rand_delta':base_ppl_v-rand_ppl_v,
           'sn_layers':sorted(sn_top),'cka_layers':sorted(cka_top),'rand_layers':sorted(rand_top)}
        results[str(seed)]=r
        print(f"Base:{base_ppl_v:.4f} SN:{sn_ppl_v:.4f}(Δ{r['sn_delta']:+.4f}) CKA:{cka_ppl_v:.4f}(Δ{r['cka_delta']:+.4f}) Rand:{rand_ppl_v:.4f}(Δ{r['rand_delta']:+.4f})")

    sd=[results[str(s)]['sn_delta'] for s in seeds]
    cd=[results[str(s)]['cka_delta'] for s in seeds]
    rd=[results[str(s)]['rand_delta'] for s in seeds]
    t_sn_cka=stats.ttest_rel(sd,cd); t_sn_rand=stats.ttest_rel(sd,rd)
    summary={'sn_delta':f"{np.mean(sd):.4f}+/-{np.std(sd):.4f}",
             'cka_delta':f"{np.mean(cd):.4f}+/-{np.std(cd):.4f}",
             'rand_delta':f"{np.mean(rd):.4f}+/-{np.std(rd):.4f}",
             'sn_vs_cka_p':float(t_sn_cka.pvalue),'sn_vs_rand_p':float(t_sn_rand.pvalue)}
    results['summary']=summary
    with open(f"{RESULT_DIR}/e4_lr_repair.json",'w') as f: json.dump(results,f,indent=2)
    print(f"\n{'='*40} SUMMARY {'='*40}")
    print(f"SN:{summary['sn_delta']} CKA:{summary['cka_delta']} Rand:{summary['rand_delta']}")
    print(f"SN vs CKA: p={summary['sn_vs_cka_p']:.4f} | SN vs Rand: p={summary['sn_vs_rand_p']:.4f}")

if __name__=='__main__': main()
