"""E4 PREDICTIVE REPAIR: SN predicts weight-sharing tax BEFORE training.

Train paired models (GQA vs MHA, matched params). At step 0, SN measures GQA coupling.
SN predicts: high coupling → GQA will underperform MHA → choose MHA.
Verify: compare actual GQA vs MHA performance gap against SN prediction.

This IS the repair: using SN to avoid bad architecture decisions before committing compute.
"""
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np, json, os, sys, time
from torch.utils.data import DataLoader, Dataset, TensorDataset
from scipy import stats

DEVICE = torch.device("cuda"); RESULT_DIR = "/root/results"; os.makedirs(RESULT_DIR, exist_ok=True)

DM, NH, NL = 384, 24, 12  # Same model size for fair comparison
GQA_RATIOS = [(24,2),(24,3),(24,4),(24,6),(24,8),(24,12)]  # (nh, n_kv) pairs
STEPS = 1500; SEEDS = [42,123,456,789,1024,2048,4096,8192]
BATCH = 16; SEQ = 128; VOCAB = 50257

print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"PREDICTIVE REPAIR: SN predicts GQA tax at initialization")
print(f"d={DM} | {len(GQA_RATIOS)} GQA ratios × {len(SEEDS)} seeds")
sys.stdout.flush()

class WikiTextData(Dataset):
    def __init__(self):
        data=np.load("/root/rivermind-data/wikitext_tokens_gpt2.npy")
        n_total=len(data)//SEQ; n=min(1800,n_total); s=int(n*0.8)
        self.all=data[:n*SEQ].reshape(-1,SEQ)
        self.t_data=self.all[:s]; self.v_data=self.all[s:]
    def __len__(self): return len(self.t_data)
    def __getitem__(self,i):
        return (torch.tensor(self.t_data[i,:-1],dtype=torch.long),torch.tensor(self.t_data[i,1:],dtype=torch.long))

class GQABlock(nn.Module):
    def __init__(self,dm,nh,n_kv):
        super().__init__(); self.dm,self.nh,self.n_kv,self.hd=dm,nh,n_kv,dm//nh
        self.ln1=nn.LayerNorm(dm); self.ln2=nn.LayerNorm(dm)
        self.W_q=nn.Linear(dm,nh*self.hd,bias=False)
        self.W_k=nn.Linear(dm,n_kv*self.hd,bias=False)
        self.W_v=nn.Linear(dm,n_kv*self.hd,bias=False)
        self.W_o=nn.Linear(nh*self.hd,dm,bias=False)
        self.mlp=nn.Sequential(nn.Linear(dm,dm*4),nn.GELU(),nn.Linear(dm*4,dm))
    def forward(self,x):
        B,S,D=x.shape; hd=self.hd
        q=self.W_q(self.ln1(x)).view(B,S,self.nh,hd).transpose(1,2)
        k=self.W_k(self.ln1(x)).view(B,S,self.n_kv,hd).transpose(1,2)
        v=self.W_v(self.ln1(x)).view(B,S,self.n_kv,hd).transpose(1,2)
        r=self.nh//self.n_kv
        k=k.repeat_interleave(r,dim=1); v=v.repeat_interleave(r,dim=1)
        o=F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(B,S,-1)
        return x+self.W_o(o)+self.mlp(self.ln2(x))

class GQAModel(nn.Module):
    def __init__(self,nh,n_kv,nl=NL):
        super().__init__(); self.dm,self.nh,self.nl=DM,nh,nl
        self.embed=nn.Embedding(VOCAB,DM); self.pos=nn.Embedding(512,DM)
        self.blocks=nn.ModuleList([GQABlock(DM,nh,n_kv) for _ in range(nl)])
        self.ln_f=nn.LayerNorm(DM); self.head=nn.Linear(DM,VOCAB)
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

def train(m,dl,steps,lr=3e-4):
    m.train(); opt=torch.optim.AdamW(m.parameters(),lr=lr); s=0
    while s<steps:
        for x,y in dl:
            if s>=steps: break
            x,y=x.to(DEVICE),y.to(DEVICE)
            loss=F.cross_entropy(m(x).reshape(-1,m(x).shape[-1]),y.reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step(); s+=1
    return m

@torch.no_grad()
def ppl(m,vx,vy,nb=10):
    m.eval(); t,n=0,0
    for i in range(0,min(nb*BATCH,len(vx)-BATCH),BATCH):
        x=vx[i:i+BATCH].to(DEVICE); y=vy[i:i+BATCH].to(DEVICE)
        t+=F.cross_entropy(m(x).reshape(-1,m(x).shape[-1]),y.reshape(-1)).item(); n+=1
    return float(np.exp(t/n))

@torch.no_grad()
def measure_sn_at_init(model, x_eval):
    """Per-layer SN coupling at initialization."""
    nl=model.nl; coupling=np.zeros(nl)
    for l in range(nl):
        blk=model.blocks[l]; ko,vo=blk.W_k.weight.data.clone(),blk.W_v.weight.data.clone()
        hc=model.get_hs(x_eval)
        g=torch.Generator(device=DEVICE).manual_seed(l*1000)
        blk.W_k.weight.data.add_(torch.randn_like(ko,generator=g)*0.05)
        blk.W_v.weight.data.add_(torch.randn_like(vo,generator=g)*0.05)
        hp=model.get_hs(x_eval)
        coupling[l]=float((1-F.cosine_similarity(hc[:,l+1],hp[:,l+1],dim=-1)).mean().cpu())
        blk.W_k.weight.data.copy_(ko); blk.W_v.weight.data.copy_(vo)
    return coupling

def main():
    ds=WikiTextData(); x_init=torch.tensor(ds.t_data[:8,:-1],dtype=torch.long).to(DEVICE)

    all_data=[]
    for nh,n_kv in GQA_RATIOS:
        ratio=nh//n_kv
        for seed in SEEDS:
            torch.manual_seed(seed); np.random.seed(seed)
            td=torch.tensor(ds.t_data.reshape(-1),dtype=torch.long).reshape(-1,SEQ)
            vd=torch.tensor(ds.v_data.reshape(-1),dtype=torch.long).reshape(-1,SEQ)
            dl=DataLoader(TensorDataset(td[:,:-1],td[:,1:]),batch_size=BATCH,shuffle=True)
            vx,vy=vd[:,:-1],vd[:,1:]

            # GQA model
            gqa=GQAModel(nh,n_kv).to(DEVICE)
            sn_coupling=measure_sn_at_init(gqa,x_init)
            sn_mean=float(np.mean(sn_coupling))
            gqa=train(gqa,dl,STEPS); gqa_ppl=ppl(gqa,vx,vy)
            n_gqa=sum(p.numel() for p in gqa.parameters())
            del gqa; torch.cuda.empty_cache()

            # MHA control (nh, n_kv=nh)
            torch.manual_seed(seed)
            mha=GQAModel(nh,nh).to(DEVICE)
            mha=train(mha,dl,STEPS); mha_ppl=ppl(mha,vx,vy)
            del mha; torch.cuda.empty_cache()

            gap=mha_ppl-gqa_ppl  # positive = GQA better, negative = MHA better
            all_data.append({'nh':nh,'n_kv':n_kv,'ratio':ratio,'seed':seed,
                           'sn_mean':sn_mean,'gqa_ppl':gqa_ppl,'mha_ppl':mha_ppl,'gap':gap})
            print(f"  r={ratio}:1 SN={sn_mean:.4f} GQA={gqa_ppl:.1f} MHA={mha_ppl:.1f} gap={gap:+.1f}")
            sys.stdout.flush()

    # Correlation: does SN coupling predict GQA vs MHA gap?
    sn_vals=np.array([d['sn_mean'] for d in all_data])
    gaps=np.array([d['gap'] for d in all_data])
    rho,p=stats.spearmanr(sn_vals,gaps)
    pearson_r,pp=stats.pearsonr(sn_vals,gaps)

    # Binned analysis: high SN → predict gap
    median_sn=np.median(sn_vals)
    high_sn=[d for d in all_data if d['sn_mean']>median_sn]
    low_sn=[d for d in all_data if d['sn_mean']<=median_sn]
    high_gap_mean=np.mean([d['gap'] for d in high_sn])
    low_gap_mean=np.mean([d['gap'] for d in low_sn])

    summary={
        'n_samples':len(all_data),
        'spearman_rho':float(rho),'spearman_p':float(p),
        'pearson_r':float(pearson_r),'pearson_p':float(pp),
        'median_sn':float(median_sn),
        'high_sn_gap':float(high_gap_mean),'low_sn_gap':float(low_gap_mean),
        'sn_predicts_gap':bool(rho<0 and p<0.05),  # negative rho: high SN → worse GQA vs MHA
    }
    with open(f"{RESULT_DIR}/e4_predictive.json",'w') as f: json.dump({'summary':summary,'data':all_data},f,indent=2,default=str)
    print(f"\n{'='*50} PREDICTIVE REPAIR {'='*50}")
    print(f"Spearman ρ={summary['spearman_rho']:.3f} p={summary['spearman_p']:.4f}")
    print(f"Pearson r={summary['pearson_r']:.3f} p={summary['pearson_p']:.4f}")
    print(f"High SN (>{median_sn:.4f}): GQA-MHA gap = {high_gap_mean:+.2f}")
    print(f"Low SN (<={median_sn:.4f}): GQA-MHA gap = {low_gap_mean:+.2f}")
    print(f"SN predicts GQA tax: {summary['sn_predicts_gap']}")

if __name__=='__main__': main()
