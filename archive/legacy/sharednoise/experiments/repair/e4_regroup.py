"""E4 REGROUP: SN discovers optimal weight-sharing group structure.

Start with suboptimal sharing groups. SN measures pairwise coupling.
Regroup layers: high-coupling pairs → same group, low-coupling → separate.
Compare PPL: original groups vs SN-regrouped vs CKA-regrouped vs Random.

THIS is the real repair: using SN to discover the right sharing structure.
"""
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np, json, os, sys, copy, time
from torch.utils.data import DataLoader, Dataset, TensorDataset
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

DEVICE = torch.device("cuda"); RESULT_DIR = "/root/results"; os.makedirs(RESULT_DIR, exist_ok=True)

DM, NH, NL = 384, 12, 12
STEPS = 2000; PRE_STEPS = 500  # train with initial groups, then regroup
SEEDS = [42,123,456,789,1024]
BATCH = 16; SEQ = 128; VOCAB = 50257  # GPT-2 WikiText
N_GROUPS = 4  # target number of groups after regrouping

print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"REGROUP: Start with random groups → SN discovers optimal grouping")
print(f"d={DM} nh={NH} nl={NL} | {N_GROUPS} target groups | {len(SEEDS)} seeds")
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

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1=nn.LayerNorm(DM); self.ln2=nn.LayerNorm(DM)
        self.attn=nn.MultiheadAttention(DM,NH,batch_first=True)
        self.mlp=nn.Sequential(nn.Linear(DM,DM*4),nn.GELU(),nn.Linear(DM*4,DM))
    def forward(self,x):
        x=x+self.attn(self.ln1(x),self.ln1(x),self.ln1(x))[0]
        return x+self.mlp(self.ln2(x))

class GroupedModel(nn.Module):
    """NL layers organized into n_groups unique blocks."""
    def __init__(self, groups):
        """groups: list of length NL, groups[l] = which unique block layer l uses"""
        super().__init__()
        self.nl=NL; self.groups=list(groups); self.n_groups=len(set(groups))
        self.embed=nn.Embedding(VOCAB,DM); self.pos=nn.Embedding(512,DM)
        self.blocks=nn.ModuleList([Block() for _ in range(self.n_groups)])
        self.ln_f=nn.LayerNorm(DM); self.head=nn.Linear(DM,VOCAB)
    def forward(self,x):
        B,S=x.shape
        h=self.embed(x)+self.pos(torch.arange(S,device=x.device).unsqueeze(0))
        for l in range(NL):
            h=self.blocks[self.groups[l]](h)
        return self.head(self.ln_f(h))
    @torch.no_grad()
    def get_hs(self,x):
        B,S=x.shape
        h=self.embed(x)+self.pos(torch.arange(S,device=x.device).unsqueeze(0))
        hs=[h.reshape(B,-1)]
        for l in range(NL):
            h=self.blocks[self.groups[l]](h)
            hs.append(h.reshape(B,-1))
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
def pairwise_coupling(model, x_eval):
    """Measure pairwise SN coupling matrix [NL x NL].
    For each pair (i,j): perturb shared param if same group, measure effect.
    Returns dissimilarity matrix where HIGH = different response to perturbation.
    """
    nl = model.nl; coupling = np.zeros((nl, nl))
    # Clean forward
    hc = model.get_hs(x_eval)

    for i in range(nl):
        blk_i = model.blocks[model.groups[i]]
        saved_i = {n: p.data.clone() for n, p in blk_i.named_parameters()}
        # Perturb block of layer i
        g = torch.Generator(device=DEVICE).manual_seed(i*1000)
        for p in blk_i.parameters():
            if p.dim() >= 2:
                p.data.add_(torch.randn_like(p, generator=g) * 0.05)
        hp = model.get_hs(x_eval)
        for j in range(nl):
            coupling[i,j] = float((1-F.cosine_similarity(hc[:,j+1],hp[:,j+1],dim=-1)).mean().cpu())
        # Restore
        for n, p in blk_i.named_parameters():
            p.data.copy_(saved_i[n])
    return coupling

def regroup_from_coupling(coupling, n_groups=N_GROUPS):
    """Hierarchical clustering of layers based on coupling similarity.
    Layers with SIMILAR coupling patterns → same group (they respond similarly to perturbations).
    """
    # Symmetrize: average of (i,j) and (j,i)
    sym = (coupling + coupling.T) / 2
    # Convert to distance: high coupling similarity → low distance
    dist = 1 - np.corrcoef(sym)  # correlation distance between coupling vectors
    dist = np.nan_to_num(dist, nan=1.0)
    # Hierarchical clustering
    condensed = squareform(dist, checks=False)
    Z = linkage(condensed, method='ward')
    groups = fcluster(Z, n_groups, criterion='maxclust') - 1  # 0-indexed
    return groups.tolist()

def main():
    ds = WikiTextData()
    results = {}
    for seed in SEEDS:
        t0=time.time()
        torch.manual_seed(seed); np.random.seed(seed)
        td=torch.tensor(ds.t_data.reshape(-1),dtype=torch.long).reshape(-1,SEQ)
        vd=torch.tensor(ds.v_data.reshape(-1),dtype=torch.long).reshape(-1,SEQ)
        dl=DataLoader(TensorDataset(td[:,:-1],td[:,1:]),batch_size=BATCH,shuffle=True)
        vx,vy=vd[:,:-1],vd[:,1:]

        # Generate initial (bad) groups: random assignment
        rng=np.random.RandomState(seed)
        init_groups=rng.randint(0,N_GROUPS,NL).tolist()

        # Train with initial groups for PRE_STEPS
        torch.manual_seed(seed)
        m=GroupedModel(init_groups).to(DEVICE)
        n_init=sum(p.numel() for p in m.parameters())
        m=train(m,dl,PRE_STEPS)

        # Measure pairwise coupling, regroup by SN
        coupling=pairwise_coupling(m, next(iter(dl))[0][:8].to(DEVICE))
        sn_groups=regroup_from_coupling(coupling)

        # CKA-based regrouping
        with torch.no_grad():
            hs=m.get_hs(next(iter(dl))[0][:8].to(DEVICE))
            hs_n=F.normalize(hs[:,1:].float(),dim=-1)
            cka_mat=(hs_n@hs_n.transpose(1,2)).mean(0).cpu().numpy()
        cka_groups=regroup_from_coupling(1-cka_mat)  # high CKA → same group

        # Random regrouping
        rand_groups=rng.randint(0,N_GROUPS,NL).tolist()

        # Optimal: each layer independent (NL groups)
        opt_groups=list(range(NL))

        print(f"\n{'='*35} SEED {seed} {'='*35}")
        print(f"  Init groups: {init_groups}")
        print(f"  SN groups:   {sn_groups}")
        print(f"  CKA groups:  {cka_groups}"); sys.stdout.flush()

        rs={}
        for name,groups in [('INIT',init_groups),('SN',sn_groups),('CKA',cka_groups),('RAND',rand_groups),('OPT',opt_groups)]:
            torch.manual_seed(seed)
            gm=GroupedModel(groups).to(DEVICE)
            n_p=sum(p.numel() for p in gm.parameters())
            gm=train(gm,dl,STEPS)
            p=ppl(gm,vx,vy)
            rs[f'{name}_ppl']=p; rs[f'{name}_params']=n_p
            print(f"  {name}: {n_p/1e6:.1f}M PPL={p:.2f}")
            del gm; torch.cuda.empty_cache()

        rs['seed']=seed; results[str(seed)]=rs
        print(f"  Time:{(time.time()-t0)/60:.0f}min"); sys.stdout.flush()

    ip=[results[str(s)]['INIT_ppl'] for s in SEEDS]
    sp=[results[str(s)]['SN_ppl'] for s in SEEDS]
    cp=[results[str(s)]['CKA_ppl'] for s in SEEDS]
    rp=[results[str(s)]['RAND_ppl'] for s in SEEDS]
    op=[results[str(s)]['OPT_ppl'] for s in SEEDS]

    summary={
        'INIT':f"{np.mean(ip):.3f}+/-{np.std(ip):.3f}",
        'SN':f"{np.mean(sp):.3f}+/-{np.std(sp):.3f}",
        'CKA':f"{np.mean(cp):.3f}+/-{np.std(cp):.3f}",
        'RAND':f"{np.mean(rp):.3f}+/-{np.std(rp):.3f}",
        'OPT':f"{np.mean(op):.3f}+/-{np.std(op):.3f}",
        'sn_vs_init_p':float(stats.ttest_rel(sp,ip).pvalue),
        'sn_vs_rand_p':float(stats.ttest_rel(sp,rp).pvalue),
        'sn_best':bool(np.mean(sp)<min(np.mean(ip),np.mean(cp),np.mean(rp))),
    }
    results['summary']=summary
    with open(f"{RESULT_DIR}/e4_regroup.json",'w') as f: json.dump(results,f,indent=2,default=str)
    print(f"\n{'='*50} REGROUP {'='*50}")
    print(f"INIT(rand): {summary['INIT']}")
    print(f"SN:         {summary['SN']}")
    print(f"CKA:        {summary['CKA']}")
    print(f"RAND:       {summary['RAND']}")
    print(f"OPT(indep): {summary['OPT']}")
    print(f"SN vs INIT: p={summary['sn_vs_init_p']:.4f}")
    print(f"SN vs RAND: p={summary['sn_vs_rand_p']:.4f}")
    print(f"SN is best: {summary['sn_best']}")

if __name__=='__main__': main()
