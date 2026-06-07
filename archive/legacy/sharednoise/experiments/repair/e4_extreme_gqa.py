"""E4 EXTREME GQA: nh=24, n_kv=1 (24:1 ratio). Architecture IS the bottleneck.
Pre-train 50 steps, SN/CKA allocate more KV heads (1→valid higher), train.
Valid n_kv for nh=24: 1,2,3,4,6,8,12,24.
"""
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np, json, os, sys, time
from torch.utils.data import DataLoader, TensorDataset, Dataset
from scipy import stats

DEVICE = torch.device("cuda"); RESULT_DIR = "/root/results"; os.makedirs(RESULT_DIR, exist_ok=True)

DM, NH, N_KV, NL = 384, 24, 1, 12  # 24:1 extreme GQA
TOTAL_KV = 36  # avg 3 per layer
VALID_NKV = [1,2,3,4,6,8,12]
STEPS = 2000; PRE_STEPS = 50
SEEDS = [42,123,456,789,1024,2048,4096,8192,16384,32768]
BATCH = 16; SEQ = 128; VOCAB = 50257

print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"EXTREME GQA {NH}:{N_KV} (24:1) | d={DM} nl={NL} | {TOTAL_KV} KV budget")
print(f"Pre-train {PRE_STEPS} steps | {len(SEEDS)} seeds | WikiText+GPT2")
sys.stdout.flush()

class WikiTextData(Dataset):
    def __init__(self):
        data = np.load("/root/rivermind-data/wikitext_tokens_gpt2.npy")
        n_total = len(data) // SEQ; n = min(1800, n_total); s = int(n*0.8)
        self.all = data[:n*SEQ].reshape(-1, SEQ)
        self.t_data = self.all[:s]; self.v_data = self.all[s:]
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
    def __init__(self,nkv_list):
        super().__init__(); self.dm,self.nh,self.nl=DM,NH,len(nkv_list)
        self.embed=nn.Embedding(VOCAB,DM); self.pos=nn.Embedding(512,DM)
        self.blocks=nn.ModuleList([GQABlock(DM,NH,n) for n in nkv_list])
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
def measure_coupling(model, x_eval):
    nl = model.nl; coupling = np.zeros(nl)
    for l in range(nl):
        blk = model.blocks[l]; ko, vo = blk.W_k.weight.data.clone(), blk.W_v.weight.data.clone()
        hc = model.get_hs(x_eval)
        g = torch.Generator(device=DEVICE).manual_seed(l*1000)
        blk.W_k.weight.data.add_(torch.randn_like(ko,generator=g)*0.05)
        blk.W_v.weight.data.add_(torch.randn_like(vo,generator=g)*0.05)
        hp = model.get_hs(x_eval)
        coupling[l] = float((1-F.cosine_similarity(hc[:,l+1],hp[:,l+1],dim=-1)).mean().cpu())
        blk.W_k.weight.data.copy_(ko); blk.W_v.weight.data.copy_(vo)
    hs = model.get_hs(x_eval); hs_n = F.normalize(hs[:,1:].float(),dim=-1)
    cka_mat = (hs_n@hs_n.transpose(1,2)).mean(0).cpu().numpy()
    cka_adj = np.array([cka_mat[i,i+1] for i in range(nl-1)])
    return coupling, cka_adj

def allocate(scores, base=1, total=TOTAL_KV):
    """Allocate: top 1/3 → 6, mid → 3, bottom → 1 (base)."""
    n=len(scores); order=np.argsort(scores); n3=n//3
    alloc=np.full(n,base,dtype=int)
    alloc[order[2*n3:]]=6; alloc[order[n3:2*n3]]=3
    return alloc.tolist()

def main():
    ds = WikiTextData()
    results = {}
    for seed in SEEDS:
        t0=time.time()
        torch.manual_seed(seed); np.random.seed(seed)
        td = torch.tensor(ds.t_data.reshape(-1),dtype=torch.long).reshape(-1,SEQ)
        vd = torch.tensor(ds.v_data.reshape(-1),dtype=torch.long).reshape(-1,SEQ)
        dl = DataLoader(TensorDataset(td[:,:-1],td[:,1:]),batch_size=BATCH,shuffle=True)
        vx,vy = vd[:,:-1],vd[:,1:]

        torch.manual_seed(seed)
        pm = GQAModel([N_KV]*NL).to(DEVICE)
        pm = train(pm, dl, PRE_STEPS)
        coupling, cka_adj = measure_coupling(pm, next(iter(dl))[0][:8].to(DEVICE))
        del pm; torch.cuda.empty_cache()

        sn_alloc = allocate(coupling)
        cka_alloc = allocate(cka_adj)
        rng=np.random.RandomState(seed); rand_alloc=allocate(rng.random(NL))
        uni_alloc=[3]*NL  # uniform 3 KV/layer ≈ same budget

        print(f"\n{'='*35} SEED {seed} {'='*35}")
        print(f"  SN alloc:  {sn_alloc}")
        print(f"  CKA alloc: {cka_alloc}")
        print(f"  Uni alloc: {uni_alloc}"); sys.stdout.flush()

        rs={}; n_uni=0
        for name,alloc in [('UNI',uni_alloc),('SN',sn_alloc),('CKA',cka_alloc),('RAND',rand_alloc)]:
            torch.manual_seed(seed)
            m=GQAModel(alloc).to(DEVICE); n_p=sum(p.numel() for p in m.parameters())
            m=train(m,dl,STEPS); p=ppl(m,vx,vy)
            rs[f'{name}_ppl']=p; rs[f'{name}_params']=n_p
            if name=='UNI': n_uni=n_p
            print(f"  {name}: {n_p/1e6:.1f}M PPL={p:.1f}")
            del m; torch.cuda.empty_cache()

        rs['seed']=seed; results[str(seed)]=rs
        print(f"  Time:{(time.time()-t0)/60:.0f}min"); sys.stdout.flush()

    up=[results[str(s)]['UNI_ppl'] for s in SEEDS]
    sp=[results[str(s)]['SN_ppl'] for s in SEEDS]
    cp=[results[str(s)]['CKA_ppl'] for s in SEEDS]
    rp=[results[str(s)]['RAND_ppl'] for s in SEEDS]
    summary={
        'UNI':f"{np.mean(up):.3f}+/-{np.std(up):.3f}",
        'SN':f"{np.mean(sp):.3f}+/-{np.std(sp):.3f}",
        'CKA':f"{np.mean(cp):.3f}+/-{np.std(cp):.3f}",
        'RAND':f"{np.mean(rp):.3f}+/-{np.std(rp):.3f}",
        'sn_vs_rand_p':float(stats.ttest_rel(sp,rp).pvalue),
        'sn_vs_cka_p':float(stats.ttest_rel(sp,cp).pvalue),
        'sn_best':bool(np.mean(sp)<min(np.mean(up),np.mean(cp),np.mean(rp))),
    }
    results['summary']=summary
    with open(f"{RESULT_DIR}/e4_extreme_gqa.json",'w') as f: json.dump(results,f,indent=2,default=str)
    print(f"\n{'='*50} EXTREME GQA {NH}:{N_KV} {'='*50}")
    print(f"UNI(3): {summary['UNI']}")
    print(f"SN:     {summary['SN']}")
    print(f"CKA:    {summary['CKA']}")
    print(f"RAND:   {summary['RAND']}")
    print(f"SN vs RAND: p={summary['sn_vs_rand_p']:.4f}")
    print(f"SN BEST: {summary['sn_best']}")

if __name__=='__main__': main()
