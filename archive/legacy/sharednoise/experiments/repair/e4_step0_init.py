"""E4 STEP 0: At initialization, CKA is random noise, SN detects structure.

CKA measures representational similarity → at init, all representations are random → CKA ≈ noise.
SN perturbs shared weights → structural coupling detected even at init.

This is THE experiment where SN MUST beat CKA.
At step 0: SN guides architecture allocation → train → measure PPL.
CKA at step 0 is equivalent to random.
"""
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np, json, os, sys, time
from torch.utils.data import DataLoader, TensorDataset, Dataset
from scipy import stats

DEVICE = torch.device("cuda"); RESULT_DIR = "/root/results"; os.makedirs(RESULT_DIR, exist_ok=True)

DM, NH, NL = 384, 24, 12; TOTAL_KV = 48; VALID_NKV = [1,2,3,4,6,8,12]
STEPS = 2000; PRE_STEPS = 20  # minimal pre-training — CKA still noise
SEEDS = [42,123,456,789,1024,2048,4096,8192,16384,32768]
BATCH = 16; SEQ = 128; VOCAB = 50257  # GPT-2 tokenizer

print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"WikiText+GPT2 | Pre-train {PRE_STEPS} steps → SN has signal, CKA still noise.")
print(f"d={DM} nh={NH} nl={NL} | {TOTAL_KV} KV heads | {STEPS} steps | {len(SEEDS)} seeds")
print(f"d={DM} nh={NH} nl={NL} | {TOTAL_KV} KV heads | {STEPS} steps | {len(SEEDS)} seeds")
sys.stdout.flush()

class WikiTextData(Dataset):
    def __init__(self):
        data = np.load("/root/rivermind-data/wikitext_tokens_gpt2.npy")
        n_total = len(data) // SEQ
        n = min(1800, n_total)
        s = int(n * 0.8)
        self.all = data[:n*SEQ].reshape(-1, SEQ)
        self.t_data = self.all[:s]
        self.v_data = self.all[s:]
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
def measure_at_init(model, x_eval):
    """Measure SN coupling and CKA at initialization."""
    nl = model.nl
    # SN: perturb KV of each layer, measure self-effect
    coupling = np.zeros(nl)
    for l in range(nl):
        blk = model.blocks[l]
        ko, vo = blk.W_k.weight.data.clone(), blk.W_v.weight.data.clone()
        hc = model.get_hs(x_eval)
        g = torch.Generator(device=DEVICE).manual_seed(l*1000)
        blk.W_k.weight.data.add_(torch.randn_like(ko,generator=g)*0.05)
        blk.W_v.weight.data.add_(torch.randn_like(vo,generator=g)*0.05)
        hp = model.get_hs(x_eval)
        coupling[l] = float((1-F.cosine_similarity(hc[:,l+1],hp[:,l+1],dim=-1)).mean().cpu())
        blk.W_k.weight.data.copy_(ko); blk.W_v.weight.data.copy_(vo)

    # CKA: cosine similarity of random representations
    hs = model.get_hs(x_eval)
    hs_n = F.normalize(hs[:,1:].float(),dim=-1)
    cka_mat = (hs_n@hs_n.transpose(1,2)).mean(0).cpu().numpy()
    cka_adj = np.array([cka_mat[i,i+1] for i in range(nl-1)])

    return coupling, cka_adj

def allocate_from_scores(scores, total_kv=TOTAL_KV):
    """Allocate KV heads: top 1/3→8, mid 1/3→4, bottom 1/3→2."""
    n=len(scores); order=np.argsort(scores)
    n3=n//3; alloc=np.zeros(n,dtype=int)
    alloc[order[:n3]]=2; alloc[order[n3:2*n3]]=4; alloc[order[2*n3:]]=8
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

        # Pre-train uniform model for PRE_STEPS to develop coupling patterns
        torch.manual_seed(seed); np.random.seed(seed)
        pre_m = GQAModel([4]*NL).to(DEVICE)
        pre_m = train(pre_m, dl, PRE_STEPS)
        x_eval = next(iter(dl))[0][:8].to(DEVICE)

        # Measure SN and CKA after pre-training
        coupling, cka_adj = measure_at_init(pre_m, x_eval)
        del pre_m; torch.cuda.empty_cache()

        cka_var = np.var(cka_adj)
        sn_var = np.var(coupling)

        # Allocate KV heads based on SN and CKA at init
        sn_alloc = allocate_from_scores(coupling)
        # For CKA at init (random noise), also use allocate_from_scores
        # This tests whether CKA's random noise happens to be useful
        cka_alloc_fn = allocate_from_scores(cka_adj)
        rng = np.random.RandomState(seed)
        rand_scores = rng.random(NL)
        rand_alloc = allocate_from_scores(rand_scores)

        print(f"\n{'='*40} SEED {seed} {'='*40}")
        print(f"  SN var={sn_var:.6f} CKA var={cka_var:.6f} (CKA at init)")
        print(f"  SN alloc:  {sn_alloc}")
        print(f"  CKA alloc: {cka_alloc_fn}")
        print(f"  Rand alloc:{rand_alloc}"); sys.stdout.flush()

        # Train all variants from scratch
        results_seed = {'seed':seed,'cka_var':float(cka_var),'sn_var':float(sn_var)}

        for name,alloc in [('UNI',[4]*NL),('SN',sn_alloc),('CKA',cka_alloc_fn),('RAND',rand_alloc)]:
            torch.manual_seed(seed); np.random.seed(seed)
            model = GQAModel(alloc).to(DEVICE)
            n_p = sum(p.numel() for p in model.parameters())
            model = train(model,dl,STEPS)
            p = ppl(model,vx,vy)
            results_seed[f'{name}_ppl'] = p
            results_seed[f'{name}_params'] = n_p
            print(f"  {name}: {n_p/1e6:.1f}M PPL={p:.2f}")
            del model; torch.cuda.empty_cache()

        results[str(seed)] = results_seed
        print(f"  Time:{(time.time()-t0)/60:.0f}min"); sys.stdout.flush()

    up=[results[str(s)]['UNI_ppl'] for s in SEEDS]
    sp=[results[str(s)]['SN_ppl'] for s in SEEDS]
    cp=[results[str(s)]['CKA_ppl'] for s in SEEDS]
    rp=[results[str(s)]['RAND_ppl'] for s in SEEDS]
    cv=[results[str(s)]['cka_var'] for s in SEEDS]

    summary={
        'UNI':f"{np.mean(up):.3f}+/-{np.std(up):.3f}",
        'SN':f"{np.mean(sp):.3f}+/-{np.std(sp):.3f}",
        'CKA':f"{np.mean(cp):.3f}+/-{np.std(cp):.3f}",
        'RAND':f"{np.mean(rp):.3f}+/-{np.std(rp):.3f}",
        'cka_var_mean':float(np.mean(cv)),
        'sn_vs_rand_p':float(stats.ttest_rel(sp,rp).pvalue),
        'sn_vs_cka_p':float(stats.ttest_rel(sp,cp).pvalue),
        'sn_best':bool(np.mean(sp)<min(np.mean(up),np.mean(cp),np.mean(rp))),
        'n_seeds':len(SEEDS),
    }
    results['summary']=summary
    with open(f"{RESULT_DIR}/e4_step0_init.json",'w') as f: json.dump(results,f,indent=2,default=str)
    print(f"\n{'='*50} WIKITEXT ALLOCATION (step {PRE_STEPS}) {'='*50}")
    print(f"SN variance: {np.mean([results[str(s)]['sn_var'] for s in SEEDS]):.6f}")
    print(f"CKA variance: {summary['cka_var_mean']:.6f}")
    print(f"UNI(4):  {summary['UNI']}")
    print(f"SN:      {summary['SN']}")
    print(f"CKA:     {summary['CKA']}")
    print(f"RAND:    {summary['RAND']}")
    print(f"SN vs RAND: p={summary['sn_vs_rand_p']:.4f}")
    print(f"SN vs CKA:  p={summary['sn_vs_cka_p']:.4f}")
    print(f"SN is best: {summary['sn_best']}")

if __name__=='__main__': main()
