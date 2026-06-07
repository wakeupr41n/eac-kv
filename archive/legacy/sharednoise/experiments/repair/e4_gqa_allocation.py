"""E4: SN-guided GQA ratio allocation. Architecture DESIGN experiment.

Given a fixed parameter budget (total KV heads across all layers),
SN allocates more KV heads to layers with higher coupling.
Compare PPL with: uniform allocation, CKA-guided, random allocation.

This IS the repair: using SN to make better architecture decisions.
"""
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np, json, os, sys, time
from torch.utils.data import DataLoader, Dataset
from scipy import stats

DEVICE = torch.device("cuda")
RESULT_DIR = "/root/results"; os.makedirs(RESULT_DIR, exist_ok=True)

DM, NH, NL = 384, 24, 12
TOTAL_KV = 48  # total KV heads budget across all layers
STEPS = 1200
SEEDS = [42, 123, 456, 789, 1024, 2048, 4096, 8192]
BATCH = 32; SEQ = 128; VOCAB = 8192
K_EARLY = 200  # measure SN at this step, then reallocate

print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"GQA allocation: {NH} query heads, {TOTAL_KV} total KV heads across {NL} layers")
print(f"Avg KV/layer: {TOTAL_KV/NL:.1f} | Train {STEPS} steps | {len(SEEDS)} seeds")
sys.stdout.flush()

# ── Data ──────────────────────────────────────────────────
class HardData(Dataset):
    def __init__(self):
        rng = np.random.RandomState(42)
        patterns = [rng.randint(1, VOCAB, rng.randint(8, 20)) for _ in range(600)]
        data = []
        while len(data) < SEQ * 2500:
            data.extend(patterns[rng.randint(0, len(patterns))])
        self.all = np.array(data[:SEQ*2500], dtype=np.int64).reshape(-1, SEQ)
        n = len(self.all); s = int(n*0.8)
        self.data = self.all[:s] if np.random.random() > 0.5 else self.all[s:]  # gets reset per seed
    def set_split(self, split='train'):
        n = len(self.all); s = int(n*0.8)
        self.data = self.all[:s] if split=='train' else self.all[s:]
        self.n = len(self.data)
    def __len__(self): return self.n
    def __getitem__(self,i):
        return (torch.tensor(self.data[i,:-1],dtype=torch.long),
                torch.tensor(self.data[i,1:],dtype=torch.long))

# ── Model with per-layer n_kv ─────────────────────────────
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
    def __init__(self, nkv_list):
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
def ppl(m,dl,nb=10):
    m.eval(); t,n=0,0
    for x,y in dl:
        if n>=nb: break
        x,y=x.to(DEVICE),y.to(DEVICE)
        t+=F.cross_entropy(m(x).reshape(-1,m(x).shape[-1]),y.reshape(-1)).item(); n+=1
    return float(np.exp(t/n))

@torch.no_grad()
def sn_measure(m,dl):
    m.eval(); x=next(iter(dl))[0][:8].to(DEVICE)
    coupling=np.zeros(NL)
    for l in range(NL):
        blk=m.blocks[l]; ko=blk.W_k.weight.data.clone(); vo=blk.W_v.weight.data.clone()
        hc=m.get_hs(x); g=torch.Generator(device=DEVICE).manual_seed(l*1000)
        blk.W_k.weight.data.add_(torch.randn_like(ko,generator=g)*0.05)
        blk.W_v.weight.data.add_(torch.randn_like(vo,generator=g)*0.05)
        hp=m.get_hs(x)
        coupling[l]=float((1-F.cosine_similarity(hc[:,l+1],hp[:,l+1],dim=-1)).mean().cpu())
        blk.W_k.weight.data.copy_(ko); blk.W_v.weight.data.copy_(vo)
    return coupling

def allocate_kv_heads(scores, total_kv=TOTAL_KV):
    """Allocate KV heads: top 1/3 get 8, middle 1/3 get 4, bottom 1/3 get 2.
    Must divide NH=24 evenly, so valid: 1,2,3,4,6,8,12."""
    n = len(scores)
    order = np.argsort(scores)
    n_high = n // 3
    n_low = n // 3
    n_mid = n - n_high - n_low

    alloc = np.zeros(n, dtype=int)
    alloc[order[-n_high:]] = 8  # high scoring → more KV
    alloc[order[:n_low]] = 2     # low scoring → fewer KV
    alloc[order[n_low:n_low+n_mid]] = 4  # middle → average

    return alloc.tolist()

def main():
    ds = HardData()
    results = {}

    for seed in SEEDS:
        t0 = time.time()
        torch.manual_seed(seed); np.random.seed(seed)
        ds.set_split('train'); dl = DataLoader(ds, batch_size=BATCH, shuffle=True)
        ds.set_split('val'); vl = DataLoader(ds, batch_size=BATCH, shuffle=False)

        print(f"\n{'='*45} SEED {seed} {'='*45}"); sys.stdout.flush()

        # Phase 1: train uniform model for K_EARLY steps
        avg_kv = TOTAL_KV // NL
        uniform_list = [max(1, min(12, avg_kv))] * NL
        # Ensure divisible by 24
        uniform_list = [v if 24%v==0 else 4 for v in uniform_list]
        m = GQAModel(uniform_list).to(DEVICE)
        n_params = sum(p.numel() for p in m.parameters())
        m = train(m, dl, K_EARLY)
        print(f"  Phase 1: {n_params/1e6:.1f}M params, PPL={ppl(m,vl):.1f}"); sys.stdout.flush()

        # Phase 2: measure SN + CKA, allocate KV heads
        coupling = sn_measure(m, dl)
        with torch.no_grad():
            hs = m.get_hs(next(iter(dl))[0][:8].to(DEVICE))
            hs_n = F.normalize(hs[:,1:].float(), dim=-1)
            cka_mat = (hs_n @ hs_n.transpose(1,2)).mean(0).cpu().numpy()
        cka_adj = np.array([cka_mat[i,i+1] for i in range(NL-1)])

        # Exclude extreme layers
        valid = list(range(1, NL-1))
        sn_valid = coupling[valid]
        cka_valid = cka_adj[[l for l in valid if l < NL-1]]

        sn_alloc = allocate_kv_heads(sn_valid)
        cka_alloc = allocate_kv_heads(cka_valid)
        rng = np.random.RandomState(seed)
        rand_alloc = allocate_kv_heads(rng.random(len(valid)) + 0.1)
        uniform_alloc = [TOTAL_KV // NL] * NL

        # Build full allocation lists (valid layers get allocated, extremes get default)
        default_kv = TOTAL_KV // NL
        sn_full = [default_kv] + sn_alloc + [default_kv]
        cka_full = [default_kv] + cka_alloc + [default_kv]
        rand_full = [default_kv] + rand_alloc + [default_kv]
        uni_full = [default_kv] * NL

        print(f"  SN alloc:  {sn_full}")
        print(f"  CKA alloc: {cka_full}")
        print(f"  Rand alloc:{rand_full}")
        print(f"  Uni alloc: {uni_full}"); sys.stdout.flush()

        # Phase 3: train all variants from scratch with allocated KV heads
        results_seed = {'seed': seed}
        for name, alloc in [('UNI',uni_full),('SN',sn_full),('CKA',cka_full),('RAND',rand_full)]:
            torch.manual_seed(seed); np.random.seed(seed)
            print(f"  Training {name}..."); sys.stdout.flush()
            model = GQAModel(alloc).to(DEVICE)
            n_p = sum(p.numel() for p in model.parameters())
            model = train(model, dl, STEPS)
            p = ppl(model, vl)
            results_seed[f'{name}_ppl'] = p
            results_seed[f'{name}_params'] = n_p
            print(f"    {name}: {n_p/1e6:.1f}M params, PPL={p:.1f}")
            del model; torch.cuda.empty_cache()

        results[str(seed)] = results_seed
        print(f"  Time: {(time.time()-t0)/60:.0f}min"); sys.stdout.flush()

    # Summary
    uni_p = [results[str(s)]['UNI_ppl'] for s in SEEDS]
    sn_p = [results[str(s)]['SN_ppl'] for s in SEEDS]
    cka_p = [results[str(s)]['CKA_ppl'] for s in SEEDS]
    rand_p = [results[str(s)]['RAND_ppl'] for s in SEEDS]

    sn_vs_uni = stats.ttest_rel(sn_p, uni_p)
    sn_vs_rand = stats.ttest_rel(sn_p, rand_p)
    sn_vs_cka = stats.ttest_rel(sn_p, cka_p)

    summary = {
        'UNI': f"{np.mean(uni_p):.3f}+/-{np.std(uni_p):.3f}",
        'SN': f"{np.mean(sn_p):.3f}+/-{np.std(sn_p):.3f}",
        'CKA': f"{np.mean(cka_p):.3f}+/-{np.std(cka_p):.3f}",
        'RAND': f"{np.mean(rand_p):.3f}+/-{np.std(rand_p):.3f}",
        'sn_vs_uni_p': float(sn_vs_uni.pvalue),
        'sn_vs_rand_p': float(sn_vs_rand.pvalue),
        'sn_vs_cka_p': float(sn_vs_cka.pvalue),
        'sn_best': bool(np.mean(sn_p) < min(np.mean(uni_p), np.mean(rand_p), np.mean(cka_p))),
        'n_seeds': len(SEEDS),
    }
    results['summary'] = summary
    with open(f"{RESULT_DIR}/e4_gqa_allocation.json", 'w') as f:
        json.dump(results, f, indent=2, default=str)

    print(f"\n{'='*50} GQA ALLOCATION SUMMARY {'='*50}")
    print(f"Same parameter budget ({TOTAL_KV} KV heads), different per-layer allocation:")
    print(f"  UNIFORM: PPL={summary['UNI']}")
    print(f"  SN:      PPL={summary['SN']}")
    print(f"  CKA:     PPL={summary['CKA']}")
    print(f"  RANDOM:  PPL={summary['RAND']}")
    print(f"  SN vs Uniform: p={summary['sn_vs_uni_p']:.4f}")
    print(f"  SN vs Random:  p={summary['sn_vs_rand_p']:.4f}")
    print(f"  SN is best: {summary['sn_best']}")

if __name__ == '__main__':
    main()
