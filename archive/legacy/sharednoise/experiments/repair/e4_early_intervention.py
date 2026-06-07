"""E4: Early-stage KV expansion intervention. Tests the core repair claim:
At step 250, SN identifies layers where KV expansion helps most.
Prediction: SN-guided expansion > CKA-guided ≈ Random at early training.
"""
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np, json, os, sys, copy, time
from torch.utils.data import DataLoader, Dataset
from scipy import stats

DEVICE = torch.device("cuda")
RESULT_DIR = "/root/results"; os.makedirs(RESULT_DIR, exist_ok=True)

# GQA 12:1: nh=24, n_kv=2 → expand to n_kv=6. Extreme sharing = big repair potential.
DM, NH, N_KV, NL = 512, 24, 2, 12
NEW_N_KV = 6; K = 3; SIGMA = 0.05
STEPS_EARLY = 50; STEPS_AFTER = 2000
SEEDS = [42, 123, 456, 789, 1024]; BATCH = 16; SEQ = 128

print(f"GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB)")
print(f"GQA {NH}:{N_KV}→{NEW_N_KV} | d={DM} | nl={NL} | {STEPS_EARLY}+{STEPS_AFTER} steps")
print(f"Batch={BATCH} Seq={SEQ} | Early intervention at step {STEPS_EARLY}")
sys.stdout.flush()

# ── WikiText Data (pre-computed GPT-2 tokens) ───────────
DATA_PATH = "/root/rivermind-data/wikitext_tokens_gpt2.npy"
data_arr = np.load(DATA_PATH)
VOCAB = 50257
n_total = len(data_arr) // SEQ

class WikiData(Dataset):
    def __init__(self, split='train'):
        n = min(1800, n_total)
        split_idx = int(n * 0.8)
        if split == 'train':
            self.data = data_arr[:split_idx * SEQ].reshape(-1, SEQ)
        else:
            self.data = data_arr[split_idx * SEQ:n * SEQ].reshape(-1, SEQ)
        self.n = len(self.data)
    def __len__(self): return self.n
    def __getitem__(self, i):
        x = torch.tensor(self.data[i, :-1], dtype=torch.long)
        y = torch.tensor(self.data[i, 1:], dtype=torch.long)
        return x, y

# ── Model ──────────────────────────────────────────────────
class GQABlock(nn.Module):
    def __init__(self, dm, nh, n_kv):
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
    def __init__(self, n_kv_list, vocab=VOCAB):
        super().__init__()
        self.dm,self.nh,self.nl=DM,NH,len(n_kv_list)
        self.embed=nn.Embedding(vocab,DM); self.pos=nn.Embedding(512,DM)
        self.blocks=nn.ModuleList([GQABlock(DM,NH,n_kv) for n_kv in n_kv_list])
        self.ln_f=nn.LayerNorm(DM); self.head=nn.Linear(DM,vocab)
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

# ── Training ──────────────────────────────────────────────
def train(m,dl,steps,lr=3e-4):
    m.train(); opt=torch.optim.AdamW(m.parameters(),lr=lr); s=0
    while s<steps:
        for x,y in dl:
            if s>=steps: break
            x,y=x.to(DEVICE),y.to(DEVICE)
            logits=m(x)
            loss=F.cross_entropy(logits.reshape(-1,logits.shape[-1]),y.reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step(); s+=1
    return m

@torch.no_grad()
def ppl(m,dl,nb=12):
    m.eval(); t,n=0,0
    for x,y in dl:
        if n>=nb: break
        x,y=x.to(DEVICE),y.to(DEVICE)
        t+=F.cross_entropy(m(x).reshape(-1,m(x).shape[-1]),y.reshape(-1)).item(); n+=1
    return float(np.exp(t/n))

# ── SN ─────────────────────────────────────────────────────
@torch.no_grad()
def sn_measure(m,dl):
    m.eval(); nl=m.nl; x=next(iter(dl))[0][:8].to(DEVICE)
    coupling=np.zeros(nl)
    for l in range(nl):
        blk=m.blocks[l]; ko=blk.W_k.weight.data.clone(); vo=blk.W_v.weight.data.clone()
        hc=m.get_hs(x)
        g=torch.Generator(device=DEVICE).manual_seed(l*1000)
        blk.W_k.weight.data.add_(torch.randn_like(ko,generator=g)*SIGMA)
        blk.W_v.weight.data.add_(torch.randn_like(vo,generator=g)*SIGMA)
        hp=m.get_hs(x)
        coupling[l]=float((1-F.cosine_similarity(hc[:,l+1],hp[:,l+1],dim=-1)).mean().cpu())
        blk.W_k.weight.data.copy_(ko); blk.W_v.weight.data.copy_(vo)
    return coupling

# ── KV Expand ──────────────────────────────────────────────
def expand(m,layers):
    nkv_list=[NEW_N_KV if l in layers else m.blocks[l].n_kv for l in range(NL)]
    nm=GQAModel(nkv_list,vocab=m.embed.weight.shape[0]).to(DEVICE)
    old_s=m.state_dict(); new_s=nm.state_dict()
    for name,param in new_s.items():
        if name not in old_s: continue
        op=old_s[name]
        if param.shape==op.shape:
            param.data.copy_(op.data)
        elif 'W_k' in name or 'W_v' in name:
            # Determine layer index
            parts=name.split('.'); li=None
            for i,p in enumerate(parts):
                if p=='blocks' and i+1<len(parts):
                    try: li=int(parts[i+1]); break
                    except: pass
            if li is not None and li in layers:
                old_kv=m.blocks[li].n_kv; ratio=NEW_N_KV//old_kv; hd=DM//NH
                for i in range(old_kv):
                    oslice=op.data[i*hd:(i+1)*hd,:].clone()
                    for r in range(ratio):
                        param.data[(i*ratio+r)*hd:(i*ratio+r+1)*hd,:]=oslice
                        if r>0: param.data[(i*ratio+r)*hd:(i*ratio+r+1)*hd,:]+=torch.randn_like(oslice)*0.01*oslice.std()
            else:
                fo=op.data.reshape(-1); fn_=param.data.reshape(-1)
                mn=min(fo.shape[0],fn_.shape[0]); fn_[:mn]=fo[:mn]
        else:
            fo=op.data.reshape(-1); fn_=param.data.reshape(-1)
            mn=min(fo.shape[0],fn_.shape[0]); fn_[:mn]=fo[:mn]
    return nm

# ── Main ───────────────────────────────────────────────────
def main():
    ds_train=WikiData('train'); ds_val=WikiData('val')
    print(f"Data: {ds_train.n}train + {ds_val.n}val x{SEQ} vocab={VOCAB}")
    sys.stdout.flush()
    results={}

    for seed in SEEDS:
        t0=time.time()
        torch.manual_seed(seed); np.random.seed(seed)
        dl=DataLoader(ds_train,batch_size=BATCH,shuffle=True)
        vl=DataLoader(ds_val,batch_size=BATCH,shuffle=False)
        print(f"\n{'='*50} SEED {seed} {'='*50}"); sys.stdout.flush()

        # Init and pre-train
        print("Pre-training GQA 4:1 for 250 steps..."); sys.stdout.flush()
        m=GQAModel([N_KV]*NL,vocab=VOCAB).to(DEVICE)
        n=sum(p.numel() for p in m.parameters())
        print(f"  {n/1e6:.1f}M params, GPU={torch.cuda.memory_allocated()/1e9:.1f}GB"); sys.stdout.flush()
        m=train(m,dl,STEPS_EARLY)
        p_early=ppl(m,dl)
        p_early_val=ppl(m,vl)
        print(f"  Train PPL@{STEPS_EARLY}: {p_early:.1f}, Val PPL: {p_early_val:.1f}"); sys.stdout.flush()

        # SN + CKA at step 250
        print("SN+CKA at step 250..."); sys.stdout.flush()
        coupling=sn_measure(m,dl)
        with torch.no_grad():
            hs=m.get_hs(next(iter(dl))[0][:8].to(DEVICE))
            hs_n=F.normalize(hs[:,1:].float(),dim=-1)
            cka_mat=(hs_n@hs_n.transpose(1,2)).mean(0).cpu().numpy()
        cka_adj=np.array([cka_mat[i,i+1] for i in range(NL-1)])

        sn_top=np.argsort(coupling)[-K:].tolist()
        cka_top=np.argsort(cka_adj)[-K:].tolist()
        rand_top=np.random.RandomState(seed).choice(NL,K,replace=False).tolist()

        print(f"  SN:{sorted(sn_top)} CKA:{sorted(cka_top)} Rand:{sorted(rand_top)}"); sys.stdout.flush()

        # Continue training all variants
        print("Baseline (GQA 4:1, no change)..."); sys.stdout.flush()
        bm=copy.deepcopy(m); bm=train(bm,dl,STEPS_AFTER); bp=ppl(bm,vl)
        del bm; torch.cuda.empty_cache()

        print(f"SN expand in {sorted(sn_top)}..."); sys.stdout.flush()
        sm=expand(m,sn_top); sm=train(sm,dl,STEPS_AFTER); sp=ppl(sm,vl)
        del sm; torch.cuda.empty_cache()

        print(f"CKA expand in {sorted(cka_top)}..."); sys.stdout.flush()
        cm=expand(m,cka_top); cm=train(cm,dl,STEPS_AFTER); cp=ppl(cm,vl)
        del cm; torch.cuda.empty_cache()

        print(f"Rand expand in {sorted(rand_top)}..."); sys.stdout.flush()
        rm=expand(m,rand_top); rm=train(rm,dl,STEPS_AFTER); rp=ppl(rm,vl)
        del rm; torch.cuda.empty_cache()

        r={'seed':seed,'base':bp,'sn':sp,'cka':cp,'rand':rp,
           'sn_d':bp-sp,'cka_d':bp-cp,'rand_d':bp-rp,
           'sn_l':sorted(sn_top),'cka_l':sorted(cka_top),'rand_l':sorted(rand_top),
           'early_ppl':p_early}
        results[str(seed)]=r
        print(f"  Base(GQA4:1):{bp:.1f} SN(exp):{sp:.1f}(Δ{r['sn_d']:+.1f}) CKA:{cp:.1f}(Δ{r['cka_d']:+.1f}) Rand:{rp:.1f}(Δ{r['rand_d']:+.1f})")
        print(f"  Time:{(time.time()-t0)/60:.0f}min"); sys.stdout.flush()

    sd=[results[str(s)]['sn_d'] for s in SEEDS]
    cd=[results[str(s)]['cka_d'] for s in SEEDS]
    rd=[results[str(s)]['rand_d'] for s in SEEDS]
    tsr=stats.ttest_rel(sd,rd); tsc=stats.ttest_rel(sd,cd)
    cohens_d=(np.mean(sd)-np.mean(rd))/max(np.std(rd,ddof=1),1e-8)
    summary={
        'sn':f"{np.mean(sd):.3f}+/-{np.std(sd):.3f}",
        'cka':f"{np.mean(cd):.3f}+/-{np.std(cd):.3f}",
        'rand':f"{np.mean(rd):.3f}+/-{np.std(rd):.3f}",
        'sn_vs_rand_p':float(tsr.pvalue),'sn_vs_cka_p':float(tsc.pvalue),
        'cohens_d':float(cohens_d),'sn_better':bool(np.mean(sd)>np.mean(rd))
    }
    results['summary']=summary
    with open(f"{RESULT_DIR}/e4_early_intervention.json",'w') as f: json.dump(results,f,indent=2)
    print(f"\n{'='*50} SUMMARY {'='*50}")
    print(f"PPL improvement over GQA 4:1 baseline:")
    print(f"  SN:   {summary['sn']}")
    print(f"  CKA:  {summary['cka']}")
    print(f"  Rand: {summary['rand']}")
    print(f"  SN vs Rand: p={summary['sn_vs_rand_p']:.4f} d={summary['cohens_d']:.2f}")
    print(f"  SN better than Random: {summary['sn_better']}")

if __name__=='__main__': main()
