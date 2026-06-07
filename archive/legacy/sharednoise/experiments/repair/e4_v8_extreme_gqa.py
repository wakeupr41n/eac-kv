"""E4 v8: Extreme GQA 12:1 (nh=24, n_kv=2). WikiText real data.
Where GQA IS the bottleneck. KV expand 2→6. SN vs CKA vs Random.
"""
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np, json, os, sys, copy, time
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer
from scipy import stats

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
DEVICE = torch.device("cuda")
RESULT_DIR = "/root/results"; os.makedirs(RESULT_DIR, exist_ok=True)

# Extreme GQA: 24 query heads, 2 KV heads → 12:1 sharing
DM, NH, N_KV, NL = 768, 24, 2, 12
NEW_N_KV = 6  # expand 2→6: 12:1→4:1
K, SIGMA = 3, 0.05
STEPS_EARLY = 300; STEPS_AFTER = 1200
SEEDS = [42, 123, 456]; BATCH = 12; SEQ = 128

print(f"GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB)")
print(f"GQA {NH}:{N_KV} (12:1) expand→{NH}:{NEW_N_KV} (4:1)")
print(f"d={DM} nl={NL} batch={BATCH} seq={SEQ} steps={STEPS_EARLY}+{STEPS_AFTER}")
sys.stdout.flush()

# ── Data ──────────────────────────────────────────────────
class WikiTextData(Dataset):
    def __init__(self):
        t0=time.time()
        tok = AutoTokenizer.from_pretrained("openai-community/gpt2")
        tok.pad_token = tok.eos_token
        self.vocab = tok.vocab_size
        with open("/root/rivermind-data/wikitext/train.txt") as f:
            text = f.read()[:3000000]
        tokens = tok.encode(text)[:SEQ * 3000]
        self.data = np.array(tokens, dtype=np.int64)
        self.seq_len = SEQ
        self.n_samples = min(3000, len(self.data) // SEQ)
        print(f"  Data: {self.n_samples}samples x{SEQ} vocab={self.vocab} ({time.time()-t0:.1f}s)")
        sys.stdout.flush()
    def __len__(self): return self.n_samples
    def __getitem__(self, i):
        s = i * self.seq_len
        return (torch.tensor(self.data[s:s+self.seq_len-1], dtype=torch.long),
                torch.tensor(self.data[s+1:s+self.seq_len], dtype=torch.long))

# ── Model ──────────────────────────────────────────────────
class GQABlock(nn.Module):
    def __init__(self, dm, nh, n_kv):
        super().__init__()
        assert nh % n_kv == 0
        self.dm,self.nh,self.n_kv,self.hd = dm,nh,n_kv,dm//nh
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
    def __init__(self,dm,nh,n_kv_list,vocab):
        super().__init__()
        self.dm,self.nh,self.nl=dm,nh,len(n_kv_list)
        self.embed=nn.Embedding(vocab,dm); self.pos=nn.Embedding(512,dm)
        self.blocks=nn.ModuleList([GQABlock(dm,nh,n_kv) for n_kv in n_kv_list])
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

# ── Train ──────────────────────────────────────────────────
def train(m,dl,steps,lr=3e-4):
    m.train(); opt=torch.optim.AdamW(m.parameters(),lr=lr); s=0
    while s<steps:
        for x,y in dl:
            if s>=steps: break
            x,y=x.to(DEVICE),y.to(DEVICE)
            loss=F.cross_entropy(m(x).reshape(-1,m(x).shape[-1]),y.reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step(); s+=1
            if s%200==0: print(f"  step{s}/{steps} loss={loss.item():.3f} gpu={torch.cuda.memory_allocated()/1e9:.1f}GB"); sys.stdout.flush()
    return m

@torch.no_grad()
def ppl(m,dl,nb=15):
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
        hc=m.get_hs(x); g=torch.Generator(device=DEVICE).manual_seed(l*1000)
        blk.W_k.weight.data.add_(torch.randn_like(ko,generator=g)*SIGMA)
        blk.W_v.weight.data.add_(torch.randn_like(vo,generator=g)*SIGMA)
        hp=m.get_hs(x)
        coupling[l]=float((1-F.cosine_similarity(hc[:,l+1],hp[:,l+1],dim=-1)).mean().cpu())
        blk.W_k.weight.data.copy_(ko); blk.W_v.weight.data.copy_(vo)
    return coupling

# ── Expand ─────────────────────────────────────────────────
def expand(m,layers):
    nkv_list=[NEW_N_KV if l in layers else m.blocks[l].n_kv for l in range(NL)]
    nm=GQAModel(DM,NH,nkv_list,vocab=m.embed.weight.shape[0]).to(DEVICE)
    old_s=m.state_dict(); new_s=nm.state_dict()
    for name,param in new_s.items():
        if name not in old_s: continue
        op=old_s[name]
        if param.shape==op.shape:
            param.data.copy_(op.data)
        elif 'W_k' in name or 'W_v' in name:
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
                        if r>0:
                            param.data[(i*ratio+r)*hd:(i*ratio+r+1)*hd,:]+=torch.randn_like(oslice)*0.01*oslice.std()
            else:
                fo=op.data.reshape(-1); fn_=param.data.reshape(-1)
                mn=min(fo.shape[0],fn_.shape[0]); fn_[:mn]=fo[:mn]
        else:
            fo=op.data.reshape(-1); fn_=param.data.reshape(-1)
            mn=min(fo.shape[0],fn_.shape[0]); fn_[:mn]=fo[:mn]
    return nm

# ── Main ───────────────────────────────────────────────────
def main():
    print("Loading WikiText..."); sys.stdout.flush()
    ds=WikiTextData()
    dl=DataLoader(ds,batch_size=BATCH,shuffle=True)
    results={}

    for seed in SEEDS:
        t0=time.time()
        print(f"\n{'='*55} SEED {seed} {'='*55}"); sys.stdout.flush()
        torch.manual_seed(seed); np.random.seed(seed)

        print(f"Pre-training GQA {NH}:{N_KV} (12:1)...")
        m=GQAModel(DM,NH,[N_KV]*NL,vocab=ds.vocab).to(DEVICE)
        n=sum(p.numel() for p in m.parameters())
        print(f"  {n/1e6:.1f}M params"); sys.stdout.flush()
        m=train(m,dl,STEPS_EARLY)
        p_early=ppl(m,dl)
        print(f"  PPL@{STEPS_EARLY}: {p_early:.1f}"); sys.stdout.flush()

        print("SN+CKA..."); sys.stdout.flush()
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

        print("Base(GQA 12:1)..."); sys.stdout.flush()
        bm=copy.deepcopy(m); bm=train(bm,dl,STEPS_AFTER)
        bp=ppl(bm,dl); del bm; torch.cuda.empty_cache()

        print(f"SN expand 2→6 in {sorted(sn_top)}..."); sys.stdout.flush()
        sm=expand(m,sn_top); sm=train(sm,dl,STEPS_AFTER)
        n_sn=sum(p.numel() for p in sm.parameters())
        sp=ppl(sm,dl); del sm; torch.cuda.empty_cache()

        print(f"CKA expand in {sorted(cka_top)}..."); sys.stdout.flush()
        cm=expand(m,cka_top); cm=train(cm,dl,STEPS_AFTER)
        cp=ppl(cm,dl); del cm; torch.cuda.empty_cache()

        print(f"Rand expand in {sorted(rand_top)}..."); sys.stdout.flush()
        rm=expand(m,rand_top); rm=train(rm,dl,STEPS_AFTER)
        rp=ppl(rm,dl); del rm; torch.cuda.empty_cache()

        r={'seed':seed,'base':bp,'sn':sp,'cka':cp,'rand':rp,
           'sn_d':bp-sp,'cka_d':bp-cp,'rand_d':bp-rp,
           'sn_l':sorted(sn_top),'cka_l':sorted(cka_top),'rand_l':sorted(rand_top),
           'n_params':n_sn}
        results[str(seed)]=r
        print(f"\n  Base(12:1):{bp:.2f} SN(exp 4:1):{sp:.2f}(+{r['sn_d']:.2f})")
        print(f"  CKA:{cp:.2f}(+{r['cka_d']:.2f}) Rand:{rp:.2f}(+{r['rand_d']:.2f})")
        print(f"  Time:{(time.time()-t0)/60:.0f}min"); sys.stdout.flush()

    sd=[results[str(s)]['sn_d'] for s in SEEDS]
    cd=[results[str(s)]['cka_d'] for s in SEEDS]
    rd=[results[str(s)]['rand_d'] for s in SEEDS]
    tsr=stats.ttest_rel(sd,rd); tsc=stats.ttest_rel(sd,cd)
    cohens_d_sr=(np.mean(sd)-np.mean(rd))/max(np.std(sd,ddof=1),1e-8)
    summary={
        'sn':f"{np.mean(sd):.4f}+/-{np.std(sd):.4f}",
        'cka':f"{np.mean(cd):.4f}+/-{np.std(cd):.4f}",
        'rand':f"{np.mean(rd):.4f}+/-{np.std(rd):.4f}",
        'sn_vs_rand_p':float(tsr.pvalue),'sn_vs_cka_p':float(tsc.pvalue),
        'cohens_d_sr':float(cohens_d_sr),
        'sn_better_rand':bool(np.mean(sd)>np.mean(rd))
    }
    results['summary']=summary
    with open(f"{RESULT_DIR}/e4_v8_extreme_gqa.json",'w') as f: json.dump(results,f,indent=2)
    print(f"\n{'='*55} SUMMARY {'='*55}")
    print(f"PPL improvement over GQA 12:1 baseline:")
    print(f"  SN:   {summary['sn']}  (identifies most constrained layers)")
    print(f"  CKA:  {summary['cka']}")
    print(f"  Rand: {summary['rand']}")
    print(f"  SN vs Rand: p={summary['sn_vs_rand_p']:.4f} d={summary['cohens_d_sr']:.2f}")
    print(f"  SN better than Random: {summary['sn_better_rand']}")

if __name__=='__main__': main()
