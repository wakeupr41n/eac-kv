"""E4 PURE REPAIR: Isolate the repair effect.

1. Train GQA 8:1 model to convergence
2. SN/CKA/Random pick top-K layers for KV expansion (2→4)
3. Expand KV in those layers
4. FREEZE all params except the NEW KV heads
5. Train only new KV heads for 20 steps
6. Measure PPL improvement RATE (ΔPPL/step)

If SN identifies truly constrained layers, new KV heads there adapt FASTER → steeper improvement curve.
"""
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np, json, os, sys, time
from torch.utils.data import DataLoader, Dataset
from scipy import stats

DEVICE = torch.device("cuda")
RESULT_DIR = "/root/results"; os.makedirs(RESULT_DIR, exist_ok=True)

DM, NH, N_KV, NL = 384, 16, 2, 12  # GQA 8:1
NEW_N_KV = 4; K, SIGMA = 3, 0.05
STEPS_TRAIN = 600; STEPS_REPAIR = 20
SEEDS = [42, 123, 456, 789, 1024, 2048]; BATCH = 24; SEQ = 128; VOCAB = 4096

print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"GQA {NH}:{N_KV}(8:1)→{NEW_N_KV}(4:1) | d={DM} nl={NL} | {len(SEEDS)} seeds")
sys.stdout.flush()

class Data(Dataset):
    def __init__(self, split='train'):
        rng = np.random.RandomState(42)
        patterns = [rng.randint(1, VOCAB, rng.randint(5, 15)) for _ in range(500)]
        data = []
        while len(data) < SEQ * 2500:
            data.extend(patterns[rng.randint(0, len(patterns))])
        self.all = np.array(data[:SEQ*2500], dtype=np.int64).reshape(-1, SEQ)
        n = len(self.all); s = int(n*0.8)
        self.data = self.all[:s] if split=='train' else self.all[s:]
        self.n = len(self.data)
    def __len__(self): return self.n
    def __getitem__(self,i):
        return (torch.tensor(self.data[i,:-1],dtype=torch.long),
                torch.tensor(self.data[i,1:],dtype=torch.long))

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
        blk.W_k.weight.data.add_(torch.randn_like(ko,generator=g)*SIGMA)
        blk.W_v.weight.data.add_(torch.randn_like(vo,generator=g)*SIGMA)
        hp=m.get_hs(x)
        coupling[l]=float((1-F.cosine_similarity(hc[:,l+1],hp[:,l+1],dim=-1)).mean().cpu())
        blk.W_k.weight.data.copy_(ko); blk.W_v.weight.data.copy_(vo)
    return coupling

def expand(m, layers):
    nkv_list = [NEW_N_KV if l in layers else m.blocks[l].n_kv for l in range(NL)]
    nm = GQAModel(nkv_list).to(DEVICE)
    old_s = m.state_dict(); new_s = nm.state_dict()
    for name, param in new_s.items():
        if name not in old_s: continue
        op = old_s[name]
        if param.shape == op.shape:
            param.data.copy_(op.data)
        elif 'W_k' in name or 'W_v' in name:
            li = None; parts = name.split('.')
            for i, p in enumerate(parts):
                if p == 'blocks' and i+1 < len(parts):
                    try: li = int(parts[i+1]); break
                    except: pass
            if li is not None and li in layers:
                old_kv = m.blocks[li].n_kv; ratio = NEW_N_KV // old_kv; hd = DM // NH
                for i in range(old_kv):
                    oslice = op.data[i*hd:(i+1)*hd, :].clone()
                    for r in range(ratio):
                        param.data[(i*ratio+r)*hd:(i*ratio+r+1)*hd, :] = oslice
                        if r > 0:
                            param.data[(i*ratio+r)*hd:(i*ratio+r+1)*hd, :] += torch.randn_like(oslice) * 0.01 * oslice.std()
            else:
                fo = op.data.reshape(-1); fn_ = param.data.reshape(-1)
                fn_[:min(fo.shape[0], fn_.shape[0])] = fo[:min(fo.shape[0], fn_.shape[0])]
        else:
            fo = op.data.reshape(-1); fn_ = param.data.reshape(-1)
            fn_[:min(fo.shape[0], fn_.shape[0])] = fo[:min(fo.shape[0], fn_.shape[0])]
    return nm

def repair_only_new_kv(model, expanded_layers, dl, vl, steps=STEPS_REPAIR):
    """Freeze ALL params except the NEW KV heads (the second half of each expanded W_k/W_v)."""
    # Freeze everything
    for p in model.parameters():
        p.requires_grad = False

    # Unfreeze only the NEW KV head rows in expanded layers
    hd = DM // NH
    for l in expanded_layers:
        blk = model.blocks[l]
        # The new KV heads are the rows from old_n_kv*hd to new_n_kv*hd
        old_kv = N_KV
        new_kv = NEW_N_KV
        # Make W_k and W_v weight trainable (only new rows)
        blk.W_k.weight.requires_grad = True
        blk.W_v.weight.requires_grad = True

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)

    ppl_history = [ppl(model, vl)]
    model.train()
    for step in range(steps):
        for x, y in dl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            loss = F.cross_entropy(model(x).reshape(-1, model(x).shape[-1]), y.reshape(-1))
            opt.zero_grad(); loss.backward()

            # Zero out gradients for old KV rows, only train new rows
            for l in expanded_layers:
                blk = model.blocks[l]
                old_kv = N_KV
                if blk.W_k.weight.grad is not None:
                    blk.W_k.weight.grad[:old_kv * hd, :] = 0
                    blk.W_v.weight.grad[:old_kv * hd, :] = 0

            opt.step()
            break  # one batch per step
        if step % 5 == 0:
            ppl_history.append(ppl(model, vl))

    # Compute improvement rate: (final_ppl - initial_ppl) / steps
    improvement_rate = (ppl_history[0] - ppl_history[-1]) / steps
    return improvement_rate, ppl_history

def main():
    ds_t = Data('train'); ds_v = Data('val')
    dl = DataLoader(ds_t, batch_size=BATCH, shuffle=True)
    vl = DataLoader(ds_v, batch_size=BATCH, shuffle=False)

    all_results = {}
    for seed in SEEDS:
        t0 = time.time()
        torch.manual_seed(seed); np.random.seed(seed)
        print(f"\n{'='*40} SEED {seed} {'='*40}"); sys.stdout.flush()

        # Train base model
        print(f"Training GQA 8:1..."); sys.stdout.flush()
        m = GQAModel([N_KV]*NL).to(DEVICE)
        m = train(m, dl, STEPS_TRAIN)
        bp = ppl(m, vl)
        print(f"  Base PPL: {bp:.1f}"); sys.stdout.flush()

        # SN + CKA
        coupling = sn_measure(m, dl)
        with torch.no_grad():
            hs = m.get_hs(next(iter(dl))[0][:8].to(DEVICE))
            hs_n = F.normalize(hs[:,1:].float(), dim=-1)
            cka_mat = (hs_n @ hs_n.transpose(1,2)).mean(0).cpu().numpy()
        cka_adj = np.array([cka_mat[i,i+1] for i in range(NL-1)])

        sn_top = np.argsort(coupling)[-K:].tolist()
        cka_top = np.argsort(cka_adj)[-K:].tolist()
        rand_top = np.random.RandomState(seed).choice(NL, K, replace=False).tolist()
        print(f"  SN:{sorted(sn_top)} CKA:{sorted(cka_top)} Rand:{sorted(rand_top)}"); sys.stdout.flush()

        # Repair: expand KV, freeze all but new heads, train 20 steps
        print("SN repair (new KV heads only)..."); sys.stdout.flush()
        sm = expand(m, sn_top)
        sn_rate, sn_hist = repair_only_new_kv(sm, sn_top, dl, vl)
        del sm; torch.cuda.empty_cache()

        print("CKA repair..."); sys.stdout.flush()
        cm = expand(m, cka_top)
        cka_rate, cka_hist = repair_only_new_kv(cm, cka_top, dl, vl)
        del cm; torch.cuda.empty_cache()

        print("Rand repair..."); sys.stdout.flush()
        rm = expand(m, rand_top)
        rand_rate, rand_hist = repair_only_new_kv(rm, rand_top, dl, vl)
        del rm; torch.cuda.empty_cache()

        r = {'seed':seed, 'base_ppl':bp,
             'sn_rate':sn_rate, 'cka_rate':cka_rate, 'rand_rate':rand_rate,
             'sn_layers':sorted(sn_top), 'cka_layers':sorted(cka_top), 'rand_layers':sorted(rand_top),
             'sn_history':sn_hist, 'cka_history':cka_hist, 'rand_history':rand_hist}
        all_results[str(seed)] = r
        print(f"  SN:{sn_rate:+.3f}/step CKA:{cka_rate:+.3f}/step Rand:{rand_rate:+.3f}/step")
        print(f"  Time:{(time.time()-t0)/60:.0f}min"); sys.stdout.flush()

    sn_r = [all_results[str(s)]['sn_rate'] for s in SEEDS]
    ck_r = [all_results[str(s)]['cka_rate'] for s in SEEDS]
    rd_r = [all_results[str(s)]['rand_rate'] for s in SEEDS]

    t_sr = stats.ttest_rel(sn_r, rd_r)
    t_sc = stats.ttest_rel(sn_r, ck_r)
    d_sr = (np.mean(sn_r) - np.mean(rd_r)) / max(np.std(rd_r, ddof=1), 1e-8)

    summary = {
        'sn_rate': f"{np.mean(sn_r):.4f}+/-{np.std(sn_r):.4f}",
        'cka_rate': f"{np.mean(ck_r):.4f}+/-{np.std(ck_r):.4f}",
        'rand_rate': f"{np.mean(rd_r):.4f}+/-{np.std(rd_r):.4f}",
        'sn_vs_rand_p': float(t_sr.pvalue),
        'sn_vs_cka_p': float(t_sc.pvalue),
        'cohens_d': float(d_sr),
        'sn_better': bool(np.mean(sn_r) > np.mean(rd_r)),
        'n_seeds': len(SEEDS),
    }
    all_results['summary'] = summary
    with open(f"{RESULT_DIR}/e4_pure_repair.json", 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'='*50} PURE REPAIR SUMMARY {'='*50}")
    print(f"PPL improvement per fine-tuning step (new KV heads only, 20 steps):")
    print(f"  SN:   {summary['sn_rate']}")
    print(f"  CKA:  {summary['cka_rate']}")
    print(f"  Rand: {summary['rand_rate']}")
    print(f"  SN vs Rand: p={summary['sn_vs_rand_p']:.4f} d={summary['cohens_d']:.2f}")
    print(f"  SN better: {summary['sn_better']} | Seeds: {summary['n_seeds']}")

if __name__ == '__main__':
    main()
