"""E4 ABLATION PROOF: Does SN's coupling ranking match true KV head importance?

For each layer, reduce KV heads by 1 → measure ΔPPL.
The layers where KV reduction hurts MOST are the most dependent on KV capacity.
If SN's ranking correlates with true importance better than CKA's → SN provides genuine repair guidance.

This is the definitive test: SN identifies layers where KV capacity matters most.
"""
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np, json, os, sys, time
from torch.utils.data import DataLoader, Dataset
from scipy import stats

DEVICE = torch.device("cuda")
RESULT_DIR = "/root/results"; os.makedirs(RESULT_DIR, exist_ok=True)

# GQA 4:1: nh=16, n_kv=4
DM, NH, N_KV, NL = 512, 16, 4, 12
SIGMA = 0.05
STEPS = 800
SEEDS = [42, 123, 456]; BATCH = 16; SEQ = 192; VOCAB = 4096

# Hard enough task with realistic patterns
class PatternData(Dataset):
    def __init__(self, split='train'):
        rng = np.random.RandomState(42)
        patterns = [rng.randint(1, VOCAB, rng.randint(5, 15)) for _ in range(500)]
        data = []
        while len(data) < SEQ * 2500:
            data.extend(patterns[rng.randint(0, len(patterns))])
        self.all_data = np.array(data[:SEQ * 2500], dtype=np.int64)
        n = min(2000, len(self.all_data) // SEQ)
        split_idx = int(n * 0.8)
        if split == 'train':
            idx = slice(0, split_idx)
        else:
            idx = slice(split_idx, n)
        self.data = self.all_data[idx].reshape(-1, SEQ)
        self.n = len(self.data)
    def __len__(self): return self.n
    def __getitem__(self, i):
        return (torch.tensor(self.data[i, :-1], dtype=torch.long),
                torch.tensor(self.data[i, 1:], dtype=torch.long))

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
    def __init__(self, n_kv_list):
        super().__init__()
        self.dm,self.nh,self.nl=DM,NH,len(n_kv_list)
        self.embed=nn.Embedding(VOCAB,DM); self.pos=nn.Embedding(512,DM)
        self.blocks=nn.ModuleList([GQABlock(DM,NH,n_kv) for n_kv in n_kv_list])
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

@torch.no_grad()
def ablate_and_measure(model, vl):
    """For each layer, reduce KV heads by 1, measure ΔPPL. Returns importance per layer."""
    base_ppl_val = ppl(model, vl)
    importance = np.zeros(NL)

    for l in range(NL):
        # Create model with n_kv-1 in layer l
        nkv_list = []
        for i in range(NL):
            if i == l and model.blocks[i].n_kv > 1:
                nkv_list.append(model.blocks[i].n_kv - 1)
            else:
                nkv_list.append(model.blocks[i].n_kv)

        ablated = GQAModel(nkv_list).to(DEVICE)

        # Copy weights
        old_s = model.state_dict(); new_s = ablated.state_dict()
        for name, param in new_s.items():
            if name not in old_s: continue
            op = old_s[name]
            if param.shape == op.shape:
                param.data.copy_(op.data)
            elif 'W_k' in name or 'W_v' in name:
                # KV reduction: copy first (n_kv-1) heads
                li=None; parts=name.split('.')
                for i,p in enumerate(parts):
                    if p=='blocks' and i+1<len(parts):
                        try: li=int(parts[i+1]); break
                        except: pass
                if li == l:
                    old_kv = model.blocks[l].n_kv; new_kv = old_kv - 1; hd = DM//NH
                    for i in range(new_kv):
                        param.data[i*hd:(i+1)*hd,:] = op.data[i*hd:(i+1)*hd,:].clone()
                else:
                    fo=op.data.reshape(-1); fn_=param.data.reshape(-1)
                    fn_[:min(fo.shape[0],fn_.shape[0])]=fo[:min(fo.shape[0],fn_.shape[0])]
            else:
                fo=op.data.reshape(-1); fn_=param.data.reshape(-1)
                fn_[:min(fo.shape[0],fn_.shape[0])]=fo[:min(fo.shape[0],fn_.shape[0])]

        ablated_ppl = ppl(ablated, vl)
        importance[l] = ablated_ppl - base_ppl_val  # positive = this layer's KV matters
        del ablated; torch.cuda.empty_cache()

    return importance, base_ppl_val

def main():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GQA {NH}:{N_KV} | d={DM} | nl={NL}")
    print(f"Ablation: reduce KV by 1 in each layer, measure ΔPPL")
    sys.stdout.flush()

    all_results = {}
    for seed in SEEDS:
        t0 = time.time()
        torch.manual_seed(seed); np.random.seed(seed)
        ds_t = PatternData('train'); ds_v = PatternData('val')
        dl = DataLoader(ds_t, batch_size=BATCH, shuffle=True)
        vl = DataLoader(ds_v, batch_size=BATCH, shuffle=False)

        print(f"\n{'='*50} SEED {seed} {'='*50}"); sys.stdout.flush()

        # Train model
        print("Training GQA 4:1 model..."); sys.stdout.flush()
        m = GQAModel([N_KV]*NL).to(DEVICE)
        m = train(m, dl, STEPS)
        bp = ppl(m, vl)
        print(f"  Val PPL: {bp:.1f}"); sys.stdout.flush()

        # SN and CKA measurement
        print("SN + CKA..."); sys.stdout.flush()
        coupling = sn_measure(m, dl)
        with torch.no_grad():
            hs = m.get_hs(next(iter(dl))[0][:8].to(DEVICE))
            hs_n = F.normalize(hs[:,1:].float(), dim=-1)
            cka_mat = (hs_n @ hs_n.transpose(1,2)).mean(0).cpu().numpy()
        cka_adj = np.array([cka_mat[i,i+1] for i in range(NL-1)])

        # Ablation: measure true KV importance
        print("Ablation: per-layer KV reduction..."); sys.stdout.flush()
        importance, base_ppl = ablate_and_measure(m, vl)
        print(f"  Base PPL: {base_ppl:.1f}"); sys.stdout.flush()
        for l in range(NL):
            print(f"  L{l}: ΔPPL={importance[l]:+.2f} (SN={coupling[l]:.4f}, CKA_adj={cka_adj[min(l,NL-2)]:.4f})")

        # Correlation analysis
        sn_rho, sn_p = stats.spearmanr(coupling, importance)
        cka_rho, cka_p = stats.spearmanr(cka_adj, importance)

        # Top-K overlap
        K = 3
        sn_top = set(np.argsort(coupling)[-K:])
        cka_top = set(np.argsort(cka_adj)[-K:])
        true_top = set(np.argsort(importance)[-K:])
        sn_overlap = len(sn_top & true_top)
        cka_overlap = len(cka_top & true_top)

        print(f"\n  SN  ρ={sn_rho:.3f} p={sn_p:.3f} | top-K overlap with truth: {sn_overlap}/{K}")
        print(f"  CKA ρ={cka_rho:.3f} p={cka_p:.3f} | top-K overlap with truth: {cka_overlap}/{K}")
        print(f"  SN top-K: {sorted(sn_top)}, CKA top-K: {sorted(cka_top)}, True top-K: {sorted(true_top)}")

        all_results[str(seed)] = {
            'seed': seed, 'base_ppl': base_ppl,
            'sn_coupling': coupling.tolist(),
            'cka_adj': cka_adj.tolist(),
            'ablation_importance': importance.tolist(),
            'sn_rho': float(sn_rho), 'sn_p': float(sn_p),
            'cka_rho': float(cka_rho), 'cka_p': float(cka_p),
            'sn_top': sorted(sn_top), 'cka_top': sorted(cka_top),
            'true_top': sorted(true_top),
            'sn_overlap': sn_overlap, 'cka_overlap': cka_overlap,
        }
        print(f"  Time: {(time.time()-t0)/60:.0f}min"); sys.stdout.flush()

    # Summary
    sn_rhos = [all_results[str(s)]['sn_rho'] for s in SEEDS]
    cka_rhos = [all_results[str(s)]['cka_rho'] for s in SEEDS]
    sn_ov = [all_results[str(s)]['sn_overlap'] for s in SEEDS]
    cka_ov = [all_results[str(s)]['cka_overlap'] for s in SEEDS]

    t_rho = stats.ttest_rel(sn_rhos, cka_rhos)
    t_ov = stats.ttest_rel(sn_ov, cka_ov)

    summary = {
        'sn_rho_mean': float(np.mean(sn_rhos)), 'sn_rho_std': float(np.std(sn_rhos)),
        'cka_rho_mean': float(np.mean(cka_rhos)), 'cka_rho_std': float(np.std(cka_rhos)),
        'sn_overlap_mean': float(np.mean(sn_ov)), 'cka_overlap_mean': float(np.mean(cka_ov)),
        'rho_diff_p': float(t_rho.pvalue),
        'overlap_diff_p': float(t_ov.pvalue),
        'sn_better_correlation': bool(np.mean(sn_rhos) > np.mean(cka_rhos)),
    }
    all_results['summary'] = summary

    with open(f"{RESULT_DIR}/e4_ablation_proof.json", 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'='*50} ABLATION PROOF SUMMARY {'='*50}")
    print(f"SN  correlation with true KV importance: ρ={summary['sn_rho_mean']:.3f}±{summary['sn_rho_std']:.3f}")
    print(f"CKA correlation with true KV importance: ρ={summary['cka_rho_mean']:.3f}±{summary['cka_rho_std']:.3f}")
    print(f"SN vs CKA correlation: p={summary['rho_diff_p']:.4f}")
    print(f"SN top-K overlap: {summary['sn_overlap_mean']:.1f}/3, CKA: {summary['cka_overlap_mean']:.1f}/3")
    print(f"SN better predictor of KV importance: {summary['sn_better_correlation']}")

if __name__ == '__main__':
    main()
