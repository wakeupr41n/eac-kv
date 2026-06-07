"""E4 DYNAMIC ADAPTATION: SN guides architecture evolution DURING training.

Only SN can do this — CKA is constant during training (Pythia ρ=0.17 p=0.69).
Every 200 steps: SN measures coupling → expand/contract KV heads → continue training.
Compare: SN-guided, CKA-guided (can't work — no signal), static optimal, static baseline.
"""
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np, json, os, sys, copy, time
from torch.utils.data import DataLoader, Dataset
from scipy import stats

DEVICE = torch.device("cuda")
RESULT_DIR = "/root/results"; os.makedirs(RESULT_DIR, exist_ok=True)

# Big model on hard task. Full GPU.
DM, NH, NL = 512, 24, 16
STEPS_TOTAL = 2000; ADAPT_EVERY = 200  # check coupling every 200 steps
SEEDS = [42, 123, 456, 789, 1024]
BATCH = 24; SEQ = 192; VOCAB = 16384
VALID_NKV = [2, 3, 4, 6, 8, 12]  # must divide 24

print(f"GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB)")
print(f"Dynamic GQA: d={DM} nh={NH} nl={NL} | {STEPS_TOTAL} steps | adapt every {ADAPT_EVERY}")
print(f"{len(SEEDS)} seeds | Hard task vocab={VOCAB}")
sys.stdout.flush()

# ── Data ──────────────────────────────────────────────────
class HardData(Dataset):
    def __init__(self):
        rng = np.random.RandomState(42)
        patterns = [rng.randint(1, VOCAB, rng.randint(8, 20)) for _ in range(800)]
        data = []
        while len(data) < SEQ * 2500:
            data.extend(patterns[rng.randint(0, len(patterns))])
        self.all = np.array(data[:SEQ*2500], dtype=np.int64).reshape(-1, SEQ)
        n = len(self.all); s = int(n*0.8)
        self.t_data = self.all[:s]; self.v_data = self.all[s:]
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

@torch.no_grad()
def ppl(m, data_x, data_y, nb=8):
    m.eval(); t, n = 0, 0
    for i in range(0, min(nb*BATCH, len(data_x)-BATCH), BATCH):
        x = data_x[i:i+BATCH].to(DEVICE)
        y = data_y[i:i+BATCH].to(DEVICE)
        logits = m(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        t += loss.item(); n += 1
    return float(np.exp(t / n)) if n > 0 else float('inf')

from torch.utils.data import TensorDataset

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

def adapt_kv(model, coupling, step):
    """Dynamic KV adaptation based on SN coupling.
    Top 1/3 layers by coupling → increase KV (max 12)
    Bottom 1/3 → decrease KV (min 2)
    Middle → keep current
    Copy weights, expand/reduce KV heads properly.
    """
    nl = model.nl; order = np.argsort(coupling)
    n_third = nl // 3
    new_nkv = [model.blocks[l].n_kv for l in range(nl)]

    for rank, l in enumerate(order):
        if rank >= nl - n_third:  # top: increase
            cur = model.blocks[l].n_kv
            bigger = [v for v in VALID_NKV if v > cur]
            if bigger:
                new_nkv[l] = min(bigger)
        elif rank < n_third:  # bottom: decrease
            cur = model.blocks[l].n_kv
            smaller = [v for v in VALID_NKV if v < cur]
            if smaller:
                new_nkv[l] = max(smaller)

    # Check if any change
    if new_nkv == [model.blocks[l].n_kv for l in range(nl)]:
        return model  # no change needed

    # Create adapted model
    nm = GQAModel(new_nkv).to(DEVICE)
    old_s = model.state_dict(); new_s = nm.state_dict()
    for name, param in new_s.items():
        if name not in old_s: continue
        op = old_s[name]
        if param.shape == op.shape:
            param.data.copy_(op.data)
        elif 'W_k' in name or 'W_v' in name:
            li=None; parts=name.split('.')
            for i,p in enumerate(parts):
                if p=='blocks' and i+1<len(parts):
                    try: li=int(parts[i+1]); break
                    except: pass
            if li is not None and new_nkv[li] != model.blocks[li].n_kv:
                old_kv = model.blocks[li].n_kv; new_kv = new_nkv[li]; hd = DM//NH
                for i in range(min(old_kv, new_kv)):
                    param.data[i*hd:(i+1)*hd,:] = op.data[i*hd:(i+1)*hd,:].clone()
                if new_kv > old_kv:
                    for i in range(old_kv, new_kv):
                        param.data[i*hd:(i+1)*hd,:] = op.data[(i%old_kv)*hd:((i%old_kv)+1)*hd,:].clone()
                        param.data[i*hd:(i+1)*hd,:] += torch.randn_like(op.data[:hd,:]) * 0.01 * op.data[:hd,:].std()
            else:
                fo=op.data.reshape(-1); fn_=param.data.reshape(-1)
                fn_[:min(fo.shape[0],fn_.shape[0])]=fo[:min(fo.shape[0],fn_.shape[0])]
        else:
            fo=op.data.reshape(-1); fn_=param.data.reshape(-1)
            fn_[:min(fo.shape[0],fn_.shape[0])]=fo[:min(fo.shape[0],fn_.shape[0])]
    return nm

def train_dynamic(model, dl, vl_x, vl_y, total_steps, adapt_every, mode='sn'):
    """Train with periodic architecture adaptation."""
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    step = 0; ppl_history = []

    while step < total_steps:
        for x, y in dl:
            if step >= total_steps: break
            x, y = x.to(DEVICE), y.to(DEVICE)
            loss = F.cross_entropy(model(x).reshape(-1, model(x).shape[-1]), y.reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step(); step += 1

            # Periodic adaptation
            if step > 0 and step % adapt_every == 0 and step < total_steps - 200:
                coupling = sn_measure(model, dl)
                if mode == 'cka':
                    with torch.no_grad():
                        hs = model.get_hs(next(iter(dl))[0][:8].to(DEVICE))
                        hs_n = F.normalize(hs[:,1:].float(), dim=-1)
                        cka_mat = (hs_n @ hs_n.transpose(1,2)).mean(0).cpu().numpy()
                    cka_adj = np.array([cka_mat[i,i+1] for i in range(NL-1)])
                    # Use CKA similarity as "coupling" (higher = more similar = more redundant)
                    coupling = np.array([1 - cka_adj[min(l, NL-2)] for l in range(NL)])

                new_model = adapt_kv(model, coupling, step)
                if new_model is not model:
                    model = new_model
                    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
                    kv_list = [model.blocks[l].n_kv for l in range(NL)]
                    print(f"    step{step} {mode} adapt: {kv_list}"); sys.stdout.flush()

        ppl_history.append(ppl(model, vl_x, vl_y))

    return model, ppl_history

def main():
    ds = HardData()
    results = {}

    for seed in SEEDS:
        t0 = time.time()
        torch.manual_seed(seed); np.random.seed(seed)
        t_data = torch.tensor(ds.t_data.reshape(-1), dtype=torch.long).reshape(-1, SEQ)
        dl = DataLoader(TensorDataset(t_data[:, :-1], t_data[:, 1:]), batch_size=BATCH, shuffle=True)
        vl_full = torch.tensor(ds.v_data.reshape(-1), dtype=torch.long).reshape(-1, SEQ)
        vl_x, vl_y = vl_full[:, :-1], vl_full[:, 1:]

        print(f"\n{'='*45} SEED {seed} {'='*45}"); sys.stdout.flush()

        # Static baseline: uniform KV=4
        torch.manual_seed(seed)
        base = GQAModel([4]*NL).to(DEVICE)
        n_p = sum(p.numel() for p in base.parameters())
        opt_b = torch.optim.AdamW(base.parameters(), lr=3e-4)
        step = 0
        while step < STEPS_TOTAL:
            for x, y in dl:
                if step >= STEPS_TOTAL: break
                x, y = x.to(DEVICE), y.to(DEVICE)
                loss = F.cross_entropy(base(x).reshape(-1, base(x).shape[-1]), y.reshape(-1))
                opt_b.zero_grad(); loss.backward(); opt_b.step(); step += 1
        base_ppl = ppl(base, vl_x, vl_y)
        print(f"  STATIC(4): {n_p/1e6:.1f}M params, PPL={base_ppl:.1f}"); sys.stdout.flush()
        del base; torch.cuda.empty_cache()

        # Static optimal: all KV=6 (more params baseline)
        torch.manual_seed(seed)
        opt_m = GQAModel([6]*NL).to(DEVICE)
        n_opt = sum(p.numel() for p in opt_m.parameters())
        opt_o = torch.optim.AdamW(opt_m.parameters(), lr=3e-4)
        step = 0
        while step < STEPS_TOTAL:
            for x, y in dl:
                if step >= STEPS_TOTAL: break
                x, y = x.to(DEVICE), y.to(DEVICE)
                loss = F.cross_entropy(opt_m(x).reshape(-1, opt_m(x).shape[-1]), y.reshape(-1))
                opt_o.zero_grad(); loss.backward(); opt_o.step(); step += 1
        opt_ppl = ppl(opt_m, vl_x, vl_y)
        print(f"  STATIC(6): {n_opt/1e6:.1f}M params, PPL={opt_ppl:.1f}"); sys.stdout.flush()
        del opt_m; torch.cuda.empty_cache()

        # SN-guided dynamic adaptation
        torch.manual_seed(seed)
        sn_m = GQAModel([4]*NL).to(DEVICE)
        sn_m, sn_hist = train_dynamic(sn_m, dl, vl_x, vl_y, STEPS_TOTAL, ADAPT_EVERY, 'sn')
        sn_ppl = ppl(sn_m, vl_x, vl_y)
        sn_final_kv = [sn_m.blocks[l].n_kv for l in range(NL)]
        sn_n = sum(p.numel() for p in sn_m.parameters())
        print(f"  SN-DYN: {sn_n/1e6:.1f}M params, PPL={sn_ppl:.1f}, KV={sn_final_kv}"); sys.stdout.flush()
        del sn_m; torch.cuda.empty_cache()

        # CKA-guided dynamic adaptation
        torch.manual_seed(seed)
        ck_m = GQAModel([4]*NL).to(DEVICE)
        ck_m, ck_hist = train_dynamic(ck_m, dl, vl_x, vl_y, STEPS_TOTAL, ADAPT_EVERY, 'cka')
        ck_ppl = ppl(ck_m, vl_x, vl_y)
        ck_final_kv = [ck_m.blocks[l].n_kv for l in range(NL)]
        ck_n = sum(p.numel() for p in ck_m.parameters())
        print(f"  CKA-DYN: {ck_n/1e6:.1f}M params, PPL={ck_ppl:.1f}, KV={ck_final_kv}"); sys.stdout.flush()
        del ck_m; torch.cuda.empty_cache()

        r = {'seed':seed, 'base':base_ppl, 'opt':opt_ppl, 'sn':sn_ppl, 'cka':ck_ppl,
             'sn_params':sn_n, 'cka_params':ck_n, 'sn_kv':sn_final_kv, 'ck_kv':ck_final_kv}
        results[str(seed)] = r
        print(f"  STATIC4:{base_ppl:.1f} OPT6:{opt_ppl:.1f} SN:{sn_ppl:.1f} CKA:{ck_ppl:.1f}")
        print(f"  Time:{(time.time()-t0)/60:.0f}min"); sys.stdout.flush()

    bp = [results[str(s)]['base'] for s in SEEDS]
    op = [results[str(s)]['opt'] for s in SEEDS]
    sp = [results[str(s)]['sn'] for s in SEEDS]
    cp = [results[str(s)]['cka'] for s in SEEDS]

    summary = {
        'STATIC4': f"{np.mean(bp):.3f}+/-{np.std(bp):.3f}",
        'STATIC6': f"{np.mean(op):.3f}+/-{np.std(op):.3f}",
        'SN_DYN': f"{np.mean(sp):.3f}+/-{np.std(sp):.3f}",
        'CKA_DYN': f"{np.mean(cp):.3f}+/-{np.std(cp):.3f}",
        'sn_vs_static4_p': float(stats.ttest_rel(sp, bp).pvalue),
        'sn_vs_cka_p': float(stats.ttest_rel(sp, cp).pvalue),
        'sn_best': bool(np.mean(sp) < min(np.mean(bp), np.mean(op), np.mean(cp))),
        'n_seeds': len(SEEDS),
    }
    results['summary'] = summary
    with open(f"{RESULT_DIR}/e4_dynamic_adapt.json", 'w') as f:
        json.dump(results, f, indent=2, default=str)

    print(f"\n{'='*50} DYNAMIC ADAPTATION {'='*50}")
    print(f"STATIC(4):     {summary['STATIC4']}")
    print(f"STATIC(6):     {summary['STATIC6']} (upper bound)")
    print(f"SN DYNAMIC:    {summary['SN_DYN']}")
    print(f"CKA DYNAMIC:   {summary['CKA_DYN']}")
    print(f"SN vs STATIC4: p={summary['sn_vs_static4_p']:.4f}")
    print(f"SN vs CKA:     p={summary['sn_vs_cka_p']:.4f}")
    print(f"SN is best:    {summary['sn_best']}")

if __name__ == '__main__':
    main()
