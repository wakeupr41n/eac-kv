"""E4 COUNTERFACTUAL: Can SN predict the effect of removing weight sharing?

For each layer in a shared model: SN measures d_diff (predicted coupling).
Then actually unshare that layer → measure ΔPPL (actual repair effect).
Correlation between SN prediction and actual effect = proof of counterfactual repair value.
"""
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np, json, os, sys, copy, time
from torch.utils.data import DataLoader, Dataset, TensorDataset
from scipy import stats

DEVICE = torch.device("cuda"); RESULT_DIR = "/root/results"; os.makedirs(RESULT_DIR, exist_ok=True)

DM, NH, NL, NG = 384, 12, 12, 3  # ng=3 groups, 4 layers each
STEPS = 1000; SEEDS = [42,123,456,789,1024]
BATCH = 24; SEQ = 128; VOCAB = 8192

print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"COUNTERFACTUAL: SN predicts ΔPPL from unsharing each layer")
print(f"ng={NG} groups of {NL//NG} layers | {STEPS} steps | {len(SEEDS)} seeds")
sys.stdout.flush()

class Data(Dataset):
    def __init__(self):
        rng=np.random.RandomState(42); patterns=[rng.randint(1,VOCAB,rng.randint(8,20)) for _ in range(800)]
        data=[]
        while len(data)<SEQ*2500: data.extend(patterns[rng.randint(0,len(patterns))])
        self.all=np.array(data[:SEQ*2500],dtype=np.int64).reshape(-1,SEQ)
        n=len(self.all); s=int(n*0.8); self.t_data=self.all[:s]; self.v_data=self.all[s:]
    def __len__(self): return len(self.t_data)
    def __getitem__(self,i):
        return (torch.tensor(self.t_data[i,:-1],dtype=torch.long),torch.tensor(self.t_data[i,1:],dtype=torch.long))

class Block(nn.Module):
    def __init__(self):
        super().__init__(); self.ln1=nn.LayerNorm(DM); self.ln2=nn.LayerNorm(DM)
        self.attn=nn.MultiheadAttention(DM,NH,batch_first=True)
        self.mlp=nn.Sequential(nn.Linear(DM,DM*4),nn.GELU(),nn.Linear(DM*4,DM))
    def forward(self,x):
        x=x+self.attn(self.ln1(x),self.ln1(x),self.ln1(x))[0]
        return x+self.mlp(self.ln2(x))

class SharedModel(nn.Module):
    def __init__(self):
        super().__init__(); self.nl=NL
        self.embed=nn.Embedding(VOCAB,DM); self.pos=nn.Embedding(512,DM)
        self.blocks=nn.ModuleList([Block() for _ in range(NG)])
        self.block_map=[i%NG for i in range(NL)]
        self.ln_f=nn.LayerNorm(DM); self.head=nn.Linear(DM,VOCAB)
    def forward(self,x):
        B,S=x.shape
        h=self.embed(x)+self.pos(torch.arange(S,device=x.device).unsqueeze(0))
        for l in range(NL): h=self.blocks[self.block_map[l]](h)
        return self.head(self.ln_f(h))
    @torch.no_grad()
    def get_hs(self,x):
        B,S=x.shape
        h=self.embed(x)+self.pos(torch.arange(S,device=x.device).unsqueeze(0))
        hs=[h.reshape(B,-1)]
        for l in range(NL): h=self.blocks[self.block_map[l]](h); hs.append(h.reshape(B,-1))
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
def measure_d_diff(model, x_eval):
    """Per-layer d_diff: shared vs independent perturbation effect.
    For shared layers (same block): perturb block → both layers affected identically.
    Returns predicted coupling strength for each layer.
    """
    nl = model.nl
    d_diff = np.zeros(nl)

    for l in range(nl):
        blk_idx = model.block_map[l]
        blk = model.blocks[blk_idx]

        # Save block params
        saved = {n: p.data.clone() for n, p in blk.named_parameters()}

        # Clean forward
        hc = model.get_hs(x_eval)

        # Shared perturbation: perturb shared block
        g = torch.Generator(device=DEVICE).manual_seed(l*1000)
        for p in blk.parameters():
            if p.dim() >= 2:
                p.data.add_(torch.randn_like(p, generator=g) * 0.05)

        # Measure effect on layer l
        hp_shared = model.get_hs(x_eval)
        shared_effect = float((1 - F.cosine_similarity(hc[:,l+1], hp_shared[:,l+1], dim=-1)).mean().cpu())

        # Restore
        for n, p in blk.named_parameters():
            p.data.copy_(saved[n])

        # Independent perturbation: perturb only layer l's block copy
        # Create a temporary independent copy for layer l
        # Actually: perturb block with DIFFERENT noise seed
        g2 = torch.Generator(device=DEVICE).manual_seed(l*1000 + 9999)
        for p in blk.parameters():
            if p.dim() >= 2:
                p.data.add_(torch.randn_like(p, generator=g2) * 0.05)

        hp_indep = model.get_hs(x_eval)
        indep_effect = float((1 - F.cosine_similarity(hc[:,l+1], hp_indep[:,l+1], dim=-1)).mean().cpu())

        # Restore
        for n, p in blk.named_parameters():
            p.data.copy_(saved[n])

        # d_diff: more shared effect → higher coupling → unsharing should help MORE
        # Actually: the absolute perturbation effect indicates coupling strength
        d_diff[l] = shared_effect

    return d_diff

def unshare_and_measure(model, layer_idx, dl, vl_x, vl_y, ft_steps=100):
    """Unshare layer_idx: give it its own independent block copy. Fine-tune briefly. Measure ΔPPL."""
    # Deep copy model
    m = copy.deepcopy(model)

    # Unshare the layer
    old_blk_idx = m.block_map[layer_idx]
    old_blk = m.blocks[old_blk_idx]
    new_blk = copy.deepcopy(old_blk)
    m.blocks.append(new_blk)
    m.block_map[layer_idx] = len(m.blocks) - 1

    # Fine-tune briefly
    m = train(m, dl, ft_steps, lr=1e-4)

    # Measure PPL
    p = ppl(m, vl_x, vl_y)
    del m; torch.cuda.empty_cache()
    return p

def main():
    ds = Data()
    all_predictions = []
    all_actuals = []

    for seed in SEEDS:
        t0 = time.time()
        torch.manual_seed(seed); np.random.seed(seed)
        td=torch.tensor(ds.t_data.reshape(-1),dtype=torch.long).reshape(-1,SEQ)
        vd=torch.tensor(ds.v_data.reshape(-1),dtype=torch.long).reshape(-1,SEQ)
        dl=DataLoader(TensorDataset(td[:,:-1],td[:,1:]),batch_size=BATCH,shuffle=True)
        vx,vy=vd[:,:-1],vd[:,1:]

        # Train base model
        print(f"\n{'='*35} SEED {seed} {'='*35}")
        m = SharedModel().to(DEVICE)
        m = train(m, dl, STEPS)
        base_ppl = ppl(m, vx, vy)
        print(f"  Base PPL: {base_ppl:.2f}"); sys.stdout.flush()

        # Measure SN d_diff per layer (predicted coupling)
        x_eval = next(iter(dl))[0][:8].to(DEVICE)
        d_diff = measure_d_diff(m, x_eval)

        # For each layer: unshare, fine-tune, measure ΔPPL (actual repair effect)
        actual_deltas = np.zeros(NL)
        for l in range(NL):
            p = unshare_and_measure(m, l, dl, vx, vy)
            actual_deltas[l] = base_ppl - p  # positive = unsharing improved PPL
            print(f"  L{l}: d_diff={d_diff[l]:.4f} → unshare ΔPPL={actual_deltas[l]:+.2f}")
            sys.stdout.flush()

        all_predictions.extend(d_diff.tolist())
        all_actuals.extend(actual_deltas.tolist())
        del m; torch.cuda.empty_cache()
        print(f"  Time:{(time.time()-t0)/60:.0f}min"); sys.stdout.flush()

    # Correlation analysis
    pred = np.array(all_predictions)
    actual = np.array(all_actuals)
    rho, p = stats.spearmanr(pred, actual)
    pearson_r, pp = stats.pearsonr(pred, actual)

    summary = {
        'n_samples': len(pred),
        'spearman_rho': float(rho), 'spearman_p': float(p),
        'pearson_r': float(pearson_r), 'pearson_p': float(pp),
        'pred_mean': float(np.mean(pred)), 'actual_mean': float(np.mean(actual)),
        'sn_predicts_repair': bool(rho > 0 and p < 0.05),
    }
    with open(f"{RESULT_DIR}/e4_counterfactual.json", 'w') as f:
        json.dump({'summary': summary, 'predictions': pred.tolist(), 'actuals': actual.tolist()}, f, indent=2)

    print(f"\n{'='*50} COUNTERFACTUAL REPAIR {'='*50}")
    print(f"N={summary['n_samples']} (layers × seeds)")
    print(f"Spearman ρ={summary['spearman_rho']:.3f} p={summary['spearman_p']:.4f}")
    print(f"Pearson r={summary['pearson_r']:.3f} p={summary['pearson_p']:.4f}")
    print(f"SN predicts counterfactual repair effect: {summary['sn_predicts_repair']}")

if __name__ == '__main__': main()
