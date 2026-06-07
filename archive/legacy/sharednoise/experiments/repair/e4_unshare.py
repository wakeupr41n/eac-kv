"""E4 UNSHARE: The real repair — remove weight sharing during training.

Start with layer-shared model (ng groups). SN monitors coupling during training.
When coupling is high → layers in that group are forced to do the same thing → UN-SHARE them.
Each unshared layer gets its own independent copy of parameters → can specialize.

This IS the repair: removing the sharing constraint where it hurts most.
KV expansion was wrong because it adds MORE sharing, not less.
"""
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np, json, os, sys, copy, time
from torch.utils.data import DataLoader, Dataset, TensorDataset
from scipy import stats

DEVICE = torch.device("cuda"); RESULT_DIR = "/root/results"; os.makedirs(RESULT_DIR, exist_ok=True)

DM, NH, NL = 384, 12, 12  # 12 layers, 12 heads
NG = 3  # 3 groups of 4 layers each → layers share params within group
SEQ, BATCH, VOCAB = 128, 24, 8192
STEPS = 2000; CHECK_EVERY = 200; UNSHARE_THRESHOLD = 0.8  # relative coupling threshold
SEEDS = [42,123,456,789,1024,2048,4096,8192]

print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"LAYER SHARING: ng={NG} groups of {NL//NG} layers each")
print(f"REPAIR: UN-SHARE layers when SN coupling exceeds threshold")
print(f"Check every {CHECK_EVERY} steps | {len(SEEDS)} seeds")
sys.stdout.flush()

class Data(Dataset):
    def __init__(self):
        rng = np.random.RandomState(42)
        patterns = [rng.randint(1,VOCAB,rng.randint(8,20)) for _ in range(800)]
        data = []
        while len(data) < SEQ*2500: data.extend(patterns[rng.randint(0,len(patterns))])
        self.all = np.array(data[:SEQ*2500],dtype=np.int64).reshape(-1,SEQ)
        n=len(self.all); s=int(n*0.8)
        self.t_data=self.all[:s]; self.v_data=self.all[s:]
    def __len__(self): return len(self.t_data)
    def __getitem__(self,i):
        return (torch.tensor(self.t_data[i,:-1],dtype=torch.long),torch.tensor(self.t_data[i,1:],dtype=torch.long))

class TransformerBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1=nn.LayerNorm(DM); self.ln2=nn.LayerNorm(DM)
        self.attn=nn.MultiheadAttention(DM,NH,batch_first=True)
        self.mlp=nn.Sequential(nn.Linear(DM,DM*4),nn.GELU(),nn.Linear(DM*4,DM))
    def forward(self,x):
        x=x+self.attn(self.ln1(x),self.ln1(x),self.ln1(x))[0]
        return x+self.mlp(self.ln2(x))

class SharedModel(nn.Module):
    """NL layers, but only NG unique blocks (shared)."""
    def __init__(self):
        super().__init__(); self.nl=NL; self.ng=NG
        self.embed=nn.Embedding(VOCAB,DM); self.pos=nn.Embedding(512,DM)
        self.unique_blocks=nn.ModuleList([TransformerBlock() for _ in range(NG)])
        self.block_map=[i%NG for i in range(NL)]  # which unique block each layer uses
        self.ln_f=nn.LayerNorm(DM); self.head=nn.Linear(DM,VOCAB)
        self.unshared=set()  # layers that have been un-shared (got their own copy)
    def forward(self,x):
        B,S=x.shape
        h=self.embed(x)+self.pos(torch.arange(S,device=x.device).unsqueeze(0))
        for l in range(NL):
            h=self.unique_blocks[self.block_map[l]](h)
        return self.head(self.ln_f(h))
    @torch.no_grad()
    def get_hs(self,x):
        B,S=x.shape
        h=self.embed(x)+self.pos(torch.arange(S,device=x.device).unsqueeze(0))
        hs=[h.reshape(B,-1)]
        for l in range(NL):
            h=self.unique_blocks[self.block_map[l]](h)
            hs.append(h.reshape(B,-1))
        return torch.stack(hs,dim=1)

def unshare_layer(model, layer_idx):
    """Give layer_idx its own independent copy of its block's parameters."""
    old_block_idx = model.block_map[layer_idx]
    old_block = model.unique_blocks[old_block_idx]

    # Create new independent block (deep copy of shared block)
    new_block = copy.deepcopy(old_block)
    model.unique_blocks.append(new_block)
    new_idx = len(model.unique_blocks) - 1
    model.block_map[layer_idx] = new_idx
    model.unshared.add(layer_idx)
    return model

def train_dynamic(model, dl, vl_x, vl_y, total_steps, check_every):
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    step = 0; history = []

    while step < total_steps:
        for x, y in dl:
            if step >= total_steps: break
            x, y = x.to(DEVICE), y.to(DEVICE)
            loss = F.cross_entropy(model(x).reshape(-1, model(x).shape[-1]), y.reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step(); step += 1

            # Check coupling and unshare if needed
            if step > 0 and step % check_every == 0 and step < total_steps - 100:
                # SN: perturb each unique block, measure effect on its layers
                with torch.no_grad():
                    x_eval = next(iter(dl))[0][:8].to(DEVICE)
                    hc = model.get_hs(x_eval)

                    # Per-layer coupling: perturb the unique block of layer l, measure self-effect
                    coupling = np.zeros(NL)
                    for l in range(NL):
                        if l in model.unshared: continue  # already independent
                        blk_idx = model.block_map[l]
                        blk = model.unique_blocks[blk_idx]
                        # Save all params of this block
                        saved = {n: p.data.clone() for n, p in blk.named_parameters()}
                        # Perturb
                        g = torch.Generator(device=DEVICE).manual_seed(l*1000)
                        for p in blk.parameters():
                            if p.dim() >= 2:
                                p.data.add_(torch.randn_like(p, generator=g) * 0.05)
                        hp = model.get_hs(x_eval)
                        coupling[l] = float((1-F.cosine_similarity(hc[:,l+1],hp[:,l+1],dim=-1)).mean().cpu())
                        # Restore
                        for n, p in blk.named_parameters():
                            p.data.copy_(saved[n])

                    # If coupling[l] is much higher than the median among shared layers → unshare
                    shared_layers = [l for l in range(NL) if l not in model.unshared]
                    if len(shared_layers) >= 2:
                        shared_coupling = coupling[shared_layers]
                        median_c = np.median(shared_coupling)
                        for l in shared_layers:
                            if coupling[l] > median_c * UNSHARE_THRESHOLD * 2 and len(model.unshared) < NL - NG:
                                model = unshare_layer(model, l)
                                # Rebuild optimizer with new parameters
                                opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
                                print(f"    step{step}: UN-SHARED layer {l} (coupling={coupling[l]:.4f} > median={median_c:.4f})")
                                print(f"    Shared groups: {[(i,model.block_map[i]) for i in range(NL)]}")
                                sys.stdout.flush()

        # Eval
        model.eval(); t=0
        for i in range(0, min(8*BATCH, len(vl_x)-BATCH), BATCH):
            bx=vl_x[i:i+BATCH].to(DEVICE); by=vl_y[i:i+BATCH].to(DEVICE)
            t+=F.cross_entropy(model(bx).reshape(-1,model(bx).shape[-1]),by.reshape(-1)).item()
        p = float(np.exp(t/8))
        history.append(p)

    return model, history

@torch.no_grad()
def ppl(m,vx,vy,nb=10):
    m.eval(); t,n=0,0
    for i in range(0,min(nb*BATCH,len(vx)-BATCH),BATCH):
        x=vx[i:i+BATCH].to(DEVICE); y=vy[i:i+BATCH].to(DEVICE)
        t+=F.cross_entropy(m(x).reshape(-1,m(x).shape[-1]),y.reshape(-1)).item(); n+=1
    return float(np.exp(t/n))

def train_static(model,dl,steps,lr=3e-4):
    opt=torch.optim.AdamW(model.parameters(),lr=lr); s=0
    while s<steps:
        for x,y in dl:
            if s>=steps: break
            x,y=x.to(DEVICE),y.to(DEVICE)
            loss=F.cross_entropy(model(x).reshape(-1,model(x).shape[-1]),y.reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step(); s+=1
    return model

def main():
    ds = Data()
    results = {}
    for seed in SEEDS:
        t0=time.time()
        torch.manual_seed(seed); np.random.seed(seed)
        td=torch.tensor(ds.t_data.reshape(-1),dtype=torch.long).reshape(-1,SEQ)
        vd=torch.tensor(ds.v_data.reshape(-1),dtype=torch.long).reshape(-1,SEQ)
        dl=DataLoader(TensorDataset(td[:,:-1],td[:,1:]),batch_size=BATCH,shuffle=True)
        vx,vy=vd[:,:-1],vd[:,1:]

        # Static shared baseline
        torch.manual_seed(seed)
        sm=SharedModel().to(DEVICE); sm=train_static(sm,dl,STEPS)
        sp=ppl(sm,vx,vy); n_shared=sum(p.numel() for p in sm.parameters())
        del sm; torch.cuda.empty_cache()

        # Fully unshared baseline (each layer independent = NL unique blocks)
        torch.manual_seed(seed)
        um=SharedModel().to(DEVICE)
        # Unshare ALL layers
        for l in range(NL):
            if l not in um.unshared:
                um=unshare_layer(um,l)
        um=train_static(um,dl,STEPS)
        up=ppl(um,vx,vy); n_unshared=sum(p.numel() for p in um.parameters())
        del um; torch.cuda.empty_cache()

        # SN-guided dynamic unsharing
        torch.manual_seed(seed)
        dm=SharedModel().to(DEVICE)
        dm,dhist=train_dynamic(dm,dl,vx,vy,STEPS,CHECK_EVERY)
        dp=ppl(dm,vx,vy); n_dyn=sum(p.numel() for p in dm.parameters())
        n_unshared_layers=len(dm.unshared)
        del dm; torch.cuda.empty_cache()

        r={'seed':seed,'shared_ppl':sp,'unshared_ppl':up,'dynamic_ppl':dp,
           'shared_params':n_shared,'unshared_params':n_unshared,'dynamic_params':n_dyn,
           'n_unshared':n_unshared_layers}
        results[str(seed)]=r
        print(f"\n{'='*35} SEED {seed} {'='*35}")
        print(f"  SHARED(ng={NG}):     {n_shared/1e6:.1f}M PPL={sp:.2f}")
        print(f"  UNSHARED(all indep): {n_unshared/1e6:.1f}M PPL={up:.2f}")
        print(f"  SN-DYNAMIC:          {n_dyn/1e6:.1f}M PPL={dp:.2f} ({n_unshared_layers} unshared)")
        print(f"  Time:{(time.time()-t0)/60:.0f}min"); sys.stdout.flush()

    shp=[results[str(s)]['shared_ppl'] for s in SEEDS]
    unp=[results[str(s)]['unshared_ppl'] for s in SEEDS]
    dyp=[results[str(s)]['dynamic_ppl'] for s in SEEDS]
    summary={
        'SHARED':f"{np.mean(shp):.3f}+/-{np.std(shp):.3f}",
        'UNSHARED':f"{np.mean(unp):.3f}+/-{np.std(unp):.3f}",
        'SN_DYNAMIC':f"{np.mean(dyp):.3f}+/-{np.std(dyp):.3f}",
        'sn_vs_shared_p':float(stats.ttest_rel(dyp,shp).pvalue),
        'sn_better_than_shared':bool(np.mean(dyp)<np.mean(shp)),
    }
    results['summary']=summary
    with open(f"{RESULT_DIR}/e4_unshare.json",'w') as f: json.dump(results,f,indent=2,default=str)
    print(f"\n{'='*50} UNSHARE REPAIR {'='*50}")
    print(f"SHARED(ng={NG}):   {summary['SHARED']}")
    print(f"UNSHARED(all):     {summary['UNSHARED']}")
    print(f"SN-DYNAMIC:        {summary['SN_DYNAMIC']}")
    print(f"SN vs SHARED: p={summary['sn_vs_shared_p']:.4f}")
    print(f"SN beats SHARED: {summary['sn_better_than_shared']}")

if __name__=='__main__': main()
