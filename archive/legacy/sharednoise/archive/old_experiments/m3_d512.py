"""d=512 scale sweep — minimal, self-contained."""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np
from torch.utils.data import DataLoader, Dataset

class SynDS(Dataset):
    def __init__(self,ns=1000,sl=48,vs=32,seed=42):
        self.sl=sl;self.data=[]
        rng=np.random.RandomState(seed)
        for _ in range(ns):
            seq=[rng.randint(0,vs)]
            for _ in range(sl-1):
                seq.append((seq[-1]+rng.randint(-2,3))%vs if rng.random()<0.7 else rng.randint(0,vs))
            self.data.append(torch.tensor(seq,dtype=torch.long))
    def __len__(self):return len(self.data)
    def __getitem__(self,i):x=self.data[i];return x[:-1],x[1:]

class Block(nn.Module):
    def __init__(self,dm,nh,ff):
        super().__init__()
        self.attn=nn.MultiheadAttention(dm,nh,batch_first=True)
        self.ln1=nn.LayerNorm(dm);self.ln2=nn.LayerNorm(dm)
        self.mlp=nn.Sequential(nn.Linear(dm,ff),nn.GELU(),nn.Linear(ff,dm))
    def forward(self,x):
        a,_=self.attn(self.ln1(x),self.ln1(x),self.ln1(x));x=x+a;return x+self.mlp(self.ln2(x))

class Indep(nn.Module):
    def __init__(self,vs,dm=512,nh=8,nl=4,ff=2048):
        super().__init__();self.nl=nl
        self.emb=nn.Embedding(vs,dm);self.pos=nn.Embedding(64,dm)
        self.layers=nn.ModuleList([Block(dm,nh,ff) for _ in range(nl)])
        self.ln_f=nn.LayerNorm(dm);self.head=nn.Linear(dm,vs)
    def forward(self,x):
        B,S=x.shape;h=self.emb(x)+self.pos(torch.arange(S,device=x.device).unsqueeze(0))
        for l in self.layers:h=l(h)
        return self.head(self.ln_f(h))

class Shared(nn.Module):
    def __init__(self,vs,dm=512,nh=8,nl=4,ff=2048):
        super().__init__();self.nl=nl
        self.emb=nn.Embedding(vs,dm);self.pos=nn.Embedding(64,dm)
        self.block=Block(dm,nh,ff);self.ln_f=nn.LayerNorm(dm);self.head=nn.Linear(dm,vs)
    def forward(self,x):
        B,S=x.shape;h=self.emb(x)+self.pos(torch.arange(S,device=x.device).unsqueeze(0))
        for _ in range(self.nl):h=self.block(h)
        return self.head(self.ln_f(h))

def train_and_measure(ModelCls, vs, train_ds, val_ds, steps=1200, lr=3e-4):
    model = ModelCls(vs).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1)
    tl = DataLoader(train_ds, batch_size=8, shuffle=True)
    vl = DataLoader(val_ds, batch_size=8)
    di = iter(tl); best = float('inf'); bs = None
    for step in range(steps+1):
        model.train()
        try: x, y = next(di)
        except StopIteration: di = iter(tl); x, y = next(di)
        x, y = x.cuda(), y.cuda()
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, vs), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 200 == 0:
            model.eval()
            vloss, n = 0.0, 0
            for xv, yv in vl:
                xv, yv = xv.cuda(), yv.cuda()
                with torch.no_grad():
                    lv = model(xv)
                vloss += F.cross_entropy(lv.reshape(-1, vs), yv.reshape(-1)).item() * yv.numel()
                n += yv.numel()
            if vloss/n < best:
                best = vloss/n
                bs = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(bs)

    # Measure dissim
    model.eval(); nl = model.nl; diss = []
    for i, (x, _) in enumerate(vl):
        if i >= 10: break
        x = x.cuda()
        h = model.emb(x) + model.pos(torch.arange(x.shape[1], device='cuda').unsqueeze(0))
        outs = []
        if hasattr(model, 'block'):
            for _ in range(nl): h = model.block(h); outs.append(h.mean(dim=1))
        else:
            for l in model.layers: h = l(h); outs.append(h.mean(dim=1))
        st = torch.stack(outs).transpose(0, 1)
        xn = F.normalize(st.float(), dim=-1); sim = xn @ xn.transpose(-2, -1)
        msk = torch.triu(torch.ones(nl, nl, device=sim.device), diagonal=1)
        diss.append(max(0.0, min(1.0, float(1.0 - (sim*msk.unsqueeze(0)).sum(dim=(1,2)).mean() / (nl*(nl-1)/2)))))
    return float(np.mean(diss))

def main():
    print("d=512 CONTROLLED TRAINING (n=3 seeds)")
    reds = []
    for seed in [42, 123, 456]:
        ds = SynDS(ns=1000, seed=seed, sl=48)
        dv = SynDS(ns=250, seed=seed+1000, sl=48)
        vs = 32
        print(f'Seed {seed}...')
        di_val = train_and_measure(Indep, vs, ds, dv)
        torch.cuda.empty_cache()
        ds_val = train_and_measure(Shared, vs, ds, dv)
        torch.cuda.empty_cache()
        red = (di_val - ds_val) / max(di_val, 1e-6) * 100
        reds.append(red)
        print(f'  Ind={di_val:.4f}, Shared={ds_val:.4f}, Red={red:.1f}%')
    reds = np.array(reds)
    print(f'd=512: {np.mean(reds):.1f}% ± {np.std(reds, ddof=1):.1f}% (n={len(reds)})')
    print('DONE')

if __name__ == "__main__":
    main()
