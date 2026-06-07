"""
Scale curve: d=128 → 256 → 512 (with more steps)
Tests whether d=512 "effect disappears" finding is real or undertraining artifact.
"""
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
    def __init__(self,vs,dm=128,nh=4,nl=4,ff=None):
        if ff is None: ff=dm*4
        super().__init__();self.nl=nl
        self.emb=nn.Embedding(vs,dm);self.pos=nn.Embedding(64,dm)
        self.layers=nn.ModuleList([Block(dm,nh,ff) for _ in range(nl)])
        self.ln_f=nn.LayerNorm(dm);self.head=nn.Linear(dm,vs)
    def forward(self,x):
        B,S=x.shape;h=self.emb(x)+self.pos(torch.arange(S,device=x.device).unsqueeze(0))
        for l in self.layers:h=l(h)
        return self.head(self.ln_f(h))

class Shared(nn.Module):
    def __init__(self,vs,dm=128,nh=4,nl=4,ff=None):
        if ff is None: ff=dm*4
        super().__init__();self.nl=nl
        self.emb=nn.Embedding(vs,dm);self.pos=nn.Embedding(64,dm)
        self.block=Block(dm,nh,ff);self.ln_f=nn.LayerNorm(dm);self.head=nn.Linear(dm,vs)
    def forward(self,x):
        B,S=x.shape;h=self.emb(x)+self.pos(torch.arange(S,device=x.device).unsqueeze(0))
        for _ in range(self.nl):h=self.block(h)
        return self.head(self.ln_f(h))

def train_and_measure(ModelCls, vs, ds, dv, steps=1500, lr=3e-4, bs=8):
    model = ModelCls(vs).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1)
    tl = DataLoader(ds, batch_size=bs, shuffle=True)
    vl = DataLoader(dv, batch_size=bs)
    di = iter(tl); best = float('inf'); best_state = None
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
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)

    # Measure dissim
    model.eval(); diss = []
    for i, (x, _) in enumerate(vl):
        if i >= 10: break
        x = x.cuda()
        h = model.emb(x) + model.pos(torch.arange(x.shape[1], device='cuda').unsqueeze(0))
        outs = []
        if hasattr(model, 'block'):
            for _ in range(model.nl): h = model.block(h); outs.append(h.mean(dim=1))
        else:
            for l in model.layers: h = l(h); outs.append(h.mean(dim=1))
        st = torch.stack(outs).transpose(0, 1)
        xn = F.normalize(st.float(), dim=-1); sim = xn @ xn.transpose(-2, -1)
        msk = torch.triu(torch.ones(model.nl, model.nl, device=sim.device), diagonal=1)
        diss.append(max(0.0, min(1.0, float(1.0-(sim*msk.unsqueeze(0)).sum(dim=(1,2)).mean()/(model.nl*(model.nl-1)/2)))))
    return float(np.mean(diss)), best

def main():
    configs = [
        ("d128", 128, 4, 512, 2000, 32),
        ("d256", 256, 4, 1024, 2000, 16),
        ("d512", 512, 8, 2048, 3000, 8),   # more steps!
        ("d512_short", 512, 8, 2048, 1500, 8),  # original steps for comparison
    ]

    print("SCALE CURVE")
    for name, dm, nh, ff, steps, bs in configs:
        reds = []
        di_vals = []
        ds_vals = []
        for seed in [42, 123]:
            ds = SynDS(ns=1000, seed=seed, sl=48)
            dv = SynDS(ns=250, seed=seed+1000, sl=48)
            vs = 32

            def make_indep(vs): return Indep(vs, dm=dm, nh=nh, nl=4, ff=ff)
            def make_shared(vs): return Shared(vs, dm=dm, nh=nh, nl=4, ff=ff)

            di, _ = train_and_measure(make_indep, vs, ds, dv, steps=steps, bs=bs)
            torch.cuda.empty_cache()
            ds_val, best_s = train_and_measure(make_shared, vs, ds, dv, steps=steps, bs=bs)
            torch.cuda.empty_cache()

            red = (di - ds_val) / max(di, 1e-6) * 100
            reds.append(red)
            di_vals.append(di)
            ds_vals.append(ds_val)

        reds = np.array(reds)
        di_mean = np.mean(di_vals)
        ds_mean = np.mean(ds_vals)
        print(f"  {name}: dm={dm}, nh={nh}, steps={steps}")
        print(f"    Indep dissim: {di_mean:.4f} (avg across seeds), Shared: {ds_mean:.4f} (avg across seeds)")
        print(f"    Reduction: {np.mean(reds):.1f}% ± {np.std(reds,ddof=1):.1f}% (n={len(reds)})")
        print(f"    Shared val loss: {best_s:.4f}")

    print("\nDONE")

if __name__ == "__main__":
    main()
