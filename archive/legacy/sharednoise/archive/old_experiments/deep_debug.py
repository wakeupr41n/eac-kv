"""Deep debug: understand raw_dd in real transformer."""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np
from torch.utils.data import DataLoader, Dataset

with open("/root/autodl-tmp/wikitext/train.txt") as f: text = f.read()
chars = sorted(list(set(text)))
vocab = {c: i+1 for i, c in enumerate(chars)}
vocab["<unk>"] = 0
VS = len(vocab)
t2 = text[2000000:2100000]

class CDS(Dataset):
    def __init__(self, t, sl=128): self.t = t; self.sl = sl; self.n = len(t)//sl
    def __len__(self): return self.n
    def __getitem__(self, i):
        c = self.t[i*self.sl:(i+1)*self.sl+1]
        ids = [vocab.get(x, 0) for x in c]
        return torch.tensor(ids[:-1], dtype=torch.long), torch.tensor(ids[1:], dtype=torch.long)

def coll(batch):
    xs, ys = zip(*batch); mx = max(len(x) for x in xs)
    px = torch.zeros(len(xs), mx, dtype=torch.long)
    py = torch.zeros(len(ys), mx, dtype=torch.long)
    for i,(x,y) in enumerate(zip(xs,ys)): px[i,:len(x)]=x; py[i,:len(y)]=y
    return px,py

vl = DataLoader(CDS(t2), batch_size=8, shuffle=False, collate_fn=coll)

class B(nn.Module):
    def __init__(self, dm, nh, ff):
        super().__init__()
        self.attn=nn.MultiheadAttention(dm,nh,batch_first=True)
        self.ln1=nn.LayerNorm(dm); self.ln2=nn.LayerNorm(dm)
        self.mlp=nn.Sequential(nn.Linear(dm,ff),nn.GELU(),nn.Linear(ff,dm))
    def forward(self, x):
        a,_=self.attn(self.ln1(x),self.ln1(x),self.ln1(x))
        return x+a+self.mlp(self.ln2(x+a))

class M(nn.Module):
    def __init__(self, vs, dm, nh, nl, ng, ff, ml=128):
        super().__init__()
        self.dm=dm;self.nh=nh;self.nl=nl;self.ng=ng;self._ml=ml
        self.embed=nn.Embedding(vs,dm);self.pos=nn.Embedding(ml,dm)
        self.blocks=nn.ModuleList([B(dm,nh,ff) for _ in range(ng)])
        self.ln_f=nn.LayerNorm(dm);self.head=nn.Linear(dm,vs)
    def forward(self, x):
        B,S=x.shape;S=min(S,self._ml);x=x[:,:S]
        h=self.embed(x)+self.pos(torch.arange(S,device=x.device).unsqueeze(0))
        for g in range(self.ng):
            for _ in range(self.nl//self.ng): h=self.blocks[g](h)
        return self.head(self.ln_f(h))

print("Creating model ng=2...", flush=True)
m = M(VS, 768, 12, 48, 2, 5636, 128).cuda()
m.eval()

for i, (x, _) in enumerate(vl):
    if i >= 2: break
    x = x.cuda(); S = min(x.shape[1], 128); x = x[:,:S]
    h = m.embed(x) + m.pos(torch.arange(S, device="cuda").unsqueeze(0))
    o = []
    for g in range(2):
        for _ in range(24): h = m.blocks[g](h); o.append(h.mean(dim=1))
    st = torch.stack(o, dim=1)
    nl, dm = 48, 768

    print(f"Batch {i}: st.shape={st.shape}", flush=True)
    print(f"  ||st|| per layer: mean={st.norm(dim=-1).mean():.2f}, std={st.norm(dim=-1).std():.2f}", flush=True)

    # Baseline analysis
    xn_b = F.normalize(st.float(), dim=-1)
    sim_b = xn_b @ xn_b.transpose(-2, -1)
    msk = torch.triu(torch.ones(nl, nl, device="cuda"), diagonal=1)
    upper_b = sim_b[0][msk==1]
    print(f"  Baseline: cos_sim={upper_b.mean():.6f} std={upper_b.std():.6f}", flush=True)
    print(f"  Baseline: dissim={1-upper_b.mean():.6f}", flush=True)
    print(f"  cos_sim range: [{upper_b.min():.6f}, {upper_b.max():.6f}]", flush=True)

    for sigma in [0.10, 0.50, 1.00]:
        sn = torch.randn(1, dm, device="cuda").repeat(nl, 1) * sigma
        cn = torch.randn(nl, dm, device="cuda") * sigma

        nn_s = sn.norm(dim=-1).mean().item()
        nn_st = st.norm(dim=-1).mean().item()
        print(f"\n  sigma={sigma:.2f}: ||n||={nn_s:.1f}, ||st||={nn_st:.1f}, ratio={nn_s/nn_st:.3f}", flush=True)

        xn_s = F.normalize((st + sn.unsqueeze(0)).float(), dim=-1)
        xn_c = F.normalize((st + cn.unsqueeze(0)).float(), dim=-1)

        sim_s = xn_s @ xn_s.transpose(-2, -1)
        sim_c = xn_c @ xn_c.transpose(-2, -1)

        upper_s = sim_s[0][msk==1]
        upper_c = sim_c[0][msk==1]

        dissim_s = 1 - upper_s.mean().item()
        dissim_c = 1 - upper_c.mean().item()
        d_diff = dissim_c - dissim_s

        print(f"  Shared:  cos_sim={upper_s.mean():.6f}, dissim={dissim_s:.6f}", flush=True)
        print(f"  Control: cos_sim={upper_c.mean():.6f}, dissim={dissim_c:.6f}", flush=True)
        print(f"  d_diff = {d_diff:.8f}", flush=True)

    break

del m; torch.cuda.empty_cache()
print("\nDONE - check the d_diff values above", flush=True)
