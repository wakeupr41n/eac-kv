"""Debug: compare d_diff on trained vs untrained model."""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np
from torch.utils.data import DataLoader, Dataset

with open("/root/autodl-tmp/wikitext/train.txt") as f: text = f.read()
chars = sorted(list(set(text)))
vocab = {c: i+1 for i, c in enumerate(chars)}
vocab["<unk>"] = 0
VS = len(vocab)
t1 = text[:2000000]; t2 = text[2000000:2100000]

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

tl = DataLoader(CDS(t1), batch_size=8, shuffle=True, collate_fn=coll)
vl = DataLoader(CDS(t2), batch_size=8, shuffle=False, collate_fn=coll)

class B(nn.Module):
    def __init__(self, dm, nh, ff): super().__init__(); self.attn=nn.MultiheadAttention(dm,nh,batch_first=True); self.ln1=nn.LayerNorm(dm); self.ln2=nn.LayerNorm(dm); self.mlp=nn.Sequential(nn.Linear(dm,ff),nn.GELU(),nn.Linear(ff,dm))
    def forward(self, x): a,_=self.attn(self.ln1(x),self.ln1(x),self.ln1(x)); return x+a+self.mlp(self.ln2(x+a))

class M(nn.Module):
    def __init__(self, vs, dm, nh, nl, ng, ff, ml=128): super().__init__(); self.dm=dm;self.nh=nh;self.nl=nl;self.ng=ng;self._ml=ml; self.embed=nn.Embedding(vs,dm);self.pos=nn.Embedding(ml,dm); self.blocks=nn.ModuleList([B(dm,nh,ff) for _ in range(ng)]); self.ln_f=nn.LayerNorm(dm);self.head=nn.Linear(dm,vs)
    def forward(self, x): B,S=x.shape;S=min(S,self._ml);x=x[:,:S];h=self.embed(x)+self.pos(torch.arange(S,device=x.device).unsqueeze(0)); _ = [[h := self.blocks[g](h) for _ in range(self.nl//self.ng)] for g in range(self.ng)]; return self.head(self.ln_f(h))

@torch.no_grad()
def compute_dd_stats(m, vl, nb=12, noise_std=0.50):
    """Exact replica of mdd_multi logic, printing debug."""
    m.eval(); nl=m.nl; dm=m.dm
    bd_list, sd_list, cd_list = [], [], []

    for i, (x, _) in enumerate(vl):
        if i >= nb: break
        x = x.cuda(); S = min(x.shape[1], m._ml); x = x[:,:S]
        h = m.embed(x) + m.pos(torch.arange(S, device="cuda").unsqueeze(0))
        o = []
        for g in range(m.ng):
            for _ in range(nl // m.ng): h = m.blocks[g](h); o.append(h.mean(dim=1))
        st = torch.stack(o, dim=1)

        xn_b = F.normalize(st.float(), dim=-1)
        sim_b = xn_b @ xn_b.transpose(-2, -1)
        msk = torch.triu(torch.ones(nl, nl, device=sim_b.device), diagonal=1)
        npairs = nl*(nl-1)/2
        bd_val = (1.0 - (sim_b * msk.unsqueeze(0)).sum(dim=(1,2)) / npairs).cpu().numpy()

        sn = torch.randn(1, dm, device="cuda").repeat(nl, 1) * noise_std
        cn = torch.randn(nl, dm, device="cuda") * noise_std

        xn_s = F.normalize((st + sn.unsqueeze(0)).float(), dim=-1)
        sim_s = xn_s @ xn_s.transpose(-2, -1)
        sd_val = (1.0 - (sim_s * msk.unsqueeze(0)).sum(dim=(1,2)) / npairs).cpu().numpy()

        xn_c = F.normalize((st + cn.unsqueeze(0)).float(), dim=-1)
        sim_c = xn_c @ xn_c.transpose(-2, -1)
        cd_val = (1.0 - (sim_c * msk.unsqueeze(0)).sum(dim=(1,2)) / npairs).cpu().numpy()

        if i == 0:
            print(f"  Batch 0: bd={bd_val.mean():.6f} sd={sd_val.mean():.6f} cd={cd_val.mean():.6f}")
            print(f"  d_diff per item: {(cd_val-sd_val)[:4]}")

        bd_list.extend(bd_val); sd_list.extend(sd_val); cd_list.extend(cd_val)

    ba=np.array(bd_list); sa=np.array(sd_list); ca=np.array(cd_list)
    diff=ca-sa
    print(f"  N={len(diff)}, mean(diff)={np.mean(diff):.8f}, std(diff)={np.std(diff):.6f}")
    print(f"  mean(ca)={np.mean(ca):.6f}, mean(sa)={np.mean(sa):.6f}")
    print(f"  mean(ba)={np.mean(ba):.6f}")
    return float(np.mean(diff))

print("=== UNTRAINED MODEL (ng=2) ===")
m_untrained = M(VS, 768, 12, 48, 2, 5636, 128).cuda()
dd_untrained = compute_dd_stats(m_untrained, vl, nb=12, noise_std=0.50)
print(f"raw_dd (untrained) = {dd_untrained:.8f}")
del m_untrained; torch.cuda.empty_cache()

print("\n=== TRAINING FOR 500 STEPS (ng=2) ===")
m_trained = M(VS, 768, 12, 48, 2, 5636, 128).cuda()
opt = torch.optim.AdamW(m_trained.parameters(), lr=1e-3, weight_decay=0.1)
it = iter(tl)
vs_out = m_trained.head.out_features
for step in range(501):
    m_trained.train()
    try: x, y = next(it)
    except StopIteration: it = iter(tl); x, y = next(it)
    x, y = x.cuda(), y.cuda()
    loss = F.cross_entropy(m_trained(x).reshape(-1, vs_out), y.reshape(-1))
    opt.zero_grad(); loss.backward(); opt.step()
print(f"Training done. Final loss={loss.item():.4f}")

print("\n=== TRAINED MODEL (ng=2) ===")
dd_trained = compute_dd_stats(m_trained, vl, nb=12, noise_std=0.50)
print(f"raw_dd (trained) = {dd_trained:.8f}")
del m_trained; torch.cuda.empty_cache()

print("\n=== COMPARISON ===")
print(f"Untrained: {dd_untrained:.8f}")
print(f"Trained:   {dd_trained:.8f}")
print(f"Ratio:     {dd_trained/max(dd_untrained,1e-10):.2f}x")
