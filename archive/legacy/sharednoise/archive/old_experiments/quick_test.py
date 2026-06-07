"""Quick test: verify run_v5 training loop works with first config (ng=1, ff=12811)."""
import torch, torch.nn as nn, torch.nn.functional as F, time, os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
from torch.utils.data import DataLoader, Dataset

print("Loading data...", flush=True)
with open("/root/autodl-tmp/wikitext/train.txt") as f: text = f.read()
chars = sorted(list(set(text)))
vocab = {c: i+1 for i, c in enumerate(chars)}
vocab["<unk>"] = 0
VS = len(vocab)
t1 = text[:2000000]
t2 = text[2000000:2100000]
print(f"Vocab={VS}, t1={len(t1)}, t2={len(t2)}", flush=True)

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
    for i, (x, y) in enumerate(zip(xs, ys)): px[i,:len(x)] = x; py[i,:len(y)] = y
    return px, py

tl = DataLoader(CDS(t1), batch_size=8, shuffle=True, collate_fn=coll)
vl = DataLoader(CDS(t2), batch_size=8, shuffle=False, collate_fn=coll)
print(f"DataLoader: train={len(tl)} batches, val={len(vl)} batches", flush=True)

class B(nn.Module):
    def __init__(self, dm, nh, ff):
        super().__init__()
        self.attn = nn.MultiheadAttention(dm, nh, batch_first=True)
        self.ln1 = nn.LayerNorm(dm); self.ln2 = nn.LayerNorm(dm)
        self.mlp = nn.Sequential(nn.Linear(dm, ff), nn.GELU(), nn.Linear(ff, dm))
    def forward(self, x):
        a, _ = self.attn(self.ln1(x), self.ln1(x), self.ln1(x))
        return x + a + self.mlp(self.ln2(x + a))

class M(nn.Module):
    def __init__(self, vs, dm, nh, nl, ng, ff, ml=128):
        super().__init__()
        self.dm=dm; self.nh=nh; self.nl=nl; self.ng=ng; self._ml=ml
        self.embed=nn.Embedding(vs,dm); self.pos=nn.Embedding(ml,dm)
        self.blocks=nn.ModuleList([B(dm,nh,ff) for _ in range(ng)])
        self.ln_f=nn.LayerNorm(dm); self.head=nn.Linear(dm,vs)
    def forward(self, x):
        B,S=x.shape; S=min(S,self._ml); x=x[:,:S]
        h=self.embed(x)+self.pos(torch.arange(S,device=x.device).unsqueeze(0))
        for g in range(self.ng):
            for _ in range(self.nl//self.ng): h=self.blocks[g](h)
        return self.head(self.ln_f(h))

print("Creating model (ng=1, ff=12811)...", flush=True)
m = M(VS, 768, 12, 48, 1, 12811, 128).cuda()
ap = sum(p.numel() for p in m.parameters())
print(f"Model: {ap/1e6:.1f}M params", flush=True)

# Quick train + val
print("Starting 10 training steps...", flush=True)
m.train()
opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.1)
it = iter(tl)
vs_out = m.head.out_features
t0 = time.time()
for step in range(10):
    try: x, y = next(it)
    except StopIteration: it = iter(tl); x, y = next(it)
    x, y = x.cuda(), y.cuda()
    loss = F.cross_entropy(m(x).reshape(-1, vs_out), y.reshape(-1))
    opt.zero_grad(); loss.backward(); opt.step()
print(f"10 steps: {time.time()-t0:.1f}s, final loss={loss.item():.4f}", flush=True)

print("Full validation...", flush=True)
t0 = time.time()
m.eval(); tl2, tt = 0.0, 0
with torch.no_grad():
    for xv, yv in vl:
        xv, yv = xv.cuda(), yv.cuda()
        lo = m(xv)
        tl2 += F.cross_entropy(lo.reshape(-1, vs_out), yv.reshape(-1)).item() * yv.numel()
        tt += yv.numel()
ppl = tl2/tt
print(f"Full val ({tt} tokens) ppl={ppl:.4f}, {time.time()-t0:.1f}s", flush=True)

# 500-step test
print("500-step training test with 1 validation...", flush=True)
del m; torch.cuda.empty_cache()
m2 = M(VS, 768, 12, 48, 1, 12811, 128).cuda()
opt2 = torch.optim.AdamW(m2.parameters(), lr=1e-3, weight_decay=0.1)
it2 = iter(tl)
best_v = float("inf")
t0 = time.time()
for step in range(501):
    m2.train()
    try: x, y = next(it2)
    except StopIteration: it2 = iter(tl); x, y = next(it2)
    x, y = x.cuda(), y.cuda()
    loss = F.cross_entropy(m2(x).reshape(-1, vs_out), y.reshape(-1))
    opt2.zero_grad(); loss.backward(); opt2.step()
    if step % 150 == 0:
        m2.eval(); tl2, tt = 0.0, 0
        with torch.no_grad():
            for xv, yv in vl:
                xv, yv = xv.cuda(), yv.cuda()
                lo = m2(xv)
                tl2 += F.cross_entropy(lo.reshape(-1, vs_out), yv.reshape(-1)).item() * yv.numel()
                tt += yv.numel()
        ppl = tl2/tt
        if ppl < best_v: best_v = ppl
        print(f"  step {step}: val_ppl={ppl:.4f} best={best_v:.4f} ({time.time()-t0:.0f}s)", flush=True)
print(f"Total: {time.time()-t0:.0f}s, best_val_ppl={best_v:.4f}", flush=True)

del m2; torch.cuda.empty_cache()
print("DONE - training loop verified!", flush=True)
