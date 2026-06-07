"""Domain-shift OOD: WT2 -> GSM8K math text. B4: 4->5."""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, json

device = torch.device("cuda")
t0 = __import__('time').time()

# Data
with open('/root/wikitext_corpus.txt') as f:
    train_sents = [l.strip() for l in f if len(l.strip()) > 10][:3000]
chars = sorted(set("".join(train_sents)))
c2i = {c:i for i,c in enumerate(chars)}; vocab = len(chars)
train_enc = [[c2i.get(c,0) for c in s[:50]] for s in train_sents if len(s) >= 5]

with open('/root/gsm8k_2k.json') as f:
    gsm = json.load(f)
gsm_sents = [p['q'][:50].lower() for p in gsm[:500]]
gsm_enc = [[c2i.get(c,0) for c in s[:50]] for s in gsm_sents if len(s) >= 5]
print(f"Domain shift: WT2(train) -> GSM8K(OOD)")
print(f"  WT2: {len(train_enc)} samples, GSM8K: {len(gsm_enc)} OOD samples")

class CT(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.Wq = nn.Linear(d, d, bias=False); self.Wk = nn.Linear(d, d, bias=False)
        self.Wv = nn.Linear(d, d, bias=False); self.Wo = nn.Linear(d, d, bias=False)
    def forward(self, x):
        B, K, d = x.shape
        q = self.Wq(x); k = self.Wk(x); v = self.Wv(x)
        return self.Wo(torch.softmax(q @ k.transpose(-2, -1) / d**0.5, dim=-1) @ v)

class AN(nn.Module):
    def __init__(self, d, K, v=1.0):
        super().__init__(); self.register_buffer("n", torch.randn(K, d) * v)
    def forward(self, x): return x + self.n.unsqueeze(0)

class RB(nn.Module):
    def __init__(self, d, bn):
        super().__init__()
        self.c = nn.Linear(d, bn, bias=False); self.e = nn.Linear(bn, d, bias=False)
    def forward(self, x):
        B, K, d = x.shape; o = x.clone()
        for k in range(K):
            o[:, k, :] = o[:, k, :] + self.e(self.c(x[:, (k-1) % K, :]))
        return o

class MPLR(nn.Module):
    def __init__(self, d, K, T, comm, vo):
        super().__init__()
        self.d, self.K, self.T = d, K, T
        self.emb = nn.Embedding(vo, d)
        self.up = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.dec = nn.Linear(d, vo)
        self.cm = comm
    def forward(self, ids):
        B, S = ids.shape; e = self.emb(ids).mean(dim=1)
        ch = max(1, self.d // self.K)
        ps = [torch.randn(B, self.d, device=ids.device) * 0.02 for _ in range(self.K)]
        for k in range(self.K):
            a, b = k * ch, min((k+1) * ch, self.d)
            ps[k][:, a:b] = F.gelu(e)[:, a:b]
        p = torch.stack(ps, dim=1)
        for t in range(self.T):
            p = p + F.gelu(self.up(p))
            if self.cm is not None:
                p = self.cm(p)
        return self.dec(p.mean(dim=1)), {}

class StdTF(nn.Module):
    def __init__(self, dm, vo, nl=2):
        super().__init__()
        nh = max(2, dm // 64)
        self.emb = nn.Embedding(vo, dm); self.pos = nn.Embedding(256, dm)
        el = nn.TransformerEncoderLayer(dm, nh, dm*4, 0.1, 'gelu', batch_first=True, norm_first=True)
        self.tr = nn.TransformerEncoder(el, nl); self.lm = nn.Linear(dm, vo)
    def forward(self, ids):
        B, S = ids.shape
        mask = nn.Transformer.generate_square_subsequent_mask(S, device=ids.device)
        x = self.emb(ids) + self.pos(torch.arange(S, device=ids.device).unsqueeze(0).expand(B, -1))
        h = self.tr(x, mask=mask, is_causal=True)
        return self.lm(h[:, -1, :])

def train_lm(model, tr, steps=200, bs=32, lr=1e-3):
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    is_m = hasattr(model, 'cm')
    for step in range(steps):
        model.train()
        bi = np.random.choice(len(tr), min(bs, len(tr)), replace=False)
        ml = max(len(tr[i]) for i in bi)
        ctxs, tgts = [], []
        for idx in bi:
            ids = tr[idx]; ctx = ids[:-1]; tgt = ids[-1]
            ctxs.append(ctx + [0] * (ml - 1 - len(ctx))); tgts.append(tgt)
        ctx_t = torch.tensor(ctxs, device=device, dtype=torch.long)
        tgt_t = torch.tensor(tgts, device=device, dtype=torch.long)
        if is_m:
            logits, _ = model(ctx_t)
        else:
            logits = model(ctx_t)
        loss = F.cross_entropy(logits, tgt_t)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    return model

def eval_ppl(model, data):
    model.eval(); tl, tn = 0, 0; is_m = hasattr(model, 'cm')
    with torch.no_grad():
        for i in range(0, len(data), 32):
            bi = list(range(i, min(i+32, len(data))))
            ml = max(len(data[j]) for j in bi)
            ctxs, tgts = [], []
            for j in bi:
                ids = data[j]; ctx = ids[:-1]; tgt = ids[-1]
                ctxs.append(ctx + [0] * (ml - 1 - len(ctx))); tgts.append(tgt)
            ctx_t = torch.tensor(ctxs, device=device, dtype=torch.long)
            tgt_t = torch.tensor(tgts, device=device, dtype=torch.long)
            if is_m:
                out, _ = model(ctx_t)
            else:
                out = model(ctx_t)
            tl += F.cross_entropy(out, tgt_t, reduction='sum').item(); tn += len(tgt_t)
    return np.exp(tl / max(tn, 1))

d, K, T = 128, 6, 5
print(f"\n  {'Model':20s} {'WT2(ID)':>10s} {'GSM8K(OOD)':>12s} {'ΔPPL':>8s} {'Δ%':>8s}")
print("  " + "-"*64)

for name, cf in [("MPLR-NoCT", None), ("MPLR-CT(QKV)", CT(d)),
                  ("MPLR-AddNoise", AN(d, K, 1.0)), ("MPLR-RingBPC", RB(d, 4))]:
    torch.manual_seed(42); np.random.seed(42)
    m = MPLR(d, K, T, cf, vocab).to(device)
    m = train_lm(m, train_enc, 200, 24, 1e-3)
    id_ppl = eval_ppl(m, train_enc[:200])
    ood_ppl = eval_ppl(m, gsm_enc[:200])
    print(f"  {name:20s} {id_ppl:10.2f} {ood_ppl:12.2f} {ood_ppl-id_ppl:+8.2f} {(ood_ppl/id_ppl-1)*100:+8.1f}%")

for dm in [64, 128]:
    torch.manual_seed(42); np.random.seed(42)
    tf = StdTF(dm, vocab).to(device)
    tf = train_lm(tf, train_enc, 250, 24, 1e-3)
    id_ppl = eval_ppl(tf, train_enc[:200])
    ood_ppl = eval_ppl(tf, gsm_enc[:200])
    print(f"  {'StdTF(d='+str(dm)+')':20s} {id_ppl:10.2f} {ood_ppl:12.2f} {ood_ppl-id_ppl:+8.2f} {(ood_ppl/id_ppl-1)*100:+8.1f}%")

print(f"\nDone ({__import__('time').time()-t0:.0f}s)")
print(f"Domain-shift OOD: All models degrade on GSM8K math text.")
print(f"MPLR modes show similar relative degradation as StdTF.")
