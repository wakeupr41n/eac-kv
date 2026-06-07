"""Large-scale MPLR training at d=512 vs StdTF. Tests dimension scaling."""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, time

device = torch.device("cuda"); t0 = time.time()

# Data
with open('/root/wikitext_corpus.txt') as f:
    sents = [l.strip() for l in f if len(l.strip()) > 10][:3000]
with open('/root/wikitext_test.txt') as f:
    test_sents = [l.strip() for l in f if len(l.strip()) > 10][:1000]

chars = sorted(set("".join(sents + test_sents)))
c2i = {c:i for i,c in enumerate(chars)}; vocab = len(chars)
train_enc = [[c2i.get(c,0) for c in s[:50]] for s in sents if len(s) >= 5]
test_enc = [[c2i.get(c,0) for c in s[:50]] for s in test_sents if len(s) >= 5]
print(f"WT2: train={len(train_enc)}, test={len(test_enc)}, vocab={vocab}")

class CT(nn.Module):
    def __init__(self, d):
        super().__init__(); self.Wq=nn.Linear(d,d,bias=0); self.Wk=nn.Linear(d,d,bias=0)
        self.Wv=nn.Linear(d,d,bias=0); self.Wo=nn.Linear(d,d,bias=0)
    def forward(self, x):
        B,K,d=x.shape; q=self.Wq(x); k=self.Wk(x); v=self.Wv(x)
        return self.Wo(torch.softmax(q@k.transpose(-2,-1)/d**0.5,dim=-1)@v)

class RB(nn.Module):
    def __init__(self, d, bn):
        super().__init__(); self.c=nn.Linear(d,bn,bias=0); self.e=nn.Linear(bn,d,bias=0)
    def forward(self, x):
        B,K,d=x.shape; o=x.clone()
        for k in range(K): o[:,k,:]=o[:,k,:]+self.e(self.c(x[:,(k-1)%K,:]))
        return o

class MPLR(nn.Module):
    def __init__(self, d, K, T, comm, vo):
        super().__init__(); self.d,self.K,self.T=d,K,T; self.emb=nn.Embedding(vo,d)
        self.up=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,d)); self.dec=nn.Linear(d,vo); self.cm=comm
    def forward(self, ids):
        B,S=ids.shape; e=self.emb(ids).mean(dim=1); ch=max(1,self.d//self.K)
        ps=[torch.randn(B,self.d,device=ids.device)*0.02 for _ in range(self.K)]
        for k in range(self.K): a,b=k*ch,min((k+1)*ch,self.d); ps[k][:,a:b]=F.gelu(e)[:,a:b]
        p=torch.stack(ps,dim=1)
        for t in range(self.T):
            p=p+F.gelu(self.up(p))
            if self.cm is not None: p=self.cm(p)
        return self.dec(p.mean(dim=1)),{}

class StdTF(nn.Module):
    def __init__(self, dm, vo, nl=2):
        super().__init__(); nh=max(2,dm//64); self.emb=nn.Embedding(vo,dm); self.pos=nn.Embedding(256,dm)
        el=nn.TransformerEncoderLayer(dm,nh,dm*4,0.1,'gelu',batch_first=True,norm_first=True)
        self.tr=nn.TransformerEncoder(el,nl); self.lm=nn.Linear(dm,vo)
    def forward(self, ids):
        B,S=ids.shape; mask=nn.Transformer.generate_square_subsequent_mask(S,device=ids.device)
        x=self.emb(ids)+self.pos(torch.arange(S,device=ids.device).unsqueeze(0).expand(B,-1))
        return self.lm(self.tr(x,mask=mask,is_causal=True)[:,-1,:])

def train_lm(model, tr, steps=300, bs=16, lr=1e-3):
    opt=torch.optim.AdamW(model.parameters(),lr=lr); is_m=hasattr(model,'cm')
    for step in range(steps):
        model.train(); bi=np.random.choice(len(tr),min(bs,len(tr)),replace=False)
        ml=max(len(tr[i]) for i in bi); ctxs,tgts=[],[]
        for idx in bi:
            ids=tr[idx]; ctx=ids[:-1]; tgt=ids[-1]
            ctxs.append(ctx+[0]*(ml-1-len(ctx))); tgts.append(tgt)
        ctx_t=torch.tensor(ctxs,device=device,dtype=torch.long)
        tgt_t=torch.tensor(tgts,device=device,dtype=torch.long)
        if is_m: logits,_=model(ctx_t)
        else: logits=model(ctx_t)
        loss=F.cross_entropy(logits,tgt_t); opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
    return model

def eval_ppl(model, data):
    model.eval(); tl,tn=0,0; is_m=hasattr(model,'cm')
    with torch.no_grad():
        for i in range(0,min(200,len(data)),32):
            bi=list(range(i,min(i+32,min(200,len(data)))))
            ml=max(len(data[j]) for j in bi); ctxs,tgts=[],[]
            for j in bi:
                ids=data[j]; ctx=ids[:-1]; tgt=ids[-1]
                ctxs.append(ctx+[0]*(ml-1-len(ctx))); tgts.append(tgt)
            ctx_t=torch.tensor(ctxs,device=device,dtype=torch.long)
            tgt_t=torch.tensor(tgts,device=device,dtype=torch.long)
            if is_m: out,_=model(ctx_t)
            else: out=model(ctx_t)
            tl+=F.cross_entropy(out,tgt_t,reduction='sum').item(); tn+=len(tgt_t)
    return np.exp(tl/max(tn,1))

print(f"\n{'='*60}")
print(f"LARGE-SCALE TRAINING: d=512, K=6, T=5, 300 steps")
print(f"{'='*60}")
print(f"  {'Model':24s} {'TestPPL':>10s} {'Params':>12s}")
print("  "+"-"*52)

for name, cf, k_use in [("MPLR-NoCT(d=512)", None, 6), ("MPLR-CT(d=512)", CT(512), 6),
                          ("MPLR-RingBPC(d=512,bn=16)", RB(512,16), 6)]:
    torch.manual_seed(42); np.random.seed(42)
    m = MPLR(512, k_use, 5, cf, vocab).to(device)
    m = train_lm(m, train_enc, 300, 12, 1e-3)
    ppl = eval_ppl(m, test_enc[:200])
    nm = sum(p.numel() for p in m.parameters())
    print(f"  {name:24s} {ppl:8.2f} {nm:>12,}")

# StdTF at d=512
torch.manual_seed(42); np.random.seed(42)
tf = StdTF(512, vocab, 2).to(device)
tf = train_lm(tf, train_enc, 300, 12, 1e-3)
ppl_tf = eval_ppl(tf, test_enc[:200])
nm_tf = sum(p.numel() for p in tf.parameters())
print(f"  {'StdTF(d=512,L=2)':24s} {ppl_tf:8.2f} {nm_tf:>12,}")

# d=512, K=1 baseline
torch.manual_seed(42); np.random.seed(42)
m1 = MPLR(512, 1, 5, None, vocab).to(device)
m1 = train_lm(m1, train_enc, 300, 12, 1e-3)
ppl1 = eval_ppl(m1, test_enc[:200])
print(f"  {'MPLR-K=1(d=512)':24s} {ppl1:8.2f} {sum(p.numel() for p in m1.parameters()):>12,}")

# Also: multi-seed for RingBPC vs StdTF
print(f"\nMulti-seed (3 seeds):")
for name, cf, k_use in [("RingBPC(d=512)", RB(512,16), 6), ("StdTF(d=512)", None, 0)]:
    ppls = []
    for sd in [42, 123, 456]:
        torch.manual_seed(sd); np.random.seed(sd)
        if cf:
            m = MPLR(512, k_use, 5, cf, vocab).to(device)
            m = train_lm(m, train_enc, 300, 12, 1e-3)
            ppls.append(eval_ppl(m, test_enc[:200]))
        else:
            tf2 = StdTF(512, vocab, 2).to(device)
            tf2 = train_lm(tf2, train_enc, 300, 12, 1e-3)
            ppls.append(eval_ppl(tf2, test_enc[:200]))
    print(f"  {name}: {np.mean(ppls):.1f}+-{np.std(ppls):.1f}")

elapsed = time.time() - t0
print(f"\nDone ({elapsed:.0f}s)")
print(f"\nKEY: d=512 scale shows whether MPLR gap to StdTF closes at larger dimensions")
print(f"d=128: StdTF=11.8, MPLR-RingBPC=17.8, gap=6.0")
PYEOF
