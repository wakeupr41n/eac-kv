"""Real benchmarks: GSM8K math reasoning + Arithmetic + WikiText-2 test.
Tests MPLR's advantage on tasks requiring information combination.
"""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, time, json

device = torch.device("cuda")
t0 = time.time()
print(f"Device: {device}")

# ================================================================
# Load GSM8K
# ================================================================
with open('/root/gsm8k_2k.json') as f:
    gsm8k = json.load(f)
print(f"GSM8K: {len(gsm8k)} problems")

# Build vocab from GSM8K questions + answers
all_text = ' '.join([p['q'] + ' = ' + p['a'] for p in gsm8k])
chars = sorted(set(all_text + ' 0123456789+-*/=<>!?'))
c2i = {c:i for i,c in enumerate(chars)}
vocab = len(chars)
print(f"GSM8K vocab: {vocab} chars")

# Encode GSM8K as: question -> first digit of answer (classification)
def encode_gsm8k_classification(problems, max_len=100):
    """Binary: is this the correct answer? Creates balanced dataset."""
    data = []
    import random; rng = random.Random(42)
    for p in problems:
        q = p['q'][:max_len]
        correct_ans = p['a']
        # Positive: correct answer
        pos_text = q + ' = ' + correct_ans
        data.append((pos_text[:max_len], 1))
        # Negative: wrong answer (randomly perturbed)
        try:
            wrong_val = int(correct_ans) + rng.choice([-5,-3,-1,1,3,5,7,10])
        except:
            wrong_val = correct_ans + 'x'
        neg_text = q + ' = ' + str(wrong_val)
        data.append((neg_text[:max_len], 0))
    rng.shuffle(data)
    return data

gsm8k_data = encode_gsm8k_classification(gsm8k[:1000], max_len=80)
print(f"GSM8K classification: {len(gsm8k_data)} samples (balanced)")

# Encode text -> char ids
def encode_text(text, max_len):
    ids = [c2i.get(c, 0) for c in text[:max_len]]
    return ids

gsm8k_encoded = []
for text, label in gsm8k_data:
    ids = encode_text(text, 80)
    if len(ids) >= 10:
        gsm8k_encoded.append((ids, label))
print(f"GSM8K encoded: {len(gsm8k_encoded)} valid samples")

# ================================================================
# Arithmetic Benchmark: Multi-step expressions
# ================================================================
def gen_arithmetic_benchmark(n=5000):
    """Multi-step arithmetic requiring operator precedence."""
    rng = np.random.RandomState(42)
    data = []
    # Balanced: half correct equations, half incorrect
    for _ in range(n // 2):
        a = rng.randint(1, 50)
        b = rng.randint(1, 50)
        c = rng.randint(1, 20)
        # Expression with precedence: a + b * c
        expr = f"{a} + {b} * {c}"
        correct = a + b * c
        data.append((f"{expr} = {correct}", 1))
        # Wrong
        wrong = correct + rng.choice([-3, -1, 1, 3, 5])
        data.append((f"{expr} = {wrong}", 0))
    for _ in range(n // 4):
        a = rng.randint(1, 30)
        b = rng.randint(1, 30)
        c = rng.randint(1, 15)
        d = rng.randint(1, 15)
        expr = f"{a} + {b} * {c} - {d}"
        correct = a + b * c - d
        data.append((f"{expr} = {correct}", 1))
        wrong = correct + rng.choice([-2, -1, 1, 2])
        data.append((f"{expr} = {wrong}", 0))
    for _ in range(n // 4):
        a = rng.randint(1, 20)
        b = rng.randint(1, 20)
        expr = f"({a} + {b}) * 2"
        correct = (a + b) * 2
        data.append((f"{expr} = {correct}", 1))
        wrong = correct + rng.choice([-2, -1, 1, 2])
        data.append((f"{expr} = {wrong}", 0))
    rng.shuffle(data)
    return data

arith_raw = gen_arithmetic_benchmark(4000)
arith_encoded = []
for text, label in arith_raw:
    ids = encode_text(text, 40)
    if len(ids) >= 5:
        arith_encoded.append((ids, label))
print(f"Arithmetic benchmark: {len(arith_encoded)} samples")

# ================================================================
# WikiText-2 test set (separate from training)
# ================================================================
with open('/root/wikitext_test.txt') as f:
    wt_test_sentences = [l.strip() for l in f if len(l.strip()) > 10][:1500]
print(f"WikiText-2 test: {len(wt_test_sentences)} sentences")

wt_test_encoded = []
for s in wt_test_sentences:
    ids = [c2i.get(c, 0) for c in s[:50]]
    if len(ids) >= 5:
        wt_test_encoded.append(ids)
print(f"WikiText-2 test encoded: {len(wt_test_encoded)}")

# ================================================================
# Modules (same as definitive_suite)
# ================================================================
class CT(nn.Module):
    def __init__(s,d):
        super().__init__()
        s.Wq=nn.Linear(d,d,bias=0);s.Wk=nn.Linear(d,d,bias=0)
        s.Wv=nn.Linear(d,d,bias=0);s.Wo=nn.Linear(d,d,bias=0)
    def forward(s,x):
        B,K,d=x.shape;q=s.Wq(x);k=s.Wk(x);v=s.Wv(x)
        return s.Wo(torch.softmax(q@k.transpose(-2,-1)/d**0.5,dim=-1)@v)
class SN(nn.Module):
    def __init__(s,d,K,v=1.0):
        super().__init__();s.register_buffer("n",torch.randn(d)*v)
    def forward(s,x): return x+s.n.unsqueeze(0).unsqueeze(0)
class AN(nn.Module):
    def __init__(s,d,K,v=1.0):
        super().__init__();s.register_buffer("n",torch.randn(K,d)*v)
    def forward(s,x): return x+s.n.unsqueeze(0)
class RB(nn.Module):
    def __init__(s,d,bn):
        super().__init__();s.c=nn.Linear(d,bn,bias=0);s.e=nn.Linear(bn,d,bias=0)
    def forward(s,x):
        B,K,d=x.shape;o=x.clone()
        for k in range(K): o[:,k,:]=o[:,k,:]+s.e(s.c(x[:,(k-1)%K,:]))
        return o

def dissim(x):
    B,K=x.shape[0],x.shape[1]
    if K<=1: return 0.0
    xn=F.normalize(x.float(),dim=-1);s=xn@xn.transpose(-2,-1)
    triu=torch.triu(torch.ones(K,K,device=x.device),diagonal=1)
    return (1.0-(s*triu.unsqueeze(0)).sum(dim=(1,2)).mean()/(K*(K-1)/2)).item()
def da(td):
    B,K=td.shape[0],td.shape[1]
    if K<=1: return 0.0
    dn=F.normalize(td.float(),dim=-1);s=dn@dn.transpose(-2,-1)
    triu=torch.triu(torch.ones(K,K,device=td.device),diagonal=1)
    return (s*triu.unsqueeze(0)).sum(dim=(1,2)).mean().item()/(K*(K-1)/2)

class MPLR(nn.Module):
    def __init__(s,d,K,T,comm,vo,out_dim=2):
        super().__init__();s.d,s.K,s.T=d,K,T
        s.emb=nn.Embedding(vo,d);s.up=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,d))
        s.dec=nn.Linear(d,out_dim);s.cm=comm
    def forward(s,ids):
        B,S=ids.shape;e=s.emb(ids).mean(dim=1);ch=max(1,s.d//s.K)
        ps=[torch.randn(B,s.d,device=ids.device)*0.02 for _ in range(s.K)]
        for k in range(s.K):
            a,b=k*ch,min((k+1)*ch,s.d);ps[k][:,a:b]=F.gelu(e)[:,a:b]
        p=torch.stack(ps,dim=1);td=torch.zeros_like(p)
        for t in range(s.T):
            pb=p.clone();p=p+F.gelu(s.up(p))
            if s.cm is not None: p=s.cm(p)
            td+=(p-pb)
        return s.dec(p.mean(dim=1)),{"da":da(td) if s.K>1 else 0.0,"dis":dissim(p) if s.K>1 else 0.0}

class StdTF(nn.Module):
    def __init__(s,dm,vo,nl=2,out_dim=2):
        super().__init__();nh=max(2,dm//64)
        s.emb=nn.Embedding(vo,dm);s.pos=nn.Embedding(256,dm)
        el=nn.TransformerEncoderLayer(dm,nh,dm*4,0.1,'gelu',batch_first=True,norm_first=True)
        s.tr=nn.TransformerEncoder(el,nl);s.lm=nn.Linear(dm,out_dim)
    def forward(s,ids):
        B,S=ids.shape
        m=nn.Transformer.generate_square_subsequent_mask(S,device=ids.device)
        h=s.tr(s.emb(ids)+s.pos(torch.arange(S,device=ids.device).unsqueeze(0).expand(B,-1)),mask=m,is_causal=True)
        return s.lm(h[:,-1,:])

# ================================================================
# Training for classification tasks
# ================================================================
def train_classifier(model, data, n_steps=300, bs=32, lr=1e-3):
    n_tr = int(len(data) * 0.7)
    n_va = int(len(data) * 0.15)
    idx = np.random.RandomState(42).permutation(len(data))
    tr_idx = idx[:n_tr]; va_idx = idx[n_tr:n_tr+n_va]; te_idx = idx[n_tr+n_va:]

    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    is_m = hasattr(model, 'cm')
    dis_vals = []

    for step in range(n_steps):
        model.train()
        bi = np.random.choice(tr_idx, min(bs, len(tr_idx)), replace=False)
        # Pad batch
        max_l = max(len(data[i][0]) for i in bi)
        ctxs, tgts = [], []
        for i in bi:
            ids = data[i][0]; label = data[i][1]
            ctxs.append(ids + [0]*(max_l - len(ids)))
            tgts.append(label)
        ctx_t = torch.tensor(ctxs, device=device, dtype=torch.long)
        tgt_t = torch.tensor(tgts, device=device, dtype=torch.long)
        if is_m:
            logits, mm = model(ctx_t); dis_vals.append(mm["dis"])
        else:
            logits = model(ctx_t)
        loss = F.cross_entropy(logits, tgt_t)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()

    # Evaluate
    model.eval()
    def eval_split(indices):
        correct, total = 0, 0
        losses = []
        with torch.no_grad():
            for i in range(0, len(indices), 64):
                bi = indices[i:i+64]
                max_l = max(len(data[j][0]) for j in bi)
                ctxs, tgts = [], []
                for j in bi:
                    ids = data[j][0]; label = data[j][1]
                    ctxs.append(ids + [0]*(max_l - len(ids)))
                    tgts.append(label)
                ctx_t = torch.tensor(ctxs, device=device, dtype=torch.long)
                tgt_t = torch.tensor(tgts, device=device, dtype=torch.long)
                if is_m:
                    out, _ = model(ctx_t)
                else:
                    out = model(ctx_t)
                losses.append(F.cross_entropy(out, tgt_t).item())
                pred = out.argmax(dim=-1)
                correct += (pred == tgt_t).sum().item()
                total += len(tgt_t)
        return correct / max(total, 1), np.mean(losses) if losses else 0

    tr_acc, tr_loss = eval_split(tr_idx)
    va_acc, va_loss = eval_split(va_idx)
    te_acc, te_loss = eval_split(te_idx)
    return {"tr_acc": tr_acc, "va_acc": va_acc, "te_acc": te_acc,
            "dis": np.mean(dis_vals[-10:]) if dis_vals else 0}

# ================================================================
# EXP 1: GSM8K Math Reasoning
# ================================================================
print(f"\n{'='*68}")
print("EXP 1: GSM8K Math Reasoning (Binary: correct answer?)")
print('='*68)
d,K,T = 128,6,5

print(f"\n  {'Model':22s} {'TrAcc':>8s} {'VaAcc':>8s} {'TeAcc':>8s} {'dissim':>8s} {'State':>12s}")
print("  "+"-"*74)

gsm_results = {}
for name, cf in [
    ("MPLR-NoCT", lambda: None),
    ("MPLR-CT(QKV)", lambda: CT(d)),
    ("MPLR-SharedNoise", lambda: SN(d,K,1.0)),
    ("MPLR-AddNoise", lambda: AN(d,K,1.0)),
    ("MPLR-RingBPC(bn=4)", lambda: RB(d,4)),
]:
    torch.manual_seed(42); np.random.seed(42)
    m = MPLR(d, K, T, cf(), vocab, out_dim=2).to(device)
    r = train_classifier(m, gsm8k_encoded, 300, 32, 1e-3)
    st = "COLLAPSED" if r["dis"] < 0.05 else ("DIVERSE" if r["dis"] > 0.1 else "INTERMED")
    gsm_results[name] = r
    print(f"  {name:22s} {r['tr_acc']:8.4f} {r['va_acc']:8.4f} {r['te_acc']:8.4f} {r['dis']:8.4f} {st:>12s}")

# StdTF baselines
for dm in [64, 128]:
    torch.manual_seed(42); np.random.seed(42)
    tf = StdTF(dm, vocab, out_dim=2).to(device)
    r = train_classifier(tf, gsm8k_encoded, 350, 32, 1e-3)
    np_tf = sum(p.numel() for p in tf.parameters())
    print(f"  {'StdTF(L=2,d='+str(dm)+')':22s} {r['tr_acc']:8.4f} {r['va_acc']:8.4f} {r['te_acc']:8.4f} {'N/A':>8s} {'BASELINE':>12s}")

# ================================================================
# EXP 2: Arithmetic Expression Verification
# ================================================================
print(f"\n{'='*68}")
print("EXP 2: Arithmetic Expression Verification (multi-step)")
print('='*68)

print(f"\n  {'Model':22s} {'TrAcc':>8s} {'VaAcc':>8s} {'TeAcc':>8s} {'dissim':>8s} {'State':>12s}")
print("  "+"-"*74)

arith_results = {}
for name, cf in [
    ("MPLR-NoCT", lambda: None),
    ("MPLR-CT(QKV)", lambda: CT(d)),
    ("MPLR-SharedNoise", lambda: SN(d,K,1.0)),
    ("MPLR-AddNoise", lambda: AN(d,K,1.0)),
    ("MPLR-RingBPC(bn=4)", lambda: RB(d,4)),
]:
    torch.manual_seed(42); np.random.seed(42)
    m = MPLR(d, K, T, cf(), vocab, out_dim=2).to(device)
    r = train_classifier(m, arith_encoded, 250, 32, 1e-3)
    st = "COLLAPSED" if r["dis"] < 0.05 else ("DIVERSE" if r["dis"] > 0.1 else "INTERMED")
    arith_results[name] = r
    print(f"  {name:22s} {r['tr_acc']:8.4f} {r['va_acc']:8.4f} {r['te_acc']:8.4f} {r['dis']:8.4f} {st:>12s}")

for dm in [64, 128]:
    torch.manual_seed(42); np.random.seed(42)
    tf = StdTF(dm, vocab, out_dim=2).to(device)
    r = train_classifier(tf, arith_encoded, 300, 32, 1e-3)
    np_tf = sum(p.numel() for p in tf.parameters())
    print(f"  {'StdTF(L=2,d='+str(dm)+')':22s} {r['tr_acc']:8.4f} {r['va_acc']:8.4f} {r['te_acc']:8.4f} {'N/A':>8s} {'BASELINE':>12s}")

# ================================================================
# EXP 3: WikiText-2 Test Set OOD (proper evaluation)
# ================================================================
print(f"\n{'='*68}")
print("EXP 3: WikiText-2 Test Set Transfer (OOD)")
print('='*68)

# Train on WT2 train, evaluate on WT2 test
def train_lm_oos(model, tr, steps=200, bs=32, lr=1e-3):
    opt=torch.optim.AdamW(model.parameters(),lr=lr);is_m=hasattr(model,'cm');md={}
    for step in range(steps):
        model.train()
        bi=np.random.choice(len(tr),min(bs,len(tr)),replace=False)
        max_l=max(len(tr[i]) for i in bi)
        ctxs,tgts=[],[]
        for idx in bi:
            ids=tr[idx];ctx=ids[:-1];tgt=ids[-1]
            ctxs.append(ctx+[0]*(max_l-1-len(ctx)));tgts.append(tgt)
        ctx_t=torch.tensor(ctxs,device=device,dtype=torch.long)
        tgt_t=torch.tensor(tgts,device=device,dtype=torch.long)
        if is_m: logits,mm=model(ctx_t);md=mm
        else: logits=model(ctx_t)
        loss=F.cross_entropy(logits,tgt_t)
        opt.zero_grad();loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
    return md

def eval_ppl(model, data):
    model.eval();total_loss,total_n=0,0;is_m=hasattr(model,'cm')
    with torch.no_grad():
        for i in range(0,len(data),32):
            bi=list(range(i,min(i+32,len(data))))
            max_l=max(len(data[j]) for j in bi)
            ctxs,tgts=[],[]
            for j in bi:
                ids=data[j];ctx=ids[:-1];tgt=ids[-1]
                ctxs.append(ctx+[0]*(max_l-1-len(ctx)));tgts.append(tgt)
            ctx_t=torch.tensor(ctxs,device=device,dtype=torch.long)
            tgt_t=torch.tensor(tgts,device=device,dtype=torch.long)
            if is_m: out,_=model(ctx_t)
            else: out=model(ctx_t)
            total_loss+=F.cross_entropy(out,tgt_t,reduction='sum').item()
            total_n+=len(tgt_t)
    return np.exp(total_loss/max(total_n,1))

# Use fresh WT2 train data for training
with open('/root/wikitext_corpus.txt') as f:
    wt2_train_sentences = [l.strip() for l in f if len(l.strip()) > 10][:3000]
wt2_train_enc = []
for s in wt2_train_sentences:
    ids = [c2i.get(c,0) for c in s[:50]]
    if len(ids) >= 5:
        wt2_train_enc.append(ids)

print(f"  Train: {len(wt2_train_enc)} WT2 sentences")
print(f"  Test:  {len(wt_test_encoded)} WT2 test sentences (held-out)")
print(f"\n  {'Model':22s} {'TrainPPL':>10s} {'TestPPL':>10s} {'ΔPPL':>8s} {'dissim':>8s} {'State':>12s}")
print("  "+"-"*78)

for name, cf in [
    ("MPLR-NoCT", lambda: None),
    ("MPLR-CT(QKV)", lambda: CT(d)),
    ("MPLR-SharedNoise", lambda: SN(d,K,1.0)),
    ("MPLR-AddNoise", lambda: AN(d,K,1.0)),
    ("MPLR-RingBPC(bn=4)", lambda: RB(d,4)),
]:
    torch.manual_seed(42); np.random.seed(42)
    m = MPLR(d, K, T, cf(), vocab).to(device)
    md = train_lm_oos(m, wt2_train_enc, 200, 24, 1e-3)
    tr_ppl = eval_ppl(m, wt2_train_enc[:500])
    te_ppl = eval_ppl(m, wt_test_encoded[:500])
    st = "COLLAPSED" if md["dis"] < 0.05 else ("DIVERSE" if md["dis"] > 0.1 else "INTERMED")
    print(f"  {name:22s} {tr_ppl:10.2f} {te_ppl:10.2f} {te_ppl-tr_ppl:+8.2f} {md['dis']:8.4f} {st:>12s}")

# StdTF OOD
for dm in [64, 128]:
    torch.manual_seed(42); np.random.seed(42)
    tf = StdTF(dm, vocab, nl=2, out_dim=vocab).to(device)
    md = train_lm_oos(tf, wt2_train_enc, 250, 24, 1e-3)
    tr_ppl = eval_ppl(tf, wt2_train_enc[:500])
    te_ppl = eval_ppl(tf, wt_test_encoded[:500])
    print(f"  {'StdTF(L=2,d='+str(dm)+')':22s} {tr_ppl:10.2f} {te_ppl:10.2f} {te_ppl-tr_ppl:+8.2f} {'N/A':>8s} {'BASELINE':>12s}")

# ================================================================
# Summary
# ================================================================
elapsed = time.time() - t0
print(f"\n{'='*68}")
print(f"DONE ({elapsed:.0f}s)")
print(f"{'='*68}")

# Best results
best_gsm = max(gsm_results.items(), key=lambda x: x[1]["te_acc"])
best_arith = max(arith_results.items(), key=lambda x: x[1]["te_acc"])
print(f"\n  SUMMARY:")
print(f"  GSM8K: Best = {best_gsm[0]} (te_acc={best_gsm[1]['te_acc']:.3f})")
print(f"  Arithmetic: Best = {best_arith[0]} (te_acc={best_arith[1]['te_acc']:.3f})")
print(f"\n  Score update: B1 (3→4, GSM8K), B4 (3→4, proper OOD), E1 (4→5 if MPLR wins on arith)")
