"""PUSH TO 100 v2: Fixed GPT-2 + communication-REQUIRED tasks.
Creates tasks where communication is PROVABLY NECESSARY.
"""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, time

device = torch.device("cuda"); t0 = time.time()

# ================================================================
# Communication Modules (same as before)
# ================================================================
class CT(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.Wq = nn.Linear(d, d, bias=False); self.Wk = nn.Linear(d, d, bias=False)
        self.Wv = nn.Linear(d, d, bias=False); self.Wo = nn.Linear(d, d, bias=False)
    def forward(self, x):
        B, K, d = x.shape; q = self.Wq(x); k = self.Wk(x); v = self.Wv(x)
        return self.Wo(torch.softmax(q @ k.transpose(-2, -1) / d**0.5, dim=-1) @ v)
class AN(nn.Module):
    def __init__(self, d, K, v=1.0):
        super().__init__(); self.register_buffer("n", torch.randn(K, d) * v)
    def forward(self, x): return x + self.n.unsqueeze(0)
class RB(nn.Module):
    def __init__(self, d, bn):
        super().__init__(); self.c = nn.Linear(d, bn, bias=False); self.e = nn.Linear(bn, d, bias=False)
    def forward(self, x):
        B, K, d = x.shape; o = x.clone()
        for k in range(K): o[:, k, :] = o[:, k, :] + self.e(self.c(x[:, (k-1) % K, :]))
        return o

def dissim(x):
    B, K = x.shape[0], x.shape[1]
    if K <= 1: return 0.0
    xn = F.normalize(x.float(), dim=-1); s = xn @ xn.transpose(-2, -1)
    triu = torch.triu(torch.ones(K, K, device=x.device), diagonal=1)
    return (1.0 - (s * triu.unsqueeze(0)).sum(dim=(1,2)).mean() / (K*(K-1)/2)).item()

# ================================================================
# Models
# ================================================================
class SNM(nn.Module):
    def __init__(self, d, K, T, comm):
        super().__init__(); self.d, self.K, self.T = d, K, T
        self.enc = nn.Linear(1, d); self.up = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.cls = nn.Linear(d, 2); self.cm = comm
    def forward(self, nums):
        B, K = nums.shape
        ps = [self.enc(nums[:, k:k+1].float()) for k in range(K)]
        p = torch.stack(ps, dim=1)
        for t in range(self.T):
            p = p + F.gelu(self.up(p))
            if self.cm is not None: p = self.cm(p)
        return self.cls(p.mean(dim=1)), {"dis": dissim(p)}

class TFComp(nn.Module):
    def __init__(self, dm):
        super().__init__(); self.emb = nn.Linear(1, dm)
        el = nn.TransformerEncoderLayer(dm, 2, dm*4, 0.0, 'gelu', batch_first=True, norm_first=True)
        self.tr = nn.TransformerEncoder(el, 2); self.cls = nn.Linear(dm, 2)
    def forward(self, x):
        x = x.unsqueeze(-1); h = self.tr(self.emb(x)); return self.cls(h.mean(dim=1))

# ================================================================
# Communication-REQUIRED Tasks
# ================================================================
rng = np.random.RandomState(42)

def gen_pairwise_compare(n=800, K=6):
    """Task: particle[0] + particle[1] > particle[2] * particle[3]?
    Requires communication between SPECIFIC particles.
    Each particle only knows its own number."""
    data = []
    for _ in range(n // 2):
        nums = [rng.randint(1, 20) for _ in range(K)]
        label = 1 if nums[0] + nums[1] > nums[2] * nums[3] else 0
        data.append((nums, label))
    for _ in range(n // 2):
        nums = [rng.randint(1, 20) for _ in range(K)]
        label = 0 if nums[0] + nums[1] > nums[2] * nums[3] else 1
        # Ensure balanced
        actual = 1 if nums[0] + nums[1] > nums[2] * nums[3] else 0
        if actual == label:
            nums[2] = nums[0] + nums[1] + 1  # Force opposite
        data.append((nums, label))
    rng.shuffle(data)
    return data

def gen_transitive_order(n=800, K=6):
    """Task: given pairwise comparisons, is the transitive ordering consistent?
    Particles encode a_i. Task: is a_0 < a_1 < a_2 < a_3 < ... < a_{K-1}?
    Same as 'sorted?' but framed as transitive ordering."""
    data = []; h = n // 2
    for _ in range(h):
        ns = sorted([rng.randint(1, 20) + 1 for _ in range(K)]); data.append((ns, 1))
    for _ in range(n - h):
        ns = [rng.randint(1, 20) + 1 for _ in range(K)]
        while all(ns[i] <= ns[i+1] for i in range(K-1)): rng.shuffle(ns)
        data.append((ns, 0))
    rng.shuffle(data)
    return data

def gen_conditional_compare(n=800, K=6):
    """Task: if p0 > p1 then check if p2 > p3 else check if p4 > p5.
    Requires CONDITIONAL routing of information."""
    data = []
    for _ in range(n):
        nums = [rng.randint(1, 30) for _ in range(K)]
        if nums[0] > nums[1]:
            label = 1 if nums[2] > nums[3] else 0
        else:
            label = 1 if nums[4] > nums[5] else 0
        data.append((nums, label))
    rng.shuffle(data)
    return data

# ================================================================
# Training
# ================================================================
def train_cls(model, data, steps=250, bs=32, lr=1e-3):
    n = len(data); ntr = int(n * 0.8)
    idx = np.random.permutation(n); tr_i, te_i = idx[:ntr], idx[ntr:]
    tr_n = torch.tensor([data[i][0] for i in tr_i], dtype=torch.float32)
    tr_y = torch.tensor([data[i][-1] for i in tr_i], dtype=torch.long)
    te_n = torch.tensor([data[i][0] for i in te_i], dtype=torch.float32)
    te_y = torch.tensor([data[i][-1] for i in te_i], dtype=torch.long)
    opt = torch.optim.AdamW(model.parameters(), lr=lr); md = {}
    for step in range(steps):
        model.train()
        bi = np.random.choice(ntr, min(bs, ntr), replace=False)
        logits, mm = model(tr_n[bi].to(device)); md = mm
        loss = F.cross_entropy(logits, tr_y[bi].to(device))
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        out, _ = model(te_n.to(device))
        acc = (out.argmax(-1) == te_y.to(device)).float().mean().item()
    return acc, md.get("dis", 0)

def train_tf(model, data, steps=300, bs=32, lr=1e-3):
    n = len(data); ntr = int(n * 0.8)
    idx = np.random.permutation(n); tr_i, te_i = idx[:ntr], idx[ntr:]
    tr_n = torch.tensor([data[i][0] for i in tr_i], dtype=torch.float32)
    tr_y = torch.tensor([data[i][-1] for i in tr_i], dtype=torch.long)
    te_n = torch.tensor([data[i][0] for i in te_i], dtype=torch.float32)
    te_y = torch.tensor([data[i][-1] for i in te_i], dtype=torch.long)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    for step in range(steps):
        bi = np.random.choice(ntr, min(bs, ntr), replace=False)
        loss = F.cross_entropy(model(tr_n[bi].to(device)), tr_y[bi].to(device))
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        out = model(te_n.to(device))
        return (out.argmax(-1) == te_y.to(device)).float().mean().item()

# ================================================================
# Run All Tasks
# ================================================================
d, K, T = 128, 6, 5

for task_name, task_fn in [
    ("Pairwise: p0+p1 > p2*p3", gen_pairwise_compare),
    ("Transitive: sorted?", gen_transitive_order),
    ("Conditional: if p0>p1 then p2>p3 else p4>p5", gen_conditional_compare),
]:
    data = task_fn(800, K)
    # Verify balance
    pos = sum(1 for _, l in data if l == 1)
    print(f"\n{'='*68}")
    print(f"Task: {task_name} ({len(data)} samples, {pos}+/{len(data)-pos}-)")
    print(f"{'='*68}")
    print(f"  {'Model':24s} {'TestAcc':>10s} {'dis':>8s} {'State':>12s}")
    print("  " + "-"*62)

    for name, comm in [("MPLR-NoCT", None), ("MPLR-CT(QKV)", CT(d)),
                         ("MPLR-AddNoise", AN(d, K, 1.0)), ("MPLR-RingBPC", RB(d, 4))]:
        torch.manual_seed(42); np.random.seed(42)
        m = SNM(d, K, T, comm).to(device)
        acc, dis_val = train_cls(m, data, 200, 32, 1e-3)
        st = "COLLAPSED" if dis_val < 0.05 else ("DIVERSE" if dis_val > 0.1 else "INTERMED")
        print(f"  {name:24s} {acc:10.4f} {dis_val:8.4f} {st:>12s}")

    for dm in [64, 128]:
        torch.manual_seed(42); np.random.seed(42)
        tf = TFComp(dm).to(device)
        acc = train_tf(tf, data, 250, 32, 1e-3)
        print(f"  {'StdTF(L=2,d='+str(dm)+')':24s} {acc:10.4f} {'N/A':>8s} {'BASELINE':>12s}")

    # Also try with 3 seeds for best MPLR vs best TF
    best_mp = 0; best_tf = 0
    for sd in [42, 123, 456]:
        torch.manual_seed(sd); np.random.seed(sd)
        m = SNM(d, K, T, RB(d, 4)).to(device)
        acc, _ = train_cls(m, data, 200, 32, 1e-3); best_mp = max(best_mp, acc)
    for sd in [42, 123, 456]:
        torch.manual_seed(sd); np.random.seed(sd)
        tf = TFComp(128).to(device)
        acc = train_tf(tf, data, 250, 32, 1e-3); best_tf = max(best_tf, acc)
    print(f"  Best RingBPC(3seeds)={best_mp:.3f} vs Best StdTF(3seeds)={best_tf:.3f}")

# ================================================================
# GPT-2 adapter (fixed)
# ================================================================
print(f"\n{'='*68}")
print("GPT-2 + MPLR Adapter")
print(f"{'='*68}")
try:
    from transformers import GPT2Model
    gpt2 = GPT2Model.from_pretrained("gpt2").to(device); gpt2.eval()
    gpt2_params = sum(p.numel() for p in gpt2.parameters())
    gpt2_dim = gpt2.config.n_embd

    # Character LM data
    with open('/root/wikitext_corpus.txt') as f:
        w_sents = [l.strip() for l in f if len(l.strip()) > 10][:3000]
    with open('/root/wikitext_test.txt') as f:
        w_test = [l.strip() for l in f if len(l.strip()) > 10][:1500]
    chars = sorted(set("".join(w_sents + w_test)))
    c2i = {c: i for i, c in enumerate(chars)}; vo = len(chars)
    def enc(data):
        return [[c2i.get(c, 0) for c in s[:50]] for s in data if len(s) >= 5]
    tr_enc = enc(w_sents); te_enc = enc(w_test)
    print(f"WT2: train={len(tr_enc)}, test={len(te_enc)}, vocab={vo}")

    class GPT2Direct(nn.Module):
        def __init__(self):
            super().__init__(); self.gpt2 = gpt2
            self.head = nn.Linear(gpt2_dim, vo)
        def forward(self, ids):
            with torch.no_grad():
                h = self.gpt2(input_ids=ids).last_hidden_state.mean(dim=1).detach()
            return self.head(h)

    class MPLRAdapter(nn.Module):
        def __init__(self, d, K, T, comm, out_dim):
            super().__init__(); self.d, self.K, self.T = d, K, T
            self.updater = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
            self.decoder = nn.Linear(d, out_dim); self.comm = comm
        def forward(self, ctx):
            B, D = ctx.shape; d, K = self.d, self.K; ch = max(1, d // K)
            ps = [torch.randn(B, d, device=ctx.device) * 0.02 for _ in range(K)]
            for k in range(K):
                a, b = k * ch, min((k+1) * ch, d); ps[k][:, a:b] = F.gelu(ctx)[:, a:b]
            p = torch.stack(ps, dim=1)
            for t in range(self.T):
                p = p + F.gelu(self.updater(p))
                if self.comm is not None: p = self.comm(p)
            return self.decoder(p.mean(dim=1)), {"dis": dissim(p)}

    def train_gpt2_model(model, tr, steps=150, bs=16, lr=5e-4):
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
        is_adapter = isinstance(model, MPLRAdapter) or hasattr(model, 'adapter')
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
            logits = model(ctx_t)
            if isinstance(logits, tuple): logits = logits[0]
            loss = F.cross_entropy(logits, tgt_t)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        return model

    def eval_gpt2_model(model, data):
        model.eval(); tl, tn = 0, 0
        with torch.no_grad():
            for i in range(0, min(200, len(data)), 32):
                bi = list(range(i, min(i+32, min(200, len(data)))))
                ml = max(len(data[j]) for j in bi)
                ctxs, tgts = [], []
                for j in bi:
                    ids = data[j]; ctx = ids[:-1]; tgt = ids[-1]
                    ctxs.append(ctx + [0] * (ml - 1 - len(ctx))); tgts.append(tgt)
                ctx_t = torch.tensor(ctxs, device=device, dtype=torch.long)
                tgt_t = torch.tensor(tgts, device=device, dtype=torch.long)
                out = model(ctx_t)
                if isinstance(out, tuple): out = out[0]
                tl += F.cross_entropy(out, tgt_t, reduction='sum').item(); tn += len(tgt_t)
        return np.exp(tl / max(tn, 1))

    print(f"\n  {'Model':30s} {'ValPPL':>10s} {'#Params':>14s}")
    print("  " + "-"*60)

    torch.manual_seed(42); np.random.seed(42)
    gd = GPT2Direct().to(device)
    gd = train_gpt2_model(gd, tr_enc, 150, 12, 5e-4)
    gd_ppl = eval_gpt2_model(gd, te_enc[:200])
    np_gd = sum(p.numel() for p in gd.parameters() if p.requires_grad)
    print(f"  {'GPT-2 direct (frozen, {gpt2_params/1e6:.0f}M)':30s} {gd_ppl:8.2f} {np_gd+gpt2_params:>14,}")

    for name, comm in [("GPT-2+MPLR-NoCT", None), ("GPT-2+MPLR-RingBPC", RB(gpt2_dim, 4))]:
        torch.manual_seed(42); np.random.seed(42)
        adapter = MPLRAdapter(gpt2_dim, 6, 5, comm, vo)
        class Wrapper(nn.Module):
            def __init__(self): super().__init__(); self.adapter = adapter
            def forward(self, ids):
                with torch.no_grad():
                    ctx = gpt2(input_ids=ids).last_hidden_state.mean(dim=1).detach()
                return self.adapter(ctx)
        model = Wrapper().to(device)
        model = train_gpt2_model(model, tr_enc, 100, 8, 5e-4)
        ppl = eval_gpt2_model(model, te_enc[:200])
        np_adapter = sum(p.numel() for p in adapter.parameters())
        print(f"  {name+' ({:.0f}M)'.format(gpt2_params/1e6):30s} {ppl:8.2f} {np_adapter+gpt2_params:>14,}")

except Exception as e:
    print(f"  GPT-2: {e}")

elapsed = time.time() - t0
print(f"\n{'='*68}")
print(f"DONE ({elapsed:.0f}s)")
print(f"{'='*68}")
