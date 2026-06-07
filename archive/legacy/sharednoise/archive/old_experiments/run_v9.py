"""IPC v9: minimal clean experiment. Does IPC K=N outperform Huginn on N-step chains?"""
import torch, torch.nn as nn, torch.nn.functional as F, math, json, random, os, sys
from pathlib import Path
from torch.utils.data import DataLoader, Dataset
from torch.nn.utils import clip_grad_norm_
sys.path.insert(0, "/root/late_reasoning")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
torch.set_float32_matmul_precision("high")

OPS = [("+", lambda a, b: a + b), ("-", lambda a, b: a - b), ("*", lambda a, b: a * b)]

def generate(N, num, max_val):
    samples = []
    for _ in range(num):
        x = random.randint(1, max_val)
        parts = [f"x0={x}"]
        for i in range(N):
            sym, fn = random.choice(OPS)
            v = random.randint(1, max_val)
            x = fn(x, v)
            parts.append(f"{sym}{v}")
        inp = ",".join(parts)
        out = str(x)
        samples.append((inp, out))
    return samples

CHARS = " 0123456789abcdefghijklmnopqrstuvwxyz=+-*,"
C2I = {c: i for i, c in enumerate(CHARS)}
VOCAB = len(C2I)

def enc(s):
    return [C2I.get(c, 0) for c in s]

class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * self.w

class Attn(nn.Module):
    def __init__(self, d, nh, nk):
        super().__init__()
        self.nh, self.nk, self.hd = nh, nk, d // nh
        self.nrep = nh // nk
        self.Wqkv = nn.Linear(d, (nh + 2 * nk) * self.hd, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
    def forward(self, x, mask=None):
        B, S, E = x.shape
        qkv = self.Wqkv(x)
        qc, kc = self.nh * self.hd, self.nk * self.hd
        q, k, v = qkv[:, :, :qc], qkv[:, :, qc:qc + kc], qkv[:, :, qc + kc:]
        q = q.view(B, S, self.nh, self.hd)
        k = k.view(B, S, self.nk, self.hd)
        v = v.view(B, S, self.nk, self.hd)
        if self.nrep > 1:
            k = k.repeat_interleave(self.nrep, 2)
            v = v.repeat_interleave(self.nrep, 2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        y = y.transpose(1, 2).reshape(B, S, E)
        return self.proj(y)

class Blk(nn.Module):
    def __init__(self, d, nh, nk, inter):
        super().__init__()
        self.n1 = RMSNorm(d)
        self.attn = Attn(d, nh, nk)
        self.n2 = RMSNorm(d)
        self.mlp = nn.Sequential(
            nn.Linear(d, inter, bias=False), nn.GELU(), nn.Linear(inter, d, bias=False)
        )
    def forward(self, x, mask=None):
        x = x + self.attn(self.n1(x), mask)
        x = x + self.mlp(self.n2(x))
        return x

class IPCNet(nn.Module):
    def __init__(self, d=128, nh=4, nk=2, inter=384, K=3, bn=32, T=9):
        super().__init__()
        self.d, self.K, self.bn, self.T = d, K, bn, T
        self.wte = nn.Embedding(VOCAB, d)
        self.lm_head = nn.Linear(d, VOCAB, bias=False)
        self.lm_head.weight = self.wte.weight
        self.pre = nn.ModuleList([Blk(d, nh, nk, inter) for _ in range(1)])
        self.upd = nn.ModuleList([Blk(d, nh, nk, inter) for _ in range(2)])
        self.coda = nn.ModuleList([Blk(d, nh, nk, inter) for _ in range(1)])
        self.ln_f = RMSNorm(d)
        self.compress = nn.Sequential(
            nn.Linear(d, d // 2, bias=False), nn.GELU(),
            nn.Linear(d // 2, bn, bias=False)
        )
        self.expand = nn.Sequential(
            nn.Linear(bn, d // 2, bias=False), nn.GELU(),
            nn.Linear(d // 2, d, bias=False)
        )
    def forward(self, ids, labels=None, num_steps=None):
        B, S = ids.shape
        K, d, T = self.K, self.d, (num_steps or self.T)
        mask = torch.triu(
            torch.full((S, S), float("-inf"), device=ids.device, dtype=torch.float32),
            diagonal=1,
        )
        e = self.wte(ids)
        for blk in self.pre:
            e = blk(e, mask)
        h = e + torch.randn_like(e) * 0.02
        for k in range(K):
            for t in range(T // K):
                for blk in self.upd:
                    h = blk(h, mask)
            if k < K - 1:
                c = self.compress(h.mean(dim=1))
                h = e + self.expand(c).unsqueeze(1).expand(-1, S, -1)
                h = h + torch.randn_like(h) * 0.02
        for blk in self.coda:
            h = blk(h, mask)
        h = self.ln_f(h)
        if labels is not None:
            logits = self.lm_head(h)
            loss = F.cross_entropy(
                logits.view(-1, VOCAB), labels.view(-1), ignore_index=-100
            )
            return {"loss": loss, "logits": logits}
        return {"loss": None, "logits": self.lm_head(h)}
    def cfg_opt(self):
        d, nd = [], []
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            (nd if "norm" in n else d).append(p)
        return torch.optim.AdamW(
            [{"params": d, "weight_decay": 0.1}, {"params": nd, "weight_decay": 0.0}],
            lr=3e-4, betas=(0.9, 0.95),
        )

class HugNet(nn.Module):
    def __init__(self, d=128, nh=4, nk=2, inter=384, T=9):
        super().__init__()
        self.T = T
        self.wte = nn.Embedding(VOCAB, d)
        self.lm_head = nn.Linear(d, VOCAB, bias=False)
        self.lm_head.weight = self.wte.weight
        self.pre = nn.ModuleList([Blk(d, nh, nk, inter) for _ in range(1)])
        self.core = nn.ModuleList([Blk(d, nh, nk, inter) for _ in range(2)])
        self.coda = nn.ModuleList([Blk(d, nh, nk, inter) for _ in range(1)])
        self.ln_f = RMSNorm(d)
    def forward(self, ids, labels=None, num_steps=None):
        B, S = ids.shape
        T = num_steps or self.T
        mask = torch.triu(
            torch.full((S, S), float("-inf"), device=ids.device, dtype=torch.float32),
            diagonal=1,
        )
        e = self.wte(ids)
        for blk in self.pre:
            e = blk(e, mask)
        h = e + torch.randn_like(e) * 0.02
        for _ in range(T):
            for blk in self.core:
                h = blk(h, mask)
        for blk in self.coda:
            h = blk(h, mask)
        h = self.ln_f(h)
        if labels is not None:
            logits = self.lm_head(h)
            loss = F.cross_entropy(
                logits.view(-1, VOCAB), labels.view(-1), ignore_index=-100
            )
            return {"loss": loss, "logits": logits}
        return {"loss": None, "logits": self.lm_head(h)}
    def cfg_opt(self):
        d, nd = [], []
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            (nd if "norm" in n else d).append(p)
        return torch.optim.AdamW(
            [{"params": d, "weight_decay": 0.1}, {"params": nd, "weight_decay": 0.0}],
            lr=3e-4, betas=(0.9, 0.95),
        )

class SynthDS(Dataset):
    def __init__(self, samples):
        self.data = [
            torch.tensor(enc(inp + "|" + out + "|"), dtype=torch.long)
            for inp, out in samples
        ]
    def __len__(self):
        return len(self.data)
    def __getitem__(self, i):
        ids = self.data[i]
        return {"input_ids": ids, "labels": ids.clone()}

def coll(batch, ml=128):
    m = min(max(it["input_ids"].shape[0] for it in batch), ml)
    ids = torch.full((len(batch), m), 0, dtype=torch.long)
    lbls = torch.full((len(batch), m), -100, dtype=torch.long)
    for i, it in enumerate(batch):
        L = min(it["input_ids"].shape[0], m)
        ids[i, :L] = it["input_ids"][:L]
        lbls[i, :L] = it["labels"][:L]
    return {"input_ids": ids, "labels": lbls}

def lr_s(s, w, S, L):
    if s < w: return L * s / w
    if s > S: return 0.0
    r = (s - w) / (S - w)
    return L * 0.5 * (1.0 + math.cos(math.pi * r))

@torch.no_grad()
def ev(model, ds, T, dev):
    model.eval()
    loader = DataLoader(ds, batch_size=64, shuffle=False, collate_fn=coll)
    tot, cor = 0, 0
    for batch in loader:
        ids = batch["input_ids"].to(dev)
        lbls = batch["labels"].to(dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16):
            out = model(ids, labels=lbls, num_steps=T)
        preds = out["logits"].argmax(-1)
        mask = lbls != -100
        tot += mask.sum().item()
        cor += (preds[mask] == lbls[mask]).sum().item()
    model.train()
    return cor / max(tot, 1)

def run(N, KL, bnL, T, dev, train_steps=2000):
    train_s = generate(N, 8000, 1000)
    val_s = generate(N, 1000, 1000)
    train_ds = SynthDS(train_s)
    val_ds = SynthDS(val_s)
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, collate_fn=coll)
    results = {}
    print(f"\n  Chain N={N}: {len(train_s)} train, {len(val_s)} val, T={T}")

    # Huginn baselines
    for Ti in [3, 6, 9, 12, 15, 18]:
        m = HugNet(T=Ti).to(dev).to(torch.bfloat16)
        opt = m.cfg_opt()
        it = iter(train_loader)
        for step in range(train_steps):
            lr = lr_s(step, 100, train_steps, 3e-4)
            for pg in opt.param_groups: pg["lr"] = lr
            try: batch = next(it)
            except StopIteration: it = iter(train_loader); batch = next(it)
            ids = batch["input_ids"].to(dev); lbls = batch["labels"].to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = m(ids, labels=lbls, num_steps=Ti)
            opt.zero_grad(); out["loss"].backward()
            clip_grad_norm_(m.parameters(), 1.0); opt.step()
        acc = ev(m, val_ds, Ti, dev)
        pc = sum(p.numel() for p in m.parameters()) / 1e6
        results[f"H_T{Ti}"] = float(acc)
        print(f"    Huginn T={Ti}: acc={acc:.4f} ({pc:.1f}M)")

    # IPC
    for K in KL:
        for bn in bnL:
            m = IPCNet(K=K, bn=bn, T=T).to(dev).to(torch.bfloat16)
            opt = m.cfg_opt()
            it = iter(train_loader)
            for step in range(train_steps):
                lr = lr_s(step, 100, train_steps, 3e-4)
                for pg in opt.param_groups: pg["lr"] = lr
                try: batch = next(it)
                except StopIteration: it = iter(train_loader); batch = next(it)
                ids = batch["input_ids"].to(dev); lbls = batch["labels"].to(dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = m(ids, labels=lbls, num_steps=T)
                opt.zero_grad(); out["loss"].backward()
                clip_grad_norm_(m.parameters(), 1.0); opt.step()
            acc = ev(m, val_ds, T, dev)
            pc = sum(p.numel() for p in m.parameters()) / 1e6
            results[f"IPC_K{K}_bn{bn}"] = float(acc)
            print(f"    IPC K={K} bn={bn}: acc={acc:.4f} ({pc:.1f}M)")
    return results

if __name__ == "__main__":
    random.seed(42)
    torch.manual_seed(42)
    dev = torch.device("cuda")
    all_r = {}

    for N in [3, 7, 10]:
        all_r[f"N={N}"] = run(N, KL=[1, 3], bnL=[16, 64, 256], T=N * 3, dev=dev)

    Path("/root/late_reasoning/results").mkdir(exist_ok=True)
    with open("/root/late_reasoning/results/v9.json", "w") as f:
        json.dump(all_r, f, indent=2)
    print("\n=== FINAL RESULTS ===")
    for k, v in all_r.items():
        print(f"\n{k}:")
        for kk, vv in sorted(v.items()):
            print(f"  {kk}: {vv:.4f}")
