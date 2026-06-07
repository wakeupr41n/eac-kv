"""v11: Local experiment — U-curve in bottleneck dimension + specialization.

Core claim: Information bottleneck (m < d) minimizes mutual information
between sequential particles, inducing functional specialization.
This produces a U-shaped accuracy curve in bottleneck dimension m.

Small model (~0.6M params), synthetic N-step arithmetic chains.
Runs on CPU/MPS in ~15 minutes.
"""
import torch, torch.nn as nn, torch.nn.functional as F, math, random, json, time, sys
from pathlib import Path
from torch.utils.data import DataLoader, Dataset

# ---- Synthetic arithmetic chain data ----
OPS = [("+", lambda a, b: a + b), ("-", lambda a, b: a - b), ("*", lambda a, b: a * b)]

def generate(N, num, lo, hi):
    samples = []
    for _ in range(num):
        x = random.randint(lo, hi)
        parts = [f"x0={x}"]
        for _ in range(N):
            sym, fn = random.choice(OPS)
            v = random.randint(lo, hi)
            x = fn(x, v)
            parts.append(f"{sym}{v}")
        samples.append((",".join(parts), str(x)))
    return samples

CHARS = " 0123456789-=+*,"
C2I = {c: i for i, c in enumerate(CHARS)}
VOCAB = len(C2I)

def enc(s):
    return [C2I.get(c, 0) for c in s]

# ---- Model Components ----
class RMSNorm(nn.Module):
    def __init__(self, d): super().__init__(); self.w = nn.Parameter(torch.ones(d))
    def forward(self, x): return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * self.w

class Attn(nn.Module):
    def __init__(self, d, nh, nk):
        super().__init__(); self.nh, self.nk = nh, nk; self.hd = d // nh; self.nrep = nh // nk
        self.Wqkv = nn.Linear(d, (nh + 2 * nk) * self.hd, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
    def forward(self, x, mask=None):
        B, S, E = x.shape; qkv = self.Wqkv(x); qc, kc = self.nh * self.hd, self.nk * self.hd
        q, k, v = qkv[:, :, :qc], qkv[:, :, qc:qc+kc], qkv[:, :, qc+kc:]
        q = q.view(B, S, self.nh, self.hd); k = k.view(B, S, self.nk, self.hd); v = v.view(B, S, self.nk, self.hd)
        if self.nrep > 1: k = k.repeat_interleave(self.nrep, 2); v = v.repeat_interleave(self.nrep, 2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.proj(y.transpose(1, 2).reshape(B, S, E))

class Blk(nn.Module):
    def __init__(self, d, nh, nk, inter):
        super().__init__(); self.n1 = RMSNorm(d); self.attn = Attn(d, nh, nk)
        self.n2 = RMSNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, inter, bias=False), nn.GELU(), nn.Linear(inter, d, bias=False))
    def forward(self, x, mask=None): return x + self.mlp(self.n2(x + self.attn(self.n1(x), mask)))

class IBLR(nn.Module):
    """Information-Bottleneck Latent Reasoning with K sequential particles."""
    def __init__(self, d=128, nh=4, nk=2, inter=384, K=7, bn=32, T=21):
        super().__init__(); self.d, self.K, self.bn, self.T = d, K, bn, T
        self.wte = nn.Embedding(VOCAB, d); self.lm_head = nn.Linear(d, VOCAB, bias=False)
        self.lm_head.weight = self.wte.weight
        self.pre = nn.ModuleList([Blk(d, nh, nk, inter)])
        self.upd = nn.ModuleList([Blk(d, nh, nk, inter)])
        self.coda = nn.ModuleList([Blk(d, nh, nk, inter)])
        self.ln_f = RMSNorm(d)
        if bn < d:
            mid = d // 2
            self.compress = nn.Sequential(nn.Linear(d, mid, bias=False), nn.GELU(), nn.Linear(mid, bn, bias=False))
            self.expand = nn.Sequential(nn.Linear(bn, mid, bias=False), nn.GELU(), nn.Linear(mid, d, bias=False))
        else:
            self.compress = nn.Identity(); self.expand = lambda x: x

    def forward(self, ids, labels=None, num_steps=None, return_particle_states=False):
        B, S = ids.shape; K, d, T_steps = self.K, self.d, (num_steps or self.T)
        mask = torch.triu(torch.full((S, S), float("-inf"), device=ids.device), diagonal=1)
        e = self.wte(ids)
        for blk in self.pre: e = blk(e, mask)
        h = e + torch.randn_like(e) * 0.02
        particle_states = []
        for k in range(K):
            for _ in range(T_steps // K):
                for blk in self.upd: h = blk(h, mask)
            if return_particle_states:
                particle_states.append(h.mean(dim=1).detach())
            if k < K - 1:
                if self.bn < d:
                    c = self.compress(h.mean(dim=1))
                    h = e + self.expand(c).unsqueeze(1).expand(-1, S, -1) + torch.randn_like(e) * 0.02
                else:
                    h = e + torch.randn_like(e) * 0.02
        for blk in self.coda: h = blk(h, mask); h = self.ln_f(h)
        if labels is not None:
            logits = self.lm_head(h)
            loss = F.cross_entropy(logits.view(-1, VOCAB), labels.view(-1), ignore_index=-100)
            out = {"loss": loss, "logits": logits}
        else:
            out = {"loss": None, "logits": self.lm_head(h)}
        if return_particle_states: out["particle_states"] = particle_states
        return out

# ---- Data ----
class SynthDS(Dataset):
    def __init__(self, samples):
        self.data = [torch.tensor(enc(inp + "|" + out + "|"), dtype=torch.long) for inp, out in samples]
    def __len__(self): return len(self.data)
    def __getitem__(self, i): ids = self.data[i]; return {"input_ids": ids, "labels": ids.clone()}

def coll(batch, ml=256):
    m = min(max(it["input_ids"].shape[0] for it in batch), ml)
    ids = torch.full((len(batch), m), 0, dtype=torch.long)
    lbls = torch.full((len(batch), m), -100, dtype=torch.long)
    for i, it in enumerate(batch):
        L = min(it["input_ids"].shape[0], m); ids[i,:L] = it["input_ids"][:L]; lbls[i,:L] = ids[i,:L].clone()
    return {"input_ids": ids, "labels": lbls}

# ---- Evaluation ----
@torch.no_grad()
def evaluate_accuracy(model, ds, T, dev):
    model.eval(); loader = DataLoader(ds, batch_size=64, shuffle=False, collate_fn=coll)
    tot, cor = 0, 0
    for batch in loader:
        ids = batch["input_ids"].to(dev); lbls = batch["labels"].to(dev)
        with (torch.autocast(dev.type, dtype=torch.bfloat16) if dev.type == "cuda" else
              torch.autocast("mps", dtype=torch.float16) if dev.type == "mps" else
              torch.no_grad()):
            out = model(ids, labels=lbls, num_steps=T)
        preds = out["logits"].argmax(-1); mask = lbls != -100
        tot += mask.sum().item(); cor += (preds[mask] == lbls[mask]).sum().item()
    model.train(); return cor / max(tot, 1)

@torch.no_grad()
def specialization_score(model, ds, T, dev):
    """Per-particle functional differentiation via cosine dissimilarity."""
    model.eval(); loader = DataLoader(ds, batch_size=32, shuffle=False, collate_fn=coll)
    all_states = []
    for batch in loader:
        ids = batch["input_ids"].to(dev)
        with (torch.autocast(dev.type, dtype=torch.bfloat16) if dev.type == "cuda" else
              torch.autocast("mps", dtype=torch.float16) if dev.type == "mps" else
              torch.no_grad()):
            out = model(ids, num_steps=T, return_particle_states=True)
        all_states.append(torch.stack(out["particle_states"], dim=1))
    if not all_states: return 0.0
    states = torch.cat(all_states, dim=0)  # [N, K, d]
    N, K, d = states.shape
    # For each particle k, compute avg cosine dissimilarity to other particles
    distinctiveness = []
    for k in range(K):
        h_k = states[:, k, :]
        sims = []
        for j in range(K):
            if j != k:
                sims.append(F.cosine_similarity(h_k, states[:, j, :], dim=-1).mean().item())
        distinctiveness.append(1.0 - sum(sims)/len(sims))
    model.train()
    return float(sum(distinctiveness)/len(distinctiveness))

# ---- Training ----
def train_config(bn, K, T, train_ds, val_ds, dev, steps=2000):
    model = IBLR(K=K, bn=bn, T=T).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1)
    loader = DataLoader(train_ds, batch_size=64, shuffle=True, collate_fn=coll)
    it = iter(loader); best_acc = 0.0
    for step in range(steps):
        if step < 100: lr = 3e-4 * step/100
        else:
            r = (step-100)/(steps-100)
            lr = 3e-4 * 0.5 * (1.0 + math.cos(math.pi * r))
        for pg in opt.param_groups: pg["lr"] = lr
        try: batch = next(it)
        except StopIteration: it = iter(loader); batch = next(it)
        ids = batch["input_ids"].to(dev); lbls = batch["labels"].to(dev)
        with (torch.autocast(dev.type, dtype=torch.bfloat16) if dev.type == "cuda" else
              torch.autocast("mps", dtype=torch.float16) if dev.type == "mps" else
              torch.no_grad()):
            out = model(ids, labels=lbls, num_steps=T)
        opt.zero_grad(); out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    acc = evaluate_accuracy(model, val_ds, T, dev)
    spec = specialization_score(model, val_ds, T, dev)
    return acc, spec

if __name__ == "__main__":
    random.seed(42); torch.manual_seed(42)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {dev}")

    # N=7 chain: train on [1,500], test on [501,1000]
    print("Generating N=7 arithmetic chain data...")
    train_s = generate(7, 8000, 1, 500)
    val_s = generate(7, 1000, 501, 1000)
    train_ds = SynthDS(train_s); val_ds = SynthDS(val_s)
    print(f"  Train: {len(train_s)} (values 1-500), Val: {len(val_s)} (values 501-1000)")

    results = {}
    bn_list = [4, 8, 16, 32, 64, 128]

    print("\n=== Bottleneck Sweep (K=7, T=21) ===")
    for bn in bn_list:
        t0 = time.time()
        acc, spec = train_config(bn, 7, 21, train_ds, val_ds, dev)
        elapsed = time.time() - t0
        results[f"bn={bn}"] = {"accuracy": float(acc), "specialization": float(spec)}
        print(f"  bn={bn:3d}: acc={acc:.4f} spec={spec:.6f} ({elapsed:.0f}s)")

    # No bottleneck
    print("\n=== No Bottleneck (bn=d=128) ===")
    t0 = time.time()
    acc, spec = train_config(128, 7, 21, train_ds, val_ds, dev)
    results["no_bottleneck"] = {"accuracy": float(acc), "specialization": float(spec)}
    print(f"  no_bn: acc={acc:.4f} spec={spec:.6f} ({time.time()-t0:.0f}s)")

    # K=1 baseline
    print("\n=== K=1 (single particle) ===")
    t0 = time.time()
    acc, spec = train_config(32, 1, 21, train_ds, val_ds, dev)
    results["K1"] = {"accuracy": float(acc), "specialization": float(spec)}
    print(f"  K=1: acc={acc:.4f} spec={spec:.6f} ({time.time()-t0:.0f}s)")

    # Random bottleneck ablation
    print("\n=== Random Bottleneck (bn=32, shuffled) ===")
    # Use same architecture but shuffle compress output at each step
    # This breaks the information channel while keeping parameter count same
    class IBLR_Random(IBLR):
        def forward(self, ids, labels=None, num_steps=None, return_particle_states=False):
            B, S = ids.shape; K, d, T_steps = self.K, self.d, (num_steps or self.T)
            mask = torch.triu(torch.full((S, S), float("-inf"), device=ids.device), diagonal=1)
            e = self.wte(ids)
            for blk in self.pre: e = blk(e, mask)
            h = e + torch.randn_like(e) * 0.02
            for k in range(K):
                for _ in range(T_steps // K):
                    for blk in self.upd: h = blk(h, mask)
                if k < K - 1:
                    if self.bn < d:
                        c = self.compress(h.mean(dim=1))
                        # Random shuffle breaks the structured information channel
                        idx = torch.randperm(c.shape[0], device=c.device)
                        c = c[idx]
                        h = e + self.expand(c).unsqueeze(1).expand(-1, S, -1) + torch.randn_like(e) * 0.02
                    else:
                        h = e + torch.randn_like(e) * 0.02
            for blk in self.coda: h = blk(h, mask); h = self.ln_f(h)
            if labels is not None:
                logits = self.lm_head(h)
                loss = F.cross_entropy(logits.view(-1, VOCAB), labels.view(-1), ignore_index=-100)
                return {"loss": loss, "logits": logits}
            return {"loss": None, "logits": self.lm_head(h)}

    t0 = time.time()
    m = IBLR_Random(K=7, bn=32, T=21).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1)
    loader = DataLoader(train_ds, batch_size=64, shuffle=True, collate_fn=coll)
    it = iter(loader)
    for step in range(2000):
        if step < 100: lr = 3e-4 * step/100
        else:
            r = (step-100)/1900
            lr = 3e-4 * 0.5 * (1.0 + math.cos(math.pi * r))
        for pg in opt.param_groups: pg["lr"] = lr
        try: batch = next(it)
        except StopIteration: it = iter(loader); batch = next(it)
        ids = batch["input_ids"].to(dev); lbls = batch["labels"].to(dev)
        with (torch.autocast(dev.type, dtype=torch.bfloat16) if dev.type == "cuda" else
              torch.autocast("mps", dtype=torch.float16) if dev.type == "mps" else
              torch.no_grad()):
            out = m(ids, labels=lbls, num_steps=21)
        opt.zero_grad(); out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    acc = evaluate_accuracy(m, val_ds, 21, dev)
    spec = specialization_score(m, val_ds, 21, dev)
    results["random_bn"] = {"accuracy": float(acc), "specialization": float(spec)}
    print(f"  random_bn: acc={acc:.4f} spec={spec:.6f} ({time.time()-t0:.0f}s)")

    # Save and display
    out_dir = Path("/Users/liqiulin/Desktop/late_reasoning/results")
    out_dir.mkdir(exist_ok=True)
    with open(out_dir / "v11.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*60}")
    print("FINAL RESULTS")
    print(f"{'='*60}")
    print(f"{'Config':<20} {'Accuracy':>10} {'Specialization':>16}")
    print("-" * 48)
    for k in sorted(results.keys()):
        v = results[k]
        print(f"{k:<20} {v['accuracy']:10.4f} {v['specialization']:16.8f}")

    # Check for U-curve
    bn_results = [(int(k.split("=")[1]), v["accuracy"]) for k, v in results.items() if k.startswith("bn=")]
    bn_results.sort()
    print(f"\n=== U-CURVE ANALYSIS ===")
    for bn, acc in bn_results:
        bar = "#" * int(acc * 50)
        print(f"  bn={bn:3d}: {bar} {acc:.4f}")
    print(f"  no_bn: {'#'*int(results['no_bottleneck']['accuracy']*50)} {results['no_bottleneck']['accuracy']:.4f}")

    # Correlation: specialization vs accuracy
    spec_acc = [(v["specialization"], v["accuracy"]) for k, v in results.items() if k not in ["random_bn"]]
    if len(spec_acc) > 1:
        import numpy as np
        corr = np.corrcoef([s[0] for s in spec_acc], [s[1] for s in spec_acc])[0, 1]
        print(f"\nSpecialization-Accuracy correlation: r={corr:.4f}")

    print(f"\nResults saved to {out_dir / 'v11.json'}")
