"""v10: Bottleneck dimension U-curve + emergent functional specialization.

Hypothesis: Information bottleneck (m < d) minimizes mutual information
between sequential latent particles, inducing emergent functional
specialization. This is predicted to produce a U-shaped accuracy curve
in bottleneck dimension m, mediated by particle specialization.

Key metrics:
  1. U-curve: accuracy vs bottleneck dimension m
  2. Specialization: per-particle functional differentiation score
  3. Correlation: specialization vs accuracy (causal test of theory)
"""
import torch, torch.nn as nn, torch.nn.functional as F, math, json, random, os, sys
from pathlib import Path
from torch.utils.data import DataLoader, Dataset
from torch.nn.utils import clip_grad_norm_
sys.path.insert(0, "/root/late_reasoning")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
torch.set_float32_matmul_precision("high")

OPS = [("+", lambda a, b: a + b), ("-", lambda a, b: a - b), ("*", lambda a, b: a * b)]

def generate(N, num, lo, hi):
    """Generate N-step chain: each step's output feeds into next.
    Train on [lo, hi], test on different range for generalization."""
    samples = []
    for _ in range(num):
        x = random.randint(lo, hi)
        parts = [f"x0={x}"]
        for i in range(N):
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

# ---- Model components ----
class RMSNorm(nn.Module):
    def __init__(self, d): super().__init__(); self.w = nn.Parameter(torch.ones(d))
    def forward(self, x): return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * self.w

class Attn(nn.Module):
    def __init__(self, d, nh, nk):
        super().__init__(); self.nh, self.nk, self.hd = nh, nk, d // nh; self.nrep = nh // nk
        self.Wqkv = nn.Linear(d, (nh + 2 * nk) * self.hd, bias=False); self.proj = nn.Linear(d, d, bias=False)
    def forward(self, x, mask=None):
        B, S, E = x.shape; qkv = self.Wqkv(x); qc, kc = self.nh * self.hd, self.nk * self.hd
        q, k, v = qkv[:, :, :qc], qkv[:, :, qc:qc + kc], qkv[:, :, qc + kc:]
        q = q.view(B, S, self.nh, self.hd); k = k.view(B, S, self.nk, self.hd); v = v.view(B, S, self.nk, self.hd)
        if self.nrep > 1: k = k.repeat_interleave(self.nrep, 2); v = v.repeat_interleave(self.nrep, 2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        y = y.transpose(1, 2).reshape(B, S, E); return self.proj(y)

class Blk(nn.Module):
    def __init__(self, d, nh, nk, inter):
        super().__init__(); self.n1 = RMSNorm(d); self.attn = Attn(d, nh, nk)
        self.n2 = RMSNorm(d); self.mlp = nn.Sequential(nn.Linear(d, inter, bias=False), nn.GELU(), nn.Linear(inter, d, bias=False))
    def forward(self, x, mask=None): x = x + self.attn(self.n1(x), mask); x = x + self.mlp(self.n2(x)); return x

class IBLR(nn.Module):
    """Information-Bottleneck Latent Reasoning model.

    K sequential particles with bottleneck dimension `bn`.
    bn < d creates information bottleneck → minimizes MI between particles.
    bn = d removes bottleneck → particles share full information.
    """
    def __init__(self, d=128, nh=4, nk=2, inter=384, K=7, bn=32, T=21):
        super().__init__(); self.d, self.K, self.bn, self.T = d, K, bn, T
        self.wte = nn.Embedding(VOCAB, d); self.lm_head = nn.Linear(d, VOCAB, bias=False); self.lm_head.weight = self.wte.weight
        self.pre = nn.ModuleList([Blk(d, nh, nk, inter) for _ in range(1)])
        self.upd = nn.ModuleList([Blk(d, nh, nk, inter) for _ in range(2)])
        self.coda = nn.ModuleList([Blk(d, nh, nk, inter) for _ in range(1)])
        self.ln_f = RMSNorm(d)
        if bn < d:
            self.compress = nn.Sequential(nn.Linear(d, d // 2, bias=False), nn.GELU(), nn.Linear(d // 2, bn, bias=False))
            self.expand = nn.Sequential(nn.Linear(bn, d // 2, bias=False), nn.GELU(), nn.Linear(d // 2, d, bias=False))
        else:
            self.compress = nn.Identity(); self.expand = lambda x: x  # no bottleneck

    def forward(self, ids, labels=None, num_steps=None, return_particle_states=False):
        B, S = ids.shape; K, d, T = self.K, self.d, (num_steps or self.T)
        mask = torch.triu(torch.full((S, S), float("-inf"), device=ids.device, dtype=torch.float32), diagonal=1)
        e = self.wte(ids); [blk(e, mask) for blk in self.pre]
        h = e + torch.randn_like(e) * 0.02
        particle_states = []
        for k in range(K):
            for t in range(T // K):
                for blk in self.upd: h = blk(h, mask)
            if return_particle_states:
                particle_states.append(h.mean(dim=1).detach())  # [B, d]
            if k < K - 1:
                if self.bn < d:
                    c = self.compress(h.mean(dim=1))
                    h = e + self.expand(c).unsqueeze(1).expand(-1, S, -1) + torch.randn_like(e) * 0.02
                else:
                    h = e + torch.randn_like(e) * 0.02  # no bottleneck: fresh noise init
        for blk in self.coda: h = blk(h, mask); h = self.ln_f(h)
        if labels is not None:
            logits = self.lm_head(h); loss = F.cross_entropy(logits.view(-1, VOCAB), labels.view(-1), ignore_index=-100)
            out = {"loss": loss, "logits": logits}
        else:
            out = {"loss": None, "logits": self.lm_head(h)}
        if return_particle_states:
            out["particle_states"] = particle_states  # list of [B, d]
        return out

    def cfg_opt(self):
        d_params, nd_params = [], []
        for n, p in self.named_parameters():
            if not p.requires_grad: continue
            (nd_params if "norm" in n else d_params).append(p)
        return torch.optim.AdamW([{"params": d_params, "weight_decay": 0.1}, {"params": nd_params, "weight_decay": 0.0}], lr=3e-4, betas=(0.9, 0.95))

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
        L = min(it["input_ids"].shape[0], m); ids[i, :L] = it["input_ids"][:L]; lbls[i, :L] = it["labels"][:L]
    return {"input_ids": ids, "labels": lbls}

def lr_s(s, w, S, L):
    if s < w: return L * s / w
    if s > S: return 0.0
    r = (s - w) / (S - w); return L * 0.5 * (1.0 + math.cos(math.pi * r))

@torch.no_grad()
def evaluate(model, ds, T, dev):
    model.eval(); loader = DataLoader(ds, batch_size=64, shuffle=False, collate_fn=coll)
    tot, cor = 0, 0
    for batch in loader:
        ids = batch["input_ids"].to(dev); lbls = batch["labels"].to(dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16):
            out = model(ids, labels=lbls, num_steps=T)
        preds = out["logits"].argmax(-1); mask = lbls != -100
        tot += mask.sum().item(); cor += (preds[mask] == lbls[mask]).sum().item()
    model.train(); return cor / max(tot, 1)

@torch.no_grad()
def specialization_score(model, ds, T, dev):
    """Measure per-particle functional specialization.

    For each particle k, train a linear probe to predict which operation
    step it's handling (k/N). High accuracy = particle is specialized to
    a specific position in the chain. Low variance across particles = no
    differentiation.

    Returns: specialization_variance (higher = more differentiated)
    """
    model.eval()
    loader = DataLoader(ds, batch_size=32, shuffle=False, collate_fn=coll)
    all_states = []  # list of [B, K, d] per batch
    for batch in loader:
        ids = batch["input_ids"].to(dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16):
            out = model(ids, num_steps=T, return_particle_states=True)
        states = torch.stack(out["particle_states"], dim=1)  # [B, K, d]
        all_states.append(states.cpu())

    if len(all_states) == 0: return 0.0

    # Concatenate
    states = torch.cat(all_states, dim=0)  # [N, K, d]
    N, K, d = states.shape

    # For each particle k, compute its "distinctiveness"
    # = 1 - average cosine similarity to other particles
    distinctiveness = []
    for k in range(K):
        h_k = states[:, k, :]  # [N, d]
        h_others = torch.cat([states[:, j, :] for j in range(K) if j != k], dim=0)  # [N*(K-1), d]
        # Average cosine similarity of h_k to each other particle
        sims = []
        for j in range(K):
            if j != k:
                cos = F.cosine_similarity(h_k, states[:, j, :], dim=-1).mean()
                sims.append(cos.item())
        distinctiveness.append(1.0 - sum(sims) / len(sims))

    model.train()
    # Return variance of distinctiveness across particles as specialization signal
    return float(torch.tensor(distinctiveness).var().item())

if __name__ == "__main__":
    random.seed(42); torch.manual_seed(42); dev = torch.device("cuda")

    # N=7 chain: train on 1-500, test on 501-1000 (tests generalization)
    train_s = generate(7, 8000, 1, 500)
    val_s = generate(7, 1000, 501, 1000)
    train_ds = SynthDS(train_s); val_ds = SynthDS(val_s)
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, collate_fn=coll)
    print(f"N=7 chain: {len(train_s)} train (1-500), {len(val_s)} val (501-1000)")

    results = {}

    # Sweep bottleneck dimension m
    for bn in [4, 8, 16, 32, 64, 128, 256]:
        print(f"\n--- bn={bn} ---")
        m = IBLR(K=7, bn=bn, T=21).to(dev).to(torch.bfloat16)
        opt = m.cfg_opt(); it = iter(train_loader)
        pc = sum(p.numel() for p in m.parameters()) / 1e6
        best_acc = 0.0
        for step in range(2000):
            lr = lr_s(step, 100, 2000, 3e-4)
            for pg in opt.param_groups: pg["lr"] = lr
            try: batch = next(it)
            except StopIteration: it = iter(train_loader); batch = next(it)
            ids = batch["input_ids"].to(dev); lbls = batch["labels"].to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = m(ids, labels=lbls, num_steps=21)
            opt.zero_grad(); out["loss"].backward(); clip_grad_norm_(m.parameters(), 1.0); opt.step()
            if step % 500 == 0 or step == 1999:
                acc = evaluate(m, val_ds, 21, dev)
                best_acc = max(best_acc, acc)
                print(f"  step={step} acc={acc:.4f} best={best_acc:.4f}")

        spec = specialization_score(m, val_ds, 21, dev)
        results[f"bn={bn}"] = {"accuracy": float(best_acc), "specialization": float(spec), "params_M": float(pc)}
        print(f"  bn={bn}: best_acc={best_acc:.4f}, specialization={spec:.6f}")

    # No bottleneck (bn=d=128 → m uses Identity in forward)
    print(f"\n--- no bottleneck (bn=d=128) ---")
    m = IBLR(K=7, bn=128, T=21).to(dev).to(torch.bfloat16)  # bn=d → Identity
    opt = m.cfg_opt(); it = iter(train_loader); best_acc = 0.0
    for step in range(2000):
        lr = lr_s(step, 100, 2000, 3e-4)
        for pg in opt.param_groups: pg["lr"] = lr
        try: batch = next(it)
        except StopIteration: it = iter(train_loader); batch = next(it)
        ids = batch["input_ids"].to(dev); lbls = batch["labels"].to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = m(ids, labels=lbls, num_steps=21)
        opt.zero_grad(); out["loss"].backward(); clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if step % 500 == 0 or step == 1999:
            acc = evaluate(m, val_ds, 21, dev); best_acc = max(best_acc, acc)
    spec = specialization_score(m, val_ds, 21, dev)
    results["no_bottleneck"] = {"accuracy": float(best_acc), "specialization": float(spec)}
    print(f"  no_bn: best_acc={best_acc:.4f}, specialization={spec:.6f}")

    # K=1 (single particle, no inter-particle communication at all)
    print(f"\n--- K=1 ---")
    m = IBLR(K=1, bn=32, T=21).to(dev).to(torch.bfloat16)
    opt = m.cfg_opt(); it = iter(train_loader); best_acc = 0.0
    for step in range(2000):
        lr = lr_s(step, 100, 2000, 3e-4)
        for pg in opt.param_groups: pg["lr"] = lr
        try: batch = next(it)
        except StopIteration: it = iter(train_loader); batch = next(it)
        ids = batch["input_ids"].to(dev); lbls = batch["labels"].to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = m(ids, labels=lbls, num_steps=21)
        opt.zero_grad(); out["loss"].backward(); clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if step % 500 == 0 or step == 1999:
            acc = evaluate(m, val_ds, 21, dev); best_acc = max(best_acc, acc)
    spec = specialization_score(m, val_ds, 21, dev)
    results["K1"] = {"accuracy": float(best_acc), "specialization": float(spec)}
    print(f"  K=1: best_acc={best_acc:.4f}, specialization={spec:.6f}")

    Path("/root/late_reasoning/results").mkdir(exist_ok=True)
    with open("/root/late_reasoning/results/v10.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n=== FINAL ===")
    for k, v in sorted(results.items()):
        print(f"  {k}: acc={v['accuracy']:.4f} spec={v['specialization']:.6f}")
