"""Observe: Do particles naturally specialize when allowed to freely communicate?

No bottleneck. No MI regularization. No hypothesis.
Just K particles with full CrossTalk attention on N-step arithmetic chains.

Measurement: For each particle k, train a linear probe to predict which
operation step it's handling (0..N-1). If particles specialize, different
particles will have different per-step probe accuracies.
"""
import torch, torch.nn as nn, torch.nn.functional as F, random, math, time
from torch.utils.data import DataLoader, Dataset

# ---- Data: N-step arithmetic chains ----
OPS = [("+", lambda a, b: a + b), ("-", lambda a, b: a - b), ("*", lambda a, b: a * b)]

def generate(N, num, lo, hi):
    samples, ops = [], []
    for _ in range(num):
        x = random.randint(lo, hi); parts = [f"x0={x}"]; steps = []
        for _ in range(N):
            sym, fn = random.choice(OPS)
            v = random.randint(lo, hi); x = fn(x, v)
            parts.append(f"{sym}{v}"); steps.append(sym)
        samples.append((",".join(parts), str(x), steps))
    return samples

C2I = {c: i for i, c in enumerate(" 0123456789-=+*,")}
VOCAB = len(C2I)

class DS(Dataset):
    def __init__(self, samples):
        self.data = [(torch.tensor([C2I.get(c, 0) for c in inp + "|" + out + "|"], dtype=torch.long), steps)
                     for inp, out, steps in samples]
    def __len__(self): return len(self.data)
    def __getitem__(self, i):
        ids, steps = self.data[i]
        return {"input_ids": ids, "labels": ids.clone(),
                "step_labels": torch.tensor(["+*-".index(s) for s in steps], dtype=torch.long)}

def coll(batch, ml=256):
    m = min(max(it["input_ids"].shape[0] for it in batch), ml)
    ids = torch.full((len(batch), m), 0, dtype=torch.long)
    lbls = torch.full((len(batch), m), -100, dtype=torch.long)
    step_lbls = torch.stack([it["step_labels"] for it in batch])
    for i, it in enumerate(batch):
        L = min(it["input_ids"].shape[0], m); ids[i,:L] = it["input_ids"][:L]; lbls[i,:L] = ids[i,:L].clone()
    return {"input_ids": ids, "labels": lbls, "step_labels": step_lbls}

# ---- Model: K particles with CrossTalk ----
class RMSNorm(nn.Module):
    def __init__(self, d): super().__init__(); self.w = nn.Parameter(torch.ones(d))
    def forward(self, x): return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * self.w

class ParticleBlock(nn.Module):
    def __init__(self, d=128, nh=4, nk=2, inter=384):
        super().__init__(); self.hd = d // nh
        self.n1 = RMSNorm(d); self.Wqkv = nn.Linear(d, (nh + 2*nk) * self.hd, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.n2 = RMSNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, inter, bias=False), nn.GELU(), nn.Linear(inter, d, bias=False))
        self.nh, self.nk = nh, nk
    def forward(self, x, mask=None):
        B, S, E = x.shape; qkv = self.Wqkv(self.n1(x))
        qc, kc = self.nh * self.hd, self.nk * self.hd
        q, k, v = qkv[:,:,:qc], qkv[:,:,qc:qc+kc], qkv[:,:,qc+kc:]
        q = q.view(B,S,self.nh,self.hd).transpose(1,2)
        k = k.view(B,S,self.nk,self.hd).transpose(1,2)
        v = v.view(B,S,self.nk,self.hd).transpose(1,2)
        k = k.repeat_interleave(self.nh//self.nk, 1); v = v.repeat_interleave(self.nh//self.nk, 1)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1,2).reshape(B,S,E)
        return x + self.mlp(self.n2(x + self.proj(y)))

class CrossTalk(nn.Module):
    """K particles attend to each other: particle i's Q attends to particle j's K,V."""
    def __init__(self, d=128, nh=4):
        super().__init__(); self.nh = nh; self.hd = d // nh
        self.norm = RMSNorm(d); self.Wq = nn.Linear(d, nh*self.hd, bias=False)
        self.Wk = nn.Linear(d, nh*self.hd, bias=False)
        self.Wv = nn.Linear(d, nh*self.hd, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
    def forward(self, particles):
        B, K, S, d = particles.shape
        p = particles.reshape(B*K, S, d)
        q = self.Wq(self.norm(p)).view(B*K, S, self.nh, self.hd).transpose(0, 1)
        k = self.Wk(self.norm(p)).view(B*K, S, self.nh, self.hd).transpose(0, 1)
        v = self.Wv(self.norm(p)).view(B*K, S, self.nh, self.hd).transpose(0, 1)
        y = F.scaled_dot_product_attention(q, k, v).transpose(0, 1).reshape(B*K, S, d)
        return particles + self.proj(y).view(B, K, S, d)

class LatentReasoner(nn.Module):
    """K particles with CrossTalk, updated recurrently."""
    def __init__(self, d=128, nh=4, nk=2, inter=384, K=5, T=15):
        super().__init__(); self.K, self.T, self.d = K, T, d
        self.wte = nn.Embedding(VOCAB, d); self.lm_head = nn.Linear(d, VOCAB, bias=False)
        self.lm_head.weight = self.wte.weight
        self.encoder = ParticleBlock(d, nh, nk, inter)
        self.updater = ParticleBlock(d, nh, nk, inter)
        self.crosstalk = CrossTalk(d, nh)
        self.decoder = ParticleBlock(d, nh, nk, inter)
        self.ln_f = RMSNorm(d)
    def forward(self, input_ids, labels=None, return_states=False):
        B, S = input_ids.shape; K, T = self.K, self.T
        mask = torch.triu(torch.full((S,S), float("-inf"), device=input_ids.device), diagonal=1)
        e = self.wte(input_ids)
        # Encode shared context
        e = self.encoder(e, mask)
        # Initialize K particles from context + noise
        particles = e.unsqueeze(1).expand(-1, K, -1, -1) + torch.randn(B, K, S, self.d, device=e.device) * 0.02
        # Recurrent update with CrossTalk
        for t in range(T):
            u = particles.view(B*K, S, self.d)
            u = self.updater(u, mask).view(B, K, S, self.d)
            particles = self.crosstalk(particles)
        # Decode: mean of particle states
        h = particles.mean(dim=1)
        h = self.decoder(h, mask); h = self.ln_f(h)
        if labels is not None:
            logits = self.lm_head(h)
            loss = F.cross_entropy(logits.view(-1, VOCAB), labels.view(-1), ignore_index=-100)
            out = {"loss": loss, "logits": logits}
        else:
            out = {"loss": None, "logits": self.lm_head(h)}
        if return_states: out["particle_states"] = particles.detach()  # [B, K, S, d]
        return out

# ---- Training ----
@torch.no_grad()
def compute_accuracy(model, ds, dev):
    model.eval(); ld = DataLoader(ds, 64, collate_fn=coll)
    tot, cor = 0, 0
    for b in ld:
        ids, lbls = b["input_ids"].to(dev), b["labels"].to(dev)
        out = model(ids, labels=lbls)
        p = out["logits"].argmax(-1); m = lbls != -100
        tot += m.sum().item(); cor += (p[m] == lbls[m]).sum().item()
    model.train(); return cor/max(tot,1)

@torch.no_grad()
def measure_specialization(model, ds, dev, N):
    """For each particle k, measure how well we can predict operation step from its state."""
    model.eval(); ld = DataLoader(ds, 32, collate_fn=coll)
    all_particle_states, all_step_labels = [], []
    for b in ld:
        ids = b["input_ids"].to(dev); step_lbls = b["step_labels"].to(dev)
        out = model(ids, return_states=True)
        states = out["particle_states"]  # [B, K, S, d]
        # Pool each particle to [B, K, d]
        pooled = states.mean(dim=2)  # [B, K, d]
        all_particle_states.append(pooled)
        all_step_labels.append(step_lbls)  # [B, N]
    model.train()

    states = torch.cat(all_particle_states, dim=0)  # [N_samples, K, d]
    step_lbls = torch.cat(all_step_labels, dim=0)  # [N_samples, N_steps]
    N_samples, K, d = states.shape

    # For each particle k, a linear probe to predict which step it handles
    per_particle_acc = []
    for k in range(K):
        X = states[:, k, :].float()  # [N_samples, d]
        # For each sample, try to predict each of the N steps
        # Simple approach: avg probe accuracy across all N steps
        accs = []
        for step_idx in range(N):
            y = step_lbls[:, step_idx]  # [N_samples] - operation type at this step
            # Train/test split (80/20)
            split = int(N_samples * 0.8)
            # Ridge regression probe
            X_train, y_train = X[:split], y[:split]
            X_test, y_test = X[split:], y[split:]
            try:
                w = torch.linalg.lstsq(
                    torch.cat([X_train, torch.ones(split, 1)], dim=-1),
                    F.one_hot(y_train, 3).float()
                ).solution
                pred = torch.cat([X_test, torch.ones(len(y_test), 1)], dim=-1) @ w
                acc = (pred.argmax(-1) == y_test).float().mean().item()
                accs.append(acc)
            except: accs.append(0.33)
        per_particle_acc.append(sum(accs)/len(accs))

    # Specialization score: std of per-particle acc
    # High std = particles differ in what they handle
    spec_score = float(torch.tensor(per_particle_acc).std().item())
    mean_acc = float(sum(per_particle_acc)/len(per_particle_acc))
    return spec_score, mean_acc, per_particle_acc

if __name__ == "__main__":
    random.seed(42); torch.manual_seed(42)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {dev}")

    N = 7
    train_s = generate(N, 8000, 1, 500)
    val_s = generate(N, 1000, 501, 1000)
    train_ds = DS(train_s); val_ds = DS(val_s)
    print(f"Data: {len(train_s)} train, {len(val_s)} val, {N}-step chains")

    results = []

    for K in [1, 3, 5, 7]:
        print(f"\n--- K={K} ---")
        model = LatentReasoner(K=K, T=K*3).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9,0.95), weight_decay=0.1)
        ld = DataLoader(train_ds, 64, True, collate_fn=coll)
        it = iter(ld); N_STEPS = 2000

        t0 = time.time()
        for s in range(N_STEPS):
            if s < 100: lr = 3e-4 * s/100
            else:
                r = (s-100)/(N_STEPS-100); lr = 3e-4 * 0.5 * (1 + math.cos(math.pi*r))
            for pg in opt.param_groups: pg["lr"] = lr
            try: b = next(it)
            except: it = iter(ld); b = next(it)
            out = model(b["input_ids"].to(dev), labels=b["labels"].to(dev))
            opt.zero_grad(); out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()

        acc = compute_accuracy(model, val_ds, dev)
        spec, mean_probe, per_particle = measure_specialization(model, val_ds, dev, N)
        elapsed = time.time() - t0
        print(f"  K={K}: acc={acc:.4f} spec_std={spec:.6f} probe_acc={mean_probe:.4f} ({elapsed:.0f}s)")
        print(f"  Per-particle: {[f'{x:.4f}' for x in per_particle]}")
        results.append({"K": K, "accuracy": float(acc), "spec_std": float(spec),
                        "probe_acc": float(mean_probe), "per_particle": per_particle})

    # K=5, vary num. CrossTalk calls
    print(f"\n--- Varying CrossTalk frequency (K=5) ---")
    for ct_freq in [0, 1, 3, 5]:
        class LatentReasonerVarCT(LatentReasoner):
            def forward(self, input_ids, labels=None, return_states=False):
                B, S = input_ids.shape; K, T = self.K, self.T
                mask = torch.triu(torch.full((S,S), float("-inf"), device=input_ids.device), diagonal=1)
                e = self.wte(input_ids); e = self.encoder(e, mask)
                particles = e.unsqueeze(1).expand(-1, K, -1, -1) + torch.randn(B, K, S, self.d, device=e.device) * 0.02
                for t in range(T):
                    u = particles.view(B*K, S, self.d); u = self.updater(u, mask).view(B, K, S, self.d)
                    if ct_freq > 0 and t % (T // ct_freq) == 0:
                        particles = self.crosstalk(particles)
                h = particles.mean(dim=1); h = self.decoder(h, mask); h = self.ln_f(h)
                if labels is not None:
                    logits = self.lm_head(h)
                    loss = F.cross_entropy(logits.view(-1, VOCAB), labels.view(-1), ignore_index=-100)
                    return {"loss": loss, "logits": logits}
                out = {"loss": None, "logits": self.lm_head(h)}
                if return_states: out["particle_states"] = particles.detach()
                return out

        model = LatentReasonerVarCT(K=5, T=15).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9,0.95), weight_decay=0.1)
        ld = DataLoader(train_ds, 64, True, collate_fn=coll)
        it = iter(ld)
        for s in range(N_STEPS):
            if s < 100: lr = 3e-4 * s/100
            else: r = (s-100)/(N_STEPS-100); lr = 3e-4 * 0.5 * (1 + math.cos(math.pi*r))
            for pg in opt.param_groups: pg["lr"] = lr
            try: b = next(it)
            except: it = iter(ld); b = next(it)
            out = model(b["input_ids"].to(dev), labels=b["labels"].to(dev))
            opt.zero_grad(); out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()

        acc = compute_accuracy(model, val_ds, dev)
        spec, mean_probe, per_particle = measure_specialization(model, val_ds, dev, N)
        print(f"  ct_freq={ct_freq}: acc={acc:.4f} spec_std={spec:.6f} probe_acc={mean_probe:.4f}")
        results.append({"ct_freq": ct_freq, "K": 5, "accuracy": float(acc),
                        "spec_std": float(spec), "per_particle": per_particle})

    print(f"\n{'='*50}")
    print("RESULTS")
    print(f"{'='*50}")
    for r in results:
        print(r)
