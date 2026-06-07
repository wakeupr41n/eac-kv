"""
Final experiment: What drives functional specialization in multi-particle latent reasoning?

Tests four competing hypotheses in a single run (~10 min on MPS/CPU):
  A. Bottleneck drives specialization (bn越小, spec越大)
  B. CrossTalk drives specialization (ct越多, spec越大)
  C. NTP loss alone drives it (all conditions equal spec)
  D. No specialization occurs (all spec_std ~ 0)

Output: final_results.json + printed summary table.
"""
import torch, torch.nn as nn, torch.nn.functional as F, random, math, time, json

# ============================================================
# Synthetic N-step arithmetic chain data
# ============================================================
OPS = [("+", lambda a, b: a + b), ("-", lambda a, b: a - b),
       ("*", lambda a, b: a * b)]
OPS_IDX = {"+": 0, "-": 1, "*": 2}

def generate(N, num, lo, hi):
    samples = []
    for _ in range(num):
        x = random.randint(lo, hi); parts = [f"x0={x}"]; steps = []
        for _ in range(N):
            sym, fn = random.choice(OPS)
            v = random.randint(lo, hi); x = fn(x, v)
            parts.append(f"{sym}{v}"); steps.append(OPS_IDX[sym])
        samples.append((",".join(parts), str(x), steps))
    return samples

C2I = {c: i for i, c in enumerate(" 0123456789-=+*,")}
VOCAB = len(C2I)

class SynthDS(torch.utils.data.Dataset):
    def __init__(self, samples):
        self.data = [(torch.tensor([C2I.get(c, 0) for c in a + "|" + b + "|"],
                                    dtype=torch.long),
                      torch.tensor(s, dtype=torch.long))
                     for a, b, s in samples]
    def __len__(self): return len(self.data)
    def __getitem__(self, i):
        ids, steps = self.data[i]
        return {"input_ids": ids, "labels": ids.clone(), "step_labels": steps}

def collate(batch, ml=256):
    m = min(max(x["input_ids"].shape[0] for x in batch), ml)
    ids = torch.full((len(batch), m), 0, dtype=torch.long)
    lbls = torch.full((len(batch), m), -100, dtype=torch.long)
    st = torch.stack([x["step_labels"] for x in batch])
    for j, x in enumerate(batch):
        L = min(x["input_ids"].shape[0], m)
        ids[j, :L] = x["input_ids"][:L]; lbls[j, :L] = ids[j, :L].clone()
    return {"input_ids": ids, "labels": lbls, "step_labels": st}

# ============================================================
# Model building blocks
# ============================================================
class RMSNorm(nn.Module):
    def __init__(self, d): super().__init__(); self.w = nn.Parameter(torch.ones(d))
    def forward(self, x): return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * self.w

class TransformerBlock(nn.Module):
    """Single transformer block with GQA."""
    def __init__(self, d=64, nh=4, inter=192):
        super().__init__(); self.hd = d // nh; self.nh = nh
        self.n1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * nh * self.hd, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.n2 = RMSNorm(d)
        self.mlp = nn.Sequential(
            nn.Linear(d, inter, bias=False), nn.GELU(),
            nn.Linear(inter, d, bias=False))
    def forward(self, x, mask=None):
        B, S, E = x.shape
        qkv = self.qkv(self.n1(x))
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, S, self.nh, self.hd).transpose(1, 2)
        k = k.view(B, S, self.nh, self.hd).transpose(1, 2)
        v = v.view(B, S, self.nh, self.hd).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        y = y.transpose(1, 2).reshape(B, S, E)
        return x + self.mlp(self.n2(x + self.proj(y)))

class CrossTalk(nn.Module):
    """Cross-particle attention: each particle's Q attends to all K,V."""
    def __init__(self, d=64, nh=4):
        super().__init__(); self.hd = d // nh; self.nh = nh
        self.norm = RMSNorm(d)
        self.wq = nn.Linear(d, nh * self.hd, bias=False)
        self.wk = nn.Linear(d, nh * self.hd, bias=False)
        self.wv = nn.Linear(d, nh * self.hd, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
    def forward(self, particles):
        B, K, S, d = particles.shape
        p = particles.reshape(B * K, S, d)
        q = self.wq(self.norm(p)).view(B*K, S, self.nh, self.hd).transpose(0,1)
        k = self.wk(self.norm(p)).view(B*K, S, self.nh, self.hd).transpose(0,1)
        v = self.wv(self.norm(p)).view(B*K, S, self.nh, self.hd).transpose(0,1)
        y = F.scaled_dot_product_attention(q, k, v)
        y = y.transpose(0, 1).reshape(B*K, S, d)
        return particles + self.proj(y).view(B, K, S, d)

class Bottleneck(nn.Module):
    """Compress pooled state to bn_dim, expand back."""
    def __init__(self, d=64, bn=16):
        super().__init__(); self.active = (0 < bn < d)
        if self.active:
            mid = d // 2
            self.compress = nn.Sequential(
                nn.Linear(d, mid, bias=False), nn.GELU(),
                nn.Linear(mid, bn, bias=False))
            self.expand = nn.Sequential(
                nn.Linear(bn, mid, bias=False), nn.GELU(),
                nn.Linear(mid, d, bias=False))
    def forward(self, h):
        if not self.active: return h
        return self.expand(self.compress(h.mean(dim=1)))

# ============================================================
# Configurable multi-particle latent reasoner
# ============================================================
class LatentReasoner(nn.Module):
    """K particles, T recurrent steps, optional CrossTalk and bottleneck.

    Configurations:
      ct_freq=0:   no CrossTalk (particles evolve independently)
      ct_freq>0:   CrossTalk every (T/ct_freq) steps
      bn<d:        bottleneck between particles (sequential compression)
      bn=d:        no bottleneck (fresh noise init between particles)
    """
    def __init__(self, d=64, K=5, T=15, ct_freq=5, bn=64):
        super().__init__()
        self.d, self.K, self.T = d, K, T
        self.ct_freq = ct_freq
        self.bn_dim = bn

        self.wte = nn.Embedding(VOCAB, d)
        self.lm_head = nn.Linear(d, VOCAB, bias=False)
        self.lm_head.weight = self.wte.weight

        self.encoder = TransformerBlock(d)
        self.updater = TransformerBlock(d)
        self.decoder = TransformerBlock(d)
        self.ln_f = RMSNorm(d)

        if ct_freq > 0:
            self.crosstalk = CrossTalk(d)
        if bn < d:
            self.bottleneck = Bottleneck(d, bn)

    def forward(self, input_ids, labels=None, return_states=False):
        B, S = input_ids.shape; K, T = self.K, self.T; d = self.d
        mask = torch.triu(torch.full((S, S), float("-inf"),
                          device=input_ids.device), diagonal=1)

        # Shared context encoding
        e = self.encoder(self.wte(input_ids), mask)

        # Initialize K particles
        particles = (e.unsqueeze(1).expand(-1, K, -1, -1) +
                     torch.randn(B, K, S, d, device=e.device) * 0.02)

        # Sequential particles with optional bottleneck
        if hasattr(self, 'bottleneck'):
            # Sequential mode: particles 0..K-1 in order with bottleneck
            for k in range(K):
                h = particles[:, k, :, :]
                for t in range(T // K):
                    h = self.updater(h, mask)
                if k < K - 1:
                    bn_out = self.bottleneck(h)
                    h_next = e + bn_out.unsqueeze(1).expand(-1, S, -1) + \
                             torch.randn(B, S, d, device=e.device) * 0.02
                    particles[:, k+1, :, :] = h_next
                particles[:, k, :, :] = h
        else:
            # Parallel mode: all particles updated together with CrossTalk
            for t in range(T):
                u = particles.reshape(B*K, S, d)
                u = self.updater(u, mask).reshape(B, K, S, d)
                if hasattr(self, 'crosstalk') and self.ct_freq > 0:
                    if t % max(T // self.ct_freq, 1) == 0:
                        particles = self.crosstalk(particles)

        # Decode from particle mean
        h = particles.mean(dim=1)
        h = self.ln_f(self.decoder(h, mask))

        if labels is not None:
            logits = self.lm_head(h)
            loss = F.cross_entropy(logits.view(-1, VOCAB),
                                   labels.view(-1), ignore_index=-100)
            out = {"loss": loss, "logits": logits}
        else:
            out = {"loss": None, "logits": self.lm_head(h)}
        if return_states:
            out["particle_states"] = particles.detach()
        return out

# ============================================================
# Metrics
# ============================================================
@torch.no_grad()
def compute_accuracy(model, ds, dev):
    model.eval()
    ld = torch.utils.data.DataLoader(ds, 64, collate_fn=collate)
    tot, cor = 0, 0
    for b in ld:
        ids = b["input_ids"].to(dev); lbls = b["labels"].to(dev)
        out = model(ids, labels=lbls)
        p = out["logits"].argmax(-1); m = lbls != -100
        tot += m.sum().item(); cor += (p[m] == lbls[m]).sum().item()
    model.train()
    return cor / max(tot, 1)

@torch.no_grad()
def measure_specialization(model, ds, dev, N_steps):
    """Per-particle specialization: can we predict which operation step
    each particle handles from its pooled hidden state?

    Returns: (mean_probe_acc, spec_std, per_particle_accs)
      spec_std = std of per-particle probe accuracy -> HIGH = differentiated
    """
    model.eval()
    ld = torch.utils.data.DataLoader(ds, 32, collate_fn=collate)
    all_states, all_step_lbls = [], []
    for b in ld:
        st = b["step_labels"].to(dev)
        out = model(b["input_ids"].to(dev), return_states=True)
        pooled = out["particle_states"].mean(dim=2)  # [B, K, d]
        all_states.append(pooled); all_step_lbls.append(st)
    model.train()

    X = torch.cat(all_states, dim=0)  # [N, K, d]
    Y = torch.cat(all_step_lbls, dim=0)  # [N, N_steps]
    N_total, K, d = X.shape

    per_particle = []
    for k in range(K):
        xk = X[:, k, :].float()
        accs = []
        for si in range(min(N_steps, Y.shape[1])):
            y = Y[:, si]
            split = int(N_total * 0.8)
            try:
                w = torch.linalg.lstsq(
                    torch.cat([xk[:split], torch.ones(split, 1)], -1),
                    F.one_hot(y[:split], 3).float()
                ).solution
                pred = torch.cat([xk[split:], torch.ones(N_total-split, 1)], -1) @ w
                accs.append((pred.argmax(-1) == y[split:]).float().mean().item())
            except Exception:
                accs.append(0.33)
        per_particle.append(sum(accs) / len(accs) if accs else 0.33)

    mean_acc = sum(per_particle) / len(per_particle)
    spec_std = float(torch.tensor(per_particle).std().item()) if K > 1 else 0.0
    return mean_acc, spec_std, [round(x, 4) for x in per_particle]


# ============================================================
# Training helper
# ============================================================
def train_model(model, train_ds, dev, steps=500):
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4,
                            betas=(0.9, 0.95), weight_decay=0.1)
    ld = torch.utils.data.DataLoader(train_ds, 64, True, collate_fn=collate)
    it = iter(ld)
    for s in range(steps):
        if s < 50: lr = 3e-4 * s / 50
        else: r = (s-50)/(steps-50); lr = 3e-4*0.5*(1+math.cos(math.pi*r))
        for pg in opt.param_groups: pg["lr"] = lr
        try: b = next(it)
        except StopIteration: it = iter(ld); b = next(it)
        out = model(b["input_ids"].to(dev), labels=b["labels"].to(dev))
        opt.zero_grad(); out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()


# ============================================================
# Main experiment
# ============================================================
if __name__ == "__main__":
    random.seed(42); torch.manual_seed(42)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {dev}")
    print("=" * 70)
    print("EXPERIMENT: What drives functional specialization in latent particles?")
    print("=" * 70)

    N = 7
    train_s = generate(N, 4000, 1, 500)
    val_s = generate(N, 500, 501, 1000)
    train_ds = SynthDS(train_s); val_ds = SynthDS(val_s)
    print(f"Data: {len(train_s)} train, {len(val_s)} val (N={N} steps, OOD split)")

    results = []

    # ---- Experiment 1: K sweep with CrossTalk ----
    print("\n--- Exp 1: K sweep (CrossTalk every step) ---")
    for K in [1, 3, 5, 7]:
        t0 = time.time()
        model = LatentReasoner(K=K, T=K*3, ct_freq=K*3).to(dev)
        train_model(model, train_ds, dev)
        acc = compute_accuracy(model, val_ds, dev)
        probe, spec, pp = measure_specialization(model, val_ds, dev, N)
        elapsed = time.time() - t0
        results.append({"experiment": "K_sweep", "K": K, "ct_freq": K*3,
                        "accuracy": round(acc, 4), "spec_std": round(spec, 6),
                        "probe_acc": round(probe, 4), "per_particle": pp})
        print(f"  K={K}: acc={acc:.4f} spec_std={spec:.6f} probe={probe:.4f} "
              f"pp={pp} ({elapsed:.0f}s)")

    # ---- Experiment 2: CrossTalk frequency sweep ----
    print("\n--- Exp 2: CrossTalk frequency sweep (K=5) ---")
    for cf in [0, 1, 3, 5, 15]:
        t0 = time.time()
        model = LatentReasoner(K=5, T=15, ct_freq=cf).to(dev)
        train_model(model, train_ds, dev)
        acc = compute_accuracy(model, val_ds, dev)
        probe, spec, pp = measure_specialization(model, val_ds, dev, N)
        elapsed = time.time() - t0
        results.append({"experiment": "ct_sweep", "K": 5, "ct_freq": cf,
                        "accuracy": round(acc, 4), "spec_std": round(spec, 6),
                        "probe_acc": round(probe, 4), "per_particle": pp})
        print(f"  ct_freq={cf:2d}: acc={acc:.4f} spec_std={spec:.6f} "
              f"probe={probe:.4f} pp={pp} ({elapsed:.0f}s)")

    # ---- Experiment 3: Bottleneck vs CrossTalk comparison ----
    print("\n--- Exp 3: Bottleneck vs CrossTalk (K=5, T=15) ---")
    configs = [
        ("CrossTalk", {"ct_freq": 15, "bn": 64}),
        ("NoCrossTalk_noBN", {"ct_freq": 0, "bn": 64}),
        ("Bottleneck_bn16", {"ct_freq": 0, "bn": 16}),
        ("Bottleneck_bn8", {"ct_freq": 0, "bn": 8}),
        ("Bottleneck_bn4", {"ct_freq": 0, "bn": 4}),
        ("Both_ct15_bn16", {"ct_freq": 15, "bn": 16}),
    ]
    for name, cfg in configs:
        t0 = time.time()
        model = LatentReasoner(K=5, T=15, **cfg).to(dev)
        train_model(model, train_ds, dev)
        acc = compute_accuracy(model, val_ds, dev)
        probe, spec, pp = measure_specialization(model, val_ds, dev, N)
        elapsed = time.time() - t0
        results.append({"experiment": "comparison", "config": name,
                        "accuracy": round(acc, 4), "spec_std": round(spec, 6),
                        "probe_acc": round(probe, 4), "per_particle": pp})
        print(f"  {name:20s}: acc={acc:.4f} spec_std={spec:.6f} "
              f"probe={probe:.4f} ({elapsed:.0f}s)")

    # ---- Save & Display ----
    out = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
           "device": str(dev), "results": results}

    with open("/Users/liqiulin/Desktop/late_reasoning/results/final_results.json", "w") as f:
        json.dump(out, f, indent=2)

    print("\n" + "=" * 70)
    print("FINAL RESULTS SUMMARY")
    print("=" * 70)
    print(f"{'Experiment':<25} {'Accuracy':>8} {'SpecStd':>10} {'ProbeAcc':>8}")
    print("-" * 53)
    for r in results:
        name = r.get("config", f"K={r.get('K','?')} ct={r.get('ct_freq','?')}")
        print(f"{name:<25} {r['accuracy']:8.4f} {r['spec_std']:10.6f} {r['probe_acc']:8.4f}")

    # Determine winning hypothesis
    spec_values = [r["spec_std"] for r in results if r.get("spec_std", 0) > 0]
    max_spec = max(spec_values) if spec_values else 0

    print(f"\n=== HYPOTHESIS TEST ===")
    print(f"Max spec_std observed: {max_spec:.6f}")

    if max_spec < 0.005:
        print("RESULT: No specialization detected (Hypothesis D)")
        print("Particles do NOT naturally specialize under any condition tested.")
    else:
        # Find which condition gave max spec
        best = [r for r in results if r.get("spec_std", 0) == max_spec][0]
        print(f"Best condition: {best}")
        if "ct_freq" in best and best.get("ct_freq", 0) > 0:
            print("RESULT supports Hypothesis B: CrossTalk drives specialization")
        elif best.get("experiment") == "comparison" and "Bottleneck" in best.get("config", ""):
            print("RESULT supports Hypothesis A: Bottleneck drives specialization")

    print(f"\nFull results saved to results/final_results.json")
