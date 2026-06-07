"""GPU-scale verification: mirror the local experiment at transformer scale (d=768).
Key: particles receive DIFFERENT information through random projections (split-input mechanism).
Usage: python3 gpu_scale_verify.py
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import time, json, sys

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float32
print(f"Device: {device}")

# ================================================================
# Metrics (batch-aware)
# ================================================================
def particle_dissim(x):
    B, K, d = x.shape
    if K <= 1:
        return torch.tensor(0.0, device=x.device)
    x_n = F.normalize(x.float(), dim=-1)
    sim_mat = x_n @ x_n.transpose(-2, -1)
    triu = torch.triu(torch.ones(K, K, device=x.device), diagonal=1)
    per_batch = (sim_mat * triu.unsqueeze(0)).sum(dim=(1,2)) / (K * (K - 1) / 2)
    return (1.0 - per_batch.mean()).item()

def drift_alignment(total_drift):
    B, K, d = total_drift.shape
    if K <= 1:
        return torch.tensor(0.0, device=total_drift.device)
    drift_n = F.normalize(total_drift.float(), dim=-1)
    sim_mat = drift_n @ drift_n.transpose(-2, -1)
    triu = torch.triu(torch.ones(K, K, device=total_drift.device), diagonal=1)
    per_batch = (sim_mat * triu.unsqueeze(0)).sum(dim=(1,2)) / (K * (K - 1) / 2)
    return per_batch.mean().item()

# ================================================================
# Communication modules
# ================================================================
class CrossTalk(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.Wq = nn.Linear(d, d, bias=False)
        self.Wk = nn.Linear(d, d, bias=False)
        self.Wv = nn.Linear(d, d, bias=False)
        self.Wo = nn.Linear(d, d, bias=False)
    def forward(self, x):
        B, K, d = x.shape
        q, k, v = self.Wq(x), self.Wk(x), self.Wv(x)
        attn = torch.softmax((q @ k.transpose(-2, -1)) / (d ** 0.5), dim=-1)
        return self.Wo(attn @ v)

class SharedNoise(nn.Module):
    def __init__(self, d, K, sigma=0.1):
        super().__init__()
        self.noise = nn.Parameter(torch.randn(d) * sigma, requires_grad=False)
    def forward(self, x):
        return x + self.noise.unsqueeze(0).unsqueeze(0)

class AdditiveNoise(nn.Module):
    def __init__(self, d, K, sigma=0.1):
        super().__init__()
        self.noise = nn.Parameter(torch.randn(K, d) * sigma, requires_grad=False)
    def forward(self, x):
        return x + self.noise.unsqueeze(0)

class RingBPC(nn.Module):
    def __init__(self, d, bn_dim):
        super().__init__()
        self.compress = nn.Linear(d, bn_dim, bias=False)
        self.expand = nn.Linear(bn_dim, d, bias=False)
    def forward(self, x):
        B, K, d = x.shape
        out = x.clone()
        for k in range(K):
            out[:, k, :] += self.expand(self.compress(x[:, (k - 1) % K, :]))
        return out

class MeanPoolCT(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.linear = nn.Linear(d, d, bias=False)
    def forward(self, x):
        return x + self.linear(x.mean(dim=1, keepdim=True))

# ================================================================
# Character-level data (same as local arithmetic chain task)
# ================================================================
CHARS = " 0123456789-=+*|,"
C2I = {c: i for i, c in enumerate(CHARS)}
VOCAB = len(C2I)

def encode(text, max_len=30):
    return [C2I.get(c, 0) for c in text[:max_len]]

def gen_data(N, num, lo, hi):
    data = []
    for _ in range(num):
        x, parts, steps = lo + int(np.random.random() * (hi - lo + 1)), [], []
        parts.append(f"x0={x}")
        for _ in range(N):
            op = np.random.choice(["+", "-", "*"])
            v = lo + int(np.random.random() * (hi - lo + 1))
            if op == "+": x += v
            elif op == "-": x -= v
            else: x *= v
            parts.append(f"{op}{v}")
            steps.append({"+": 0, "-": 1, "*": 2}[op])
        data.append((",".join(parts), str(x), steps))
    return data

# ================================================================
# Multi-Particle System (mirrors local experiments)
# ================================================================
class MPLRModel(nn.Module):
    def __init__(self, d=768, K=6, T=5, comm_mode="none", bn_dim=16, noise_sigma=1.0):
        super().__init__()
        self.d, self.K, self.T = d, K, T
        self.comm_mode = comm_mode

        # Embedding: chars -> d
        self.embed = nn.Embedding(VOCAB, d)

        # Encoder: shared across particles, processes each particle's chunk
        self.encoder = nn.Linear(d, d)

        # Updater: processes each particle independently (shared weights)
        self.updater = nn.Sequential(
            nn.Linear(d, d), nn.GELU(), nn.Linear(d, d)
        )

        # Decoder: mean particles -> vocab
        self.decoder = nn.Linear(d, VOCAB)

        # Communication
        if comm_mode == "ct":
            self.comm = CrossTalk(d)
        elif comm_mode == "sharednoise":
            self.comm = SharedNoise(d, K, noise_sigma)
        elif comm_mode == "addnoise":
            self.comm = AdditiveNoise(d, K, noise_sigma)
        elif comm_mode == "ringbpc":
            self.comm = RingBPC(d, bn_dim)
        elif comm_mode == "meanpool":
            self.comm = MeanPoolCT(d)
        else:
            self.comm = None

    def forward(self, input_ids, return_metrics=True):
        """input_ids: [S] sequence of char indices."""
        S = len(input_ids)
        d, K, T = self.d, self.K, self.T
        device = input_ids.device

        # Embed input
        emb = self.embed(input_ids)  # [S, d]

        # Build initial context from first few tokens (like local experiment)
        ns = min(S, 10)
        ctx = emb[:ns].mean(dim=0)  # [d]

        # Encode context
        full_ctx = F.gelu(self.encoder(ctx.unsqueeze(0))).squeeze(0)  # [d]

        # Create K particles: each gets a different chunk of the context
        chunk = max(1, d // K)
        particles = []
        for k in range(K):
            pk = torch.randn(d, device=device) * 0.02
            start, end = k * chunk, min((k + 1) * chunk, d)
            pk[start:end] = full_ctx[start:end] + torch.randn(end - start, device=device) * 0.02
            particles.append(pk)
        p = torch.stack(particles, dim=0).unsqueeze(0)  # [1, K, d]

        # Recurrent steps
        total_drift = torch.zeros_like(p)
        for t in range(T):
            p_before = p.clone()
            pu = F.gelu(self.updater(p))
            p = p + pu
            if self.comm is not None:
                p = self.comm(p)
            total_drift = total_drift + (p - p_before)

        # Mean pool and decode
        final = p.mean(dim=1)  # [1, d]
        logits = self.decoder(final)  # [1, V]

        if return_metrics:
            da = drift_alignment(total_drift)
            dissim = particle_dissim(p)
            return logits, p, {"drift_align": da, "dissim": dissim}
        return logits, p, {}

    def train_step(self, input_ids, opt):
        S = len(input_ids)
        logits, particles, di = self.forward(input_ids)

        # Cross-entropy loss
        log_probs = F.log_softmax(logits, dim=-1)  # [1, V]
        loss = F.nll_loss(log_probs.expand(S, -1), input_ids, reduction='mean')

        opt.zero_grad()
        loss.backward()
        opt.step()

        return loss.item(), particles, di

def run_experiment(d, K, T, comm_mode, data, steps=200, lr=1e-3,
                   bn_dim=16, noise_sigma=1.0):
    model = MPLRModel(d, K, T, comm_mode, bn_dim, noise_sigma).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    losses, metrics_history = [], []
    for s in range(steps):
        text = data[s % len(data)][0] + "|" + data[s % len(data)][1] + "|"
        ids = torch.tensor(encode(text, 30), device=device, dtype=torch.long)
        loss, particles, di = model.train_step(ids, opt)
        losses.append(loss)
        metrics_history.append(di)

        if s % 50 == 0 or s == steps - 1:
            print(f"  step {s:3d}: loss={loss:.4f}  da={di['drift_align']:.4f}  dissim={di['dissim']:.4f}")

    avg_loss = sum(losses[-20:]) / 20
    final_metrics = metrics_history[-1]
    return avg_loss, final_metrics, losses, metrics_history

# ================================================================
# Main
# ================================================================
def main():
    print("=" * 72)
    print("  GPU-SCALE VERIFICATION: d=768 MPLR System")
    print("  Split-input initialization per particle (mirrors local exps)")
    print("=" * 72)

    data = gen_data(5, 100, 1, 50)
    configs = [
        ("NoCT",         "none"),
        ("CT(QKV)",      "ct"),
        ("SharedNoise",  "sharednoise"),
        ("AddNoise",     "addnoise"),
        ("RingBPC(bn=8)","ringbpc"),
        ("MeanPool",     "meanpool"),
    ]

    print(f"\n  {'Mode':18s} {'Loss':>8s} {'drift_align':>12s} {'dissim':>8s} {'State':>14s}")
    print("-" * 72)

    for name, mode in configs:
        torch.manual_seed(42)
        t0 = time.time()
        avg_loss, fm, losses, mh = run_experiment(
            d=768, K=6, T=5, comm_mode=mode, data=data, steps=200, bn_dim=8
        )
        elapsed = time.time() - t0
        state = ("COLLAPSED" if fm["dissim"] < 0.05
                 else ("DIVERSE" if fm["dissim"] > 0.1 else "INTERMED"))
        note = ""
        if name == "NoCT":
            note = " [should be DIVERSE]"
        elif name == "AddNoise":
            note = " [should be DIVERSE]"
        elif name == "SharedNoise":
            note = " [should COLLAPSE]"
        elif name == "CT(QKV)":
            note = " [should COLLAPSE]"
        print(f"  {name:18s} {avg_loss:8.4f} {fm['drift_align']:12.4f} {fm['dissim']:8.4f} {state:>14s}{note}  ({elapsed:.1f}s)")

    # Scale sweep
    print("\n--- Scale Sweep (CT mode) ---")
    print(f"  {'d':>6s} {'da':>8s} {'dissim':>8s} {'State':>14s}")
    print("-" * 44)
    for d_val in [32, 64, 128, 256, 512, 768]:
        torch.manual_seed(42)
        _, fm, _, _ = run_experiment(
            d=d_val, K=6, T=5, comm_mode="ct", data=data, steps=200
        )
        state = ("COLLAPSED" if fm["dissim"] < 0.05
                 else ("DIVERSE" if fm["dissim"] > 0.1 else "INTERMED"))
        print(f"  {d_val:6d} {fm['drift_align']:8.4f} {fm['dissim']:8.4f} {state:>14s}")

    # Drift alignment threshold
    print("\n--- Drift Alignment Threshold ---")
    all_pairs = []
    for name, mode in configs:
        torch.manual_seed(42)
        _, _, _, mh = run_experiment(
            d=768, K=6, T=5, comm_mode=mode, data=data, steps=200
        )
        for m in mh:
            all_pairs.append((m["drift_align"], m["dissim"]))

    da_vals = np.array([p[0] for p in all_pairs])
    dissim_vals = np.array([p[1] for p in all_pairs])
    collapsed = dissim_vals < 0.05
    predicted = da_vals > 0.9
    tp = (collapsed & predicted).sum()
    fp = (~collapsed & predicted).sum()
    tn = (~collapsed & ~predicted).sum()
    fn = (collapsed & ~predicted).sum()
    acc = (collapsed == predicted).sum() / len(all_pairs)
    print(f"  Samples: {len(all_pairs)} | Accuracy: {acc:.2%}")
    print(f"  TP={tp} FP={fp} TN={tn} FN={fn}")

    if torch.cuda.is_available():
        print(f"\n  Peak VRAM: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")

    print("\n" + "=" * 72)
    print("  Done.")
    print("=" * 72)

if __name__ == "__main__":
    main()
