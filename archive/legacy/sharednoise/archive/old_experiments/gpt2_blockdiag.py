"""GPT-2 + Block-Diagonal Multi-Particle Latent Reasoning.

KEY DESIGN: Each particle receives only its own chunk of GPT-2's output.
Communication is the ONLY path for cross-chunk information flow.
This is the first experiment where asymmetric communication can be USEFUL.

Hypotheses:
- NoCT: HIGH loss (no cross-chunk info flow through comm)
- CT(QKV): LOW loss but COLLAPSED (info flows but particles collapse)
- SharedNoise: HIGH loss + COLLAPSED (shared noise carries no info)
- AddNoise: HIGH loss + DIVERSE (independent noise carries no info)
- RingBPC: LOW loss + DIVERSE (ring passes info, asymmetry prevents collapse)

Usage: python3 gpt2_blockdiag.py
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2Model, GPT2Config
import numpy as np
import time

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# ================================================================
# Metrics
# ================================================================
def particle_dissim(x):
    B, K = x.shape[0], x.shape[1]
    if K <= 1: return 0.0
    x_n = F.normalize(x.float(), dim=-1)
    sim_mat = x_n @ x_n.transpose(-2, -1)
    triu = torch.triu(torch.ones(K, K, device=x.device), diagonal=1)
    return (1.0 - (sim_mat * triu.unsqueeze(0)).sum(dim=(1,2)).mean() / (K*(K-1)/2)).item()

def drift_alignment(total_drift):
    B, K = total_drift.shape[0], total_drift.shape[1]
    if K <= 1: return 0.0
    drift_n = F.normalize(total_drift.float(), dim=-1)
    sim_mat = drift_n @ drift_n.transpose(-2, -1)
    triu = torch.triu(torch.ones(K, K, device=total_drift.device), diagonal=1)
    return (sim_mat * triu.unsqueeze(0)).sum(dim=(1,2)).mean().item() / (K*(K-1)/2)

# ================================================================
# Communication modules (same as before)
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
        attn = torch.softmax((q @ k.transpose(-2, -1)) / (d**0.5), dim=-1)
        return self.Wo(attn @ v)

class SharedNoise(nn.Module):
    def __init__(self, d, K, sigma=1.0):
        super().__init__()
        self.noise = nn.Parameter(torch.randn(d) * sigma, requires_grad=False)
    def forward(self, x):
        return x + self.noise.unsqueeze(0).unsqueeze(0)

class AdditiveNoise(nn.Module):
    def __init__(self, d, K, sigma=1.0):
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

# ================================================================
# GPT-2 + Block-Diagonal MPLR
# ================================================================
class GPT2BlockDiagMPLR(nn.Module):
    def __init__(self, gpt2_model, K=6, T=5, comm_mode="none", bn_dim=16):
        super().__init__()
        self.gpt2 = gpt2_model
        self.K, self.T = K, T
        self.d = gpt2_model.config.hidden_size

        # Freeze GPT-2
        for p in self.gpt2.parameters():
            p.requires_grad = False
        self.gpt2.eval()

        chunk = max(1, self.d // K)
        self.chunk = chunk

        # Block-diagonal projection: each particle gets its own chunk
        # Project GPT-2 output (d) to particle chunk
        self.particle_proj = nn.ModuleList([
            nn.Linear(self.d, chunk, bias=False) for _ in range(K)
        ])

        # Updater: processes each particle independently (shared weights)
        self.updater = nn.Sequential(
            nn.Linear(self.d, self.d), nn.GELU(), nn.Linear(self.d, self.d)
        )

        # Communication
        if comm_mode == "ct":
            self.comm = CrossTalk(self.d)
        elif comm_mode == "sharednoise":
            self.comm = SharedNoise(self.d, K)
        elif comm_mode == "addnoise":
            self.comm = AdditiveNoise(self.d, K)
        elif comm_mode == "ringbpc":
            self.comm = RingBPC(self.d, bn_dim)
        else:
            self.comm = None
        self.comm_mode = comm_mode

        # Decoder: mean of particles → vocab
        self.decoder = nn.Linear(self.d, gpt2_model.config.vocab_size)

    def forward(self, input_ids):
        B, S = input_ids.shape
        d, K, T = self.d, self.K, self.T
        chunk = self.chunk

        with torch.no_grad():
            gpt2_out = self.gpt2(input_ids).last_hidden_state  # [B, S, d]
            ctx = gpt2_out.mean(dim=1)  # [B, d]

        # Block-diagonal: each particle gets its own chunk
        particles = []
        for k in range(K):
            pk_chunk = self.particle_proj[k](ctx)  # [B, chunk]
            # Pad to full d
            pk = torch.zeros(B, d, device=input_ids.device)
            start, end = k * chunk, min((k + 1) * chunk, d)
            pk[:, start:end] = pk_chunk
            particles.append(pk)
        p = torch.stack(particles, dim=1)  # [B, K, d]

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
        final = p.mean(dim=1)  # [B, d]
        logits = self.decoder(final)  # [B, V]

        da = drift_alignment(total_drift)
        dissim = particle_dissim(p)

        return logits, p, {"drift_align": da, "dissim": dissim}

# ================================================================
# Data: WikiText-2 style (character-level, our arithmetic task)
# ================================================================
CHARS = " 0123456789-=+*|,abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
C2I = {c: i for i, c in enumerate(CHARS)}
VOCAB = len(C2I)

def gen_data(N, num, lo, hi):
    data = []
    for _ in range(num):
        x = lo + int(np.random.random() * (hi - lo + 1))
        parts = [f"x0={x}"]
        for _ in range(N):
            op = np.random.choice(["+", "-", "*"])
            v = lo + int(np.random.random() * (hi - lo + 1))
            if op == "+": x += v
            elif op == "-": x -= v
            else: x *= v
            parts.append(f"{op}{v}")
        data.append(",".join(parts) + "|" + str(x) + "|")
    return data

class CharDataset(torch.utils.data.Dataset):
    def __init__(self, texts, max_len=64, vocab_size=VOCAB):
        self.texts = texts
        self.max_len = max_len
        self.vocab_size = vocab_size
    def __len__(self): return len(self.texts)
    def __getitem__(self, idx):
        text = self.texts[idx]
        ids = [C2I.get(c, 0) for c in text[:self.max_len]]
        ids = ids + [0] * (self.max_len - len(ids))
        return {"input_ids": torch.tensor(ids, dtype=torch.long)}

# ================================================================
# TinyGPT2: minimal GPT-2-like model (faster to load, same architecture)
# ================================================================
class TinyGPT2Config:
    def __init__(self, vocab_size=VOCAB, hidden_size=256, num_layers=4, num_heads=4):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_heads = num_heads

class TinyGPT2(nn.Module):
    """Minimal GPT-2 architecture for controlled experiments."""
    def __init__(self, config):
        super().__init__()
        self.config = config
        d = config.hidden_size
        self.wte = nn.Embedding(config.vocab_size, d)
        self.wpe = nn.Embedding(128, d)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=config.num_heads, dim_feedforward=d*4,
            dropout=0.0, activation='gelu', batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=config.num_layers)
        self.lm_head = nn.Linear(d, config.vocab_size)

    def forward(self, input_ids):
        B, S = input_ids.shape
        pos = torch.arange(S, device=input_ids.device).unsqueeze(0)
        x = self.wte(input_ids) + self.wpe(pos)
        out = self.transformer(x)
        return type('obj', (object,), {'last_hidden_state': out})()

# ================================================================
# Training
# ================================================================
def train_epoch(model, dataloader, opt, max_steps=150):
    model.train()
    losses, metrics_history = [], []
    for step, batch in enumerate(dataloader):
        if step >= max_steps: break
        input_ids = batch["input_ids"].to(device)

        logits, particles, di = model(input_ids[:, :-1])

        # Predict last token
        loss = F.cross_entropy(logits, input_ids[:, -1])

        opt.zero_grad()
        loss.backward()
        opt.step()

        losses.append(loss.item())
        metrics_history.append(di)

        if step % 50 == 0 or step == max_steps - 1:
            print(f"  step {step:3d}: loss={loss.item():.4f}  da={di['drift_align']:.4f}  dissim={di['dissim']:.4f}")

    return sum(losses[-20:]) / min(20, len(losses)), metrics_history

# ================================================================
# Main
# ================================================================
def main():
    print("=" * 72)
    print("  GPT-2 + BLOCK-DIAGONAL MULTI-PARTICLE LATENT REASONING")
    print("  Each particle only sees its own chunk of GPT-2 output")
    print("  Communication is the ONLY cross-chunk information path")
    print("=" * 72)

    # Build TinyGPT2
    config = TinyGPT2Config(vocab_size=VOCAB, hidden_size=256, num_layers=4, num_heads=4)
    tiny_gpt2 = TinyGPT2(config).to(device)
    print(f"\n  TinyGPT2: d=256, layers=4, heads=4")

    # Generate data
    data = gen_data(5, 200, 1, 50)
    dataset = CharDataset(data, max_len=64)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=8, shuffle=True)

    configs = [
        ("NoCT",          "none",        "HIGH (no cross-chunk info)"),
        ("CT(QKV)",       "ct",          "LOW but COLLAPSED"),
        ("SharedNoise",   "sharednoise", "HIGH + COLLAPSED"),
        ("AddNoise",      "addnoise",    "HIGH + DIVERSE"),
        ("RingBPC(bn=8)", "ringbpc",     "LOW + DIVERSE [TARGET]"),
    ]

    print(f"\n  {'Mode':18s} {'Loss':>8s} {'drift_align':>12s} {'dissim':>8s} {'State':>14s}  Hypothesis")
    print("-" * 90)

    results = {}
    for name, mode, hypothesis in configs:
        torch.manual_seed(42)
        model = GPT2BlockDiagMPLR(tiny_gpt2, K=6, T=5, comm_mode=mode, bn_dim=8).to(device)

        # Train only MPLR params (not GPT-2)
        gpt2_param_ids = set(id(p) for p in tiny_gpt2.parameters())
        trainable = [p for p in model.parameters() if id(p) not in gpt2_param_ids]
        opt = torch.optim.AdamW(trainable, lr=1e-3)

        t0 = time.time()
        avg_loss, mh = train_epoch(model, dataloader, opt, max_steps=150)
        elapsed = time.time() - t0

        fm = mh[-1]
        state = ("COLLAPSED" if fm["dissim"] < 0.05
                 else ("DIVERSE" if fm["dissim"] > 0.1 else "INTERMED"))
        results[name] = {"loss": avg_loss, **fm, "state": state, "time": elapsed}
        print(f"  {name:18s} {avg_loss:8.4f} {fm['drift_align']:12.4f} {fm['dissim']:8.4f} {state:>14s}  {hypothesis}  ({elapsed:.1f}s)")

    # Summary
    print("\n--- ANALYSIS ---")
    noct_loss = results["NoCT"]["loss"]
    for name, mode, hypothesis in configs:
        r = results[name]
        better = "BETTER" if r["loss"] < noct_loss - 0.05 else ("SAME" if abs(r["loss"] - noct_loss) < 0.05 else "WORSE")
        print(f"  {name:18s}: loss={r['loss']:.4f} (vs NoCT={noct_loss:.4f} {better:>6s})  dissim={r['dissim']:.4f}  {r['state']}")

    print("\n" + "=" * 72)
    print("  KEY QUESTION: Can RingBPC deliver LOW loss + DIVERSE")
    print("  = useful asymmetric communication?")
    print("=" * 72)

if __name__ == "__main__":
    main()
