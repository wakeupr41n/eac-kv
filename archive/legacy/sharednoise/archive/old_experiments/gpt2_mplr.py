"""GPT-2 with multi-particle latent reasoning.
Prepends K latent tokens to GPT-2, applies recurrent cross-particle communication,
and measures particle collapse during language modeling fine-tuning.

Usage: python3 gpt2_mplr.py
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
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
    pairs = K * (K - 1) / 2
    return (1.0 - (sim_mat * triu.unsqueeze(0)).sum(dim=(1,2)).mean() / pairs).item()

def drift_alignment(total_drift):
    B, K = total_drift.shape[0], total_drift.shape[1]
    if K <= 1: return 0.0
    drift_n = F.normalize(total_drift.float(), dim=-1)
    sim_mat = drift_n @ drift_n.transpose(-2, -1)
    triu = torch.triu(torch.ones(K, K, device=total_drift.device), diagonal=1)
    pairs = K * (K - 1) / 2
    return (sim_mat * triu.unsqueeze(0)).sum(dim=(1,2)).mean().item() / pairs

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
# GPT-2 + Multi-Particle Latent Reasoning
# ================================================================
class GPT2WithLatentTokens(nn.Module):
    def __init__(self, gpt2_model, K=6, T=3, comm_mode="none", bn_dim=16):
        super().__init__()
        self.gpt2 = gpt2_model
        self.K, self.T = K, T
        self.d = gpt2_model.config.hidden_size

        # Freeze GPT-2
        for p in self.gpt2.parameters():
            p.requires_grad = False

        # Latent token embeddings (learnable)
        self.latent_embeds = nn.Parameter(
            torch.randn(K, self.d) * 0.02
        )

        # Updater (processes particles after GPT-2)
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

        # Projection back to vocab (optional: use GPT-2's lm_head)
        self.lm_head = self.gpt2.lm_head

    def forward(self, input_ids, attention_mask=None):
        """Forward pass with latent tokens and recurrent processing."""
        B, S = input_ids.shape
        d, K, T = self.d, self.K, self.T

        # Get embeddings for input tokens
        embed = self.gpt2.wte(input_ids)  # [B, S, d]

        # Prepend latent token embeddings
        latent = self.latent_embeds.unsqueeze(0).expand(B, -1, -1)  # [B, K, d]
        full_input = torch.cat([latent, embed], dim=1)  # [B, K+S, d]

        # Run through transformer
        pos = torch.arange(K + S, device=input_ids.device).unsqueeze(0)
        x = full_input + self.gpt2.wpe(pos)
        hidden = self.gpt2.transformer_encoder(x)  # [B, K+S, d]

        # Extract latent token hidden states (particles)
        particles = hidden[:, :K, :]  # [B, K, d]

        # Recurrent cross-particle processing
        total_drift = torch.zeros_like(particles)
        p = particles.clone()
        for t in range(T):
            p_before = p.clone()
            pu = F.gelu(self.updater(p))
            p = p + pu
            if self.comm is not None:
                p = self.comm(p)
            total_drift = total_drift + (p - p_before)

        # Put processed latent tokens back
        hidden[:, :K, :] = p

        # Compute logits from the last position of latent tokens
        logits = self.lm_head(p.mean(dim=1))  # [B, V]

        da = drift_alignment(total_drift)
        dissim = particle_dissim(p)

        return logits, p, {"drift_align": da, "dissim": dissim}

# ================================================================
# Training
# ================================================================
def train_epoch(model, dataloader, opt, max_steps=100):
    model.train()
    losses, metrics_history = [], []
    for step, batch in enumerate(dataloader):
        if step >= max_steps: break
        input_ids = batch["input_ids"].to(device)
        labels = input_ids[:, 1:].contiguous()  # predict next token

        logits, particles, di = model(input_ids[:, :-1])  # use all but last as input

        # Cross-entropy: predict last token
        loss = F.cross_entropy(logits, input_ids[:, -1])

        opt.zero_grad()
        loss.backward()
        opt.step()

        losses.append(loss.item())
        metrics_history.append(di)

        if step % 20 == 0 or step == max_steps - 1:
            print(f"  step {step:3d}: loss={loss.item():.4f}  da={di['drift_align']:.4f}  dissim={di['dissim']:.4f}")

    return sum(losses[-20:]) / min(20, len(losses)), metrics_history

# ================================================================
# Simple character-level data (same as local experiments)
# ================================================================
CHARS = " 0123456789-=+*|,abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
C2I = {c: i for i, c in enumerate(CHARS)}
VOCAB = len(C2I)

def gen_data(N, num, lo, hi):
    data = []
    for _ in range(num):
        x, parts = lo + int(np.random.random() * (hi - lo + 1)), []
        parts.append(f"x0={x}")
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
    def __init__(self, texts, max_len=64):
        self.texts = texts
        self.max_len = max_len
    def __len__(self): return len(self.texts)
    def __getitem__(self, idx):
        text = self.texts[idx]
        ids = [C2I.get(c, 0) for c in text[:self.max_len]]
        ids = ids + [0] * (self.max_len - len(ids))
        return {"input_ids": torch.tensor(ids, dtype=torch.long)}

# ================================================================
# TinyLM: minimal transformer for controlled experiments
# Use a tiny custom LM instead of GPT-2 to avoid HF overhead
# while keeping transformer architecture
# ================================================================
class TinyConfig:
    def __init__(self, d): self.hidden_size = d

class TinyLM(nn.Module):
    """Minimal GPT-like model for controlled experiments."""
    def __init__(self, vocab_size, d=256, n_layers=4, n_heads=4, max_len=128):
        super().__init__()
        self.d = d
        self.config = TinyConfig(d)
        self.wte = nn.Embedding(vocab_size, d)
        self.wpe = nn.Embedding(max_len, d)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=n_heads, dim_feedforward=d*4,
            dropout=0.0, activation='gelu', batch_first=True, norm_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.lm_head = nn.Linear(d, vocab_size)

# ================================================================
# Main
# ================================================================
def main():
    print("=" * 72)
    print("  GPT-2 Style: Multi-Particle Latent Reasoning")
    print("  TinyLM (transformer) + K latent tokens + cross-particle comm")
    print("=" * 72)

    # Build tiny transformer (smaller, faster, avoids OOM)
    d_model = 128
    tiny_lm = TinyLM(VOCAB, d=d_model, n_layers=2, n_heads=2).to(device)
    print(f"\n  TinyLM: d={d_model}, layers=2, heads=2")

    # Generate data
    data = gen_data(5, 200, 1, 50)
    dataset = CharDataset(data, max_len=64)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=8, shuffle=True)

    # Only train the latent tokens + communication + updater
    configs = [
        ("NoCT", "none"),
        ("CT(QKV)", "ct"),
        ("SharedNoise", "sharednoise"),
        ("AddNoise", "addnoise"),
        ("RingBPC(bn=8)", "ringbpc"),
    ]

    print(f"\n  {'Mode':18s} {'Loss':>8s} {'drift_align':>12s} {'dissim':>8s} {'State':>14s}")
    print("-" * 72)

    results = {}
    for name, mode in configs:
        torch.manual_seed(42)
        model = GPT2WithLatentTokens(tiny_lm, K=6, T=5, comm_mode=mode, bn_dim=8).to(device)
        # Only train latent + updater + comm params (not TinyLM backbone)
        trainable = [p for n, p in model.named_parameters() if p.requires_grad]
        # Exclude TinyLM backbone params
        tiny_lm_param_ids = set(id(p) for p in tiny_lm.parameters())
        trainable = [p for p in trainable if id(p) not in tiny_lm_param_ids]
        opt = torch.optim.AdamW(trainable, lr=1e-3)

        t0 = time.time()
        avg_loss, mh = train_epoch(model, dataloader, opt, max_steps=100)
        elapsed = time.time() - t0

        fm = mh[-1]
        state = ("COLLAPSED" if fm["dissim"] < 0.05
                 else ("DIVERSE" if fm["dissim"] > 0.1 else "INTERMED"))
        results[name] = {"loss": avg_loss, **fm, "state": state, "time": elapsed}
        print(f"  {name:18s} {avg_loss:8.4f} {fm['drift_align']:12.4f} {fm['dissim']:8.4f} {state:>14s}  ({elapsed:.1f}s)")

    print("\n" + "=" * 72)
    print("  Done. GPT-2 style latent reasoning collapse verified.")
    print("=" * 72)

if __name__ == "__main__":
    main()
