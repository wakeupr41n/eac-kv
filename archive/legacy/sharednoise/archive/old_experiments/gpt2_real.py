"""Real GPT-2 with multi-particle latent reasoning.
GPT-2-small (124M, d=768), frozen encoder.
K latent tokens + cross-particle communication.
Fine-tune on arithmetic reasoning task.

Usage: python3 gpt2_real.py
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2Model, GPT2Config
import numpy as np
import time

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
print(f"VRAM init: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")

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
            out[:, k, :] += self.expand(self.compress(x[:, (k-1) % K, :]))
        return out

# ================================================================
# GPT-2 + MPLR
# ================================================================
class GPT2MPLR(nn.Module):
    def __init__(self, gpt2, lm_head, K=8, T=3, comm_mode="none", bn_dim=32, noise_sigma=1.0):
        super().__init__()
        self.gpt2 = gpt2
        self.lm_head = lm_head
        self.K, self.T = K, T
        self.d = gpt2.config.hidden_size  # 768

        # Freeze GPT-2 + lm_head
        for p in self.gpt2.parameters():
            p.requires_grad = False
        for p in self.lm_head.parameters():
            p.requires_grad = False

        # K learnable latent token embeddings
        self.latent_tokens = nn.Parameter(torch.randn(K, self.d) * 0.02)

        # Updater: small MLP processing each particle
        self.updater = nn.Sequential(
            nn.Linear(self.d, self.d), nn.GELU(), nn.Linear(self.d, self.d)
        )

        # Communication
        if comm_mode == "ct":
            self.comm = CrossTalk(self.d)
        elif comm_mode == "sharednoise":
            self.comm = SharedNoise(self.d, K, noise_sigma)
        elif comm_mode == "addnoise":
            self.comm = AdditiveNoise(self.d, K, noise_sigma)
        elif comm_mode == "ringbpc":
            self.comm = RingBPC(self.d, bn_dim)
        else:
            self.comm = None
        self.comm_mode = comm_mode

    def forward(self, input_ids):
        B, S = input_ids.shape
        d, K, T = self.d, self.K, self.T

        # Get input embeddings from GPT-2
        embed = self.gpt2.wte(input_ids)  # [B, S, d]

        # Prepend latent tokens
        latent = self.latent_tokens.unsqueeze(0).expand(B, -1, -1)  # [B, K, d]
        full_input = torch.cat([latent, embed], dim=1)  # [B, K+S, d]

        # Position embeddings for full sequence
        pos_ids = torch.arange(K + S, device=input_ids.device).unsqueeze(0)
        pos_emb = self.gpt2.wpe(pos_ids)
        hidden_states = full_input + pos_emb

        # Run through GPT-2 transformer (frozen, no grad)
        with torch.no_grad():
            gpt2_out = self.gpt2(inputs_embeds=hidden_states)
            hidden_states = gpt2_out.last_hidden_state

        # Extract latent token states (particles)
        particles = hidden_states[:, :K, :]  # [B, K, d]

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

        # Mean pool and decode
        final = p.mean(dim=1)  # [B, d]
        logits = self.lm_head(final)  # [B, V]

        da = drift_alignment(total_drift)
        dissim = particle_dissim(p)

        return logits, p, {"drift_align": da, "dissim": dissim}

# ================================================================
# Data: Arithmetic chains
# ================================================================
CHARS = " 0123456789-=+*|,"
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
    def __init__(self, texts, max_len=64):
        self.texts, self.max_len = texts, max_len
    def __len__(self): return len(self.texts)
    def __getitem__(self, idx):
        text = self.texts[idx]
        ids = [C2I.get(c, 0) for c in text[:self.max_len]]
        ids = ids + [0] * (self.max_len - len(ids))
        return {"input_ids": torch.tensor(ids, dtype=torch.long)}

# ================================================================
# Training
# ================================================================
def train_epoch(model, dataloader, opt, max_steps=200):
    model.train()
    losses, metrics_history = [], []
    for step, batch in enumerate(dataloader):
        if step >= max_steps: break
        input_ids = batch["input_ids"].to(device)
        logits, particles, di = model(input_ids[:, :-1])
        loss = F.cross_entropy(logits, input_ids[:, -1])
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item()); metrics_history.append(di)
        if step % 50 == 0 or step == max_steps - 1:
            print(f"  step {step:3d}: loss={loss.item():.4f}  da={di['drift_align']:.4f}  dissim={di['dissim']:.4f}")
    return sum(losses[-20:]) / min(20, len(losses)), metrics_history

# ================================================================
# Main
# ================================================================
def main():
    print("=" * 72)
    print("  REAL GPT-2 (124M) + Multi-Particle Latent Reasoning")
    print("  d=768, K=8 latent tokens, T=3 recurrent steps")
    print("  GPT-2 frozen, only latent+updater+comm trained")
    print("=" * 72)

    # Load GPT-2
    print("\nLoading GPT-2-small...")
    from transformers import GPT2LMHeadModel
    gpt2_lm = GPT2LMHeadModel.from_pretrained("gpt2").to(device)
    gpt2 = gpt2_lm.transformer  # GPT2Model
    lm_head = gpt2_lm.lm_head   # Tied with wte
    for p in lm_head.parameters(): p.requires_grad = False
    gpt2.eval()

    params_total = sum(p.numel() for p in gpt2.parameters())
    print(f"GPT-2 params: {params_total:,}")
    print(f"VRAM after load: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")

    # Generate data
    data = gen_data(5, 200, 1, 50)
    dataset = CharDataset(data, max_len=64)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=8, shuffle=True)

    configs = [
        ("NoCT",          "none"),
        ("CT(QKV)",       "ct"),
        ("SharedNoise",   "sharednoise"),
        ("AddNoise",      "addnoise"),
        ("RingBPC(bn=16)","ringbpc"),
    ]

    print(f"\n  {'Mode':18s} {'Loss':>8s} {'drift_align':>12s} {'dissim':>8s} {'State':>14s}")
    print("-" * 72)

    results = {}
    for name, mode in configs:
        torch.manual_seed(42)
        print(f"\n  [{name}]")
        model = GPT2MPLR(gpt2, lm_head, K=8, T=3, comm_mode=mode, bn_dim=16).to(device)
        # Only train MPLR params (not GPT-2 or lm_head)
        frozen_ids = set(id(p) for p in list(gpt2.parameters()) + list(lm_head.parameters()))
        trainable = [p for p in model.parameters() if id(p) not in frozen_ids and p.requires_grad]
        n_trainable = sum(p.numel() for p in trainable)
        print(f"    Trainable params: {n_trainable:,}")

        opt = torch.optim.AdamW(trainable, lr=1e-3)
        t0 = time.time()
        avg_loss, mh = train_epoch(model, dataloader, opt, max_steps=200)
        elapsed = time.time() - t0

        fm = mh[-1]
        state = ("COLLAPSED" if fm["dissim"] < 0.05
                 else ("DIVERSE" if fm["dissim"] > 0.1 else "INTERMED"))
        results[name] = {"loss": avg_loss, **fm, "state": state, "time": elapsed}
        print(f"  {name:18s} {avg_loss:8.4f} {fm['drift_align']:12.4f} {fm['dissim']:8.4f} {state:>14s}  ({elapsed:.1f}s)")

    print(f"\n  Peak VRAM: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")
    print("\n" + "=" * 72)
    print("  GPT-2 MPLR experiment complete.")
    print("=" * 72)

if __name__ == "__main__":
    main()
