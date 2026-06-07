#!/usr/bin/env python3
"""
GPT-2 Multi-Particle with PER-PARTICLE INPUT PERTURBATION
==========================================================
KEY FIX: Each particle receives DIFFERENT input subsequences,
enabling genuine representational divergence.
This resolves the fatal confound identified by all 3 ICLR reviewers.

Compares: NoCT vs CT vs BN with 5 seeds, 3000 steps each.
"""
import os
import torch, torch.nn as nn, torch.nn.functional as F
from transformers import GPT2Config, GPT2Model
import numpy as np, json, os, time

# ============== Communication Modules ==============
class CT(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.q = nn.Linear(d, d, False); self.k = nn.Linear(d, d, False)
        self.v = nn.Linear(d, d, False); self.o = nn.Linear(d, d, False)
    def forward(self, x):
        B, K, d = x.shape
        q = self.q(x); k = self.k(x); v = self.v(x)
        a = torch.softmax(q @ k.transpose(-2, -1) / (d ** 0.5), dim=-1)
        return self.o(a @ v)

class BN(nn.Module):
    def __init__(self, d, m):
        super().__init__()
        self.c = nn.Linear(d, m, False); self.e = nn.Linear(m, d, False)
    def forward(self, x):
        B, K, d = x.shape
        parts = [x[:, k:k+1, :] + self.e(self.c(x[:, (k-1) % K:(k-1) % K+1, :])) for k in range(K)]
        return torch.cat(parts, dim=1)

# ============== Model ==============
class MPGPT2(nn.Module):
    def __init__(self, K=4, mode="NoCT", bn=64):
        super().__init__()
        cfg = GPT2Config.from_pretrained("openai-community/gpt2")
        self.d = cfg.n_embd; self.K = K; self.mode = mode
        self.tf = GPT2Model(cfg)
        self.lm = nn.Linear(self.d, cfg.vocab_size, False)
        self.lm.weight = self.tf.wte.weight
        if mode == "CT": self.comm = CT(self.d)
        elif mode == "BN": self.comm = BN(self.d, bn)
        else: self.comm = None

    def forward(self, x):
        """
        x: (B, K, L) — K particles, each with DIFFERENT input sequence.
        Process each particle independently through shared transformer.
        Then apply cross-particle communication.
        """
        B, K, L = x.shape
        # Process each particle through shared transformer
        h = self.tf(x.view(B * K, L)).last_hidden_state  # (B*K, L, d)
        h = h.view(B, K, L, self.d)

        # Cross-particle communication
        if self.comm is not None:
            hn = h.clone()
            for t in range(L):
                hn[:, :, t, :] = h[:, :, t, :] + self.comm(h[:, :, t, :])
            h = hn

        return self.lm(h), h

# ============== Metrics ==============
def dissim(states):
    """1 - mean pairwise cosine similarity (per-particle)."""
    B, K, L, d = states.shape
    h = states[:, :, -1, :]  # Last token
    sims = []
    for i in range(K):
        for j in range(i + 1, K):
            sims.append(F.cosine_similarity(h[0, i].unsqueeze(0), h[0, j].unsqueeze(0)).item())
    return 1.0 - np.mean(sims) if sims else 0.0

# ============== Training ==============
def run(seed, mode, K=4, bn=64, steps=3000, bs=4, sl=128):
    torch.manual_seed(seed)
    device = torch.device("cuda")
    tokens = np.load(os.environ.get("DATA_DIR", "") + "/wikitext_tokens_gpt2.npy")
    model = MPGPT2(K=K, mode=mode, bn=bn).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    best_loss = float("inf")
    best_dissim = 0.0
    t0 = time.time()
    hist = []

    for step in range(steps):
        model.train()
        # KEY FIX: Each particle gets a DIFFERENT input subsequence
        base = (step * bs * K * sl) % (len(tokens) - bs * K * sl)
        particle_batches = []
        for k in range(K):
            start = base + k * sl
            chunk = tokens[start:start + sl]
            if len(chunk) < sl:
                chunk = np.pad(chunk, (0, sl - len(chunk)))
            particle_batches.append(chunk)
        # Shape: (bs, K, L) - each particle sees different text
        batch = torch.tensor(np.stack([particle_batches for _ in range(bs)]), dtype=torch.long, device=device)

        inp = batch  # (B, K, L)
        logits, _ = model(inp)
        lm = logits.mean(1)  # Pool predictions over particles
        loss = F.cross_entropy(lm[:, :-1, :].reshape(-1, lm.size(-1)), batch[:, 0, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 500 == 0 or step == steps - 1:
            with torch.no_grad():
                model.eval()
                _, states = model(inp[:1])
                d = dissim(states)
                # Validation
                vi = torch.randint(0, len(tokens) - K * sl, (bs,))
                val_particles = []
                for k in range(K):
                    vs = vi + k * sl
                    chunks = [tokens[vs[i]:vs[i] + sl] for i in range(bs)]
                    val_particles.append(chunks)
                val_batch = torch.tensor([[val_particles[k][i][j] if j < sl else 0 for j in range(sl)] for i in range(bs) for k in range(K)], dtype=torch.long, device=device).view(bs, K, sl)
                vl, _ = model(val_batch)
                vlm = vl.mean(1)
                vloss = F.cross_entropy(vlm[:, :-1, :].reshape(-1, vlm.size(-1)), val_batch[:, 0, 1:].reshape(-1))

            hist.append({"step": step, "loss": float(vloss), "dissim": float(d)})
            if vloss < best_loss: best_loss = float(vloss)
            if d > best_dissim: best_dissim = float(d)
            elapsed = time.time() - t0
            print(f"  {mode} s{seed} step{step}: loss={vloss:.4f} dissim={d:.4f} ({elapsed:.0f}s)")

    return best_loss, best_dissim, hist, time.time() - t0

# ============== Main ==============
if __name__ == "__main__":
    os.makedirs(os.environ.get("DATA_DIR", "") + "/results/multiparticle", exist_ok=True)
    seeds = [42, 123, 456, 789, 1024]
    modes = ["NoCT", "CT", "BN"]
    R = {}
    t0 = time.time()

    print("=" * 70)
    print("GPT-2 PER-PARTICLE INPUT PERTURBATION EXPERIMENT")
    print(f"Modes: {modes}, Seeds: {seeds}, Steps: 3000, K=4")
    print("Each particle receives DIFFERENT input subsequence")
    print("=" * 70)

    for mode in modes:
        best_losses = []
        best_dissims = []
        for s in seeds:
            bl, bd, hist, el = run(s, mode, steps=3000)
            best_losses.append(bl)
            best_dissims.append(bd)
            print(f"  => {mode} s{s}: best_loss={bl:.4f} best_dissim={bd:.4f} ({el:.0f}s)")

        R[mode] = {
            "mean_loss": float(np.mean(best_losses)),
            "std_loss": float(np.std(best_losses)),
            "mean_dissim": float(np.mean(best_dissims)),
            "std_dissim": float(np.std(best_dissims)),
            "losses": best_losses,
            "dissims": best_dissims,
        }
        print(f"  ## {mode}: loss={R[mode]['mean_loss']:.4f}+-{R[mode]['std_loss']:.4f}  "
              f"dissim={R[mode]['mean_dissim']:.4f}+-{R[mode]['std_dissim']:.4f}\n")

    # Statistical tests
    from scipy import stats as scipy_stats
    for a, b in [("NoCT", "CT"), ("NoCT", "BN"), ("CT", "BN")]:
        t_stat, p_val = scipy_stats.ttest_ind(R[a]["losses"], R[b]["losses"])
        print(f"  {a} vs {b}: t={t_stat:.3f}, p={p_val:.4f}")

    R["elapsed"] = time.time() - t0

    with open(os.environ.get("DATA_DIR", "") + "/results/multiparticle/gpt2_perparticle.json", "w") as f:
        json.dump(R, f, indent=2)

    print(f"\nDone in {R['elapsed']:.0f}s ({R['elapsed']/60:.1f}min)")
    for mode in modes:
        print(f"  {mode}: loss={R[mode]['mean_loss']:.4f}+-{R[mode]['std_loss']:.4f}  "
              f"dissim={R[mode]['mean_dissim']:.4f}+-{R[mode]['std_dissim']:.4f}")
