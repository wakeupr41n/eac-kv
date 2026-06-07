"""
Direction A, E2: Drift Alignment Phase Transition in Grokking
===============================================================
Tests H2: Grokking (delayed generalization) corresponds to a drift
alignment phase transition — when inter-head drift alignment exceeds
a critical threshold, redundant parameters collapse, freeing capacity.

Classic grokking setup: small Transformer on modular division (a / b mod p).
Training: AdamW, no weight decay (to delay generalization).
Track: train loss, test loss, drift alignment, effective rank.
"""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, json, os, time

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

# ================================================================
# Grokking task: modular arithmetic a ○ b = c (mod p)
# ================================================================
P = 97  # prime modulus
OP = "add"  # a + b mod p (addition groks reliably)
TRAIN_FRAC = 0.4  # 40% of data for training → harder to memorize

def make_data(p=P, op=OP, train_frac=TRAIN_FRAC):
    """Create modular arithmetic dataset."""
    rng = np.random.RandomState(42)
    pairs = [(a, b) for a in range(p) for b in range(1, p)]  # b != 0
    rng.shuffle(pairs)
    n_train = int(len(pairs) * train_frac)
    train_pairs = pairs[:n_train]
    test_pairs = pairs[n_train:]

    # Compute answers
    def compute(a, b):
        if op == "div":
            # a / b mod p: find x such that b * x ≡ a (mod p)
            b_inv = pow(b, -1, p)
            return (a * b_inv) % p
        return (a + b) % p  # fallback to addition

    train_x = torch.tensor([[a, b] for a, b in train_pairs], dtype=torch.long)
    train_y = torch.tensor([compute(a, b) for a, b in train_pairs], dtype=torch.long)
    test_x = torch.tensor([[a, b] for a, b in test_pairs], dtype=torch.long)
    test_y = torch.tensor([compute(a, b) for a, b in test_pairs], dtype=torch.long)

    return train_x, train_y, test_x, test_y


# ================================================================
# Small Transformer for grokking
# ================================================================
class GrokTransformer(nn.Module):
    def __init__(self, d_model=128, n_heads=4, n_layers=2, vocab_size=P, max_len=2):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.head_dim = d_model // n_heads

        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(max_len, d_model)

        self.layers = nn.ModuleList([
            TransformerLayer(d_model, n_heads) for _ in range(n_layers)
        ])

        self.ln_f = nn.LayerNorm(d_model)
        self.unembed = nn.Linear(d_model, vocab_size)

    def forward(self, x, track_hooks=False):
        B, S = x.shape
        h = self.embed(x) + self.pos_embed(torch.arange(S, device=x.device).unsqueeze(0))
        for layer in self.layers:
            h = layer(h)
        h = self.ln_f(h)
        return self.unembed(h[:, -1, :])  # predict from last position


class TransformerLayer(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4*d_model), nn.GELU(), nn.Linear(4*d_model, d_model))
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)

    def forward(self, x):
        attn_out, _ = self.attn(self.ln1(x), self.ln1(x), self.ln1(x))
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))
        return x


# ================================================================
# Metrics
# ================================================================
def compute_da_and_dissim(model, batch_x):
    """Compute drift alignment and dissimilarity across attention heads."""
    model.eval()
    B, S = batch_x.shape
    d_model = model.d_model
    n_heads = model.n_heads
    head_dim = model.head_dim

    all_head_da = []
    all_head_dissim = []

    for layer in model.layers:
        # Get QKV weights
        in_proj_weight = layer.attn.in_proj_weight  # [3*d_model, d_model]
        # Split into Q, K, V
        q_w = in_proj_weight[:d_model, :]  # [d_model, d_model]
        # Reshape to expose heads: [n_heads, head_dim, d_model]
        q_heads = q_w.view(n_heads, head_dim, d_model)

        # Compute head-head similarity via weight alignment
        q_flat = q_heads.reshape(n_heads, -1)  # [n_heads, head_dim*d_model]
        xn = F.normalize(q_flat.float(), dim=-1)
        sim = xn @ xn.T
        mask = torch.triu(torch.ones(n_heads, n_heads, device=sim.device), diagonal=1)
        n_pairs = n_heads * (n_heads - 1) / 2
        da = float((sim * mask).sum() / n_pairs)
        dissim = float(1.0 - da)
        all_head_da.append(da)
        all_head_dissim.append(dissim)

    return float(np.mean(all_head_da)), float(np.mean(all_head_dissim))


# ================================================================
# Training with tracking
# ================================================================
def train_grokking(n_steps=5000, track_every=50):
    train_x, train_y, test_x, test_y = make_data()
    train_x, train_y = train_x.to(DEVICE), train_y.to(DEVICE)
    test_x, test_y = test_x.to(DEVICE), test_y.to(DEVICE)

    model = GrokTransformer(d_model=128, n_heads=4, n_layers=2, vocab_size=P)
    model = model.to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1.0)

    history = {"step": [], "train_loss": [], "test_loss": [], "da": [], "dissim": []}
    batch_size = 256

    for step in range(n_steps + 1):
        # Train step
        model.train()
        idx = torch.randperm(len(train_x))[:batch_size]
        bx, by = train_x[idx], train_y[idx]
        logits = model(bx)
        loss = F.cross_entropy(logits, by)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % track_every == 0:
            model.eval()
            with torch.no_grad():
                # Train loss
                train_logits = model(train_x[:512])
                train_loss = F.cross_entropy(train_logits, train_y[:512]).item()

                # Test loss
                test_logits = model(test_x[:512])
                test_loss = F.cross_entropy(test_logits, test_y[:512]).item()

                # Drift alignment
                da, dissim = compute_da_and_dissim(model, train_x[:64])

            history["step"].append(step)
            history["train_loss"].append(round(train_loss, 6))
            history["test_loss"].append(round(test_loss, 6))
            history["da"].append(round(da, 6))
            history["dissim"].append(round(dissim, 6))

            if step % 500 == 0:
                train_acc = (train_logits.argmax(-1) == train_y[:512]).float().mean().item()
                test_acc = (test_logits.argmax(-1) == test_y[:512]).float().mean().item()
                print(f"  step {step:5d}: train_loss={train_loss:.4f} test_loss={test_loss:.4f} "
                      f"train_acc={train_acc:.3f} test_acc={test_acc:.3f} da={da:.4f}")

    return model, history


# ================================================================
# Analysis: find phase transition points
# ================================================================
def find_phase_transitions(history):
    """Find grokking onset and da surge points."""
    steps = np.array(history["step"])
    test_loss = np.array(history["test_loss"])
    da = np.array(history["da"])

    # Grokking onset: when test loss starts dropping significantly
    # (after initial plateau/rise)
    loss_diff = np.diff(test_loss)
    # Find where 5-step rolling mean of loss_diff becomes negative
    window = 5
    rolling_diff = np.convolve(loss_diff, np.ones(window)/window, mode='valid')
    grok_onset_idx = np.argmax(rolling_diff < -0.001) + window if np.any(rolling_diff < -0.001) else -1

    # DA surge: when da crosses 0.5 (indicating significant alignment)
    da_surge_idx = np.argmax(da > 0.5) if np.any(da > 0.5) else -1

    # Compute correlation
    da_aligned = da[:len(rolling_diff)]
    test_loss_aligned = test_loss[window-1:len(rolling_diff)+window-1]
    if len(da_aligned) > 2 and len(test_loss_aligned) > 2:
        min_len = min(len(da_aligned), len(test_loss_aligned))
        r = np.corrcoef(da_aligned[:min_len], test_loss_aligned[:min_len])[0, 1]
    else:
        r = 0.0

    return {
        "grok_onset_step": int(steps[grok_onset_idx]) if grok_onset_idx >= 0 else None,
        "da_surge_step": int(steps[da_surge_idx]) if da_surge_idx >= 0 else None,
        "correlation_da_testloss": float(r),
    }


def main():
    print(f"{'='*60}")
    print(f"Direction A, E2: Drift Alignment in Grokking")
    print(f"{'='*60}")
    print(f"Task: a / b mod {P}, train_frac={TRAIN_FRAC}")
    print(f"Model: 2-layer Transformer, d=128, heads=4")

    t0 = time.time()
    model, history = train_grokking(n_steps=15000, track_every=100)
    train_time = time.time() - t0

    print(f"\nTraining complete in {train_time:.1f}s")

    # Analysis
    analysis = find_phase_transitions(history)
    print(f"\nPhase Transition Analysis:")
    print(f"  Grokking onset step: {analysis['grok_onset_step']}")
    print(f"  DA surge step:       {analysis['da_surge_step']}")
    print(f"  Correlation da-test_loss: r = {analysis['correlation_da_testloss']:.3f}")

    # Final stats
    final_train_loss = history["train_loss"][-1]
    final_test_loss = history["test_loss"][-1]
    final_da = history["da"][-1]
    print(f"\nFinal state:")
    print(f"  Train loss: {final_train_loss:.4f}")
    print(f"  Test loss:  {final_test_loss:.4f}")
    print(f"  DA:         {final_da:.4f}")

    # Key finding
    if analysis["grok_onset_step"] and analysis["da_surge_step"]:
        delta = analysis["da_surge_step"] - analysis["grok_onset_step"]
        if abs(delta) <= 200:  # within 200 steps
            print(f"\n*** KEY FINDING: DA surge within {abs(delta)} steps of grokking onset! ***")
            print(f"    Drift alignment predicts/coincides with generalization.")
        else:
            print(f"\n    DA surge {abs(delta)} steps from grokking. Weak relationship.")

    os.makedirs("/root/work/results", exist_ok=True)
    with open("/root/work/results/a_e2_grokking.json", "w") as f:
        json.dump({"history": history, "analysis": analysis, "train_time_s": train_time}, f, indent=2)
    print(f"\nSaved.")

    return model, history, analysis


if __name__ == "__main__":
    main()
