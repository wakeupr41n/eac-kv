"""
Direction A, E2 v2: Drift Alignment in Grokking — FIXED
==========================================================
BUG FIX: v1 measured WEIGHT cosine similarity, not REPRESENTATION drift alignment.
v2 correctly captures per-head hidden state outputs during forward passes
and tracks how inter-head dissimilarity evolves during grokking.

Measures:
1. Per-head output dissim at each checkpoint (static head diversity)
2. Δdissim between checkpoints (how fast head diversity changes)
3. Effective rank of head output matrix
4. Alignment with grokking onset
"""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, json, os, time

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

# ================================================================
# Grokking task
# ================================================================
P = 97
TRAIN_FRAC = 0.4

def make_data(p=P, train_frac=TRAIN_FRAC):
    rng = np.random.RandomState(42)
    pairs = [(a, b) for a in range(p) for b in range(1, p)]
    rng.shuffle(pairs)
    n_train = int(len(pairs) * train_frac)
    train_pairs = pairs[:n_train]
    test_pairs = pairs[n_train:]
    train_x = torch.tensor([[a, b] for a, b in train_pairs], dtype=torch.long)
    train_y = torch.tensor([(a + b) % p for a, b in train_pairs], dtype=torch.long)
    test_x = torch.tensor([[a, b] for a, b in test_pairs], dtype=torch.long)
    test_y = torch.tensor([(a + b) % p for a, b in test_pairs], dtype=torch.long)
    return train_x, train_y, test_x, test_y


# ================================================================
# Model with head-output extraction
# ================================================================
class GrokTransformerV2(nn.Module):
    def __init__(self, d_model=128, n_heads=4, n_layers=2, vocab_size=P):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.head_dim = d_model // n_heads

        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(2, d_model)

        self.layers = nn.ModuleList([
            TransformerLayerV2(d_model, n_heads) for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.unembed = nn.Linear(d_model, vocab_size)

    def forward(self, x, return_head_outputs=False):
        B, S = x.shape
        h = self.embed(x) + self.pos_embed(torch.arange(S, device=x.device).unsqueeze(0))
        all_head_outputs = []
        for layer in self.layers:
            h, head_outs = layer(h, return_head_outputs)
            if return_head_outputs:
                all_head_outputs.append(head_outs)
        h = self.ln_f(h)
        logits = self.unembed(h[:, -1, :])
        if return_head_outputs:
            return logits, all_head_outputs
        return logits


class TransformerLayerV2(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.in_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4*d_model), nn.GELU(), nn.Linear(4*d_model, d_model))
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)

    def _split_heads(self, x):
        B, S, D = x.shape
        x = x.view(B, S, self.n_heads, self.head_dim)
        return x.transpose(1, 2)  # [B, n_heads, S, head_dim]

    def forward(self, x, return_head_outputs=False):
        # Multi-head attention with per-head output capture
        residual = x
        x_norm = self.ln1(x)
        B, S, D = x_norm.shape

        qkv = self.in_proj(x_norm)  # [B, S, 3*D]
        q, k, v = qkv.chunk(3, dim=-1)

        q = self._split_heads(q)  # [B, n_heads, S, hd]
        k = self._split_heads(k)
        v = self._split_heads(v)

        scale = self.head_dim ** -0.5
        attn_weights = F.softmax(q @ k.transpose(-2, -1) * scale, dim=-1)
        attn_out = attn_weights @ v  # [B, n_heads, S, hd]

        # Per-head outputs BEFORE out_proj (these are the component representations)
        head_outputs = attn_out.transpose(1, 2).reshape(B, S, D)  # [B, S, D]
        # Split back into per-head: [B, n_heads, S, head_dim]
        per_head = attn_out  # [B, n_heads, S, head_dim]

        # Output projection
        attn_out = self.out_proj(head_outputs)
        x = residual + attn_out
        x = x + self.mlp(self.ln2(x))

        if return_head_outputs:
            # Return per-head outputs pooled over sequence
            # per_head: [B, n_heads, S, head_dim] → [n_heads, head_dim]
            return x, per_head.mean(dim=(0, 2))  # average over batch and sequence
        return x, None


# ================================================================
# Proper metrics
# ================================================================
def compute_head_metrics(model, batch_x):
    """Compute inter-head dissimilarity and effective rank from actual head outputs."""
    model.eval()
    with torch.no_grad():
        _, all_head_outputs = model(batch_x[:64].to(DEVICE), return_head_outputs=True)

    # Use last layer head outputs
    head_outs = all_head_outputs[-1]  # [n_heads, head_dim]

    # Inter-head dissimilarity
    K = head_outs.shape[0]
    xn = F.normalize(head_outs.float(), dim=-1)
    sim = xn @ xn.T
    mask = torch.triu(torch.ones(K, K, device=sim.device), diagonal=1)
    n_pairs = K * (K - 1) / 2
    dissim = float(1.0 - (sim * mask).sum() / n_pairs)

    # Effective rank via SVD
    try:
        # Stack head outputs into [K, head_dim] matrix
        s = torch.linalg.svdvals(head_outs.float())
        eff_rank = float((s.sum()**2) / max((s**2).sum(), 1e-10))
    except:
        eff_rank = float(K)

    return dissim, eff_rank


# ================================================================
# Training
# ================================================================
def train_grokking(n_steps=15000, track_every=100):
    train_x, train_y, test_x, test_y = make_data()
    train_x, train_y = train_x.to(DEVICE), train_y.to(DEVICE)
    test_x, test_y = test_x.to(DEVICE), test_y.to(DEVICE)

    model = GrokTransformerV2(d_model=128, n_heads=4, n_layers=2)
    model = model.to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1.0)

    history = {"step": [], "train_loss": [], "test_loss": [],
               "dissim_L0": [], "dissim_L1": [], "eff_rank_L0": [], "eff_rank_L1": []}
    batch_size = 256

    for step in range(n_steps + 1):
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
                train_logits = model(train_x[:512])
                train_loss = F.cross_entropy(train_logits, train_y[:512]).item()
                test_logits = model(test_x[:512])
                test_loss = F.cross_entropy(test_logits, test_y[:512]).item()

                # Head metrics per layer
                _, all_heads = model(train_x[:64].to(DEVICE), return_head_outputs=True)

            history["step"].append(step)
            history["train_loss"].append(round(train_loss, 6))
            history["test_loss"].append(round(test_loss, 6))

            for li, head_outs in enumerate(all_heads):
                xn = F.normalize(head_outs.float(), dim=-1)
                sim = xn @ xn.T
                n_heads = head_outs.shape[0]
                mask = torch.triu(torch.ones(n_heads, n_heads, device=sim.device), diagonal=1)
                n_pairs = n_heads * (n_heads - 1) / 2
                dissim = float(1.0 - (sim * mask).sum() / n_pairs)
                try:
                    s = torch.linalg.svdvals(head_outs.float())
                    eff_rank = float((s.sum()**2) / max((s**2).sum(), 1e-10))
                except:
                    eff_rank = float(n_heads)
                history[f"dissim_L{li}"].append(round(dissim, 6))
                history[f"eff_rank_L{li}"].append(round(eff_rank, 4))

            if step % 500 == 0:
                train_acc = (train_logits.argmax(-1) == train_y[:512]).float().mean().item()
                test_acc = (test_logits.argmax(-1) == test_y[:512]).float().mean().item()
                print(f"  step {step:5d}: train={train_loss:.4f}/{train_acc:.3f} "
                      f"test={test_loss:.4f}/{test_acc:.3f} "
                      f"dissim=[{history['dissim_L0'][-1]:.3f},{history['dissim_L1'][-1]:.3f}] "
                      f"erank=[{history['eff_rank_L0'][-1]:.1f},{history['eff_rank_L1'][-1]:.1f}]")

    return model, history


def analyze(history):
    """Find relationship between dissim dynamics and grokking."""
    steps = np.array(history["step"])
    test_loss = np.array(history["test_loss"])
    dissim_l0 = np.array(history["dissim_L0"])
    dissim_l1 = np.array(history["dissim_L1"])

    # Find grokking onset: first step where test_loss drops >50% from peak
    peak_idx = np.argmax(test_loss[:len(test_loss)//2])  # peak in first half
    if peak_idx < len(test_loss) - 1:
        # Find where test_loss drops significantly
        for i in range(peak_idx + 1, len(test_loss)):
            if test_loss[i] < test_loss[peak_idx] * 0.5:
                grok_onset = int(steps[i])
                grok_idx = i
                break
        else:
            grok_onset = None
            grok_idx = None
    else:
        grok_onset = None
        grok_idx = None

    # Check if dissim changes significantly around grokking
    if grok_idx and grok_idx > 5:
        pre_dissim_l0 = dissim_l0[grok_idx-5:grok_idx].mean()
        post_dissim_l0 = dissim_l0[grok_idx:grok_idx+5].mean() if grok_idx+5 < len(dissim_l0) else dissim_l0[grok_idx:].mean()
        delta_dissim = post_dissim_l0 - pre_dissim_l0
    else:
        delta_dissim = 0

    return {
        "grok_onset_step": grok_onset,
        "delta_dissim_L0_at_grok": float(delta_dissim),
        "final_dissim_L0": float(dissim_l0[-1]),
        "final_dissim_L1": float(dissim_l1[-1]),
        "final_erank_L0": float(np.mean(history["eff_rank_L0"][-10:])),
        "final_erank_L1": float(np.mean(history["eff_rank_L1"][-10:])),
    }


def main():
    print(f"{'='*60}")
    print(f"E2 v2: Drift Alignment in Grokking — FIXED (REPRESENTATION)")
    print(f"{'='*60}")

    t0 = time.time()
    model, history = train_grokking(n_steps=15000, track_every=100)
    train_time = time.time() - t0
    print(f"\nTraining: {train_time:.1f}s")

    analysis = analyze(history)
    print(f"\nAnalysis:")
    print(f"  Grokking onset: step {analysis['grok_onset_step']}")
    print(f"  Δdissim at grok: {analysis['delta_dissim_L0_at_grok']:.4f}")
    print(f"  Final dissim: L0={analysis['final_dissim_L0']:.4f} L1={analysis['final_dissim_L1']:.4f}")
    print(f"  Final eff_rank: L0={analysis['final_erank_L0']:.1f} L1={analysis['final_erank_L1']:.1f}")

    # Key finding
    if abs(analysis['delta_dissim_L0_at_grok']) > 0.1:
        print(f"\n*** HEADS CHANGE SIGNIFICANTLY at grokking onset! ***")
    else:
        print(f"\nHeads stable through grokking. Dissim change = {analysis['delta_dissim_L0_at_grok']:.4f}")

    os.makedirs("/root/work/results", exist_ok=True)
    with open("/root/work/results/a_e2_grokking_v2.json", "w") as f:
        json.dump({"history": history, "analysis": analysis}, f, indent=2)
    print("Saved.")


if __name__ == "__main__":
    main()
