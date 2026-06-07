"""MPLR d=256 WikiText-2 LONGER training: NoCT vs RingBPC(bn=8) vs StdTF(d=256).

1000 steps with cosine LR, test PPL every 100 steps.
Shows whether NoCT/RingBPC catches up to StdTF with longer training.

Usage: python3 /root/longer_training.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import time, sys, os, json, math

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SCRIPT_START = time.time()
print(f"Device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# ================================================================
# Data Loading
# ================================================================
def load_data(path):
    with open(path) as f:
        sentences = [l.strip() for l in f if l.strip()]
    return sentences

def build_vocab(sentences):
    chars = sorted(set("".join(sentences)))
    c2i = {c: i for i, c in enumerate(chars)}
    i2c = {i: c for c, i in c2i.items()}
    return c2i, i2c, len(chars)

def encode(sentences, c2i, max_len=128):
    encoded = []
    for s in sentences:
        ids = [c2i.get(c, 0) for c in s[:max_len]]
        if len(ids) >= 3:
            encoded.append(ids)
    return encoded

# ================================================================
# Communication Modules
# ================================================================
class RingBPCModule(nn.Module):
    """RingBPC: Ring-based bottleneck particle communication."""
    def __init__(self, d, bn_dim):
        super().__init__()
        self.compress = nn.Linear(d, bn_dim, bias=False)
        self.expand = nn.Linear(bn_dim, d, bias=False)

    def forward(self, x):
        B, K, d = x.shape
        out = x.clone()
        for k in range(K):
            out[:, k, :] = out[:, k, :] + self.expand(self.compress(x[:, (k-1) % K, :]))
        return out

# ================================================================
# Models
# ================================================================
class MPLRModel(nn.Module):
    """MPLR with configurable communication."""
    def __init__(self, d, K, T, comm_module, vocab_size):
        super().__init__()
        self.d, self.K, self.T = d, K, T
        self.embedding = nn.Embedding(vocab_size, d)
        self.updater = nn.Sequential(
            nn.Linear(d, d * 2), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(d * 2, d * 2), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(d * 2, d),
        )
        self.ln1 = nn.LayerNorm(d)
        self.ln2 = nn.LayerNorm(d)
        self.decoder = nn.Linear(d, vocab_size)
        self.comm = comm_module

    def forward(self, ids):
        B, S = ids.shape
        emb = self.embedding(ids)
        ctx = emb.mean(dim=1)  # [B, d] pooled context

        # Initialize K particles from context + noise
        chunk = max(1, self.d // self.K)
        particles = []
        for k in range(self.K):
            pk = torch.randn(B, self.d, device=ids.device) * 0.02
            s, e = k * chunk, min((k+1) * chunk, self.d)
            pk[:, s:e] = F.gelu(ctx)[:, s:e]
            particles.append(pk)
        p = torch.stack(particles, dim=1)  # [B, K, d]

        # Recurrent iteration
        for t in range(self.T):
            residual = p
            p = self.ln1(p)
            p = residual + self.updater(p)
            if self.comm is not None:
                p = self.ln2(p)
                p = p + self.comm(p)

        final = p.mean(dim=1)  # [B, d]
        logits = self.decoder(final)
        return logits, p, {}

class StandardTransformer(nn.Module):
    """Standard Transformer baseline."""
    def __init__(self, d_model, vocab_size, n_layers=4, n_heads=None, d_ff=None, dropout=0.1):
        super().__init__()
        if n_heads is None:
            n_heads = max(2, d_model // 64)
        if d_ff is None:
            d_ff = d_model * 4
        self.emb = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(256, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
            dropout=dropout, activation='gelu', batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, ids):
        B, S = ids.shape
        pos_ids = torch.arange(S, device=ids.device).unsqueeze(0).expand(B, -1)
        mask = nn.Transformer.generate_square_subsequent_mask(S, device=ids.device)
        h = self.transformer(self.emb(ids) + self.pos(pos_ids), mask=mask, is_causal=True)
        return self.lm_head(h[:, -1, :]), None, {}

# ================================================================
# Cosine LR Schedule
# ================================================================
def cosine_lr(step, max_steps, max_lr, warmup_steps=50, min_lr=1e-6):
    """Cosine learning rate schedule with linear warmup."""
    if step < warmup_steps:
        return max_lr * step / max(warmup_steps, 1)
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / max(max_steps - warmup_steps, 1)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))

# ================================================================
# Evaluation on full test set
# ================================================================
@torch.no_grad()
def evaluate_test(model, test_data):
    """Full evaluation on test set. Returns loss and perplexity."""
    model.eval()
    losses = []
    for ids_raw in test_data:
        ids = torch.tensor(ids_raw, device=device, dtype=torch.long)
        if len(ids) < 3:
            continue
        ctx = ids[:-1].unsqueeze(0)
        target = ids[-1:]
        logits, _, _ = model(ctx)
        losses.append(F.cross_entropy(logits, target).item())
    avg_loss = np.mean(losses) if losses else float('inf')
    return avg_loss, np.exp(avg_loss)

@torch.no_grad()
def evaluate_val(model, val_data, n_samples=200):
    """Evaluate on val set subset."""
    model.eval()
    vlosses = []
    n_eval = min(n_samples, len(val_data))
    indices = np.random.RandomState(123).choice(len(val_data), n_eval, replace=False)
    for vi in indices:
        ids = torch.tensor(val_data[vi], device=device, dtype=torch.long)
        if len(ids) < 3:
            continue
        ctx = ids[:-1].unsqueeze(0)
        target = ids[-1:]
        logits, _, _ = model(ctx)
        vlosses.append(F.cross_entropy(logits, target).item())
    avg_loss = np.mean(vlosses) if vlosses else float('inf')
    return avg_loss, np.exp(avg_loss)

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# ================================================================
# Training with cosine schedule, test PPL logging every 100 steps
# ================================================================
def train_model_with_tracking(model, train_data, val_data, test_data,
                               n_steps=1000, batch_size=16, lr=1e-3,
                               warmup_steps=50, eval_every=100,
                               model_name="model"):
    """Train model and return trajectory of train/val/test PPL."""
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    n_train = len(train_data)
    train_losses = []
    trajectory = []  # list of {step, train_loss, val_loss, val_ppl, test_loss, test_ppl}

    for step in range(n_steps):
        # Cosine LR
        current_lr = cosine_lr(step, n_steps, lr, warmup_steps)
        for pg in opt.param_groups:
            pg['lr'] = current_lr

        # Sample batch
        indices = np.random.choice(n_train, min(batch_size, n_train), replace=False)
        opt.zero_grad()
        batch_loss, n_valid = 0.0, 0

        for idx in indices:
            ids = torch.tensor(train_data[idx], device=device, dtype=torch.long)
            if len(ids) < 3:
                continue
            ctx = ids[:-1].unsqueeze(0)
            target = ids[-1:]
            logits, _, _ = model(ctx)
            loss = F.cross_entropy(logits, target)
            (loss / len(indices)).backward()
            batch_loss += loss.item()
            n_valid += 1

        if n_valid > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            train_losses.append(batch_loss / n_valid)

        # Logging every eval_every steps
        if (step + 1) % eval_every == 0 or step == 0 or step == n_steps - 1:
            train_loss_avg = np.mean(train_losses[-50:]) if train_losses else 0

            # Val evaluation
            val_loss, val_ppl = evaluate_val(model, val_data, n_samples=200)

            # Test evaluation (full)
            test_loss, test_ppl = evaluate_test(model, test_data)

            record = {
                "step": step + 1,
                "train_loss": float(train_loss_avg),
                "val_loss": float(val_loss),
                "val_ppl": float(val_ppl),
                "test_loss": float(test_loss),
                "test_ppl": float(test_ppl),
                "lr": float(current_lr),
            }
            trajectory.append(record)

            print(f"  [{model_name}] Step {step+1:4d}/{n_steps} | "
                  f"train_loss: {train_loss_avg:.4f} | "
                  f"val_loss: {val_loss:.4f} | val_ppl: {val_ppl:.2f} | "
                  f"test_loss: {test_loss:.4f} | test_ppl: {test_ppl:.2f} | "
                  f"lr: {current_lr:.2e}")

    return trajectory

# ================================================================
# Main
# ================================================================
def main():
    print("="*72)
    print("  MPLR d=256 WikiText-2 LONGER Training")
    print("  NoCT vs RingBPC(bn=8) vs StdTF(d=256)")
    print("  1000 steps, cosine LR, test PPL every 100 steps")
    print("="*72)

    # Load data
    print("\nLoading WikiText-2...")
    train_sentences = load_data('/root/wikitext_corpus.txt')
    test_sentences = load_data('/root/wikitext_test.txt')
    c2i, i2c, vocab_size = build_vocab(train_sentences + test_sentences)

    # Encode
    train_encoded = encode(train_sentences, c2i, max_len=128)
    test_encoded = encode(test_sentences, c2i, max_len=128)

    # Split train into train/val: 85/15 (more train data for 1000 steps)
    n_total = len(train_encoded)
    n_train = int(n_total * 0.85)
    indices = np.random.RandomState(42).permutation(n_total)
    train_data = [train_encoded[i] for i in indices[:n_train]]
    val_data = [train_encoded[i] for i in indices[n_train:]]

    print(f"  Vocab size: {vocab_size}")
    print(f"  Train: {len(train_data)}, Val: {len(val_data)}, Test: {len(test_encoded)}")
    print(f"  Sample: '{train_sentences[0][:80]}...'")

    # Hyperparameters
    d, K, T = 256, 6, 5
    N_STEPS = 1000
    BATCH_SIZE = 16
    LR = 1e-3
    EVAL_EVERY = 100

    print(f"\n  Hyperparameters:")
    print(f"  d={d}, K={K}, T={T}, steps={N_STEPS}, batch={BATCH_SIZE}, lr={LR}")
    print(f"  Cosine LR schedule, test PPL every {EVAL_EVERY} steps")

    all_trajectories = {}

    # ================================================================
    # 1. NoCT (MPLR without communication)
    # ================================================================
    print(f"\n{'='*72}")
    print(f"  [1/3] Training NoCT (d=256, K=6, T=5, no communication) - 1000 steps")
    print(f"{'='*72}")
    torch.manual_seed(42); np.random.seed(42)
    torch.cuda.empty_cache()
    model = MPLRModel(d, K, T, comm_module=None, vocab_size=vocab_size).to(device)
    n_params = count_params(model)
    print(f"  Parameters: {n_params:,}")
    t0 = time.time()
    traj = train_model_with_tracking(
        model, train_data, val_data, test_encoded,
        n_steps=N_STEPS, batch_size=BATCH_SIZE, lr=LR,
        eval_every=EVAL_EVERY, model_name="NoCT"
    )
    elapsed = time.time() - t0
    print(f"  [NoCT] Final Test PPL: {traj[-1]['test_ppl']:.2f} | Time: {elapsed:.0f}s")
    all_trajectories["NoCT"] = {"trajectory": traj, "params": n_params, "time": elapsed}
    del model; torch.cuda.empty_cache()

    # ================================================================
    # 2. RingBPC(bn=8)
    # ================================================================
    print(f"\n{'='*72}")
    print(f"  [2/3] Training RingBPC(bn=8) (d=256, K=6, T=5, bottleneck=8) - 1000 steps")
    print(f"{'='*72}")
    torch.manual_seed(42); np.random.seed(42)
    torch.cuda.empty_cache()
    comm = RingBPCModule(d, bn_dim=8)
    model = MPLRModel(d, K, T, comm_module=comm, vocab_size=vocab_size).to(device)
    n_params = count_params(model)
    print(f"  Parameters: {n_params:,}")
    t0 = time.time()
    traj = train_model_with_tracking(
        model, train_data, val_data, test_encoded,
        n_steps=N_STEPS, batch_size=BATCH_SIZE, lr=LR,
        eval_every=EVAL_EVERY, model_name="RingBPC"
    )
    elapsed = time.time() - t0
    print(f"  [RingBPC(bn=8)] Final Test PPL: {traj[-1]['test_ppl']:.2f} | Time: {elapsed:.0f}s")
    all_trajectories["RingBPC(bn=8)"] = {"trajectory": traj, "params": n_params, "time": elapsed}
    del model; torch.cuda.empty_cache()

    # ================================================================
    # 3. StdTF(d=256)
    # ================================================================
    print(f"\n{'='*72}")
    print(f"  [3/3] Training StdTF(d=256) Standard Transformer - 1000 steps")
    print(f"{'='*72}")
    torch.manual_seed(42); np.random.seed(42)
    torch.cuda.empty_cache()
    model = StandardTransformer(256, vocab_size, n_layers=4, n_heads=4, d_ff=1024, dropout=0.1).to(device)
    n_params = count_params(model)
    print(f"  Parameters: {n_params:,}")
    t0 = time.time()
    traj = train_model_with_tracking(
        model, train_data, val_data, test_encoded,
        n_steps=N_STEPS, batch_size=BATCH_SIZE, lr=LR,
        eval_every=EVAL_EVERY, model_name="StdTF"
    )
    elapsed = time.time() - t0
    print(f"  [StdTF(d=256)] Final Test PPL: {traj[-1]['test_ppl']:.2f} | Time: {elapsed:.0f}s")
    all_trajectories["StdTF(d=256)"] = {"trajectory": traj, "params": n_params, "time": elapsed}
    del model; torch.cuda.empty_cache()

    # ================================================================
    # SUMMARY
    # ================================================================
    print(f"\n{'='*72}")
    print(f"  FINAL RESULTS: d=256 WikiText-2 (1000 steps, cosine LR)")
    print(f"{'='*72}")

    # Header
    header = f"  {'Model':20s} {'Params':>10s} {'Final Test PPL':>15s} {'Min Test PPL':>15s} {'Time':>10s}"
    print(header)
    print(f"  {'-'*70}")

    for name in ["NoCT", "RingBPC(bn=8)", "StdTF(d=256)"]:
        r = all_trajectories[name]
        traj = r["trajectory"]
        final_ppl = traj[-1]["test_ppl"]
        min_ppl = min(t["test_ppl"] for t in traj)
        best_step = [t for t in traj if t["test_ppl"] == min_ppl][0]["step"]
        print(f"  {name:20s} {r['params']:>10,} {final_ppl:>15.2f} {min_ppl:>15.2f} {r['time']:>8.0f}s")

    # Detailed trajectory table
    print(f"\n  --- Test PPL Trajectory (every {EVAL_EVERY} steps) ---")
    steps_list = [t["step"] for t in all_trajectories["NoCT"]["trajectory"]]
    print(f"  {'Step':>6s}" + "".join(f" {name:>12s}" for name in ["NoCT", "RingBPC(bn=8)", "StdTF(d=256)"]))
    print(f"  {'-'*46}")
    for i, step in enumerate(steps_list):
        vals = []
        for name in ["NoCT", "RingBPC(bn=8)", "StdTF(d=256)"]:
            vals.append(f"{all_trajectories[name]['trajectory'][i]['test_ppl']:>12.2f}")
        print(f"  {step:>6d}" + "".join(vals))

    # Does MPLR catch up to StdTF?
    stdtf_min = min(t["test_ppl"] for t in all_trajectories["StdTF(d=256)"]["trajectory"])
    print(f"\n  {'='*70}")
    print(f"  ANALYSIS: Does MPLR catch up to StdTF with longer training?")
    print(f"  {'='*70}")
    print(f"  StdTF(d=256) best Test PPL: {stdtf_min:.2f}")
    for name in ["NoCT", "RingBPC(bn=8)"]:
        noct_min = min(t["test_ppl"] for t in all_trajectories[name]["trajectory"])
        noct_final = all_trajectories[name]["trajectory"][-1]["test_ppl"]
        delta = noct_min - stdtf_min
        pct = (delta / stdtf_min * 100) if stdtf_min > 0 else 0
        print(f"  {name:20s} best PPL: {noct_min:.2f} | gap to StdTF: +{delta:.2f} ({pct:+.1f}%)")
        print(f"  {'':20s} final PPL: {noct_final:.2f}")

    elapsed_total = time.time() - SCRIPT_START
    print(f"\n  Total time: {elapsed_total:.0f}s ({elapsed_total/60:.1f}m)")
    print(f"{'='*72}")

    # Save results
    output = {
        "config": {
            "d": d, "K": K, "T": T, "N_STEPS": N_STEPS,
            "batch_size": BATCH_SIZE, "lr": LR, "schedule": "cosine",
        },
        "trajectories": {name: {"trajectory": all_trajectories[name]["trajectory"],
                                 "params": all_trajectories[name]["params"],
                                 "time": all_trajectories[name]["time"]}
                          for name in all_trajectories},
    }
    with open('/root/longer_training_results.json', 'w') as f:
        # Convert numpy types
        json.dump(output, f, indent=2, default=lambda x: float(x) if hasattr(x, 'item') else x)
    print(f"\nResults saved to /root/longer_training_results.json")

if __name__ == "__main__":
    main()
