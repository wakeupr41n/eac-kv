"""MPLR d=512 WikiText-2 training: NoCT vs CT(QKV) vs RingBPC(bn=8) vs StdTF(d=512).

Usage: python3 train_d512_wikitext.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import time, sys, os, json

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
class CrossTalkModule(nn.Module):
    """CT(QKV): Cross-particle attention with Q/K/V projections."""
    def __init__(self, d):
        super().__init__()
        self.Wq = nn.Linear(d, d, bias=False)
        self.Wk = nn.Linear(d, d, bias=False)
        self.Wv = nn.Linear(d, d, bias=False)
        self.Wo = nn.Linear(d, d, bias=False)

    def forward(self, x):
        B, K, d = x.shape
        q, k, v = self.Wq(x), self.Wk(x), self.Wv(x)
        a = torch.softmax((q @ k.transpose(-2, -1)) / (d**0.5), dim=-1)
        return self.Wo(a @ v)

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
        # Deeper updater for d=512 scale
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
# Training
# ================================================================
def train_model(model, train_data, val_data, n_steps=300, batch_size=16,
                lr=1e-3, warmup_steps=50, eval_every=25):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=n_steps, pct_start=warmup_steps/n_steps)

    n_train = len(train_data)
    train_losses = []
    best_val_loss = float('inf')

    for step in range(n_steps):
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
            scheduler.step()
            train_losses.append(batch_loss / n_valid)

        # Validation
        if step % eval_every == 0 and val_data:
            model.eval()
            vlosses = []
            with torch.no_grad():
                for vi in np.random.choice(len(val_data), min(200, len(val_data)), replace=False):
                    ids = torch.tensor(val_data[vi], device=device, dtype=torch.long)
                    if len(ids) < 3:
                        continue
                    ctx = ids[:-1].unsqueeze(0)
                    target = ids[-1:]
                    logits, _, _ = model(ctx)
                    vlosses.append(F.cross_entropy(logits, target).item())
            val_loss = np.mean(vlosses) if vlosses else float('inf')
            if val_loss < best_val_loss:
                best_val_loss = val_loss
            if step % 75 == 0:
                train_loss_avg = np.mean(train_losses[-20:]) if train_losses else 0
                print(f"  Step {step:4d} | train_loss: {train_loss_avg:.4f} | val_loss: {val_loss:.4f} | val_ppl: {np.exp(val_loss):.2f}")
            model.train()

    # Final evaluation on validation set (for model selection)
    model.eval()
    final_vlosses = []
    with torch.no_grad():
        for vi in range(min(500, len(val_data))):
            ids = torch.tensor(val_data[vi], device=device, dtype=torch.long)
            if len(ids) < 3:
                continue
            ctx = ids[:-1].unsqueeze(0)
            target = ids[-1:]
            logits, _, _ = model(ctx)
            final_vlosses.append(F.cross_entropy(logits, target).item())

    val_loss = np.mean(final_vlosses) if final_vlosses else float('inf')
    return {
        "val_loss": val_loss,
        "val_perplexity": np.exp(val_loss),
        "best_val_loss": best_val_loss,
    }

def evaluate_test(model, test_data):
    """Full evaluation on test set."""
    model.eval()
    losses = []
    with torch.no_grad():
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

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# ================================================================
# Main
# ================================================================
def main():
    print("="*72)
    print("  MPLR d=512 WikiText-2 Experiment")
    print("  NoCT vs CT(QKV) vs RingBPC(bn=8) vs StdTF(d=512)")
    print("="*72)

    # Load data
    print("\nLoading WikiText-2...")
    train_sentences = load_data('/root/wikitext_corpus.txt')
    test_sentences = load_data('/root/wikitext_test.txt')
    c2i, i2c, vocab_size = build_vocab(train_sentences + test_sentences)

    # Encode
    train_encoded = encode(train_sentences, c2i, max_len=128)
    test_encoded = encode(test_sentences, c2i, max_len=128)

    # Split train into train/val: 80/20
    n_total = len(train_encoded)
    n_train = int(n_total * 0.8)
    indices = np.random.RandomState(42).permutation(n_total)
    train_data = [train_encoded[i] for i in indices[:n_train]]
    val_data = [train_encoded[i] for i in indices[n_train:]]

    print(f"  Vocab size: {vocab_size}")
    print(f"  Train: {len(train_data)}, Val: {len(val_data)}, Test: {len(test_encoded)}")
    print(f"  Sample: '{train_sentences[0][:80]}...'")

    # Hyperparameters
    d, K, T = 512, 6, 5
    N_STEPS = 300
    BATCH_SIZE = 16
    LR = 1e-3
    EVAL_EVERY = 25

    print(f"\n  Hyperparameters:")
    print(f"  d={d}, K={K}, T={T}, steps={N_STEPS}, batch={BATCH_SIZE}, lr={LR}")
    print(f"  Eval every {EVAL_EVERY} steps")

    results = {}

    # ================================================================
    # 1. NoCT
    # ================================================================
    print(f"\n{'='*72}")
    print(f"  [1/4] Training NoCT (K=6, no communication)")
    print(f"{'='*72}")
    torch.manual_seed(42); np.random.seed(42)
    torch.cuda.empty_cache()
    model = MPLRModel(d, K, T, comm_module=None, vocab_size=vocab_size).to(device)
    n_params = count_params(model)
    print(f"  Parameters: {n_params:,}")
    t0 = time.time()
    r = train_model(model, train_data, val_data, n_steps=N_STEPS, batch_size=BATCH_SIZE,
                    lr=LR, eval_every=EVAL_EVERY)
    test_loss, test_ppl = evaluate_test(model, test_encoded)
    elapsed = time.time() - t0
    print(f"  [NoCT] Val PPL: {r['val_perplexity']:.2f} | Test Loss: {test_loss:.4f} | Test PPL: {test_ppl:.2f} | Time: {elapsed:.0f}s")
    results["NoCT"] = {"val_ppl": r['val_perplexity'], "test_ppl": test_ppl, "test_loss": test_loss,
                       "params": n_params, "time": elapsed}
    del model; torch.cuda.empty_cache()

    # ================================================================
    # 2. CT(QKV)
    # ================================================================
    print(f"\n{'='*72}")
    print(f"  [2/4] Training CT(QKV) (K=6, cross-particle attention)")
    print(f"{'='*72}")
    torch.manual_seed(42); np.random.seed(42)
    torch.cuda.empty_cache()
    comm = CrossTalkModule(d)
    model = MPLRModel(d, K, T, comm_module=comm, vocab_size=vocab_size).to(device)
    n_params = count_params(model)
    print(f"  Parameters: {n_params:,}")
    t0 = time.time()
    r = train_model(model, train_data, val_data, n_steps=N_STEPS, batch_size=BATCH_SIZE,
                    lr=LR, eval_every=EVAL_EVERY)
    test_loss, test_ppl = evaluate_test(model, test_encoded)
    elapsed = time.time() - t0
    print(f"  [CT(QKV)] Val PPL: {r['val_perplexity']:.2f} | Test Loss: {test_loss:.4f} | Test PPL: {test_ppl:.2f} | Time: {elapsed:.0f}s")
    results["CT(QKV)"] = {"val_ppl": r['val_perplexity'], "test_ppl": test_ppl, "test_loss": test_loss,
                          "params": n_params, "time": elapsed}
    del model; torch.cuda.empty_cache()

    # ================================================================
    # 3. RingBPC(bn=8)
    # ================================================================
    print(f"\n{'='*72}")
    print(f"  [3/4] Training RingBPC(bn=8) (K=6, bottleneck=8)")
    print(f"{'='*72}")
    torch.manual_seed(42); np.random.seed(42)
    torch.cuda.empty_cache()
    comm = RingBPCModule(d, bn_dim=8)
    model = MPLRModel(d, K, T, comm_module=comm, vocab_size=vocab_size).to(device)
    n_params = count_params(model)
    print(f"  Parameters: {n_params:,}")
    t0 = time.time()
    r = train_model(model, train_data, val_data, n_steps=N_STEPS, batch_size=BATCH_SIZE,
                    lr=LR, eval_every=EVAL_EVERY)
    test_loss, test_ppl = evaluate_test(model, test_encoded)
    elapsed = time.time() - t0
    print(f"  [RingBPC(bn=8)] Val PPL: {r['val_perplexity']:.2f} | Test Loss: {test_loss:.4f} | Test PPL: {test_ppl:.2f} | Time: {elapsed:.0f}s")
    results["RingBPC(bn=8)"] = {"val_ppl": r['val_perplexity'], "test_ppl": test_ppl, "test_loss": test_loss,
                                 "params": n_params, "time": elapsed}
    del model; torch.cuda.empty_cache()

    # ================================================================
    # 4. StdTF(d=512)
    # ================================================================
    print(f"\n{'='*72}")
    print(f"  [4/4] Training StdTF(d=512) Standard Transformer")
    print(f"{'='*72}")
    torch.manual_seed(42); np.random.seed(42)
    torch.cuda.empty_cache()
    model = StandardTransformer(512, vocab_size, n_layers=4, n_heads=8, d_ff=2048, dropout=0.1).to(device)
    n_params = count_params(model)
    print(f"  Parameters: {n_params:,}")
    t0 = time.time()
    r = train_model(model, train_data, val_data, n_steps=N_STEPS, batch_size=BATCH_SIZE,
                    lr=LR, eval_every=EVAL_EVERY)
    test_loss, test_ppl = evaluate_test(model, test_encoded)
    elapsed = time.time() - t0
    print(f"  [StdTF(d=512)] Val PPL: {r['val_perplexity']:.2f} | Test Loss: {test_loss:.4f} | Test PPL: {test_ppl:.2f} | Time: {elapsed:.0f}s")
    results["StdTF(d=512)"] = {"val_ppl": r['val_perplexity'], "test_ppl": test_ppl, "test_loss": test_loss,
                                "params": n_params, "time": elapsed}
    del model; torch.cuda.empty_cache()

    # ================================================================
    # Summary
    # ================================================================
    print(f"\n{'='*72}")
    print(f"  FINAL RESULTS: d=512 WikiText-2 Test PPL")
    print(f"{'='*72}")
    print(f"\n  {'Model':20s} {'Params':>10s} {'ValPPL':>10s} {'TestPPL':>10s} {'TestLoss':>10s} {'Time':>10s}")
    print(f"  {'-'*70}")
    for name in ["NoCT", "CT(QKV)", "RingBPC(bn=8)", "StdTF(d=512)"]:
        r = results[name]
        print(f"  {name:20s} {r['params']:>10,} {r['val_ppl']:>10.2f} {r['test_ppl']:>10.2f} {r['test_loss']:>10.4f} {r['time']:>8.0f}s")

    # Comparison table for the report
    print(f"\n  --- Test PPL Summary ---")
    best_test_ppl = min(v['test_ppl'] for v in results.values())
    for name in ["NoCT", "CT(QKV)", "RingBPC(bn=8)", "StdTF(d=512)"]:
        r = results[name]
        marker = " <-- BEST" if r['test_ppl'] == best_test_ppl else ""
        delta = r['test_ppl'] - best_test_ppl
        pct = (delta / best_test_ppl * 100) if best_test_ppl > 0 else 0
        print(f"  {name:20s} Test PPL = {r['test_ppl']:.2f}{marker}")

    elapsed_total = time.time() - SCRIPT_START
    print(f"\n  Total time: {elapsed_total:.0f}s ({elapsed_total/60:.1f}m)")
    print(f"{'='*72}")

    # Save results to file
    with open('/root/d512_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to /root/d512_results.json")

if __name__ == "__main__":
    main()
