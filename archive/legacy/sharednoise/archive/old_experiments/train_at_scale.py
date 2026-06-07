"""
MPLR at GPT-2 Scale (d=768): NoCT vs RingBPC vs StdTF on WikiText-2
=================================================================
- Character-level modeling on WikiText-2
- d=768, K=6, T=5, 500 steps, batch=12, lr=1e-3
- MPLR-NoCT: particle model, no communication
- MPLR-RingBPC: bottleneck particle communication (bn=16)
- StdTF(d=768): 2-layer transformer, 4 heads, d_ff=2048
- Compare with d=128 and d=512 prior results
- Reports: test PPL, particle dissim, training time, param counts

Usage: python3 /root/train_at_scale.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import time, json, sys, gc

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SCRIPT_START = time.time()
print(f"Device: {device}")
if torch.cuda.is_available():
    prop = torch.cuda.get_device_properties(0)
    print(f"GPU: {prop.name}")
    print(f"VRAM total: {prop.total_memory / 1e9:.1f} GB")
    print(f"VRAM free: {torch.cuda.memory_reserved(0) / 1e9:.3f} GB allocated, "
          f"{torch.cuda.memory_allocated(0) / 1e9:.3f} GB reserved")

# ================================================================
# Data Loading (character-level, same as existing scripts)
# ================================================================
def load_wikitext(path):
    with open(path) as f:
        return [l.strip() for l in f if l.strip()]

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
class RingBPC(nn.Module):
    """Ring-based bottleneck particle communication."""
    def __init__(self, d, bn_dim):
        super().__init__()
        self.compress = nn.Linear(d, bn_dim, bias=False)
        self.expand = nn.Linear(bn_dim, d, bias=False)

    def forward(self, x):
        B, K, d = x.shape
        out = x.clone()
        for k in range(K):
            neighbor = x[:, (k - 1) % K, :]           # ring topology
            out[:, k, :] = out[:, k, :] + self.expand(self.compress(neighbor))
        return out

# ================================================================
# MPLR Model (from scratch, no pretrained GPT-2)
# ================================================================
class MPLRModel(nn.Module):
    """Multi-Particle Latent Reasoning with recurrent particle updates."""
    def __init__(self, d, K, T, comm_module, vocab_size, dropout=0.1):
        super().__init__()
        self.d, self.K, self.T = d, K, T
        self.embedding = nn.Embedding(vocab_size, d)

        # Updater: 3-layer MLP for d=768 scale
        self.updater = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d * 2, d * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d * 2, d),
        )
        self.decoder = nn.Linear(d, vocab_size)
        self.comm = comm_module

    def forward(self, ids):
        B, S = ids.shape
        emb = self.embedding(ids)                      # [B, S, d]
        ctx = emb.mean(dim=1)                          # [B, d] pooled context

        # Initialize K particles from context + noise
        chunk = max(1, self.d // self.K)
        particles = []
        for k in range(self.K):
            pk = torch.randn(B, self.d, device=ids.device) * 0.02
            s = k * chunk
            e = min((k + 1) * chunk, self.d)
            pk[:, s:e] = F.gelu(ctx)[:, s:e]
            particles.append(pk)
        p = torch.stack(particles, dim=1)              # [B, K, d]

        # Recurrent particle iteration
        for t in range(self.T):
            p = p + self.updater(p)
            if self.comm is not None:
                p = self.comm(p)

        final = p.mean(dim=1)                          # [B, d]
        logits = self.decoder(final)                   # [B, vocab_size]
        return logits, p

    def particle_dissim(self, p):
        """Mean off-diagonal (1-cosine_sim) between all pairs of particles."""
        B, K = p.shape[0], p.shape[1]
        if K <= 1:
            return 0.0
        p_n = F.normalize(p.float(), dim=-1)
        sim = p_n @ p_n.transpose(-2, -1)              # [B, K, K]
        mask = torch.triu(torch.ones(K, K, device=p.device), diagonal=1)
        n_pairs = K * (K - 1) / 2
        return (1.0 - (sim * mask.unsqueeze(0)).sum(dim=(1, 2)).mean() / n_pairs).item()


# ================================================================
# Standard Transformer Model
# ================================================================
class StandardTransformer(nn.Module):
    """Standard decoder-only transformer for fair comparison."""
    def __init__(self, d_model, vocab_size, n_layers=2, n_heads=None, d_ff=None, dropout=0.1):
        super().__init__()
        if n_heads is None:
            n_heads = max(2, d_model // 64)
        if d_ff is None:
            d_ff = d_model * 4
        self.emb = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(256, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
            dropout=dropout, activation='gelu', batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, ids):
        B, S = ids.shape
        pos_ids = torch.arange(S, device=ids.device).unsqueeze(0).expand(B, -1)
        # causal mask
        mask = nn.Transformer.generate_square_subsequent_mask(S, device=ids.device)
        h = self.transformer(self.emb(ids) + self.pos(pos_ids), mask=mask, is_causal=True)
        return self.lm_head(h[:, -1, :])


# ================================================================
# Training
# ================================================================
def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_and_eval(model, train_data, val_data, test_data, n_steps=500,
                    batch_size=12, lr=1e-3, is_mplr=False, eval_every=50):
    """Train model and return metrics."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    n_train = len(train_data)

    train_losses = []
    dissim_history = []
    best_val_ppl = float('inf')
    t_train_start = time.time()

    for step in range(n_steps):
        model.train()
        indices = np.random.choice(n_train, min(batch_size, n_train), replace=False)

        # Pad to max length in batch
        max_len = max(len(train_data[i]) for i in indices)
        ctx_batch, tgt_batch = [], []
        for idx in indices:
            ids = train_data[idx]
            ctx = ids[:-1]
            tgt = ids[-1]
            ctx_batch.append(ctx + [0] * (max_len - 1 - len(ctx)))
            tgt_batch.append(tgt)

        ctx_t = torch.tensor(ctx_batch, device=device, dtype=torch.long)
        tgt_t = torch.tensor(tgt_batch, device=device, dtype=torch.long)

        opt.zero_grad()
        if is_mplr:
            logits, particles = model(ctx_t)
        else:
            logits = model(ctx_t)

        loss = F.cross_entropy(logits, tgt_t)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        train_losses.append(loss.item())

        if is_mplr:
            with torch.no_grad():
                dissim_history.append(model.particle_dissim(particles))

        # Validation
        if step % eval_every == 0 or step == n_steps - 1:
            model.eval()
            val_losses = []
            val_indices = np.random.choice(len(val_data), min(200, len(val_data)), replace=False)
            with torch.no_grad():
                for vi in val_indices:
                    ids = val_data[vi]
                    if len(ids) < 3:
                        continue
                    ctx = torch.tensor(ids[:-1], device=device, dtype=torch.long).unsqueeze(0)
                    tgt = torch.tensor([ids[-1]], device=device, dtype=torch.long)
                    if is_mplr:
                        out, _ = model(ctx)
                    else:
                        out = model(ctx)
                    val_losses.append(F.cross_entropy(out, tgt).item())

            val_loss = np.mean(val_losses) if val_losses else float('inf')
            val_ppl = np.exp(val_loss)
            if val_loss < best_val_ppl:
                best_val_ppl = val_loss
            dissim_str = f" dissim={dissim_history[-1]:.4f}" if dissim_history else ""
            if step % 100 == 0 or step == n_steps - 1:
                tl_avg = np.mean(train_losses[-20:]) if train_losses else 0
                print(f"  step {step:4d} | train_loss={tl_avg:.4f} | val_loss={val_loss:.4f} | "
                      f"val_ppl={val_ppl:.1f}{dissim_str}")
            model.train()

    t_train = time.time() - t_train_start

    # ---- Final test evaluation ----
    model.eval()
    test_losses = []
    test_dissims = []
    with torch.no_grad():
        for i in range(0, len(test_data), 32):
            batch_end = min(i + 32, len(test_data))
            batch_indices = list(range(i, batch_end))
            max_len = max(len(test_data[j]) for j in batch_indices)
            ctx_batch, tgt_batch = [], []
            for j in batch_indices:
                ids = test_data[j]
                ctx = ids[:-1]
                tgt = ids[-1]
                ctx_batch.append(ctx + [0] * (max_len - 1 - len(ctx)))
                tgt_batch.append(tgt)

            ctx_t = torch.tensor(ctx_batch, device=device, dtype=torch.long)
            tgt_t = torch.tensor(tgt_batch, device=device, dtype=torch.long)
            if is_mplr:
                out, p = model(ctx_t)
                test_dissims.append(model.particle_dissim(p))
            else:
                out = model(ctx_t)
            loss = F.cross_entropy(out, tgt_t, reduction='sum')
            test_losses.append(loss.item())

    total_test_tokens = len(test_data)
    test_loss = sum(test_losses) / total_test_tokens
    test_ppl = np.exp(test_loss)
    final_dissim = np.mean(test_dissims) if test_dissims else None

    return {
        "test_loss": float(test_loss),
        "test_ppl": float(test_ppl),
        "train_loss_final": float(np.mean(train_losses[-20:]) if train_losses else 0),
        "final_dissim": float(final_dissim) if final_dissim is not None else None,
        "dissim_history": [float(d) for d in dissim_history],
        "train_loss_history": [float(l) for l in train_losses],
        "training_time_s": float(t_train),
    }


# ================================================================
# Main
# ================================================================
def main():
    print("=" * 80)
    print("  MPLR at GPT-2 Scale (d=768): NoCT vs RingBPC vs StdTF")
    print("  WikiText-2 | 500 steps | batch=12 | lr=1e-3")
    print("  RTX 4090 D (24 GB)")
    print("=" * 80)

    # ---- Load & encode data ----
    print("\n[1] Loading WikiText-2...")
    train_sents = load_wikitext('/root/wikitext_corpus.txt')
    test_sents  = load_wikitext('/root/wikitext_test.txt')
    c2i, i2c, vocab_size = build_vocab(train_sents + test_sents)
    print(f"  Vocab size: {vocab_size} chars")
    print(f"  Train lines: {len(train_sents)}, Test lines: {len(test_sents)}")

    train_enc = encode(train_sents, c2i, max_len=128)
    test_enc  = encode(test_sents, c2i, max_len=128)

    # 80/20 train/val split
    n_total = len(train_enc)
    n_train = int(n_total * 0.8)
    idx_perm = np.random.RandomState(42).permutation(n_total)
    train_data = [train_enc[i] for i in idx_perm[:n_train]]
    val_data   = [train_enc[i] for i in idx_perm[n_train:]]
    print(f"  Train: {len(train_data)}, Val: {len(val_data)}, Test: {len(test_enc)}")
    print(f"  Sample: '{train_sents[0][:100]}...'")

    # ---- Hyperparameters ----
    d = 768
    K = 6
    T = 5
    N_STEPS = 500
    BATCH_SIZE = 12
    LR = 1e-3
    EVAL_EVERY = 50

    print(f"\n  Hyperparameters: d={d}, K={K}, T={T}, steps={N_STEPS}, "
          f"batch={BATCH_SIZE}, lr={LR}")

    results = {}

    # ================================================================
    # 1. MPLR-NoCT (d=768)
    # ================================================================
    print(f"\n{'=' * 80}")
    print(f"  [1/3] MPLR-NoCT  (d={d}, K={K}, T={T})")
    print(f"{'=' * 80}")

    torch.manual_seed(42); np.random.seed(42)
    torch.cuda.empty_cache(); gc.collect()

    model = MPLRModel(d, K, T, comm_module=None, vocab_size=vocab_size, dropout=0.1).to(device)
    n_params = count_params(model)
    print(f"  Trainable params: {n_params:,}")

    r = train_and_eval(model, train_data, val_data, test_enc,
                        n_steps=N_STEPS, batch_size=BATCH_SIZE, lr=LR,
                        is_mplr=True, eval_every=EVAL_EVERY)
    r["params"] = n_params
    print(f"  [NoCT] Test PPL: {r['test_ppl']:.2f} | Dissim: {r['final_dissim']:.4f} | "
          f"Time: {r['training_time_s']:.0f}s ({r['training_time_s']/60:.1f}m)")
    results["MPLR-NoCT(d=768)"] = r
    del model; torch.cuda.empty_cache(); gc.collect()

    # ================================================================
    # 2. MPLR-RingBPC (d=768, bn=16)
    # ================================================================
    print(f"\n{'=' * 80}")
    print(f"  [2/3] MPLR-RingBPC(bn=16)  (d={d}, K={K}, T={T})")
    print(f"{'=' * 80}")

    torch.manual_seed(42); np.random.seed(42)
    torch.cuda.empty_cache(); gc.collect()

    comm = RingBPC(d, bn_dim=16)
    model = MPLRModel(d, K, T, comm_module=comm, vocab_size=vocab_size, dropout=0.1).to(device)
    n_params = count_params(model)
    print(f"  Trainable params: {n_params:,}")

    r = train_and_eval(model, train_data, val_data, test_enc,
                        n_steps=N_STEPS, batch_size=BATCH_SIZE, lr=LR,
                        is_mplr=True, eval_every=EVAL_EVERY)
    r["params"] = n_params
    print(f"  [RingBPC] Test PPL: {r['test_ppl']:.2f} | Dissim: {r['final_dissim']:.4f} | "
          f"Time: {r['training_time_s']:.0f}s ({r['training_time_s']/60:.1f}m)")
    results["MPLR-RingBPC(d=768)"] = r
    del model; torch.cuda.empty_cache(); gc.collect()

    # ================================================================
    # 3. StdTF (d=768, L=2, heads=4, d_ff=2048)
    #    4 heads to keep param count somewhat comparable
    # ================================================================
    print(f"\n{'=' * 80}")
    print(f"  [3/3] StdTF(d=768, L=2, heads=4, d_ff=2048)")
    print(f"{'=' * 80}")

    torch.manual_seed(42); np.random.seed(42)
    torch.cuda.empty_cache(); gc.collect()

    model = StandardTransformer(768, vocab_size, n_layers=2, n_heads=4, d_ff=2048,
                                  dropout=0.1).to(device)
    n_params = count_params(model)
    print(f"  Trainable params: {n_params:,}")

    r = train_and_eval(model, train_data, val_data, test_enc,
                        n_steps=N_STEPS, batch_size=BATCH_SIZE, lr=LR,
                        is_mplr=False, eval_every=EVAL_EVERY)
    r["params"] = n_params
    r["final_dissim"] = None
    r["dissim_history"] = []
    print(f"  [StdTF(d=768)] Test PPL: {r['test_ppl']:.2f} | "
          f"Time: {r['training_time_s']:.0f}s ({r['training_time_s']/60:.1f}m)")
    results["StdTF(d=768)"] = r
    del model; torch.cuda.empty_cache(); gc.collect()

    # ================================================================
    # Summary & Scaling Comparison
    # ================================================================
    print(f"\n{'=' * 80}")
    print(f"  RESULTS: d=768 WikiText-2")
    print(f"{'=' * 80}")

    print(f"\n  {'Model':30s} {'Params':>12s} {'TestPPL':>10s} {'Dissim':>10s} {'Time':>10s}")
    print(f"  {'-' * 75}")
    for name, r in results.items():
        dissim_str = f"{r['final_dissim']:.4f}" if r['final_dissim'] is not None else "N/A"
        print(f"  {name:30s} {r['params']:>12,} {r['test_ppl']:>10.2f} {dissim_str:>10s} "
              f"{r['training_time_s']:>7.0f}s")

    # ---- SCALING TREND ----
    # Prior results from d=128 and d=512 experiments
    prior = {
        "d128": {
            "MPLR-NoCT":     {"ppl": 15.3,  "params": 72000,  "source": "d=128, K=6, T=5"},
            "MPLR-RingBPC":  {"ppl": 17.8,  "params": 74000,  "source": "d=128, K=6, T=5, bn=8"},
            "StdTF":         {"ppl": 11.8,  "params": 520000, "source": "d=128, L=2, h=2"},
        },
        "d512": {
            "MPLR-NoCT":     {"ppl": 7.18, "params": 2321110, "source": "d=512, K=6, T=5"},
            "MPLR-RingBPC":  {"ppl": 7.39, "params": 2329302, "source": "d=512, K=6, T=5, bn=8"},
            "StdTF":         {"ppl": 4.18, "params": 12959958, "source": "d=512, L=4, h=8"},
        },
        "d768": {
            "MPLR-NoCT":     {"ppl": results["MPLR-NoCT(d=768)"]["test_ppl"],
                              "params": results["MPLR-NoCT(d=768)"]["params"],
                              "source": "d=768, K=6, T=5, 500 steps"},
            "MPLR-RingBPC":  {"ppl": results["MPLR-RingBPC(d=768)"]["test_ppl"],
                              "params": results["MPLR-RingBPC(d=768)"]["params"],
                              "source": "d=768, K=6, T=5, bn=16, 500 steps"},
            "StdTF":         {"ppl": results["StdTF(d=768)"]["test_ppl"],
                              "params": results["StdTF(d=768)"]["params"],
                              "source": "d=768, L=2, h=4, 500 steps"},
        },
    }

    print(f"\n{'=' * 80}")
    print(f"  SCALING TREND: Test PPL vs Model Dimension")
    print(f"{'=' * 80}")
    print(f"\n  {'Model':22s} {'d=128':>12s} {'d=512':>12s} {'d=768':>12s} {'Trend':>12s}")
    print(f"  {'-' * 80}")

    for model_name in ["MPLR-NoCT", "MPLR-RingBPC", "StdTF"]:
        p128 = prior["d128"][model_name]["ppl"]
        p512 = prior["d512"][model_name]["ppl"]
        p768 = prior["d768"][model_name]["ppl"]
        # improvement ratio
        imp_128_768 = (p128 - p768) / p128 * 100
        imp_512_768 = (p512 - p768) / p512 * 100
        print(f"  {model_name:22s} {p128:>10.1f}  {p512:>10.1f}  {p768:>10.1f}  "
              f"d128->d768: -{imp_128_768:.0f}%")

    # ---- Gap analysis ----
    print(f"\n  --- MPLR vs StdTF Gap ---")
    for dim_key, dim_label in [("d128", "d=128"), ("d512", "d=512"), ("d768", "d=768")]:
        std_ppl = prior[dim_key]["StdTF"]["ppl"]
        noct_ppl = prior[dim_key]["MPLR-NoCT"]["ppl"]
        rb_ppl = prior[dim_key]["MPLR-RingBPC"]["ppl"]
        noct_gap = (noct_ppl - std_ppl) / std_ppl * 100
        rb_gap = (rb_ppl - std_ppl) / std_ppl * 100
        print(f"  {dim_label}: StdTF={std_ppl:.1f} | NoCT={noct_ppl:.1f} "
              f"(+{noct_gap:.0f}%) | RingBPC={rb_ppl:.1f} (+{rb_gap:.0f}%)")

    # ---- Param efficiency ----
    print(f"\n  --- Parameter Efficiency (Test PPL per 1M params) ---")
    for dim_key, dim_label in [("d128", "d=128"), ("d512", "d=512"), ("d768", "d=768")]:
        std = prior[dim_key]["StdTF"]
        rb  = prior[dim_key]["MPLR-RingBPC"]
        eff_std = std["ppl"] / (std["params"] / 1e6)
        eff_rb  = rb["ppl"] / (rb["params"] / 1e6)
        print(f"  {dim_label}: StdTF params={std['params']:,}, RingBPC params={rb['params']:,}")
        print(f"          StdTF PPL/M-param={eff_std:.2f}, RingBPC PPL/M-param={eff_rb:.2f}")

    # ---- Dissim analysis ----
    print(f"\n  --- Particle Diversity (Dissim) ---")
    for name in ["MPLR-NoCT(d=768)", "MPLR-RingBPC(d=768)"]:
        r = results[name]
        if r["dissim_history"]:
            avg_dissim = np.mean(r["dissim_history"])
            final_dissim = r["final_dissim"]
            print(f"  {name:30s} avg_dissim={avg_dissim:.4f}  final_dissim={final_dissim:.4f}")

    # ---- Mem & time ----
    peak_vram = torch.cuda.max_memory_allocated() / 1e9
    total_time = time.time() - SCRIPT_START
    print(f"\n  Peak VRAM: {peak_vram:.2f} GB")
    print(f"  Total runtime: {total_time:.0f}s ({total_time/60:.1f}m)")

    # ---- Save ----
    out = {
        "config": {
            "d": d, "K": K, "T": T, "steps": N_STEPS, "batch_size": BATCH_SIZE,
            "lr": LR, "vocab_size": vocab_size, "device": str(device),
        },
        "results": results,
        "prior_scaling": prior,
        "peak_vram_gb": float(peak_vram),
        "total_time_s": float(total_time),
    }

    with open('/root/d768_results.json', 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nResults saved to /root/d768_results.json")
    print(f"{'=' * 80}")
    print(f"  Done.")
    print(f"{'=' * 80}")


if __name__ == "__main__":
    main()
