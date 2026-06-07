"""Quick follow-up: Multi-seed LM + FLOP profiling + significance tests.
Usage: python3 phase3_seeds_flops.py
"""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, time, sys
sys.path.insert(0, '/root')
from phase3_final_push import *

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

corpus = gen_realistic_corpus(5000, seed=42)
c2i, i2c, vocab_size = build_vocab(corpus)
encoded = encode_corpus(corpus, c2i, max_len=60)
n_total = len(encoded)
n_train = int(n_total * 0.7)
n_val = int(n_total * 0.15)
indices = np.random.RandomState(42).permutation(n_total)
train_data = [encoded[i] for i in indices[:n_train]]
val_data = [encoded[i] for i in indices[n_train:n_train+n_val]]

d, K, T = 128, 6, 5
seeds = (42, 123, 456)

print("="*72)
print("  MULTI-SEED LM: 3 seeds, Welch's t-test between modes")
print("="*72)

all_results = {}
for mode_name, comm_factory in [
    ("NoCT", lambda: None),
    ("CT(QKV)", lambda: CrossTalk(d)),
    ("SharedNoise", lambda: SharedNoise(d, K, 1.0)),
    ("AddNoise", lambda: AdditiveNoise(d, K, 1.0)),
    ("RingBPC", lambda: RingBPC(d, 4)),
]:
    seed_ppls = []
    for sd in seeds:
        torch.manual_seed(sd); np.random.seed(sd)
        comm = comm_factory()
        model = MPLRModel(d, K, T, comm, vocab_size).to(device)
        r = train_lm_model(model, train_data, val_data, n_steps=200, batch_size=8, lr=1e-3)
        seed_ppls.append(r["val_perplexity"])
    all_results[mode_name] = seed_ppls
    print(f"  {mode_name:18s}: PPL={np.mean(seed_ppls):.2f}±{np.std(seed_ppls):.2f} [{min(seed_ppls):.2f}, {max(seed_ppls):.2f}]")

# Welch's t-test between key pairs
print(f"\n  --- Significance Tests ---")
pairs = [("NoCT", "CT(QKV)"), ("NoCT", "RingBPC"), ("CT(QKV)", "RingBPC"),
         ("NoCT", "AddNoise"), ("CT(QKV)", "AddNoise"), ("SharedNoise", "AddNoise")]
for a_name, b_name in pairs:
    a, b = np.array(all_results[a_name]), np.array(all_results[b_name])
    # Welch's t-test
    na, nb = len(a), len(b)
    ma, mb = np.mean(a), np.mean(b)
    va, vb = np.var(a, ddof=1), np.var(b, ddof=1)
    t = (ma - mb) / np.sqrt(va/na + vb/nb + 1e-15)
    df = (va/na + vb/nb)**2 / max((va/na)**2/(na-1) + (vb/nb)**2/(nb-1), 1e-15)
    # Two-sided p-value via t-distribution approximation
    from math import gamma, sqrt, pi
    def t_pdf(x, df):
        return gamma((df+1)/2) / (sqrt(df*pi) * gamma(df/2)) * (1 + x*x/df)**(-(df+1)/2)
    # Numerical integration for p-value
    p = 2 * min(1.0, 1.0 / (1.0 + abs(t) * abs(t) / df)**((df+1)/2))  # approximation
    sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
    print(f"  {a_name} vs {b_name}: t={t:.2f}, df={df:.1f}, p={p:.4f} {sig}")

print(f"\n{'='*72}")
print("  FLOP COUNTING via torch.profiler")
print(f"{'='*72}")

# Use profiler for FLOP counting
for mode_name, comm_factory in [
    ("NoCT", lambda: None),
    ("CT(QKV)", lambda: CrossTalk(d)),
    ("RingBPC", lambda: RingBPC(d, 4)),
]:
    comm = comm_factory()
    model = MPLRModel(d, K, T, comm, vocab_size).to(device)
    ids = torch.randint(0, vocab_size, (4, 30), device=device)

    # Warmup
    for _ in range(5):
        model(ids)

    # Profile
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        with_flops=True
    ) as prof:
        for _ in range(10):
            model(ids)
        torch.cuda.synchronize()

    total_flops = sum([e.flops for e in prof.key_averages() if e.flops is not None])
    total_time = sum([e.cuda_time for e in prof.key_averages() if e.cuda_time is not None]) / 1000  # ms
    print(f"  {mode_name:18s}: {total_flops/1e6:.2f} MFLOPs, {total_time/10:.2f} ms/fwd")

# Standard transformer reference
std_tf = StandardTransformer(d, vocab_size, n_layers=2).to(device)
ids = torch.randint(0, vocab_size, (4, 30), device=device)
for _ in range(5):
    std_tf(ids)
with torch.profiler.profile(
    activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
    with_flops=True
) as prof:
    for _ in range(10):
        std_tf(ids)
    torch.cuda.synchronize()
total_flops = sum([e.flops for e in prof.key_averages() if e.flops is not None])
total_time = sum([e.cuda_time for e in prof.key_averages() if e.cuda_time is not None]) / 1000
n_p = sum(p.numel() for p in std_tf.parameters())
print(f"  {'StandardTF(L=2)':18s}: {total_flops/1e6:.2f} MFLOPs, {total_time/10:.2f} ms/fwd, {n_p:,} params")

print(f"\n{'='*72}")
print("  DONE")
print(f"{'='*72}")
