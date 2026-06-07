#!/usr/bin/env python3
"""
Final comprehensive experiment script.
1) 5-seed WikiText-2 LM evaluation
2) Stratified OOD evaluation (by sequence length)
3) "Contains duplicate" distributed task
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from scipy import stats
from collections import defaultdict
from tqdm import tqdm
import sys
import os
import random

# ============================================================
# Reproducibility
# ============================================================
def set_global_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True

# ============================================================
# Module definitions
# ============================================================
class CT(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.Wq = nn.Linear(d, d, bias=False)
        self.Wk = nn.Linear(d, d, bias=False)
        self.Wv = nn.Linear(d, d, bias=False)
        self.Wo = nn.Linear(d, d, bias=False)

    def forward(self, x):
        B, K, d = x.shape
        q = self.Wq(x)
        k = self.Wk(x)
        v = self.Wv(x)
        return self.Wo(torch.softmax(q @ k.transpose(-2, -1) / d**0.5, dim=-1) @ v)


class AN(nn.Module):
    def __init__(self, d, K, v=1.0):
        super().__init__()
        self.register_buffer('n', torch.randn(K, d) * v)

    def forward(self, x):
        return x + self.n.unsqueeze(0)


class RB(nn.Module):
    def __init__(self, d, bn):
        super().__init__()
        self.c = nn.Linear(d, bn, bias=False)
        self.e = nn.Linear(bn, d, bias=False)

    def forward(self, x):
        B, K, d = x.shape
        o = x.clone()
        for k in range(K):
            o[:, k, :] = o[:, k, :] + self.e(self.c(x[:, (k - 1) % K, :]))
        return o


# ============================================================
# LM Model definition
# ============================================================
class LMModel(nn.Module):
    def __init__(self, vocab_size, d_model=128, K=6, T=5, mode='NoCT'):
        super().__init__()
        self.d_model = d_model
        self.K = K
        self.T = T
        self.mode = mode
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(256, d_model)

        # Build layers
        self.layers = nn.ModuleList()
        for _ in range(T):
            layer = nn.ModuleDict()
            if mode == 'NoCT':
                pass  # no communication
            elif mode == 'CT' or mode == 'CT(QKV)':
                layer['comm'] = CT(d_model)
            elif mode == 'AddNoise':
                layer['comm'] = AN(d_model, K, v=1.0)
            elif mode == 'RingBPC':
                layer['comm'] = RB(d_model, bn=4)
            self.layers.append(layer)

        self.ln = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, vocab_size)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, x):
        # x: (B, K, L) - batch of K particles each of length L
        B, K, L = x.shape
        device = x.device

        # Transform to (B, K, L, d)
        pos = torch.arange(L, device=device).unsqueeze(0).unsqueeze(0)  # (1, 1, L)
        h = self.embed(x) + self.pos_embed(pos)  # (B, K, L, d)

        for layer in self.layers:
            # Per-timestep processing
            residual = h
            for t_idx in range(L):
                token_repr = h[:, :, t_idx, :]  # (B, K, d)
                if 'comm' in layer:
                    token_repr = token_repr + layer['comm'](token_repr)
                h_c = h.clone()
                h_c[:, :, t_idx, :] = token_repr
                h = h_c

        h = self.ln(h)
        logits = self.out_proj(h)  # (B, K, L, vocab_size)
        return logits


# ============================================================
# Standard Transformer baseline (K=1)
# ============================================================
class StdTF(nn.Module):
    def __init__(self, vocab_size, d_model=128, T=5):
        super().__init__()
        self.d_model = d_model
        self.T = T
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(256, d_model)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model, nhead=4, dim_feedforward=d_model*4,
                dropout=0.0, batch_first=True, norm_first=True
            ) for _ in range(T)
        ])
        self.ln = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, vocab_size)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, x):
        B, L = x.shape
        device = x.device
        pos = torch.arange(L, device=device).unsqueeze(0)
        h = self.embed(x) + self.pos_embed(pos)
        for layer in self.layers:
            h = layer(h)
        h = self.ln(h)
        logits = self.out_proj(h)
        return logits


# ============================================================
# WikiText-2 data loading
# ============================================================
def load_wikitext(filepath, vocab=None):
    with open(filepath, 'r') as f:
        text = f.read()
    lines = [line.strip() for line in text.split('\n') if line.strip() and not line.startswith('=')]
    tokens = ' '.join(lines).split()
    if vocab is None:
        vocab = {w: i for i, w in enumerate(sorted(set(tokens)))}
    ids = [vocab.get(w, 0) for w in tokens]
    return ids, vocab


def build_sequence_batches(ids, seq_len, batch_size, device):
    """Build batches of shape (batch, K, L) for LM model."""
    chunks = []
    for i in range(0, len(ids) - seq_len, seq_len // 2):
        chunk = ids[i:i + seq_len]
        if len(chunk) == seq_len:
            chunks.append(chunk)
    np.random.shuffle(chunks)
    batches = []
    for i in range(0, len(chunks) - batch_size, batch_size):
        batch_chunks = chunks[i:i + batch_size]
        if len(batch_chunks) == batch_size:
            batch = torch.tensor(batch_chunks, dtype=torch.long).to(device)
            batches.append(batch)
    return batches


def compute_lm_loss(model, batches, K, seq_len, vocab_size):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    device = next(model.parameters()).device
    with torch.no_grad():
        for batch in batches:
            B = batch.size(0)
            if K > 1:
                # Replicate for particles
                x = batch.unsqueeze(1).repeat(1, K, 1)  # (B, K, L)
                logits = model(x)  # (B, K, L, vocab_size)
                # Average over particles for loss
                logits = logits.mean(dim=1)  # (B, L, vocab_size)
                targets = batch  # (B, L)
            else:
                logits = model(batch)  # (B, L, vocab_size)
                targets = batch

            loss = nn.functional.cross_entropy(
                logits.reshape(-1, vocab_size),
                targets.reshape(-1),
                reduction='sum'
            )
            total_loss += loss.item()
            total_tokens += B * seq_len
    return total_loss / total_tokens


def compute_perplexity(loss):
    return np.exp(min(loss, 20))  # clamp to avoid overflow


# ============================================================
# Training routine
# ============================================================
def train_lm(model, train_batches, test_batches, vocab_size, K, seq_len,
             steps=200, lr=1e-3, verbose=True):
    device = next(model.parameters()).device
    optimizer = optim.Adam(model.parameters(), lr=lr)
    model.train()

    pbar = tqdm(range(steps), desc=f"Training {model.mode}", disable=not verbose)
    for step in pbar:
        # Cycle through batches
        batch = train_batches[step % len(train_batches)]
        B = batch.size(0)
        if K > 1:
            x = batch.unsqueeze(1).repeat(1, K, 1)
            logits = model(x)
            logits_avg = logits.mean(dim=1)
            loss = nn.functional.cross_entropy(
                logits_avg.reshape(-1, vocab_size),
                batch.reshape(-1)
            )
        else:
            logits = model(batch)
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, vocab_size),
                batch.reshape(-1)
            )
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % 50 == 0 or step == steps - 1:
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

    # Evaluate (skip if no test batches provided)
    if len(test_batches) == 0:
        if verbose:
            print(f"  [{model.mode}] No test batches, skipping evaluation")
        return float('nan')
    test_loss = compute_lm_loss(model, test_batches, K, seq_len, vocab_size)
    ppl = compute_perplexity(test_loss)
    if verbose:
        print(f"  [{model.mode}] Test loss: {test_loss:.4f}, PPL: {ppl:.2f}")
    return ppl


# ============================================================
# Experiment 1: 5-seed evaluation
# ============================================================
def experiment_1(config):
    print("=" * 80)
    print("EXPERIMENT 1: 5-Seed WikiText-2 LM Evaluation")
    print("=" * 80)

    train_path = config['train_path']
    test_path = config['test_path']
    batch_size = config.get('batch_size', 24)
    seq_len = config.get('seq_len', 50)
    d_model = config.get('d_model', 128)
    K = config.get('K', 6)
    T_layers = config.get('T', 5)
    lr = config.get('lr', 1e-3)
    steps = config.get('steps', 200)
    seeds = config['seeds']

    # Load data
    print(f"\nLoading WikiText-2 from {train_path} and {test_path}...")
    train_ids, vocab = load_wikitext(train_path)
    test_ids, _ = load_wikitext(test_path, vocab)
    vocab_size = len(vocab)
    print(f"  Vocab size: {vocab_size}, Train tokens: {len(train_ids)}, Test tokens: {len(test_ids)}")

    modes = ['NoCT', 'CT(QKV)', 'AddNoise', 'RingBPC']

    # Results: mode -> seed -> ppl
    results = {mode: [] for mode in modes}

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"  Device: {device}")

    for mode in modes:
        print(f"\n--- Mode: {mode} ---")
        for seed_idx, seed in enumerate(seeds):
            set_global_seed(seed)
            print(f"  Seed {seed} ({seed_idx+1}/{len(seeds)})...")

            # Rebuild batches per seed (shuffled differently)
            train_batches = build_sequence_batches(train_ids, seq_len, batch_size, device)
            test_batches = build_sequence_batches(test_ids, seq_len, batch_size, device)

            model = LMModel(vocab_size, d_model=d_model, K=K, T=T_layers, mode=mode).to(device)

            ppl = train_lm(model, train_batches, test_batches, vocab_size, K, seq_len,
                          steps=steps, lr=lr, verbose=(seed_idx == 0))
            results[mode].append(ppl)

    # Statistical analysis
    print("\n\n--- Statistical Analysis ---")
    print(f"{'Mode':<15} {'Mean PPL':<12} {'Std':<10}")
    print("-" * 40)
    for mode in modes:
        arr = np.array(results[mode])
        print(f"{mode:<15} {arr.mean():<12.2f} {arr.std():<10.2f}")

    # Welch's t-test and Cohen's d for key pairs
    key_pairs = [('NoCT', 'CT(QKV)'), ('NoCT', 'AddNoise'), ('NoCT', 'RingBPC'),
                 ('CT(QKV)', 'RingBPC'), ('CT(QKV)', 'AddNoise'), ('AddNoise', 'RingBPC')]

    print(f"\n{'Pair':<25} | {'t-stat':>8} | {'p-value':>8} | {'Cohen d':>8} | {'Interpretation'}")
    print("-" * 95)
    for a, b in key_pairs:
        arr_a = np.array(results[a])
        arr_b = np.array(results[b])
        t_stat, p_val = stats.ttest_ind(arr_a, arr_b, equal_var=False)
        pooled_std = np.sqrt((arr_a.var() + arr_b.var()) / 2)
        if pooled_std > 0:
            d = (arr_a.mean() - arr_b.mean()) / pooled_std
        else:
            d = 0.0
        abs_d = abs(d)
        if abs_d < 0.2:
            interp = 'negligible'
        elif abs_d < 0.5:
            interp = 'small'
        elif abs_d < 0.8:
            interp = 'medium'
        else:
            interp = 'large'
        sig = '***' if p_val < 0.001 else '**' if p_val < 0.01 else '*' if p_val < 0.05 else 'ns'
        print(f"{a} vs {b:<10} | {t_stat:>8.3f} | {p_val:>8.4f} {sig:<3} | {d:>8.3f} | {interp}")

    return results, vocab, train_ids, test_ids


# ============================================================
# Experiment 2: Stratified OOD evaluation
# ============================================================
def experiment_2(config, vocab, train_ids, test_ids):
    print("\n\n" + "=" * 80)
    print("EXPERIMENT 2: Stratified OOD Evaluation by Sequence Length")
    print("=" * 80)

    batch_size = config.get('batch_size', 24)
    d_model = config.get('d_model', 128)
    K = config.get('K', 6)
    T_layers = config.get('T', 5)
    lr = config.get('lr', 1e-3)
    steps = config.get('steps', 200)
    seed = config.get('default_seed', 42)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Define bins
    bins = {
        'Short (5-15)': (5, 15),
        'Medium (16-35)': (16, 35),
        'Long (36-50)': (36, 50),
    }

    # Build test sets for each bin
    def build_test_batches_by_bin(ids, min_len, max_len, batch_size, device):
        chunks = []
        step = min_len
        for i in range(0, len(ids) - max_len, step):
            chunk = ids[i:i + max_len]
            if len(chunk) == max_len:
                chunks.append(chunk[:min_len])  # Use min_len for now, pad/trim later
        # Just use a fixed approach: take all possible windows
        chunks = []
        for L_target in [min_len, (min_len + max_len) // 2, max_len]:
            for i in range(0, len(ids) - L_target, 8):
                chunk = ids[i:i + L_target]
                if len(chunk) == L_target:
                    chunks.append(chunk)

        if not chunks:
            # Fallback: sample from main test
            for i in range(0, len(ids) - max_len, 16):
                for L_target in [min_len, (min_len + max_len) // 2, max_len]:
                    chunk = ids[i:i + L_target]
                    if len(chunk) == L_target:
                        chunks.append(chunk)

        np.random.shuffle(chunks)
        # Now pad all to max_len so they work in the same model
        batches = []
        for i in range(0, len(chunks) - batch_size, batch_size):
            batch_chunks = chunks[i:i + batch_size]
            if len(batch_chunks) < batch_size:
                continue
            batch = torch.zeros(batch_size, max_len, dtype=torch.long).to(device)
            for j, ch in enumerate(batch_chunks):
                batch[j, :len(ch)] = torch.tensor(ch, dtype=torch.long)
            batches.append((batch, torch.tensor(batch_chunks[0].__class__.__name__ if hasattr(batch_chunks[0], '__name__') else None), min_len, max_len))
        return batches

    modes = ['NoCT', 'CT(QKV)', 'AddNoise', 'RingBPC']
    # Also StdTF
    vocab_size = len(vocab)

    print(f"\nVocab size: {vocab_size}")
    print("Training models on full training set...")

    # Build full train batches
    seq_len_full = 50
    set_global_seed(seed)
    train_batches = build_sequence_batches(train_ids, seq_len_full, batch_size, device)

    all_bin_ppls = {}  # mode -> bin_name -> ppl

    # First train StdTF
    print("\n--- StdTF (K=1) ---")
    set_global_seed(seed)
    std_model = StdTF(vocab_size, d_model=d_model, T=T_layers).to(device)
    std_batches = [b.clone() for b in train_batches]  # StdTF uses (B, L) format

    opt = optim.Adam(std_model.parameters(), lr=lr)
    std_model.train()
    for step in tqdm(range(steps), desc="Training StdTF"):
        batch = std_batches[step % len(std_batches)]
        logits = std_model(batch)
        loss = nn.functional.cross_entropy(logits.reshape(-1, vocab_size), batch.reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(std_model.parameters(), 1.0)
        opt.step()

    # Evaluate StdTF per bin using test data
    all_bin_ppls['StdTF'] = {}
    print("  Evaluating StdTF per bin...")
    for bin_name, (min_len, max_len) in bins.items():
        # Build test chunks: sample random lengths within bin range
        test_chunks = []
        for i in range(0, len(test_ids) - max_len, 8):
            L = random.randint(min_len, max_len)
            chunk = test_ids[i:i + L]
            if len(chunk) == L:
                test_chunks.append(chunk)
        np.random.shuffle(test_chunks)

        # Evaluate each chunk individually
        total_loss = 0.0
        total_tokens = 0
        std_model.eval()
        with torch.no_grad():
            for chunk in test_chunks[:min(200, len(test_chunks))]:
                x = torch.tensor(chunk, dtype=torch.long).unsqueeze(0).to(device)
                logits = std_model(x)  # (1, L, vocab_size)
                loss = nn.functional.cross_entropy(
                    logits.reshape(-1, vocab_size),
                    x.reshape(-1),
                    reduction='sum'
                )
                L_eff = x.numel()
                total_loss += loss.item()
                total_tokens += L_eff
        avg_loss = total_loss / max(total_tokens, 1)
        ppl = compute_perplexity(avg_loss)
        all_bin_ppls['StdTF'][bin_name] = ppl
        print(f"    StdTF - {bin_name}: PPL={ppl:.2f}")

    # Train each LM mode
    for mode in modes:
        print(f"\n--- {mode} ---")
        set_global_seed(seed)
        model = LMModel(vocab_size, d_model=d_model, K=K, T=T_layers, mode=mode).to(device)

        batched_train = build_sequence_batches(train_ids, seq_len_full, batch_size, device)
        _ = train_lm(model, batched_train, [], vocab_size, K, seq_len_full,
                    steps=steps, lr=lr, verbose=False)

        # Evaluate on test data per bin
        all_bin_ppls[mode] = {}
        print(f"  Evaluating {mode} per bin...")
        for bin_name, (min_len, max_len) in bins.items():
            test_chunks = []
            for i in range(0, len(test_ids) - max_len, 8):
                L = random.randint(min_len, max_len)
                chunk = test_ids[i:i + L]
                if len(chunk) == L:
                    test_chunks.append(chunk)
            np.random.shuffle(test_chunks)

            total_loss = 0.0
            total_tokens = 0
            model.eval()
            with torch.no_grad():
                for chunk in test_chunks[:min(200, len(test_chunks))]:
                    x = torch.tensor(chunk, dtype=torch.long).unsqueeze(0).unsqueeze(0).to(device)
                    x_k = x.expand(-1, K, -1)
                    logits = model(x_k)  # (1, K, L, vocab_size)
                    logits_avg = logits.mean(dim=1)  # (1, L, vocab_size)
                    loss = nn.functional.cross_entropy(
                        logits_avg.reshape(-1, vocab_size),
                        x[:, 0, :].reshape(-1),
                        reduction='sum'
                    )
                    L_eff = x[:, 0, :].numel()
                    total_loss += loss.item()
                    total_tokens += L_eff

            avg_loss = total_loss / max(total_tokens, 1)
            ppl = compute_perplexity(avg_loss)
            all_bin_ppls[mode][bin_name] = ppl
            print(f"    {mode} - {bin_name}: PPL={ppl:.2f}")

    # Print stratified results table
    print("\n\n--- Stratified PPL Results ---")
    print(f"{'Mode':<15} | {'Short(5-15)':<15} | {'Medium(16-35)':<15} | {'Long(36-50)':<15} | Degradation")
    print("-" * 90)

    for mode in ['StdTF'] + modes:
        vals = [all_bin_ppls[mode].get(bn, 0) for bn in bins.keys()]
        if len(vals) == 3 and vals[0] > 0:
            pct_increase = (vals[2] - vals[0]) / vals[0] * 100
            deg = f"{pct_increase:+.1f}%"
        else:
            deg = "N/A"
        print(f"{mode:<15} | {vals[0] if len(vals)>0 else 'N/A':<15} | {vals[1] if len(vals)>1 else 'N/A':<15} | {vals[2] if len(vals)>2 else 'N/A':<15} | {deg}")

    return all_bin_ppls


# ============================================================
# Experiment 3: Contains Duplicate Task
# ============================================================
def experiment_3(config):
    print("\n\n" + "=" * 80)
    print("EXPERIMENT 3: Contains Duplicate Distributed Task")
    print("=" * 80)

    seed = config.get('default_seed', 42)
    K = config.get('K', 6)
    num_range = config.get('num_range', 50)
    n_samples = config.get('dup_samples', 800)
    batch_size = config.get('dup_batch', 64)
    epochs = config.get('dup_epochs', 100)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"  Device: {device}")
    print(f"  K={K}, numbers in [0, {num_range}), {n_samples} samples, balanced 50/50")

    # Generate data
    set_global_seed(seed)
    def generate_data(n, has_dup=True):
        samples = []
        labels = []
        n_half = n // 2
        for _ in range(n_half):
            # No duplicate
            nums = random.sample(range(num_range), K)
            samples.append(nums)
            labels.append(0)
            if has_dup:
                # Has duplicate
                nums = random.sample(range(num_range), K - 1)
                dup_idx = random.randint(0, K - 2)
                nums.insert(dup_idx, nums[dup_idx])
                samples.append(nums)
                labels.append(1)
        # If has_dup, we get n//2 * 2 = n samples; else n//2 samples
        return torch.tensor(samples, dtype=torch.long), torch.tensor(labels, dtype=torch.float32)

    X_train, y_train = generate_data(n_samples, has_dup=True)
    X_test, y_test = generate_data(n_samples // 2, has_dup=True)

    print(f"  Train: {X_train.size(0)} samples, Test: {X_test.size(0)} samples")
    print(f"  Train positive ratio: {y_train.mean().item():.2f}")
    print(f"  Test positive ratio: {y_test.mean().item():.2f}")

    # Models
    class DupModel(nn.Module):
        def __init__(self, num_range, d_model, K, mode='NoCT'):
            super().__init__()
            self.d_model = d_model
            self.K = K
            self.mode = mode
            self.embed = nn.Embedding(num_range, d_model)
            self.comm = None
            if mode == 'CT' or mode == 'CT(QKV)':
                self.comm = CT(d_model)
            elif mode == 'AddNoise':
                self.comm = AN(d_model, K, v=1.0)
            elif mode == 'RingBPC':
                self.comm = RB(d_model, bn=4)

            self.classifier = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.ReLU(),
                nn.Linear(d_model // 2, 1)
            )

        def forward(self, x):
            B = x.size(0)
            # x: (B, K)
            h = self.embed(x)  # (B, K, d)
            if self.comm is not None:
                h = h + self.comm(h)
            # Pool over particles
            h_pool = h.mean(dim=1)  # (B, d)
            return self.classifier(h_pool).squeeze(-1)  # (B,)

    class DupStdTF(nn.Module):
        def __init__(self, num_range, d_model, K):
            super().__init__()
            self.d_model = d_model
            self.K = K
            self.embed = nn.Embedding(num_range, d_model)
            self.transformer = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(
                    d_model=d_model, nhead=4, dim_feedforward=d_model*4,
                    dropout=0.0, batch_first=True, norm_first=True
                ), num_layers=3
            )
            self.classifier = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.ReLU(),
                nn.Linear(d_model // 2, 1)
            )

        def forward(self, x):
            B = x.size(0)
            h = self.embed(x)  # (B, K, d)
            h = self.transformer(h)  # (B, K, d)
            h_pool = h.mean(dim=1)  # (B, d)
            return self.classifier(h_pool).squeeze(-1)

    # Run experiments
    configs = [
        ('NoCT', 128, False),
        ('CT(QKV)', 128, False),
        ('AddNoise', 128, False),
        ('RingBPC', 128, False),
        ('StdTF', 64, True),
        ('StdTF', 128, True),
    ]

    results_dup = {}
    print("\n--- Training & Evaluation ---")

    for mode, d_model, is_std in configs:
        set_global_seed(seed)
        print(f"\n  Mode: {mode} (d={d_model})")

        if is_std:
            model = DupStdTF(num_range, d_model, K).to(device)
        else:
            model = DupModel(num_range, d_model, K, mode=mode).to(device)

        optimizer = optim.Adam(model.parameters(), lr=1e-3)
        criterion = nn.BCEWithLogitsLoss()

        model.train()
        n_batches = (len(X_train) + batch_size - 1) // batch_size
        pbar = tqdm(range(epochs), desc=f"    Training {mode}")
        train_accs = []
        for epoch in pbar:
            perm = torch.randperm(len(X_train))
            X_shuf = X_train[perm]
            y_shuf = y_train[perm]
            epoch_loss = 0.0
            epoch_correct = 0
            for j in range(0, len(X_train), batch_size):
                xb = X_shuf[j:j + batch_size].to(device)
                yb = y_shuf[j:j + batch_size].to(device)
                logits = model(xb)
                loss = criterion(logits, yb)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * len(xb)
                preds = (torch.sigmoid(logits) > 0.5).float()
                epoch_correct += (preds == yb).sum().item()
            acc = epoch_correct / len(X_train)
            train_accs.append(acc)
            if (epoch + 1) % 20 == 0 or epoch == epochs - 1:
                pbar.set_postfix({'loss': f'{epoch_loss/len(X_train):.4f}', 'acc': f'{acc:.3f}'})

        # Test evaluation
        model.eval()
        test_acc = 0
        with torch.no_grad():
            for j in range(0, len(X_test), batch_size):
                xb = X_test[j:j + batch_size].to(device)
                yb = y_test[j:j + batch_size].to(device)
                logits = model(xb)
                preds = (torch.sigmoid(logits) > 0.5).float()
                test_acc += (preds == yb).sum().item()
        test_acc /= len(X_test)
        results_dup[f"{mode}(d={d_model})"] = {
            'train_acc': max(train_accs[-5:]),
            'test_acc': test_acc
        }
        print(f"    -> Test accuracy: {test_acc:.4f} (Last 5-epoch avg train acc: {np.mean(train_accs[-5:]):.4f})")

    # Summary
    print("\n\n--- Contains Duplicate Results ---")
    print(f"{'Mode':<20} | {'Test Acc':<10}")
    print("-" * 35)
    for mode_key, res in results_dup.items():
        print(f"{mode_key:<20} | {res['test_acc']:<10.4f}")

    return results_dup


# ============================================================
# Main
# ============================================================
def main():
    print("=" * 80)
    print("FINAL COMPREHENSIVE EXPERIMENT SUITE")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")
        print(f"CUDA mem: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print("=" * 80)

    config = {
        'train_path': '/root/wikitext_corpus.txt',
        'test_path': '/root/wikitext_test.txt',
        'batch_size': 24,
        'seq_len': 50,
        'd_model': 128,
        'K': 6,
        'T': 5,
        'lr': 1e-3,
        'steps': 200,
        'seeds': [42, 123, 456, 789, 999],
        'default_seed': 42,
        'dup_samples': 800,
        'dup_batch': 64,
        'dup_epochs': 100,
        'num_range': 50,
    }

    # ---- EXPERIMENT 1 ----
    results_exp1, vocab, train_ids, test_ids = experiment_1(config)

    # ---- EXPERIMENT 2 ----
    results_exp2 = experiment_2(config, vocab, train_ids, test_ids)

    # ---- EXPERIMENT 3 ----
    results_exp3 = experiment_3(config)

    # ---- FINAL SUMMARY ----
    print("\n\n" + "=" * 80)
    print("FINAL SUMMARY")
    print("=" * 80)

    print("\nExperiments completed successfully.")
    print(f"  Exp1 (5-seed LM): {len(config['seeds'])} seeds, modes={list(results_exp1.keys())}")
    print(f"  Exp2 (Stratified OOD): modes={list(results_exp2.keys())}, bins=3")
    print(f"  Exp3 (Contains Duplicate): {len(results_exp3)} configurations")

    print("\nAll experiments complete. Done.")


if __name__ == '__main__':
    # Install scipy if needed
    try:
        import scipy
    except ImportError:
        print("Installing scipy...")
        import subprocess
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'scipy', 'tqdm'])
        print("Installed scipy, restarting...")
        os.execv(sys.executable, [sys.executable] + sys.argv)

    main()
