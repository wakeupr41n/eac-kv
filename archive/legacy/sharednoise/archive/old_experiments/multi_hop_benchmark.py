"""Multi-Hop Reasoning Benchmark from GSM8K.

Extracts N=3 numerical facts per GSM8K problem, assigns each to one particle.
Creates tasks requiring combining ALL facts (multi-hop reasoning).

Models compared:
  - NoCT (no communication)
  - CT(QKV) cross-attention
  - RingBPC (ring bottleneck communication)
  - StdTF (standard transformer)
  - GPT-2 frozen+head

Usage: python3 multi_hop_benchmark.py
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import json
import time
import re
import sys
from collections import Counter

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
torch.manual_seed(42)
np.random.seed(42)
rng = np.random.RandomState(42)

# ================================================================
# 1. DATA: Extract numerical facts from GSM8K
# ================================================================
def extract_numbers_from_text(text):
    """Extract all numbers (integers/floats) from text."""
    # Match integers and decimals (not within URLs or dates)
    numbers = re.findall(r'(?<!\d\.\d)\b\d+(?:\.\d+)?\b', text)
    result = []
    for n in numbers:
        try:
            val = float(n)
            if val > 0 and val < 1000000:  # filter extremes
                result.append(val)
        except:
            pass
    return result

print("\n" + "="*60)
print("LOADING GSM8K DATA")
print("="*60)

with open('/root/gsm8k_2k.json') as f:
    gsm8k_raw = json.load(f)
print(f"Loaded {len(gsm8k_raw)} GSM8K problems")

# Extract 3 numerical facts per problem
all_examples = []
skip_no_numbers = 0
skip_lt3 = 0
skip_same = 0

for item in gsm8k_raw:
    q = item['q']
    a_str = str(item['a']).replace(',', '').replace(' ', '')
    try:
        answer = float(a_str)
    except:
        skip_no_numbers += 1
        continue

    nums = extract_numbers_from_text(q)
    if len(nums) < 1:
        skip_no_numbers += 1
        continue

    # Take first 3 distinct numerical facts
    distinct_nums = []
    seen = set()
    for n in nums:
        if n not in seen:
            distinct_nums.append(n)
            seen.add(n)
            if len(distinct_nums) == 3:
                break

    if len(distinct_nums) < 3:
        skip_lt3 += 1
        continue

    # Check that all 3 numbers are distinct enough
    if len(set(distinct_nums)) < 3:
        skip_same += 1
        continue

    all_examples.append({
        'nums': distinct_nums,  # [n1, n2, n3]
        'answer': answer,
        'question': q[:120],
    })

print(f"Extracted {len(all_examples)} valid examples")
print(f"  skipped: {skip_no_numbers} no-nums, {skip_lt3} <3 unique nums, {skip_same} duplicates")

# ================================================================
# 2. CREATE MULTI-HOP TASKS
# ================================================================
print("\n" + "="*60)
print("CREATING MULTI-HOP TASKS")
print("="*60)

def make_sum_close_task(examples, threshold, delta=0):
    """Binary: is n1+n2+n3 close to threshold (within delta)?"""
    data = []
    for ex in examples:
        s = sum(ex['nums'])
        label = 1 if abs(s - threshold) <= delta else 0
        data.append((ex['nums'], label))
    pos = sum(1 for _, l in data if l == 1)
    # Balance
    pos_idx = [i for i, (_, l) in enumerate(data) if l == 1]
    neg_idx = [i for i, (_, l) in enumerate(data) if l == 0]
    n = min(len(pos_idx), len(neg_idx))
    sel_pos = rng.choice(pos_idx, n, replace=False)
    sel_neg = rng.choice(neg_idx, n, replace=False)
    balanced = [data[i] for i in list(sel_pos) + list(sel_neg)]
    rng.shuffle(balanced)
    pos_b = sum(1 for _, l in balanced if l == 1)
    print(f"  sum_close({threshold}, d={delta}): {n} pos, {n} neg (balanced)")
    return balanced

def make_sum_threshold_task(examples):
    """Binary: is n1+n2+n3 > median sum?"""
    sums = [sum(ex['nums']) for ex in examples]
    median = np.median(sums)
    data = [(ex['nums'], 1 if sum(ex['nums']) > median else 0) for ex in examples]
    pos = sum(1 for _, l in data if l == 1)
    neg = sum(1 for _, l in data if l == 0)
    n = min(pos, neg)
    pos_idx = [i for i, (_, l) in enumerate(data) if l == 1]
    neg_idx = [i for i, (_, l) in enumerate(data) if l == 0]
    sel_pos = rng.choice(pos_idx, n, replace=False)
    sel_neg = rng.choice(neg_idx, n, replace=False)
    balanced = [data[i] for i in list(sel_pos) + list(sel_neg)]
    rng.shuffle(balanced)
    print(f"  sum_threshold(median={median:.1f}): {n}/{n} balanced")
    return balanced

def make_arithmetic_task(examples):
    """Binary: is n1 * n2 > n3? (multiplicative reasoning)"""
    data = [(ex['nums'], 1 if ex['nums'][0] * ex['nums'][1] > ex['nums'][2] else 0) for ex in examples]
    pos = sum(1 for _, l in data if l == 1)
    neg = sum(1 for _, l in data if l == 0)
    n = min(pos, neg)
    pos_idx = [i for i, (_, l) in enumerate(data) if l == 1]
    neg_idx = [i for i, (_, l) in enumerate(data) if l == 0]
    sel_pos = rng.choice(pos_idx, n, replace=False)
    sel_neg = rng.choice(neg_idx, n, replace=False)
    balanced = [data[i] for i in list(sel_pos) + list(sel_neg)]
    rng.shuffle(balanced)
    print(f"  arithmetic(n1*n2>n3): {n}/{n} balanced")
    return balanced

def make_weighted_sum_task(examples):
    """Binary: is 2*n1 + 3*n2 + n3 > 200?"""
    WS = 2  # weight sum multiplier
    threshold = np.median([WS*ex['nums'][0] + 3*ex['nums'][1] + ex['nums'][2] for ex in examples])
    data = []
    for ex in examples:
        ws = WS*ex['nums'][0] + 3*ex['nums'][1] + ex['nums'][2]
        label = 1 if ws > threshold else 0
        data.append((ex['nums'], label))
    pos = sum(1 for _, l in data if l == 1)
    neg = sum(1 for _, l in data if l == 0)
    n = min(pos, neg)
    pos_idx = [i for i, (_, l) in enumerate(data) if l == 1]
    neg_idx = [i for i, (_, l) in enumerate(data) if l == 0]
    sel_pos = rng.choice(pos_idx, n, replace=False)
    sel_neg = rng.choice(neg_idx, n, replace=False)
    balanced = [data[i] for i in list(sel_pos) + list(sel_neg)]
    rng.shuffle(balanced)
    print(f"  weighted_sum(threshold={threshold:.1f}): {n}/{n} balanced")
    return balanced

# Create tasks
tasks = {}
tasks['sum_close_100'] = make_sum_close_task(all_examples, 100, delta=5)
tasks['sum_threshold'] = make_sum_threshold_task(all_examples)
tasks['arithmetic'] = make_arithmetic_task(all_examples)
tasks['weighted_sum'] = make_weighted_sum_task(all_examples)

# Take the largest 3 tasks for reporting
task_names = sorted(tasks.keys())

# Split each task into train/test (80/20)
def split_task(data, train_ratio=0.8):
    n = len(data)
    n_train = int(n * train_ratio)
    return data[:n_train], data[n_train:]

for tname in task_names:
    tasks[tname] = {
        'train': split_task(tasks[tname])[0],
        'test': split_task(tasks[tname])[1],
    }
    print(f"\n{tname}: train={len(tasks[tname]['train'])}, test={len(tasks[tname]['test'])}")

# ================================================================
# 3. MODEL DEFINITIONS
# ================================================================
print("\n" + "="*60)
print("DEFINING MODELS")
print("="*60)

# Communication modules
class CT(nn.Module):
    """Cross-Talk: full cross-attention between particles."""
    def __init__(self, d):
        super().__init__()
        self.Wq = nn.Linear(d, d, bias=False)
        self.Wk = nn.Linear(d, d, bias=False)
        self.Wv = nn.Linear(d, d, bias=False)
        self.Wo = nn.Linear(d, d, bias=False)
    def forward(self, x):
        B, K, d = x.shape
        q = self.Wq(x); k = self.Wk(x); v = self.Wv(x)
        attn = torch.softmax(q @ k.transpose(-2, -1) / (d ** 0.5), dim=-1)
        return self.Wo(attn @ v)

class RingBPC(nn.Module):
    """Ring Bottleneck Particle Communication."""
    def __init__(self, d, bn_dim=8):
        super().__init__()
        self.compress = nn.Linear(d, bn_dim, bias=False)
        self.expand = nn.Linear(bn_dim, d, bias=False)
    def forward(self, x):
        B, K, d = x.shape
        out = x.clone()
        for k in range(K):
            out[:, k, :] += self.expand(self.compress(x[:, (k - 1) % K, :]))
        return out

def particle_dissim(x):
    """Measure particle dissimilarity (1 - avg cosine similarity)."""
    B, K = x.shape[0], x.shape[1]
    if K <= 1: return 0.0
    xn = F.normalize(x.float(), dim=-1)
    s = xn @ xn.transpose(-2, -1)
    triu = torch.triu(torch.ones(K, K, device=x.device), diagonal=1)
    return (1.0 - (s * triu.unsqueeze(0)).sum(dim=(1,2)).mean() / (K*(K-1)/2)).item()

# -------------------------------------------------------------------
# Model 1: MPLR family (NoCT / CT / RingBPC)
# -------------------------------------------------------------------
class MPLRModel(nn.Module):
    """Multi-Particle Latent Reasoning model.
    Each particle encodes one numerical fact. Particles interact through
    recurrent updates + optional communication.
    """
    def __init__(self, d=512, K=3, T=5, comm_mode="none", bn_dim=8, num_classes=2):
        super().__init__()
        self.d = d
        self.K = K
        self.T = T
        self.comm_mode = comm_mode

        # Encode each scalar number into d-dim latent
        self.enc = nn.Linear(1, d)

        # Updater (per-particle recurrent update)
        self.up = nn.Sequential(
            nn.Linear(d, d), nn.GELU(), nn.Linear(d, d)
        )

        # Communication module
        if comm_mode == "ct":
            self.comm = CT(d)
        elif comm_mode == "ringbpc":
            self.comm = RingBPC(d, bn_dim=bn_dim)
        else:
            self.comm = None

        # Classification head
        self.cls = nn.Linear(d, num_classes)

    def forward(self, nums):
        """nums: [B, K] - raw numbers"""
        B, K = nums.shape

        # Encode each number into a latent particle
        p_list = [self.enc(nums[:, k:k+1].float()) for k in range(K)]
        p = torch.stack(p_list, dim=1)  # [B, K, d]

        # Recurrent updates
        for t in range(self.T):
            p = p + F.gelu(self.up(p))
            if self.comm is not None:
                p = self.comm(p)

        # Classify from mean-pooled particles
        logits = self.cls(p.mean(dim=1))
        return logits, {"dissim": particle_dissim(p)}

# -------------------------------------------------------------------
# Model 2: StdTF (Standard Transformer)
# -------------------------------------------------------------------
class StdTFModel(nn.Module):
    """Standard Transformer: embeds all K numbers as a sequence, applies
    self-attention, then classifies."""
    def __init__(self, d=512, K=3, num_layers=2, num_classes=2):
        super().__init__()
        self.K = K
        # Embed each number
        self.emb = nn.Linear(1, d)
        # Positional embeddings
        self.pos_emb = nn.Parameter(torch.randn(1, K, d) * 0.02)
        # Transformer encoder layer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=8, dim_feedforward=d*4,
            activation='gelu', batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.cls = nn.Linear(d, num_classes)

    def forward(self, nums):
        B, K = nums.shape
        x = self.emb(nums.unsqueeze(-1).float())  # [B, K, d]
        x = x + self.pos_emb[:, :K, :]
        x = self.encoder(x)  # [B, K, d]
        logits = self.cls(x.mean(dim=1))
        return logits, {"dissim": 0.0}

# -------------------------------------------------------------------
# Model 3: GPT-2 frozen + head
# -------------------------------------------------------------------
class GPT2FrozenHead(nn.Module):
    """GPT-2 model with frozen transformer, numbers encoded as text tokens,
    and a trainable classification head."""
    def __init__(self, gpt2_model, d, num_classes=2):
        super().__init__()
        self.gpt2 = gpt2_model
        self.d = d

        # Freeze GPT-2
        for p in self.gpt2.parameters():
            p.requires_grad = False

        # Classification head
        self.cls = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Linear(d, num_classes)
        )

    def forward(self, nums):
        """nums: [B, K] - raw numbers. Encode as text tokens via GPT-2."""
        B, K = nums.shape
        device = nums.device

        # Convert numbers to text format
        all_logits = []
        for b in range(B):
            # Format: "num1 num2 num3"
            text = ' '.join([str(int(n.item())) if n.item() == int(n.item()) else f"{n.item():.1f}" for n in nums[b]])
            # Tokenize
            tokens = self.gpt2.tokenizer(
                text, return_tensors='pt', truncation=True, max_length=64
            ).to(device)

            with torch.no_grad():
                outputs = self.gpt2.model(**tokens, output_hidden_states=True)
                # Use last hidden state of last token
                last_hidden = outputs.hidden_states[-1][:, -1, :]  # [1, d]
            all_logits.append(last_hidden)

        hidden = torch.cat(all_logits, dim=0)  # [B, d]
        logits = self.cls(hidden)
        return logits, {"dissim": 0.0}


# ================================================================
# 4. TRAINING UTILITIES
# ================================================================
def compute_accuracy(logits, labels):
    preds = logits.argmax(dim=-1)
    return (preds == labels).float().mean().item()

def train_model(model, train_data, test_data, steps=300, batch_size=32, lr=1e-3, label_name=""):
    """Train a model on multi-hop reasoning task."""
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    X_train = torch.tensor([d[0] for d in train_data], dtype=torch.float32)
    y_train = torch.tensor([d[1] for d in train_data], dtype=torch.long)
    X_test = torch.tensor([d[0] for d in test_data], dtype=torch.float32)
    y_test = torch.tensor([d[1] for d in test_data], dtype=torch.long)

    n_train = len(X_train)
    losses = []
    train_accs = []
    test_acc = 0.0

    t0 = time.time()
    for step in range(steps):
        # Sample batch
        idx = torch.randint(0, n_train, (batch_size,))
        xb = X_train[idx].to(device)
        yb = y_train[idx].to(device)

        logits, di = model(xb)
        loss = F.cross_entropy(logits, yb)

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        scheduler.step()

        losses.append(loss.item())
        train_accs.append(compute_accuracy(logits, yb))

        if (step + 1) % 100 == 0 or step == 0:
            # Eval on test
            model.eval()
            with torch.no_grad():
                test_logits, _ = model(X_test.to(device))
                test_acc = compute_accuracy(test_logits, y_test.to(device))
            model.train()
            elapsed = time.time() - t0
            avg_loss = sum(losses[-50:]) / min(50, len(losses))
            avg_train = sum(train_accs[-50:]) / min(50, len(train_accs))
            print(f"  {label_name:12s} step {step+1:4d}: loss={avg_loss:.4f} train_acc={avg_train:.4f} test_acc={test_acc:.4f} ({elapsed:.0f}s)")

    # Final eval
    model.eval()
    with torch.no_grad():
        test_logits, _ = model(X_test.to(device))
        test_acc = compute_accuracy(test_logits, y_test.to(device))
        train_logits, _ = model(X_train.to(device))
        train_acc = compute_accuracy(train_logits, y_train.to(device))

    total_time = time.time() - t0
    return {
        'test_acc': test_acc,
        'train_acc': train_acc,
        'time': total_time,
        'final_loss': sum(losses[-20:]) / 20,
    }

def train_gpt2_frozen(model, train_data, test_data, steps=300, batch_size=8, lr=1e-3, label_name=""):
    """Train only the classification head of GPT-2."""
    model.train()
    # Only optimize the head
    opt = torch.optim.AdamW(model.cls.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    X_train = torch.tensor([d[0] for d in train_data], dtype=torch.float32)
    y_train = torch.tensor([d[1] for d in train_data], dtype=torch.long)
    X_test = torch.tensor([d[0] for d in test_data], dtype=torch.float32)
    y_test = torch.tensor([d[1] for d in test_data], dtype=torch.long)

    n_train = len(X_train)
    losses = []
    train_accs = []
    test_acc = 0.0

    t0 = time.time()
    for step in range(steps):
        idx = torch.randint(0, n_train, (batch_size,))
        xb = X_train[idx].to(device)
        yb = y_train[idx].to(device)

        logits, di = model(xb)
        loss = F.cross_entropy(logits, yb)

        opt.zero_grad()
        loss.backward()
        opt.step()
        scheduler.step()

        losses.append(loss.item())
        train_accs.append(compute_accuracy(logits, yb))

        if (step + 1) % 100 == 0 or step == 0:
            model.eval()
            with torch.no_grad():
                test_logits, _ = model(X_test.to(device))
                test_acc = compute_accuracy(test_logits, y_test.to(device))
            model.train()
            elapsed = time.time() - t0
            avg_loss = sum(losses[-50:]) / min(50, len(losses))
            avg_train = sum(train_accs[-50:]) / min(50, len(train_accs))
            print(f"  {label_name:12s} step {step+1:4d}: loss={avg_loss:.4f} train_acc={avg_train:.4f} test_acc={test_acc:.4f} ({elapsed:.0f}s)")

    model.eval()
    with torch.no_grad():
        test_logits, _ = model(X_test.to(device))
        test_acc = compute_accuracy(test_logits, y_test.to(device))
        train_logits, _ = model(X_train.to(device))
        train_acc = compute_accuracy(train_logits, y_train.to(device))

    return {
        'test_acc': test_acc,
        'train_acc': train_acc,
        'time': time.time() - t0,
        'final_loss': sum(losses[-20:]) / 20,
    }


# ================================================================
# 5. RUN EXPERIMENTS
# ================================================================
print("\n" + "="*60)
print("RUNNING EXPERIMENTS")
print("="*60)

CONFIG = {
    'd': 512,
    'K': 3,
    'T': 5,
    'steps': 300,
    'batch_size': 32,
    'lr': 1e-3,
}

results = {}

# Select primary task for comparison
primary_task = 'weighted_sum'  # Most challenging multi-hop task
print(f"\nPrimary task: {primary_task}")
train_data = tasks[primary_task]['train']
test_data = tasks[primary_task]['test']

# ---------------------------------------------------------------
# 5a. NoCT (no communication)
# ---------------------------------------------------------------
print("\n" + "-"*40)
print("Training NoCT (no communication)")
model = MPLRModel(d=CONFIG['d'], K=CONFIG['K'], T=CONFIG['T'],
                  comm_mode="none", num_classes=2).to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f"  Parameters: {n_params:,}")
results['NoCT'] = train_model(model, train_data, test_data,
                               steps=CONFIG['steps'], batch_size=CONFIG['batch_size'],
                               lr=CONFIG['lr'], label_name="NoCT")

# ---------------------------------------------------------------
# 5b. CT(QKV) - Cross-Attention
# ---------------------------------------------------------------
print("\n" + "-"*40)
print("Training CT(QKV) - Cross-Attention")
model = MPLRModel(d=CONFIG['d'], K=CONFIG['K'], T=CONFIG['T'],
                  comm_mode="ct", num_classes=2).to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f"  Parameters: {n_params:,}")
results['CT(QKV)'] = train_model(model, train_data, test_data,
                                  steps=CONFIG['steps'], batch_size=CONFIG['batch_size'],
                                  lr=CONFIG['lr'], label_name="CT(QKV)")

# ---------------------------------------------------------------
# 5c. RingBPC (bn=8)
# ---------------------------------------------------------------
print("\n" + "-"*40)
print("Training RingBPC (bn=8)")
model = MPLRModel(d=CONFIG['d'], K=CONFIG['K'], T=CONFIG['T'],
                  comm_mode="ringbpc", bn_dim=8, num_classes=2).to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f"  Parameters: {n_params:,}")
results['RingBPC(bn=8)'] = train_model(model, train_data, test_data,
                                        steps=CONFIG['steps'], batch_size=CONFIG['batch_size'],
                                        lr=CONFIG['lr'], label_name="RingBPC")

# ---------------------------------------------------------------
# 5d. StdTF (Standard Transformer, d=512)
# ---------------------------------------------------------------
print("\n" + "-"*40)
print("Training StdTF (Standard Transformer, d=512)")
model = StdTFModel(d=CONFIG['d'], K=CONFIG['K'], num_layers=2, num_classes=2).to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f"  Parameters: {n_params:,}")
results['StdTF(d=512)'] = train_model(model, train_data, test_data,
                                       steps=CONFIG['steps'], batch_size=CONFIG['batch_size'],
                                       lr=CONFIG['lr'], label_name="StdTF")

# ---------------------------------------------------------------
# 5e. GPT-2 frozen + head
# ---------------------------------------------------------------
print("\n" + "-"*40)
print("Training GPT-2 frozen + head")
try:
    from transformers import GPT2Model, GPT2Tokenizer

    class GPT2FrozenWrapper(nn.Module):
        """Wrapper to hold GPT-2 model and tokenizer."""
        def __init__(self):
            super().__init__()
            self.model = GPT2Model.from_pretrained('gpt2')
            self.tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
        def forward(self, *args, **kwargs):
            return self.model(*args, **kwargs)

    gpt2 = GPT2FrozenWrapper()
    # Move to device explicitly
    gpt2.model = gpt2.model.to(device)
    gpt2_d = gpt2.model.config.n_embd

    model = GPT2FrozenHead(gpt2, gpt2_d, num_classes=2).to(device)
    n_params_head = sum(p.numel() for p in model.cls.parameters())
    n_params_total = sum(p.numel() for p in model.parameters())
    print(f"  Parameters (head): {n_params_head:,}")
    print(f"  Parameters (total frozen): {n_params_total - n_params_head:,}")

    results['GPT2-frozen+head'] = train_gpt2_frozen(
        model, train_data, test_data,
        steps=CONFIG['steps'], batch_size=8,
        lr=CONFIG['lr'], label_name="GPT2-frozen"
    )
except Exception as e:
    print(f"  GPT-2 failed: {e}")
    results['GPT2-frozen+head'] = {'test_acc': float('nan'), 'train_acc': float('nan'),
                                     'time': 0, 'final_loss': float('nan')}
    import traceback; traceback.print_exc()

# ================================================================
# 6. REPORT RESULTS
# ================================================================
print("\n\n" + "="*60)
print("RESULTS SUMMARY")
print("="*60)
print(f"\nConfiguration: d={CONFIG['d']}, K={CONFIG['K']}, T={CONFIG['T']}, steps={CONFIG['steps']}")
print(f"Task: {primary_task} (multi-hop: requires combining all {CONFIG['K']} facts)")
print(f"Train: {len(train_data)} examples, Test: {len(test_data)} examples")
print()

print(f"{'Model':<20s} {'Test Acc':>10s} {'Train Acc':>10s} {'Time(s)':>8s} {'Loss':>8s}")
print("-" * 58)
for name, r in results.items():
    if r['test_acc'] != r['test_acc']:  # NaN check
        acc_str = "FAIL"
    else:
        acc_str = f"{r['test_acc']:.4f}"
    print(f"{name:<20s} {acc_str:>10s} {r['train_acc']:>10.4f} {r['time']:>8.0f} {r['final_loss']:>8.4f}")

# Best model
valid = [(k, v) for k, v in results.items() if v['test_acc'] == v['test_acc']]
if valid:
    best = max(valid, key=lambda x: x[1]['test_acc'])
    print(f"\nBest model: {best[0]} with test accuracy {best[1]['test_acc']:.4f}")
else:
    print("\nNo valid results!")

# Additional tasks
print("\n" + "="*60)
print("PER-TASK BREAKDOWN (NoCT vs CT)")
print("="*60)
per_task = {}
for tname in task_names:
    td = tasks[tname]['train']
    ted = tasks[tname]['test']
    print(f"\n--- {tname} ---")

    for mode, mode_label in [("none", "NoCT"), ("ct", "CT")]:
        m = MPLRModel(d=256, K=3, T=3, comm_mode=mode, num_classes=2).to(device)
        r = train_model(m, td, ted, steps=200, batch_size=32, lr=1e-3, label_name=f"{tname}/{mode_label}")
        per_task[f"{tname}/{mode_label}"] = r['test_acc']

print("\nPer-task results:")
for k, v in per_task.items():
    print(f"  {k}: {v:.4f}")

print("\n" + "="*60)
print("DONE")
print("="*60)
total_time = time.time()
print(f"Total elapsed: {total_time - t0:.0f}s")
