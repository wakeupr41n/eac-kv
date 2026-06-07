"""Round 1: P0 fixes — multi-seed (3 seeds), K=1 baseline, train/test split, 2 tasks.
Uses proven architecture from gpu_scale_verify.py.
Usage: python3 round1_comprehensive.py
"""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, time

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# ================================================================
# Metrics
# ================================================================
def particle_dissim(x):
    B, K = x.shape[0], x.shape[1]
    if K <= 1: return 0.0
    x_n = F.normalize(x.float(), dim=-1)
    sim_mat = x_n @ x_n.transpose(-2, -1)
    triu = torch.triu(torch.ones(K, K, device=x.device), diagonal=1)
    pairs = K * (K - 1) / 2
    return (1.0 - (sim_mat * triu.unsqueeze(0)).sum(dim=(1,2)).mean() / pairs).item()

def drift_alignment(total_drift):
    B, K = total_drift.shape[0], total_drift.shape[1]
    if K <= 1: return 0.0
    drift_n = F.normalize(total_drift.float(), dim=-1)
    sim_mat = drift_n @ drift_n.transpose(-2, -1)
    triu = torch.triu(torch.ones(K, K, device=total_drift.device), diagonal=1)
    pairs = K * (K - 1) / 2
    return (sim_mat * triu.unsqueeze(0)).sum(dim=(1,2)).mean().item() / pairs

# ================================================================
# Communication (properly initialized)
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
    def forward(self, x): return x + self.noise.unsqueeze(0).unsqueeze(0)

class AdditiveNoise(nn.Module):
    def __init__(self, d, K, sigma=1.0):
        super().__init__()
        self.noise = nn.Parameter(torch.randn(K, d) * sigma, requires_grad=False)
    def forward(self, x): return x + self.noise.unsqueeze(0)

class RingBPC(nn.Module):
    def __init__(self, d, bn_dim):
        super().__init__()
        self.compress = nn.Linear(d, bn_dim, bias=False)
        self.expand = nn.Linear(bn_dim, d, bias=False)
    def forward(self, x):
        B, K, d = x.shape; out = x.clone()
        for k in range(K): out[:,k,:] += self.expand(self.compress(x[:,(k-1)%K,:]))
        return out

class MeanPoolCT(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.linear = nn.Linear(d, d, bias=False)
    def forward(self, x): return x + self.linear(x.mean(dim=1, keepdim=True))

# ================================================================
# MPLR Model (proven architecture)
# ================================================================
class MPLRModel(nn.Module):
    def __init__(self, d, K, T, comm_mode, bn_dim=16, noise_sigma=1.0, vocab=32):
        super().__init__()
        self.d, self.K, self.T = d, K, T
        self.embed = nn.Embedding(vocab, d)
        self.encoder = nn.Linear(d, d)
        self.updater = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.decoder = nn.Linear(d, vocab)
        if comm_mode == "ct":            self.comm = CrossTalk(d)
        elif comm_mode == "sharednoise": self.comm = SharedNoise(d, K, noise_sigma)
        elif comm_mode == "addnoise":    self.comm = AdditiveNoise(d, K, noise_sigma)
        elif comm_mode == "ringbpc":     self.comm = RingBPC(d, bn_dim)
        elif comm_mode == "meanpool":    self.comm = MeanPoolCT(d)
        else:                            self.comm = None
        self.comm_mode = comm_mode

    def forward(self, input_ids):
        S = len(input_ids); d, K, T = self.d, self.K, self.T
        emb = self.embed(input_ids)
        ns = min(S, 10); ctx = emb[:ns].mean(dim=0)
        full_ctx = F.gelu(self.encoder(ctx.unsqueeze(0))).squeeze(0)

        # K particles with split-input initialization
        chunk = max(1, d // K)
        particles = []
        for k in range(K):
            pk = torch.randn(d, device=input_ids.device) * 0.02
            start, end = k * chunk, min((k+1)*chunk, d)
            pk[start:end] = full_ctx[start:end] + torch.randn(end-start, device=input_ids.device) * 0.02
            particles.append(pk)
        p = torch.stack(particles, dim=0).unsqueeze(0)

        # Recurrent steps
        total_drift = torch.zeros_like(p)
        for t in range(T):
            p_before = p.clone()
            pu = F.gelu(self.updater(p))
            p = p + pu
            if self.comm is not None:
                p = self.comm(p)
            total_drift += (p - p_before)

        final = p.mean(dim=1)
        logits = self.decoder(final)
        da = drift_alignment(total_drift) if K > 1 else 0.0
        dissim = particle_dissim(p) if K > 1 else 0.0
        return logits, p, {"drift_align": da, "dissim": dissim}

    def train_step(self, input_ids, opt):
        logits, particles, di = self.forward(input_ids)
        log_probs = F.log_softmax(logits, dim=-1)
        loss = F.nll_loss(log_probs.expand(len(input_ids), -1), input_ids, reduction='mean')
        opt.zero_grad(); loss.backward(); opt.step()
        return loss.item(), di

# ================================================================
# Tasks
# ================================================================
CHARS = " 0123456789-=+*|,"
C2I = {c:i for i,c in enumerate(CHARS)}
VOCAB = len(C2I)

def encode(text, max_len=30):
    return [C2I.get(c, 0) for c in text[:max_len]]

def gen_arithmetic(N, num, lo, hi):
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

def gen_sorting(num, length=6):
    """Sort: given 'sort:5,2,8|' predict '2,5,8|'"""
    data = []
    for _ in range(num):
        nums = [int(np.random.random() * 20) + 1 for _ in range(length)]
        inp = "sort:" + ",".join(str(n) for n in nums) + "|"
        out = ",".join(str(n) for n in sorted(nums)) + "|"
        data.append(inp + out)
    return data

# ================================================================
# Training with train/test split
# ================================================================
def run_with_split(d, K, T, comm_mode, task_data, n_steps=200, sd=42,
                   bn_dim=8, noise_sigma=1.0, train_ratio=0.8):
    torch.manual_seed(sd); np.random.seed(sd)
    model = MPLRModel(d, K, T, comm_mode, bn_dim, noise_sigma, vocab=VOCAB).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    n = len(task_data); n_train = int(n * train_ratio)
    indices = np.random.permutation(n)
    train_idx, test_idx = indices[:n_train], indices[n_train:]

    train_losses, test_losses = [], []
    dissims, das = [], []
    n_test = min(20, len(test_idx))

    for step in range(n_steps):
        model.train()
        idx = train_idx[step % n_train]
        ids = torch.tensor(encode(task_data[idx], 30), device=device, dtype=torch.long)
        loss, di = model.train_step(ids, opt)
        train_losses.append(loss)

        if step % 20 == 0 or step == n_steps - 1:
            model.eval()
            test_sum = 0.0
            with torch.no_grad():
                for ti in test_idx[:n_test]:
                    ids = torch.tensor(encode(task_data[ti], 30), device=device, dtype=torch.long)
                    logits, particles, _ = model.forward(ids)
                    log_probs = F.log_softmax(logits, dim=-1)
                    test_sum += F.nll_loss(log_probs.expand(len(ids),-1), ids, reduction='mean').item()
            test_losses.append(test_sum / n_test)
            dissims.append(di["dissim"])
            das.append(di["drift_align"])

    return {
        "train_loss": sum(train_losses[-20:])/20,
        "test_loss": test_losses[-1],
        "drift_align": sum(das[-5:])/5 if das else 0,
        "dissim": sum(dissims[-5:])/5 if dissims else 0,
    }

# ================================================================
# Main
# ================================================================
def main():
    print("="*72)
    print("  ROUND 1: P0 Fixes — 3 seeds, K=1, train/test, 2 tasks")
    print("="*72)

    arith_data = gen_arithmetic(5, 200, 1, 50)
    sort_data = gen_sorting(200, length=6)
    print(f"  Arithmetic: {len(arith_data)} | Sorting: {len(sort_data)}")

    seeds = [42, 123, 456]
    configs = [
        ("K=1(NoCT)",    1, "none"),
        ("NoCT",         6, "none"),
        ("CT(QKV)",      6, "ct"),
        ("SharedNoise",  6, "sharednoise"),
        ("AddNoise",     6, "addnoise"),
        ("RingBPC(bn=8)",6, "ringbpc"),
        ("MeanPool",     6, "meanpool"),
    ]

    for task_name, task_data in [("Arithmetic", arith_data), ("Sorting", sort_data)]:
        print(f"\n{'='*72}")
        print(f"  TASK: {task_name}")
        print(f"  {'Mode':18s} {'TL':>8s} {'TL_std':>8s} {'TestL':>8s} {'da':>8s} {'dissim':>8s} {'State':>14s}")
        print("-"*84)

        for name, K, mode in configs:
            results = []
            for sd in seeds:
                r = run_with_split(768, K, 5, mode, task_data, n_steps=200, sd=sd, bn_dim=8)
                results.append(r)

            tl_mean = np.mean([r["train_loss"] for r in results])
            tl_std = np.std([r["train_loss"] for r in results])
            test_mean = np.mean([r["test_loss"] for r in results])
            da_mean = np.mean([r["drift_align"] for r in results])
            dis_mean = np.mean([r["dissim"] for r in results])

            state = ("COLLAPSED" if dis_mean < 0.05
                     else ("DIVERSE" if dis_mean > 0.1 else "INTERMED"))
            if K == 1: state = "N/A"

            print(f"  {name:18s} {tl_mean:8.4f} {tl_std:8.4f} {test_mean:8.4f} "
                  f"{da_mean:8.4f} {dis_mean:8.4f} {state:>14s}")

    print(f"\n  Key additions vs baseline:")
    print(f"  - 3 seeds with mean±std: ✓")
    print(f"  - K=1 baseline: ✓")
    print(f"  - Train/test split: ✓")
    print(f"  - Second task (sorting): ✓")
    print(f"  - d=768, K=6, T=5: ✓")

if __name__ == "__main__":
    main()
