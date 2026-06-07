"""
Fix: Multi-pair replication + CKA comparison
==============================================
1. Train 2 additional independent/shared pairs (seeds 123, 456)
2. Run CKA on the same 4 architectures at same sites
"""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, json, os, time, sys
sys.path.insert(0, "/root/work")
from torch.utils.data import DataLoader, Dataset

DEVICE = "cuda"

# ================================================================
# Synthetic data (same as m3)
# ================================================================
class SyntheticTextDataset(Dataset):
    def __init__(self, n_samples=2000, seq_len=64, vocab_size=32, seed=42):
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.data = []
        rng = np.random.RandomState(seed)
        for _ in range(n_samples):
            seq = [rng.randint(0, vocab_size)]
            for _ in range(seq_len - 1):
                if rng.random() < 0.7:
                    seq.append((seq[-1] + rng.randint(-2, 3)) % vocab_size)
                else:
                    seq.append(rng.randint(0, vocab_size))
            self.data.append(torch.tensor(seq, dtype=torch.long))
    def __len__(self): return len(self.data)
    def __getitem__(self, idx):
        x = self.data[idx]; return x[:-1], x[1:]

# ================================================================
# Models (same as m3)
# ================================================================
class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, ffn_dim):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln1 = nn.LayerNorm(d_model); self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, ffn_dim), nn.GELU(), nn.Linear(ffn_dim, d_model))
    def forward(self, x):
        a, _ = self.attn(self.ln1(x), self.ln1(x), self.ln1(x))
        return x + a + self.mlp(self.ln2(x + a))

class IndepTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=128, n_heads=4, n_layers=4, ffn_dim=512):
        super().__init__()
        self.d_model, self.n_heads, self.n_layers = d_model, n_heads, n_layers
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(64, d_model)
        self.layers = nn.ModuleList([TransformerBlock(d_model, n_heads, ffn_dim) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)
    def forward(self, x):
        B, S = x.shape
        h = self.embed(x) + self.pos(torch.arange(S, device=x.device).unsqueeze(0))
        for layer in self.layers: h = layer(h)
        return self.head(self.ln_f(h))

class SharedTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=128, n_heads=4, n_layers=4, ffn_dim=512):
        super().__init__()
        self.d_model, self.n_heads, self.n_layers = d_model, n_heads, n_layers
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(64, d_model)
        self.shared_layer = TransformerBlock(d_model, n_heads, ffn_dim)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)
    def forward(self, x):
        B, S = x.shape
        h = self.embed(x) + self.pos(torch.arange(S, device=x.device).unsqueeze(0))
        for _ in range(self.n_layers): h = self.shared_layer(h)
        return self.head(self.ln_f(h))

@torch.no_grad()
def evaluate(model, loader):
    model.eval(); total_loss, total_tokens = 0.0, 0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        total_loss += loss.item() * y.numel(); total_tokens += y.numel()
    return total_loss / total_tokens

def train_model(model, train_loader, val_loader, n_steps=2000, lr=1e-3):
    model = model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1)
    data_iter = iter(train_loader); best_val = float("inf")
    for step in range(n_steps + 1):
        model.train()
        try: x, y = next(data_iter)
        except StopIteration: data_iter = iter(train_loader); x, y = next(data_iter)
        x, y = x.to(DEVICE), y.to(DEVICE)
        loss = F.cross_entropy(model(x).reshape(-1, model(x).shape[-1]), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 200 == 0:
            vl = evaluate(model, val_loader)
            if vl < best_val: best_val = vl; best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, best_val

@torch.no_grad()
def measure_layer_dissim(model, loader, n_batches=10):
    model.eval(); dissims = []
    for i, (x, _) in enumerate(loader):
        if i >= n_batches: break
        x = x.to(DEVICE)
        h = model.embed(x) + model.pos(torch.arange(x.shape[1], device=x.device).unsqueeze(0))
        outputs = []
        if hasattr(model, 'shared_layer'):
            for _ in range(model.n_layers):
                h = model.shared_layer(h); outputs.append(h.mean(dim=1))
        else:
            for layer in model.layers:
                h = layer(h); outputs.append(h.mean(dim=1))
        stacked = torch.stack(outputs).transpose(0, 1)
        xn = F.normalize(stacked.float(), dim=-1)
        sim = xn @ xn.transpose(-2, -1)
        n_l = stacked.shape[1]
        msk = torch.triu(torch.ones(n_l, n_l, device=sim.device), diagonal=1)
        d = float(1.0 - (sim * msk.unsqueeze(0)).sum(dim=(1,2)).mean() / (n_l*(n_l-1)/2))
        dissims.append(max(0.0, min(1.0, d)))
    from symmetry_trap.metrics_v2 import bootstrap_ci
    lo, hi, mean = bootstrap_ci(np.array(dissims))
    return {"mean": round(mean, 4), "ci": [round(lo, 4), round(hi, 4)]}

# ================================================================
# CKA implementation
# ================================================================
def cka(X, Y):
    """Linear CKA between two representation matrices."""
    X = X.float(); Y = Y.float()
    X = X - X.mean(dim=0, keepdim=True)
    Y = Y - Y.mean(dim=0, keepdim=True)
    hsic_xy = (X @ X.T * Y @ Y.T).sum()
    hsic_xx = (X @ X.T * X @ X.T).sum()
    hsic_yy = (Y @ Y.T * Y @ Y.T).sum()
    return float(hsic_xy / max((hsic_xx * hsic_yy) ** 0.5, 1e-10))

@torch.no_grad()
def measure_cka_matrix(model, tokenizer, model_name, texts, site="attention_heads"):
    """Compute CKA similarity matrix at the measurement site."""
    from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer
    model.eval()
    all_reps = []

    for text in texts:
        batch = tokenizer(text, return_tensors="pt", truncation=True, max_length=64).to(DEVICE)
        with torch.no_grad(): out = model(**batch, output_hidden_states=True)

        if "albert" in model_name.lower():
            hs = out.hidden_states[1:]  # 12 layers
            reps = torch.stack([h.mean(dim=1).squeeze(0) for h in hs])  # [12, d]
        else:
            # Use last layer hidden state, split by heads
            hs = out.hidden_states[-1]  # [1, S, d]
            n_heads = model.config.num_attention_heads
            hd = hs.shape[-1] // n_heads
            reps = hs.view(1, -1, n_heads, hd)[0, :32, :, :].reshape(-1, n_heads, hd).mean(dim=0)  # [n_heads, hd]
        all_reps.append(reps)

    # Stack all text representations per component
    # all_reps: list of [K, d] tensors (one per text)
    # → stack to [n_texts, K, d]
    stacked = torch.stack(all_reps)  # [n_texts, K, d]
    K = stacked.shape[1]
    cka_matrix = np.zeros((K, K))
    for i in range(K):
        for j in range(K):
            if i == j:
                cka_matrix[i, j] = 1.0
            else:
                # CKA between component i and j across all texts
                Xi = stacked[:, i, :]  # [n_texts, d]
                Xj = stacked[:, j, :]  # [n_texts, d]
                cka_matrix[i, j] = cka(Xi, Xj)

    # Mean off-diagonal CKA
    mask = ~np.eye(K, dtype=bool)
    mean_cka = float(cka_matrix[mask].mean())
    return mean_cka, cka_matrix

# ================================================================
# Main
# ================================================================
def main():
    print("=" * 60)
    print("FIX: Multi-pair + CKA")
    print("=" * 60)

    # --- Part 1: Multi-pair training ---
    print("\n--- Multi-Pair Training (seeds 42, 123, 456) ---")
    pairs = []
    for pair_seed in [42, 123, 456]:
        print(f"\nPair seed={pair_seed}:")
        ds = SyntheticTextDataset(n_samples=2000, seed=pair_seed)
        dv = SyntheticTextDataset(n_samples=500, seed=pair_seed+1000)
        tl = DataLoader(ds, batch_size=32, shuffle=True)
        vl = DataLoader(dv, batch_size=32, shuffle=False)

        # Independent
        mi = IndepTransformer(ds.vocab_size)
        mi, vl_i = train_model(mi, tl, vl)
        di = measure_layer_dissim(mi, vl)
        del mi; torch.cuda.empty_cache()

        # Shared
        ms = SharedTransformer(ds.vocab_size)
        ms, vl_s = train_model(ms, tl, vl)
        ds_m = measure_layer_dissim(ms, vl)
        del ms; torch.cuda.empty_cache()

        reduction = (di["mean"] - ds_m["mean"]) / di["mean"] * 100
        pairs.append({"seed": pair_seed, "ind_dissim": di, "sh_dissim": ds_m, "reduction_pct": round(reduction, 1)})
        print(f"  Independent: {di['mean']:.4f}, Shared: {ds_m['mean']:.4f}, Reduction: {reduction:.1f}%")

    # Summary
    reductions = [p["reduction_pct"] for p in pairs]
    print(f"\nMulti-pair summary: reduction = {np.mean(reductions):.1f}% ± {np.std(reductions):.1f}% "
          f"(range: {min(reductions):.1f}-{max(reductions):.1f}%)")

    # --- Part 2: CKA comparison ---
    print(f"\n--- CKA Comparison ---")
    from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer

    cka_results = {}
    texts = ["The quick brown fox jumps over the lazy dog. " * 3,
             "Machine learning is transforming scientific discovery. " * 3,
             "Climate change requires immediate global action. " * 3,
             "The Renaissance produced humanity's greatest art. " * 3]

    for name, mid, cls in [("BERT-tiny", "google/bert_uncased_L-2_H-128_A-2", AutoModel),
                            ("BERT-base", "bert-base-uncased", AutoModel),
                            ("ALBERT-base", "albert-base-v2", AutoModelForMaskedLM)]:
        print(f"\n  {name}:")
        m = cls.from_pretrained(mid, torch_dtype=torch.float16, device_map="auto")
        t = AutoTokenizer.from_pretrained(mid)
        mean_cka, matrix = measure_cka_matrix(m, t, name, texts)
        cka_results[name] = {"mean_cka": round(mean_cka, 4)}
        print(f"    Mean CKA (off-diag): {mean_cka:.4f}")
        del m; torch.cuda.empty_cache()

    # Comparison table
    print(f"\n{'='*60}")
    print(f"SharedNoise vs CKA Comparison")
    print(f"{'='*60}")
    print(f"  {'Model':<15s} {'Dissim':<10s} {'CKA':<10s} {'Agreement':<15s}")
    # SharedNoise dissim values from Module 2
    sn_dissim = {"BERT-tiny": 0.987, "BERT-base": 0.995, "ALBERT-base": 0.190}
    for name in ["BERT-tiny", "BERT-base", "ALBERT-base"]:
        d = sn_dissim[name]
        c = cka_results[name]["mean_cka"]
        # CKA ~1 means similar, dissim ~0 means similar
        # They should be anti-correlated
        agree = "✓ aligned" if (d < 0.5 and c > 0.5) or (d > 0.5 and c < 0.5) else "? check"
        print(f"  {name:<15s} {d:<10.4f} {c:<10.4f} {agree:<15s}")

    # Save
    os.makedirs("/root/work/results", exist_ok=True)
    with open("/root/work/results/fix_multipair_cka.json", "w") as f:
        json.dump({"multi_pair": pairs, "cka": cka_results,
                    "reduction_stats": {"mean": float(np.mean(reductions)), "std": float(np.std(reductions))}}, f, indent=2)
    print("\nSaved.")


if __name__ == "__main__":
    main()
