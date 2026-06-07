"""
Module 3b: Scale Sweep — Controlled Training at d=128 and d=256
=================================================================
Extends m3_controlled_training.py with additional scale d=256.
Validates that weight-sharing diversity cost generalizes across scales.

Independent vs Shared transformer pairs at:
  d=128, n_heads=4, n_layers=4, FFN=512  (original)
  d=256, n_heads=4, n_layers=4, FFN=1024 (scaled up)

Hypothesis: diversity reduction % is scale-invariant
  → weight sharing's structural cost is not an artifact of small models.
"""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, json, os, time, sys
sys.path.insert(0, "/root/work")
from torch.utils.data import DataLoader, Dataset

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

# ================================================================
# Synthetic data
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
# Transformer block
# ================================================================
class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, ffn_dim):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln1 = nn.LayerNorm(d_model); self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, ffn_dim), nn.GELU(), nn.Linear(ffn_dim, d_model))
    def forward(self, x):
        a, _ = self.attn(self.ln1(x), self.ln1(x), self.ln1(x))
        x = x + a
        return x + self.mlp(self.ln2(x))


class IndepTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=128, n_heads=4, n_layers=4, ffn_dim=512):
        super().__init__()
        self.d_model, self.n_heads, self.n_layers = d_model, n_heads, n_layers
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(64, d_model)
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, n_heads, ffn_dim) for _ in range(n_layers)])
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


# ================================================================
# Measurement: inter-layer + inter-head dissim
# ================================================================
@torch.no_grad()
def measure_all_dissim(model, loader, n_batches=10):
    """
    Measure both inter-layer and inter-head dissimilarity.
    Returns dict with bootstrap CIs for both.
    """
    from symmetry_trap.metrics_v2 import bootstrap_ci

    model.eval()
    layer_dissims = []
    head_dissims = []

    n_heads = model.n_heads
    hd = model.d_model // n_heads

    for i, (x, _) in enumerate(loader):
        if i >= n_batches: break
        x = x.to(DEVICE)

        # Forward pass capturing intermediate outputs
        with torch.no_grad():
            h = model.embed(x) + model.pos(torch.arange(x.shape[1], device=x.device).unsqueeze(0))
            layer_outs = []
            if hasattr(model, 'shared_layer'):
                for _ in range(model.n_layers):
                    h = model.shared_layer(h)
                    layer_outs.append(h)
            else:
                for layer in model.layers:
                    h = layer(h)
                    layer_outs.append(h)

        # --- Inter-layer dissim ---
        stacked_l = torch.stack([lo.mean(dim=1) for lo in layer_outs])  # [n_layers, B, d]
        stacked_l = stacked_l.transpose(0, 1)  # [B, n_layers, d]
        xn_l = F.normalize(stacked_l.float(), dim=-1)
        sim_l = xn_l @ xn_l.transpose(-2, -1)
        n_l = stacked_l.shape[1]
        msk_l = torch.triu(torch.ones(n_l, n_l, device=sim_l.device), diagonal=1)
        d_l = float(1.0 - (sim_l * msk_l.unsqueeze(0)).sum(dim=(1,2)).mean() / (n_l*(n_l-1)/2))
        layer_dissims.append(max(0.0, min(1.0, d_l)))

        # --- Inter-head dissim (within last layer) ---
        # Extract head outputs from final layer's attention
        final_h = layer_outs[-1]  # [B, S, d_model]
        # Reshape by heads
        heads = final_h.view(final_h.shape[0], final_h.shape[1], n_heads, hd)
        heads_pooled = heads.mean(dim=1)  # [B, n_heads, hd]
        xn_h = F.normalize(heads_pooled.float(), dim=-1)
        sim_h = xn_h @ xn_h.transpose(-2, -1)
        msk_h = torch.triu(torch.ones(n_heads, n_heads, device=sim_h.device), diagonal=1)
        d_h = float(1.0 - (sim_h * msk_h.unsqueeze(0)).sum(dim=(1,2)).mean() / (n_heads*(n_heads-1)/2))
        head_dissims.append(max(0.0, min(1.0, d_h)))

    l_lo, l_hi, l_mean = bootstrap_ci(np.array(layer_dissims))
    h_lo, h_hi, h_mean = bootstrap_ci(np.array(head_dissims))

    return {
        "inter_layer": {"mean": round(l_mean, 4), "ci": [round(l_lo, 4), round(l_hi, 4)]},
        "inter_head": {"mean": round(h_mean, 4), "ci": [round(h_lo, 4), round(h_hi, 4)]},
    }


# ================================================================
# Main
# ================================================================
def main():
    print("=" * 60)
    print("MODULE 3b: Scale Sweep — d=128, d=256")
    print("=" * 60)

    configs = [
        {"d_model": 128, "ffn_dim": 512,  "n_heads": 4, "n_layers": 4, "label": "d128"},
        {"d_model": 256, "ffn_dim": 1024, "n_heads": 4, "n_layers": 4, "label": "d256"},
    ]

    all_results = {}

    for cfg in configs:
        print(f"\n{'='*60}")
        print(f"SCALE: {cfg['label']} (d={cfg['d_model']}, FFN={cfg['ffn_dim']})")
        print(f"{'='*60}")

        ds = SyntheticTextDataset(n_samples=2000, seed=42)
        dv = SyntheticTextDataset(n_samples=500, seed=1042)
        tl = DataLoader(ds, batch_size=32, shuffle=True)
        vl = DataLoader(dv, batch_size=32, shuffle=False)
        vocab_size = ds.vocab_size

        # Independent
        print(f"\n  Training INDEPENDENT ({cfg['label']})...")
        t0 = time.time()
        mi = IndepTransformer(vocab_size, d_model=cfg['d_model'],
                              n_heads=cfg['n_heads'], n_layers=cfg['n_layers'],
                              ffn_dim=cfg['ffn_dim'])
        n_ind = sum(p.numel() for p in mi.parameters())
        print(f"  Params: {n_ind/1e3:.0f}K")
        mi, vl_i = train_model(mi, tl, vl, n_steps=2000)
        t_ind = time.time() - t0

        di = measure_all_dissim(mi, vl)
        print(f"  Val loss: {vl_i:.4f}, Time: {t_ind:.0f}s")
        print(f"  Inter-layer dissim: {di['inter_layer']}")
        print(f"  Inter-head  dissim: {di['inter_head']}")
        del mi; torch.cuda.empty_cache()

        # Shared
        print(f"\n  Training SHARED ({cfg['label']})...")
        t0 = time.time()
        ms = SharedTransformer(vocab_size, d_model=cfg['d_model'],
                               n_heads=cfg['n_heads'], n_layers=cfg['n_layers'],
                               ffn_dim=cfg['ffn_dim'])
        n_sh = sum(p.numel() for p in ms.parameters())
        print(f"  Params: {n_sh/1e3:.0f}K")
        ms, vl_s = train_model(ms, tl, vl, n_steps=2000)
        t_sh = time.time() - t0

        ds_m = measure_all_dissim(ms, vl)
        print(f"  Val loss: {vl_s:.4f}, Time: {t_sh:.0f}s")
        print(f"  Inter-layer dissim: {ds_m['inter_layer']}")
        print(f"  Inter-head  dissim: {ds_m['inter_head']}")
        del ms; torch.cuda.empty_cache()

        # Reduction
        red_layer = (di['inter_layer']['mean'] - ds_m['inter_layer']['mean']) / max(di['inter_layer']['mean'], 1e-6) * 100
        red_head = (di['inter_head']['mean'] - ds_m['inter_head']['mean']) / max(di['inter_head']['mean'], 1e-6) * 100

        all_results[cfg['label']] = {
            "d_model": cfg['d_model'],
            "independent": {
                "n_params": n_ind,
                "val_loss": round(vl_i, 4),
                "inter_layer_dissim": di['inter_layer'],
                "inter_head_dissim": di['inter_head'],
                "train_time_s": round(t_ind, 0),
            },
            "shared": {
                "n_params": n_sh,
                "val_loss": round(vl_s, 4),
                "inter_layer_dissim": ds_m['inter_layer'],
                "inter_head_dissim": ds_m['inter_head'],
                "train_time_s": round(t_sh, 0),
            },
            "reduction_pct": {
                "inter_layer": round(red_layer, 1),
                "inter_head": round(red_head, 1),
            },
        }

        print(f"\n  Reduction (inter-layer): {red_layer:.1f}%")
        print(f"  Reduction (inter-head):  {red_head:.1f}%")

    # Summary table
    print(f"\n{'='*60}")
    print(f"SCALE SWEEP SUMMARY")
    print(f"{'='*60}")
    print(f"  {'Scale':<8s} {'Params(I)':<10s} {'Params(S)':<10s} {'Layer Red.%':<12s} {'Head Red.%':<12s}")
    for cfg_key in ["d128", "d256"]:
        r = all_results[cfg_key]
        print(f"  {cfg_key:<8s} {r['independent']['n_params']/1e3:.0f}K{'':>5s} "
              f"{r['shared']['n_params']/1e3:.0f}K{'':>5s} "
              f"{r['reduction_pct']['inter_layer']:<12.1f} "
              f"{r['reduction_pct']['inter_head']:<12.1f}")

    # Scale invariance check
    reductions_d128 = all_results["d128"]["reduction_pct"]["inter_layer"]
    reductions_d256 = all_results["d256"]["reduction_pct"]["inter_layer"]
    print(f"\n  Layer diversity reduction: d128={reductions_d128:.1f}%, d256={reductions_d256:.1f}%")
    print(f"  Scale effect: Δ = {reductions_d256 - reductions_d128:+.1f}%")

    os.makedirs("/root/work/results", exist_ok=True)
    with open("/root/work/results/m3b_scale_sweep.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print("Saved.")


if __name__ == "__main__":
    main()
