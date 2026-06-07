"""
SYNTHETIC VALIDATION v2: Deeper model, harder task.
Tests whether late-layer concentration of intermediate computation
emerges with model depth and task complexity.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from collections import defaultdict
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import json, os

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Device: {device}")


class TinyTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=64, n_layers=4, n_heads=4):
        super().__init__()
        self.n_layers = n_layers
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, 32, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=256,
            dropout=0.1, batch_first=True, activation='gelu'
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers, enable_nested_tensor=False)
        self.out_proj = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        B, L = x.shape
        x_emb = self.embed(x) + self.pos_embed[:, :L, :]
        h = self.encoder(x_emb)
        return self.out_proj(h[:, -1, :])


def make_multi_step_data(n, max_val=20, n_steps=3):
    """Multi-step arithmetic: a + b + c + d + ... = ?"""
    X, Y, intermediates = [], [], []
    for _ in range(n):
        nums = [np.random.randint(1, max_val + 1) for _ in range(n_steps + 1)]
        target = sum(nums)

        # Encode: num, +, num, +, num, +, num, =
        seq = []
        for i, num in enumerate(nums):
            seq.append(num + 2)  # numbers start at 2
            if i < len(nums) - 1:
                seq.append(0)  # 0 = '+'
        seq.append(1)  # 1 = '='
        # Pad to fixed length
        seq = seq + [1] * (16 - len(seq))

        X.append(seq[:16])
        Y.append(target)
        intermediates.append(sum(nums[:-1]))  # All but last = intermediate

    return torch.tensor(X), torch.tensor(Y), torch.tensor(intermediates)


def run_experiment(n_layers=8, d_model=128, n_steps=3, max_val=15, n_epochs=50):
    """Run a complete training + probing experiment."""
    print(f"\n{'='*60}")
    print(f"  Model: {n_layers}L, d={d_model}, Task: {n_steps+1}-number sum")
    print(f"{'='*60}")

    max_answer = (n_steps + 1) * max_val
    vocab_size = max_answer + 5

    train_x, train_y, train_inter = make_multi_step_data(5000, max_val=max_val, n_steps=n_steps)
    test_x, test_y, test_inter = make_multi_step_data(500, max_val=max_val, n_steps=n_steps)

    model = TinyTransformer(vocab_size=vocab_size, d_model=d_model, n_layers=n_layers, n_heads=4).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, n_epochs)
    criterion = nn.CrossEntropyLoss()

    BATCH = 128
    n_batches = len(train_x) // BATCH

    for epoch in range(n_epochs):
        perm = torch.randperm(len(train_x))
        total_loss = 0
        for b in range(n_batches):
            idx = perm[b * BATCH:(b + 1) * BATCH]
            bx, by = train_x[idx].to(device), train_y[idx].to(device)
            logits = model(bx)
            loss = criterion(logits, by)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()

    # Test accuracy
    with torch.no_grad():
        test_logits = model(test_x.to(device))
        test_pred = test_logits.argmax(dim=-1).cpu()
        test_acc = (test_pred == test_y).float().mean().item()

    print(f"  Test accuracy: {test_acc:.3f}")

    # === PROBING ===
    model.eval()
    layer_activations = defaultdict(list)

    def make_hook(layer_idx):
        def hook(module, input, output):
            layer_activations[layer_idx].append(output[:, -1, :].detach().cpu())
        return hook

    hooks = [layer.register_forward_hook(make_hook(i)) for i, layer in enumerate(model.encoder.layers)]

    with torch.no_grad():
        _ = model(test_x.to(device))

    for h in hooks:
        h.remove()

    probe_results = {}
    for layer_idx in sorted(layer_activations.keys()):
        acts = torch.cat(layer_activations[layer_idx], dim=0).numpy()
        targets = test_inter.numpy()

        n_train = int(0.8 * len(acts))
        acts_train, acts_test = acts[:n_train], acts[n_train:]
        tgt_train, tgt_test = targets[:n_train], targets[n_train:]

        probe = LinearRegression()
        probe.fit(acts_train, tgt_train)
        pred = probe.predict(acts_test)
        r2 = r2_score(tgt_test, pred)
        mae = np.mean(np.abs(pred - tgt_test))

        probe_results[layer_idx] = {"r2": r2, "mae": mae}

    # Summarize by region
    def region_r2(lo_frac, hi_frac):
        layers = [l for l in probe_results if lo_frac <= l / n_layers < hi_frac]
        return np.mean([probe_results[l]["r2"] for l in layers]) if layers else 0

    early = region_r2(0, 0.33)
    mid = region_r2(0.33, 0.60)
    late = region_r2(0.60, 0.85)
    final = region_r2(0.85, 1.0)

    # Detailed
    print(f"  {'Layer':<6s} {'Frac':>6s} {'R2':>8s} {'MAE':>8s}")
    for l in sorted(probe_results):
        print(f"  L{l:<5d} {l/n_layers:6.2f} {probe_results[l]['r2']:8.4f} {probe_results[l]['mae']:8.2f}")

    print(f"  Early(0-33%):  R2={early:.4f}")
    print(f"  Mid(33-60%):   R2={mid:.4f}")
    print(f"  Late(60-85%):  R2={late:.4f}")
    print(f"  Final(85-100%):R2={final:.4f}")

    support = "STRONG" if late > max(early, mid) + 0.05 else ("WEAK" if late > max(early, mid) else "NONE")
    print(f"  Late-layer advantage: {support}")

    return {
        "n_layers": n_layers, "d_model": d_model, "n_steps": n_steps,
        "test_acc": float(test_acc),
        "early_r2": float(early), "mid_r2": float(mid),
        "late_r2": float(late), "final_r2": float(final),
        "layer_details": {int(k): {"r2": float(v["r2"]), "mae": float(v["mae"])}
                         for k, v in probe_results.items()},
    }


if __name__ == "__main__":
    print("="*70)
    print("  SYNTHETIC VALIDATION v2: Multi-model sweep")
    print("="*70)

    all_results = []

    # Config 1: 4-layer, simple task
    all_results.append(run_experiment(n_layers=4, d_model=64, n_steps=2, max_val=15, n_epochs=50))

    # Config 2: 8-layer, medium task
    all_results.append(run_experiment(n_layers=8, d_model=128, n_steps=3, max_val=15, n_epochs=60))

    # Config 3: 12-layer, harder task
    all_results.append(run_experiment(n_layers=12, d_model=128, n_steps=3, max_val=15, n_epochs=80))

    # Summary
    print(f"\n{'='*70}")
    print(f"  CROSS-CONFIG SUMMARY")
    print(f"{'='*70}")
    hdr = "  {:>20s} {:>8s} {:>10s} {:>10s} {:>10s} {:>12s}"
    print(hdr.format("Config", "Acc", "Early R2", "Mid R2", "Late R2", "Late>Early?"))
    print(f"  {'-'*70}")
    for r in all_results:
        late_adv = "YES" if r["late_r2"] > r["early_r2"] else "NO"
        cfg = "{}L d={} S={}".format(r["n_layers"], r["d_model"], r["n_steps"])
        print(hdr.format(cfg, "{:.3f}".format(r["test_acc"]),
                         "{:.4f}".format(r["early_r2"]), "{:.4f}".format(r["mid_r2"]),
                         "{:.4f}".format(r["late_r2"]), late_adv))

    with open(os.path.join(os.path.dirname(__file__), "synthetic_validation_v2.json"), "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n  Results saved to synthetic_validation_v2.json")
