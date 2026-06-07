"""
M21: Architecture Search — SharedNoise-Guided GQA Group Size Selection
========================================================================
GAP-6 (P2): Prove d_diff can GUIDE architecture decisions.

Experiment: Sweep GQA group sizes, use d_diff to select optimal config.
  - Vary n_kv (number of KV heads) in GQA
  - Measure d_diff for each config
  - Show d_diff rank correlates with downstream task performance rank
"""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, json, os, time
from torch.utils.data import DataLoader, Dataset
from scipy import stats as scipy_stats

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs("/root/results", exist_ok=True)

# ================================================================
# GQA Model
# ================================================================
class GQAAttention(nn.Module):
    def __init__(self, d_model, n_heads, n_kv_heads, max_len=64):
        super().__init__()
        self.d_model = d_model; self.n_heads = n_heads; self.n_kv = n_kv_heads
        self.hd = d_model // n_heads; self.kv_dim = d_model // n_heads
        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, n_kv_heads * self.kv_dim, bias=False)
        self.W_V = nn.Linear(d_model, n_kv_heads * self.kv_dim, bias=False)
        self.W_O = nn.Linear(d_model, d_model, bias=False)
    def forward(self, x):
        B, S, D = x.shape
        Q = self.W_Q(x).view(B, S, self.n_heads, self.hd).transpose(1, 2)  # [B, nh, S, hd]
        K = self.W_K(x).view(B, S, self.n_kv, self.kv_dim).transpose(1, 2)
        V = self.W_V(x).view(B, S, self.n_kv, self.kv_dim).transpose(1, 2)
        if self.n_heads > self.n_kv:
            nr = self.n_heads // self.n_kv
            K = K.repeat_interleave(nr, dim=1); V = V.repeat_interleave(nr, dim=1)
        scale = self.hd ** 0.5
        attn = F.softmax((Q @ K.transpose(-2, -1)) / scale, dim=-1)
        out = (attn @ V).transpose(1, 2).reshape(B, S, D)
        return self.W_O(out)

class GQATransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, n_kv_heads, ffn_dim):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model); self.ln2 = nn.LayerNorm(d_model)
        self.attn = GQAAttention(d_model, n_heads, n_kv_heads)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, ffn_dim), nn.GELU(), nn.Linear(ffn_dim, d_model))
    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))

class GQATransformer(nn.Module):
    def __init__(self, vocab_size=512, d_model=256, n_heads=8, n_kv_heads=8,
                 n_layers=6, ffn_dim=1024, max_len=64):
        super().__init__()
        self.d_model, self.n_heads, self.n_kv, self.n_layers = d_model, n_heads, n_kv_heads, n_layers
        self.hd = d_model // n_heads
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        self.layers = nn.ModuleList([
            GQATransformerBlock(d_model, n_heads, n_kv_heads, ffn_dim)
            for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)
    def forward(self, x):
        B, S = x.shape
        h = self.embed(x) + self.pos(torch.arange(S, device=x.device).unsqueeze(0))
        for layer in self.layers: h = layer(h)
        return self.head(self.ln_f(h))

# ================================================================
# Data
# ================================================================
class TextData(Dataset):
    def __init__(self, n_samples=1000, seq_len=48, vocab_size=512, seed=42):
        self.seq_len = seq_len; self.data = []
        rng = np.random.RandomState(seed)
        for _ in range(n_samples):
            seq = [rng.randint(0, vocab_size)]
            for _ in range(seq_len - 1):
                if rng.random() < 0.7:
                    seq.append((seq[-1] + rng.randint(-3, 4)) % vocab_size)
                else: seq.append(rng.randint(0, vocab_size))
            self.data.append(torch.tensor(seq, dtype=torch.long))
    def __len__(self): return len(self.data)
    def __getitem__(self, idx):
        x = self.data[idx]; return x[:-1], x[1:]

class HardClassify(Dataset):
    """Harder classification: 4-class, subtle pattern differences."""
    def __init__(self, n_samples=500, seq_len=48, vocab_size=512, seed=99):
        rng = np.random.RandomState(seed)
        self.data = []; self.labels = []
        for _ in range(n_samples):
            cls = rng.randint(0, 4)
            if cls == 0:  # ascending
                b = rng.randint(0, vocab_size//4)
                seq = [(b + i) % vocab_size for i in range(seq_len)]
            elif cls == 1:  # descending
                b = rng.randint(seq_len, vocab_size-1)
                seq = [(b - i) % vocab_size for i in range(seq_len)]
            elif cls == 2:  # alternating
                h = rng.randint(vocab_size//2, vocab_size-1)
                l = rng.randint(0, vocab_size//2-1)
                seq = [h if i % 2 == 0 else l for i in range(seq_len)]
            else:  # random
                seq = [rng.randint(0, vocab_size-1) for _ in range(seq_len)]
            self.data.append(torch.tensor(seq, dtype=torch.long))
            self.labels.append(cls)
    def __len__(self): return len(self.data)
    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

VOCAB = 512

def pretrain_gqa(model, tl, vl, n_steps=1500, lr=1e-3):
    model = model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1)
    it = iter(tl); best_val = float("inf"); vs = model.head.out_features
    for step in range(n_steps + 1):
        model.train()
        try: x, y = next(it)
        except StopIteration: it = iter(tl); x, y = next(it)
        x, y = x.to(DEVICE), y.to(DEVICE)
        loss = F.cross_entropy(model(x).reshape(-1, vs), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 300 == 0:
            model.eval(); tl2, tt = 0.0, 0
            with torch.no_grad():
                for xv, yv in vl:
                    xv, yv = xv.to(DEVICE), yv.to(DEVICE)
                    lo = model(xv); tl2 += F.cross_entropy(lo.reshape(-1, vs), yv.reshape(-1)).item() * yv.numel()
                    tt += yv.numel()
            vl2 = tl2 / tt
            if vl2 < best_val: best_val = vl2; best = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best); return model, best_val

@torch.no_grad()
def measure_head_ddiff(model, loader, n_batches=8):
    """Measure head-level d_diff (GQA coupling shows here)."""
    model.eval(); nh = model.n_heads; hd = model.hd; li = -1
    layer = model.layers[li]; attn = layer.attn; ln = layer.ln1
    torch.manual_seed(42); sn = torch.randn(1, hd) * 0.05
    torch.manual_seed(123); cn = torch.randn(nh, hd) * 0.05
    bd, sd, cd = [], [], []
    for i, (x, _) in enumerate(loader):
        if i >= n_batches: break
        x = x.to(DEVICE); B = x.shape[0]
        h = model.embed(x) + model.pos(torch.arange(x.shape[1], device=x.device).unsqueeze(0))
        for l_idx, lyr in enumerate(model.layers):
            if l_idx == len(model.layers) + li:
                hidden = ln(h)
                Q = attn.W_Q(hidden).view(B, -1, nh, hd).transpose(1, 2)
                K = attn.W_K(hidden).view(B, -1, model.n_kv, hd).transpose(1, 2)
                V = attn.W_V(hidden).view(B, -1, model.n_kv, hd).transpose(1, 2)
                if nh > model.n_kv:
                    nr = nh // model.n_kv
                    K = K.repeat_interleave(nr, dim=1); V = V.repeat_interleave(nr, dim=1)
                scale = hd ** 0.5
                hds = (F.softmax((Q @ K.transpose(-2, -1)) / scale, dim=-1) @ V).mean(dim=2).detach()
            h = lyr(h)
        hds = hds.mean(dim=2) if len(hds.shape) > 3 else hds  # [B, nh, hd] or [B, nh]
        if hds.dim() == 2: hds = hds.unsqueeze(-1)  # ensure [B, nh, hd]
        xn = F.normalize(hds.float(), dim=-1); sim = xn @ xn.transpose(-2, -1)
        msk = torch.triu(torch.ones(nh, nh, device=sim.device), diagonal=1)
        npairs = nh * (nh - 1) / 2
        for v in (1.0 - (sim * msk.unsqueeze(0)).sum(dim=(1,2)) / npairs).cpu():
            bd.append(float(v))
        st_s = hds + sn.unsqueeze(0).to(DEVICE).to(hds.dtype)
        xn_s = F.normalize(st_s.float(), dim=-1); sim_s = xn_s @ xn_s.transpose(-2, -1)
        for v in (1.0 - (sim_s * msk.unsqueeze(0)).sum(dim=(1,2)) / npairs).cpu():
            sd.append(float(v))
        st_c = hds + cn.unsqueeze(0).to(DEVICE).to(hds.dtype)
        xn_c = F.normalize(st_c.float(), dim=-1); sim_c = xn_c @ xn_c.transpose(-2, -1)
        for v in (1.0 - (sim_c * msk.unsqueeze(0)).sum(dim=(1,2)) / npairs).cpu():
            cd.append(float(v))
    b_arr = np.array(bd); s_arr = np.array(sd); c_arr = np.array(cd)
    d_diff = float(np.mean((b_arr - s_arr) - (b_arr - c_arr)) /
                   max(np.std((b_arr - s_arr) - (b_arr - c_arr), ddof=1), 1e-10))
    return d_diff

def finetune_classify(model, train_ds, val_ds, n_epochs=15, lr=1e-3, bs=32):
    class Head(nn.Module):
        def __init__(self, backbone, d_model, n_classes=4):
            super().__init__(); self.backbone = backbone
            self.cls = nn.Linear(d_model, n_classes)
        def forward(self, x):
            B, S = x.shape
            h = self.backbone.embed(x) + self.backbone.pos(
                torch.arange(S, device=x.device).unsqueeze(0))
            for lyr in self.backbone.layers: h = lyr(h)
            return self.cls(self.backbone.ln_f(h).mean(dim=1))
    model2 = Head(model, model.d_model).to(DEVICE)
    tl = DataLoader(train_ds, batch_size=bs, shuffle=True)
    vl = DataLoader(val_ds, batch_size=bs)
    opt = torch.optim.AdamW(model2.parameters(), lr=lr)
    best_acc = 0; best_state = None
    for _ in range(n_epochs):
        model2.train()
        for x, y in tl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            loss = F.cross_entropy(model2(x), y)
            opt.zero_grad(); loss.backward(); opt.step()
        model2.eval(); correct, total = 0, 0
        with torch.no_grad():
            for x, y in vl:
                x, y = x.to(DEVICE), y.to(DEVICE)
                correct += (model2(x).argmax(-1) == y).sum().item(); total += y.size(0)
        acc = correct / total
        if acc > best_acc: best_acc = acc; best_state = {k: v.clone() for k, v in model2.state_dict().items()}
    if best_state: model2.load_state_dict(best_state)
    del model2; torch.cuda.empty_cache()
    return round(best_acc, 4)

def main():
    print("=" * 60)
    print("M21: ARCHITECTURE SEARCH via SharedNoise")
    print("=" * 60)
    N_KV_LIST = [1, 2, 4, 8]  # GQA group size sweep
    N_HEADS = 8; N_LAYERS = 6
    N_SEEDS = 3; SEEDS = [42, 123, 456][:N_SEEDS]

    all_runs = []
    for si, seed in enumerate(SEEDS):
        print("\nSEED {}/{}".format(si+1, N_SEEDS))
        torch.manual_seed(seed); np.random.seed(seed)
        pt = TextData(n_samples=1000, seed=seed)
        pv = TextData(n_samples=300, seed=seed+1000)
        ptl = DataLoader(pt, batch_size=32, shuffle=True)
        pvl = DataLoader(pv, batch_size=32, shuffle=False)
        ct = HardClassify(n_samples=400, seed=seed+2000)
        cv = HardClassify(n_samples=150, seed=seed+3000)

        for n_kv in N_KV_LIST:
            t0 = time.time()
            m = GQATransformer(vocab_size=VOCAB, d_model=256, n_heads=N_HEADS,
                n_kv_heads=n_kv, n_layers=N_LAYERS, ffn_dim=1024, max_len=64)
            n_params = sum(p.numel() for p in m.parameters())
            m, ppl = pretrain_gqa(m, ptl, pvl, n_steps=1500)
            dd = measure_head_ddiff(m, pvl)
            acc = finetune_classify(m, ct, cv, n_epochs=15)
            dt = time.time() - t0
            run = {"seed": seed, "n_kv": n_kv, "n_params": n_params,
                   "d_diff": round(dd, 4), "classify_acc": acc,
                   "pretrain_ppl": round(ppl, 4), "time_s": round(dt, 0)}
            all_runs.append(run)
            print("  n_kv={} (gqa_ratio={}:1) dd={:+.3f} acc={:.3f} t={:.0f}s".format(
                n_kv, N_HEADS//n_kv, dd, acc, dt), flush=True)
            del m; torch.cuda.empty_cache()

    # Aggregate
    from collections import defaultdict
    grp = defaultdict(lambda: {"dd": [], "acc": []})
    for r in all_runs:
        grp[r["n_kv"]]["dd"].append(r["d_diff"])
        grp[r["n_kv"]]["acc"].append(r["classify_acc"])

    print("\n" + "=" * 60)
    print("GQA ARCHITECTURE SEARCH RESULTS")
    print("=" * 60)
    print("{:<8s} {:<12s} {:<16s} {:<16s}".format("n_kv", "Ratio", "d_diff", "Accuracy"))
    print("-" * 52)
    for n_kv in sorted(grp.keys()):
        dd_m = np.mean(grp[n_kv]["dd"]); dd_s = np.std(grp[n_kv]["dd"], ddof=1)
        ac_m = np.mean(grp[n_kv]["acc"]); ac_s = np.std(grp[n_kv]["acc"], ddof=1)
        print("{:<8d} {:<12s} {:+.4f} +- {:.4f}   {:.4f} +- {:.4f}".format(
            n_kv, "{}:1".format(N_HEADS//n_kv), dd_m, dd_s, ac_m, ac_s))

    # Correlation: d_diff rank vs accuracy rank
    n_kv_vals = sorted(grp.keys())
    avg_dd = np.array([np.mean(grp[nk]["dd"]) for nk in n_kv_vals])
    avg_acc = np.array([np.mean(grp[nk]["acc"]) for nk in n_kv_vals])

    rho, p = scipy_stats.spearmanr(avg_dd, avg_acc)
    # Exact p for n=4
    from itertools import permutations
    obs = abs(rho); cnt = 0; tot = 0
    for perm in set(permutations(avg_acc)):
        rp, _ = scipy_stats.spearmanr(avg_dd, np.array(perm))
        if abs(rp) >= obs: cnt += 1; tot += 1
    exact_p = cnt / tot

    print("\n  d_diff vs Accuracy: rho = {:.3f}, p = {:.4f}, exact_p = {:.4f}".format(
        rho, p, exact_p))
    if abs(rho) > 0.7 and exact_p < 0.1:
        print("  *** d_diff RANKS GQA configs correctly!")
        best_kv = n_kv_vals[np.argmax(avg_dd)]
        print("  Best by d_diff: n_kv={}; Best by accuracy: n_kv={}".format(
            best_kv, n_kv_vals[np.argmax(avg_acc)]))
    else:
        print("  d_diff not strongly predictive with n={} configs".format(len(n_kv_vals)))

    with open("/root/results/m21_arch_search.json", "w") as f:
        json.dump({"n_seeds": N_SEEDS, "n_kv_list": N_KV_LIST,
                   "n_heads": N_HEADS, "spearman_r": round(float(rho), 4),
                   "exact_p": round(float(exact_p), 4), "runs": all_runs}, f, indent=2)
    print("Saved to /root/results/m21_arch_search.json")
    return all_runs

if __name__ == "__main__":
    main()
