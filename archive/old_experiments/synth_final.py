"""Synthetic multi-particle collapse experiments. Robust, no in-place bugs."""
import torch, torch.nn as nn, torch.nn.functional as F, json, os, time, numpy as np

class SynthModel(nn.Module):
    def __init__(self, d, K, mode="NoCT", m=2):
        super().__init__()
        self.d = d
        self.K = K
        self.mode = mode
        self.enc = nn.Linear(1, d)
        self.upd = nn.Sequential(nn.Linear(d, d), nn.GELU())
        self.dec = nn.Linear(d, 1)
        if mode == "CT":
            self.q = nn.Linear(d, d, False)
            self.k = nn.Linear(d, d, False)
            self.v = nn.Linear(d, d, False)
            self.o = nn.Linear(d, d, False)
        elif mode == "BN":
            self.c = nn.Linear(d, m, False)
            self.e = nn.Linear(m, d, False)
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.normal_(mod.weight, 0, 0.02)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)

    def fwd(self, x, T=10):
        K, d = self.K, self.d
        p = self.enc(x).repeat(K, 1)
        for _ in range(T):
            u = p + self.upd(p)
            if self.mode == "CT":
                q = self.q(u); k = self.k(u); v = self.v(u)
                a = F.softmax(q @ k.T / (d ** 0.5), dim=-1)
                u = u + self.o(a @ v)
            elif self.mode == "BN":
                parts = []
                for i in range(K):
                    prev = u[(i-1) % K:(i-1) % K+1]
                    delta = self.e(self.c(prev))
                    parts.append(u[i:i+1] + delta)
                u = torch.cat(parts, dim=0)
            p = F.normalize(u, dim=-1)
        return self.dec(p.mean(0).unsqueeze(0)).squeeze(-1), p

def s_dissim(p):
    K = p.shape[0]
    n = F.normalize(p, dim=-1)
    s = [(n[i] * n[j]).sum().item() for i in range(K) for j in range(i+1, K)]
    return 1.0 - np.mean(s) if s else 0.0

def s_train(d, K, mode, m=2, steps=200, lr=0.008, seeds=None):
    if seeds is None:
        seeds = [42, 123, 456]
    res = []
    for seed in seeds:
        torch.manual_seed(seed)
        X = torch.randn(200, 1) * 2
        Y = X[:, 0] ** 2 + torch.randn(200) * 0.1
        model = SynthModel(d, K, mode=mode, m=m)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        for _ in range(steps):
            tl = 0.0
            for i in range(0, 200, 32):
                xb = X[i:i+32]; yb = Y[i:i+32]
                pred, _ = model.fwd(xb[0:1], 5)
                loss = F.mse_loss(pred, yb[0:1])
                opt.zero_grad(); loss.backward(); opt.step()
                tl += loss.item()
        with torch.no_grad():
            _, p = model.fwd(X[0:1], 5)
            dv = s_dissim(p) if K > 1 else 0.0
        res.append({"seed": seed, "loss": float(tl / 7), "dissim": float(dv)})
    return res

if __name__ == "__main__":
    os.makedirs("/root/rivermind-data/results/multiparticle", exist_ok=True)
    R = {}
    t0 = time.time()

    print("=" * 60)
    print("A1: Mode Comparison (3 seeds each)")
    print("=" * 60)
    for mode, m in [("NoCT", 0), ("CT", 0), ("BN", 2), ("BN", 4)]:
        r = s_train(8, 5, mode=mode, m=max(1, m))
        R[f"s_{mode}_m{m}"] = r
        ls = [x["loss"] for x in r]
        ds = [x["dissim"] for x in r]
        print(f"  {mode}(m={m}): loss={np.mean(ls):.4f}+-{np.std(ls):.4f}  dissim={np.mean(ds):.4f}+-{np.std(ds):.4f}")

    print("\n" + "=" * 60)
    print("A3: Bottleneck U-Curve")
    print("=" * 60)
    for m_val in [0, 1, 2, 3, 4, 6, 8]:
        if m_val == 0:
            r = s_train(8, 5, "NoCT", m=1, seeds=[42])
        else:
            r = s_train(8, 5, "BN", m=m_val, seeds=[42])
        print(f"  m={m_val}: loss={r[0]['loss']:.4f} dissim={r[0]['dissim']:.4f}")

    print("\n" + "=" * 60)
    print("A5: K Scaling")
    print("=" * 60)
    for K_val in [1, 2, 3, 5, 7]:
        for mode_name, mv in [("NoCT", 0), ("CT", 0), ("BN", 3)]:
            r = s_train(12, K_val, mode=mode_name, m=max(1, mv), seeds=[42])
            print(f"  K={K_val} {mode_name}: loss={r[0]['loss']:.4f} dissim={r[0]['dissim']:.4f}")

    el = time.time() - t0
    print(f"\nDone in {el:.0f}s")

    R["elapsed"] = el
    with open("/root/rivermind-data/results/multiparticle/all_results.json", "w") as f:
        json.dump(R, f, indent=2)
    print("Results saved!")
