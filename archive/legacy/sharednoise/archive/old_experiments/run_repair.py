"""
REPAIR EXPERIMENT: SharedNoise Finds WHAT to Fix, Then Fixes It
=================================================================
"诊断→定位→修复→验证" 闭环

不是"选更好的架构"(architecture search)，而是：
  1. 已有模型(ALBERT) weight sharing 过度 → PPL差
  2. SharedNoise 逐层测 d_diff → 定位"哪些层耦合最严重"
  3. 只修复 d_diff 最高的层(解耦这些层)
  4. 对比：精准修复 vs 随机修复 vs 全解耦

对标 Auron 2026: Auron 手动分析 scaling wall，我们自动诊断+定位+修复。
"""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, json, os, time
from torch.utils.data import DataLoader, Dataset
from scipy import stats as scipy_stats
from collections import defaultdict

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs("/root/results", exist_ok=True)
print("Device:", DEVICE)

# ================================================================
# Data
# ================================================================
class TextDS(Dataset):
    def __init__(self, n=2000, sl=48, vs=512, seed=42):
        rng = np.random.RandomState(seed); self.data = []
        for _ in range(n):
            s = [rng.randint(0, vs)]
            for _ in range(sl-1):
                s.append((s[-1]+rng.randint(-3,4))%vs if rng.random()<0.7 else rng.randint(0,vs))
            self.data.append(torch.tensor(s, dtype=torch.long))
    def __len__(self): return len(self.data)
    def __getitem__(self, i): x=self.data[i]; return x[:-1], x[1:]

def collate(batch):
    xs, ys = zip(*batch); mx = max(len(x) for x in xs)
    px = torch.zeros(len(xs), mx, dtype=torch.long)
    py = torch.zeros(len(ys), mx, dtype=torch.long)
    for i,(x,y) in enumerate(zip(xs,ys)): px[i,:len(x)]=x; py[i,:len(y)]=y
    return px, py

# ================================================================
# Mixed-Sharing Model: some layers shared, some independent
# ================================================================
class Block(nn.Module):
    def __init__(self, dm, nh, ff):
        super().__init__()
        self.attn = nn.MultiheadAttention(dm, nh, batch_first=True)
        self.ln1 = nn.LayerNorm(dm); self.ln2 = nn.LayerNorm(dm)
        self.mlp = nn.Sequential(nn.Linear(dm, ff), nn.GELU(), nn.Linear(ff, dm))
    def forward(self, x):
        a, _ = self.attn(self.ln1(x), self.ln1(x), self.ln1(x))
        return x + a + self.mlp(self.ln2(x + a))

class RepairableModel(nn.Module):
    """Model where EACH layer can be independently shared or unique.
    Starts with ALL layers sharing (like ALBERT). Layers are repaired individually.
    """
    def __init__(self, vs=512, dm=256, nh=8, nl=12, ff=1024, ml=64,
                 shared_mask=None):
        """
        shared_mask: list of length nl.
          shared_mask[i] = group_id (layers with same group_id share weights)
          None or all-same = full ALBERT (all layers share 1 block)
          all-unique = independent (each layer has own block)
        """
        super().__init__()
        self.dm, self.nh, self.nl, self._ml = dm, nh, nl, ml
        self.embed = nn.Embedding(vs, dm); self.pos = nn.Embedding(ml, dm)

        if shared_mask is None:
            shared_mask = [0] * nl  # all share group 0

        n_unique = len(set(shared_mask))
        self.shared_mask = shared_mask
        self.n_unique = n_unique

        # Create one block per unique group
        self.blocks = nn.ModuleList([Block(dm, nh, ff) for _ in range(n_unique)])
        self.ln_f = nn.LayerNorm(dm); self.head = nn.Linear(dm, vs)

    def forward(self, x):
        B, S = x.shape; S = min(S, self._ml); x = x[:,:S]
        h = self.embed(x) + self.pos(torch.arange(S, device=x.device).unsqueeze(0))
        for i in range(self.nl):
            group = self.shared_mask[i]
            h = self.blocks[group](h)
        return self.head(self.ln_f(h))

# ================================================================
# Per-layer SharedNoise diagnosis
# ================================================================
@torch.no_grad()
def diagnose_per_layer(m, vl, nb=8):
    """Measure d_diff for EACH LAYER by computing pairwise dissim with neighbors.

    Simple approach: for each layer i, measure how its output relates to
    the average of other layers. SharedNoise probes coupling through
    the shared weights.
    Returns: list sorted by |d_diff| descending (most problematic first).
    """
    m.eval(); nl, dm = m.nl, m.dm
    layer_diffs = defaultdict(list)

    for bi, (x, _) in enumerate(vl):
        if bi >= nb: break
        x = x.to(DEVICE); B = x.shape[0]; S = min(x.shape[1], m._ml); x = x[:,:S]
        h = m.embed(x) + m.pos(torch.arange(S, device=x.device).unsqueeze(0))

        # Collect per-layer outputs
        layer_outs = []
        for li in range(nl):
            group = m.shared_mask[li]
            h = m.blocks[group](h)
            layer_outs.append(h.mean(dim=1))  # [B, dm]
        st = torch.stack(layer_outs, dim=1)  # [B, nl, dm]

        # Fresh noise per batch
        sn = torch.randn(1, dm, device=DEVICE).repeat(nl, 1) * 0.05
        cn = torch.randn(nl, dm, device=DEVICE) * 0.05

        # For each layer, compute dissim to mean of other layers
        for li in range(nl):
            rep_i = st[:, li, :]  # [B, dm]
            others_mean = torch.cat([st[:, :li, :], st[:, li+1:, :]], dim=1).mean(dim=1)  # [B, dm]

            # Cosine dissimilarity
            xi = F.normalize(rep_i.float(), dim=-1)
            xo = F.normalize(others_mean.float(), dim=-1)
            base_d = float((1.0 - (xi * xo).sum(dim=-1)).mean().cpu())

            # Shared noise: same noise to li and others_mean
            xi_s = F.normalize(rep_i.float() + sn[li], dim=-1)
            xo_s = F.normalize(others_mean.float() + sn[0], dim=-1)
            shared_d = float((1.0 - (xi_s * xo_s).sum(dim=-1)).mean().cpu())

            # Control noise: different noise
            xi_c = F.normalize(rep_i.float() + cn[li], dim=-1)
            other_noise = cn[(li+1) % nl]  # different noise for others
            xo_c = F.normalize(others_mean.float() + other_noise, dim=-1)
            control_d = float((1.0 - (xi_c * xo_c).sum(dim=-1)).mean().cpu())

            d_diff = (base_d - shared_d) - (base_d - control_d)
            layer_diffs[li].append(d_diff)

    per_layer = []
    for li in range(nl):
        vals = layer_diffs[li]
        per_layer.append({
            "layer": li,
            "group": m.shared_mask[li],
            "d_diff": round(float(np.mean(vals)), 6),
            "d_diff_std": round(float(np.std(vals, ddof=1)), 6) if len(vals) > 1 else 0,
            "n_samples": len(vals),
        })
    per_layer.sort(key=lambda x: abs(x["d_diff"]), reverse=True)
    return per_layer

# ================================================================
# Training
# ================================================================
def train_and_eval(m, tl, vl, steps=800, lr=1e-3):
    m = m.to(DEVICE); opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.1)
    it = iter(tl); best_val = float("inf"); vs = m.head.out_features
    best_st = None
    for step in range(steps+1):
        m.train()
        try: x, y = next(it)
        except StopIteration: it = iter(tl); x, y = next(it)
        x, y = x.to(DEVICE), y.to(DEVICE)
        loss = F.cross_entropy(m(x).reshape(-1, vs), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 200 == 0:
            m.eval(); tl2, tt = 0.0, 0
            with torch.no_grad():
                for xv, yv in vl: xv,yv=xv.to(DEVICE),yv.to(DEVICE)
                lo=m(xv); tl2+=F.cross_entropy(lo.reshape(-1,vs),yv.reshape(-1)).item()*yv.numel(); tt+=yv.numel()
            if tl2/tt < best_val: best_val=tl2/tt; best_st={k:v.clone() for k,v in m.state_dict().items()}
    if best_st: m.load_state_dict(best_st)
    return m, best_val

# ================================================================
# Repair strategies
# ================================================================
def apply_repair(shared_mask, layers_to_fix, nl):
    """Repair: unshare specified layers. Returns new mask with contiguous group IDs."""
    new_mask = list(shared_mask)
    max_group = max(new_mask)
    for li in layers_to_fix:
        max_group += 1
        new_mask[li] = max_group
    # Remap to contiguous IDs
    unique_groups = sorted(set(new_mask))
    remap = {old: new for new, old in enumerate(unique_groups)}
    return [remap[g] for g in new_mask]

def sn_guided_repair(diagnosis, shared_mask, nl, k=2):
    """SharedNoise-guided: fix the k layers with highest |d_diff|."""
    # diagnosis is sorted by |d_diff| desc
    layers_to_fix = [d["layer"] for d in diagnosis[:k]
                     if d["layer"] < nl]
    return apply_repair(shared_mask, layers_to_fix, nl)

def random_repair(shared_mask, nl, k=2):
    """Random: fix k random layers."""
    import random
    layers_to_fix = random.sample(range(nl), min(k, nl))
    return apply_repair(shared_mask, layers_to_fix, nl)

# ================================================================
# Main
# ================================================================
def main():
    print("="*60)
    print("REPAIR EXPERIMENT: Diagnose → Locate → Fix → Verify")
    print("="*60)

    NL, DM, NH, FF = 12, 256, 8, 1024
    N_SEEDS = 3; N_REPAIR_ROUNDS = 3; K_FIX_PER_ROUND = 3

    all_results = []

    for seed in range(N_SEEDS):
        print("\n" + "="*40)
        print("SEED {}/{}".format(seed+1, N_SEEDS))
        print("="*40)
        torch.manual_seed(seed); np.random.seed(seed)

        td = TextDS(n=1500, seed=seed); vd = TextDS(n=400, seed=seed+1000)
        tl = DataLoader(td, batch_size=16, shuffle=True, collate_fn=collate)
        vl = DataLoader(vd, batch_size=16, shuffle=False, collate_fn=collate)

        # === BASELINE: Full ALBERT (all layers share) ===
        print("\n[BASELINE] Full sharing (ALBERT, 1 unique block)")
        base_mask = [0] * NL
        m_base = RepairableModel(vs=512, dm=DM, nh=NH, nl=NL, ff=FF, ml=64, shared_mask=base_mask)
        m_base, ppl_base = train_and_eval(m_base, tl, vl, steps=800)
        n_params_base = sum(p.numel() for p in m_base.parameters())
        print("  PPL={:.3f}, params={:.0f}K".format(ppl_base, n_params_base/1e3))
        del m_base; torch.cuda.empty_cache()

        # === ORACLE: Full independent ===
        print("\n[ORACLE] Full independent ({} unique blocks)".format(NL))
        oracle_mask = list(range(NL))
        m_ora = RepairableModel(vs=512, dm=DM, nh=NH, nl=NL, ff=FF, ml=64, shared_mask=oracle_mask)
        m_ora, ppl_oracle = train_and_eval(m_ora, tl, vl, steps=800)
        n_params_ora = sum(p.numel() for p in m_ora.parameters())
        print("  PPL={:.3f}, params={:.0f}K".format(ppl_oracle, n_params_ora/1e3))
        del m_ora; torch.cuda.empty_cache()

        # === REPAIR: SharedNoise-guided vs Random ===
        for method_name, repair_fn in [
            ("SharedNoise-guided", sn_guided_repair),
            ("Random", random_repair),
        ]:
            print("\n[REPAIR: {}] {}-round repair loop".format(method_name, N_REPAIR_ROUNDS))

            current_mask = [0] * NL
            trajectory = [{"round": 0, "mask": list(current_mask),
                          "n_unique": 1, "ppl": ppl_base}]

            for rnd in range(1, N_REPAIR_ROUNDS + 1):
                # 1. Train model with current mask
                m = RepairableModel(vs=512, dm=DM, nh=NH, nl=NL, ff=FF, ml=64,
                                    shared_mask=current_mask)
                m, ppl = train_and_eval(m, tl, vl, steps=800)
                n_params = sum(p.numel() for p in m.parameters())

                # 2. DIAGNOSE: per-layer d_diff
                diagnosis = diagnose_per_layer(m, vl, nb=8)

                # 3. Print diagnosis
                top3 = diagnosis[:3]
                print("  Round {}: PPL={:.3f} params={:.0f}K | Top3 layers:".format(
                    rnd, ppl, n_params/1e3), end="")
                for d in top3:
                    print(" L{}(dd={:+.4f})".format(d["layer"], d["d_diff"]), end="")
                print()

                # 4. REPAIR
                if method_name == "SharedNoise-guided":
                    layers_to_fix = [d["layer"] for d in diagnosis[:K_FIX_PER_ROUND]]
                    next_mask = apply_repair(current_mask, layers_to_fix, NL)
                else:
                    next_mask = random_repair(current_mask, NL, K_FIX_PER_ROUND)

                trajectory.append({
                    "round": rnd, "mask": list(current_mask),
                    "n_unique": len(set(current_mask)),
                    "ppl": round(ppl, 4),
                    "n_params": n_params,
                    "top3_layers": [(d["layer"], d["d_diff"]) for d in top3],
                    "fixed_layers": layers_to_fix if method_name == "SharedNoise-guided"
                                    else list(set(next_mask) - set(current_mask)),
                })

                current_mask = next_mask
                del m; torch.cuda.empty_cache()

            # Print repair trajectory
            ppls = [t["ppl"] for t in trajectory if "ppl" in t]
            improvement = (ppls[0] - ppls[-1]) / ppls[0] if ppls else 0
            print("  {} trajectory: PPL {:.3f} → {:.3f} ({:.1%} improvement, {} rounds)".format(
                method_name, ppls[0], ppls[-1], improvement, N_REPAIR_ROUNDS))

            all_results.append({
                "seed": seed, "method": method_name,
                "baseline_ppl": ppl_base, "oracle_ppl": ppl_oracle,
                "trajectory": trajectory,
                "final_ppl": ppls[-1] if ppls else None,
                "improvement": round(improvement, 4),
            })

    # ================================================================
    # Aggregate
    # ================================================================
    print("\n" + "="*60)
    print("REPAIR RESULTS ({} seeds)".format(N_SEEDS))
    print("="*60)

    for method in ["SharedNoise-guided", "Random"]:
        method_runs = [r for r in all_results if r["method"] == method]
        improvements = [r["improvement"] for r in method_runs]
        final_ppls = [r["final_ppl"] for r in method_runs]
        oracle_ppls = [r["oracle_ppl"] for r in method_runs]
        ppl_gap = [f / o - 1.0 for f, o in zip(final_ppls, oracle_ppls)]

        print("\n{}:".format(method))
        print("  Avg improvement: {:.1%} ± {:.1%}".format(
            np.mean(improvements), np.std(improvements, ddof=1)))
        print("  Final PPL: {:.3f} ± {:.3f}".format(
            np.mean(final_ppls), np.std(final_ppls, ddof=1)))
        print("  Gap to oracle: {:.1%} ± {:.1%}".format(
            np.mean(ppl_gap), np.std(ppl_gap, ddof=1)))

    # Statistical test: does SN-guided beat random?
    sn_imps = [r["improvement"] for r in all_results if r["method"] == "SharedNoise-guided"]
    rd_imps = [r["improvement"] for r in all_results if r["method"] == "Random"]
    if len(sn_imps) >= 2 and len(rd_imps) >= 2:
        t_stat, p_val = scipy_stats.ttest_ind(sn_imps, rd_imps, equal_var=False)
        d = (np.mean(sn_imps) - np.mean(rd_imps)) / max(
            np.sqrt((np.var(sn_imps, ddof=1) + np.var(rd_imps, ddof=1)) / 2), 1e-10)
        print("\n  SN-guided vs Random: d={:.2f}, p={:.4f}".format(d, p_val))
        if p_val < 0.05:
            print("  *** SharedNoise-guided repair SIGNIFICANTLY better than random!")
        else:
            print("  (trend, need more seeds)")

    with open("/root/results/run_repair.json", "w") as f:
        json.dump({"n_seeds": N_SEEDS, "n_rounds": N_REPAIR_ROUNDS,
                   "k_fix_per_round": K_FIX_PER_ROUND,
                   "runs": all_results}, f, indent=2)
    print("\nSaved. DONE")

if __name__ == "__main__":
    main()
