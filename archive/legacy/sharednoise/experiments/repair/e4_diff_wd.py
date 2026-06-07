"""E4 DIFFERENTIATED WEIGHT DECAY: Reduce coupling by regularizing shared params.

Key insight: SN coupling ∝ perturbation effect ∝ ||W_shared||.
Higher weight decay on shared parameters (W_k, W_v) → smaller weights →
lower perturbation sensitivity → lower coupling → model learns to rely
more on query-specific projections → potentially BETTER PPL.

This is a TRAINING fix, not architecture change. Costs zero extra compute.
"""
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np, json, os, sys, time
from torch.utils.data import DataLoader, Dataset, TensorDataset
from scipy import stats

DEVICE = torch.device("cuda"); RESULT_DIR = "/root/results"; os.makedirs(RESULT_DIR, exist_ok=True)

DM, NH, NL = 384, 12, 12
GQA_KV = 3  # GQA 4:1
STEPS = 2000; SEEDS = [42, 123, 456, 789, 1024]
BATCH = 16; SEQ = 128; VOCAB = 50257
WD_RATIOS = [1, 2, 5, 10]  # multiplier on shared KV weight decay
BASE_WD = 0.01

print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"DIFFERENTIATED WD: Higher weight decay on shared KV weights")
print(f"GQA {NH}:{GQA_KV} | WD_base={BASE_WD} | WD_kv_ratio ∈ {WD_RATIOS} | {len(SEEDS)} seeds")
sys.stdout.flush()

class WikiTextData(Dataset):
    def __init__(self):
        data = np.load("/root/rivermind-data/wikitext_tokens_gpt2.npy")
        n_total = len(data) // SEQ; n = min(2000, n_total); s = int(n * 0.85)
        self.all = data[:n*SEQ].reshape(-1, SEQ)
        self.t_data = self.all[:s]; self.v_data = self.all[s:]
    def __len__(self): return len(self.t_data)
    def __getitem__(self, i):
        return (torch.tensor(self.t_data[i,:-1], dtype=torch.long),
                torch.tensor(self.t_data[i,1:], dtype=torch.long))

class GQABlock(nn.Module):
    def __init__(self, dm, nh, n_kv):
        super().__init__(); self.dm, self.nh, self.n_kv, self.hd = dm, nh, n_kv, dm//nh
        self.ln1 = nn.LayerNorm(dm); self.ln2 = nn.LayerNorm(dm)
        self.W_q = nn.Linear(dm, nh*self.hd, bias=False)
        self.W_k = nn.Linear(dm, n_kv*self.hd, bias=False)
        self.W_v = nn.Linear(dm, n_kv*self.hd, bias=False)
        self.W_o = nn.Linear(nh*self.hd, dm, bias=False)
        self.mlp = nn.Sequential(nn.Linear(dm, dm*4), nn.GELU(), nn.Linear(dm*4, dm))
    def forward(self, x):
        B, S, D = x.shape; hd = self.hd
        q = self.W_q(self.ln1(x)).view(B, S, self.nh, hd).transpose(1,2)
        k = self.W_k(self.ln1(x)).view(B, S, self.n_kv, hd).transpose(1,2)
        v = self.W_v(self.ln1(x)).view(B, S, self.n_kv, hd).transpose(1,2)
        r = self.nh // self.n_kv
        k = k.repeat_interleave(r, dim=1); v = v.repeat_interleave(r, dim=1)
        o = F.scaled_dot_product_attention(q, k, v).transpose(1,2).reshape(B, S, -1)
        return x + self.W_o(o) + self.mlp(self.ln2(x))

class GQAModel(nn.Module):
    def __init__(self, nh, n_kv, nl=NL):
        super().__init__(); self.dm, self.nh, self.nl = DM, nh, nl
        self.embed = nn.Embedding(VOCAB, DM); self.pos = nn.Embedding(512, DM)
        self.blocks = nn.ModuleList([GQABlock(DM, nh, n_kv) for _ in range(nl)])
        self.ln_f = nn.LayerNorm(DM); self.head = nn.Linear(DM, VOCAB)
    def forward(self, x):
        B, S = x.shape
        h = self.embed(x) + self.pos(torch.arange(S, device=x.device).unsqueeze(0))
        for b in self.blocks: h = b(h)
        return self.head(self.ln_f(h))
    @torch.no_grad()
    def get_hs(self, x):
        B, S = x.shape
        h = self.embed(x) + self.pos(torch.arange(S, device=x.device).unsqueeze(0))
        hs = [h.reshape(B,-1)]
        for b in self.blocks: h = b(h); hs.append(h.reshape(B,-1))
        return torch.stack(hs, dim=1)

@torch.no_grad()
def ppl(model, vx, vy, nb=10):
    model.eval(); t, n = 0, 0
    for i in range(0, min(nb*BATCH, len(vx)-BATCH), BATCH):
        x = vx[i:i+BATCH].to(DEVICE); y = vy[i:i+BATCH].to(DEVICE)
        t += F.cross_entropy(model(x).reshape(-1, model(x).shape[-1]), y.reshape(-1)).item(); n += 1
    return float(np.exp(t/n))

@torch.no_grad()
def measure_sn_gqa(model, x_eval):
    nl = model.nl; coupling = np.zeros(nl)
    for l in range(nl):
        blk = model.blocks[l]; kw_s, vw_s = blk.W_k.weight.data.clone(), blk.W_v.weight.data.clone()
        hc = model.get_hs(x_eval)
        g = torch.Generator(device=DEVICE).manual_seed(l*1000)
        blk.W_k.weight.data.add_(torch.randn_like(kw_s, generator=g)*0.05)
        blk.W_v.weight.data.add_(torch.randn_like(vw_s, generator=g)*0.05)
        hp = model.get_hs(x_eval)
        coupling[l] = float((1-F.cosine_similarity(hc[:,l+1], hp[:,l+1], dim=-1)).mean().cpu())
        blk.W_k.weight.data.copy_(kw_s); blk.W_v.weight.data.copy_(vw_s)
    return coupling

def main():
    ds = WikiTextData()
    all_results = []

    for seed in SEEDS:
        t0 = time.time()
        torch.manual_seed(seed); np.random.seed(seed)
        td = torch.tensor(ds.t_data.reshape(-1), dtype=torch.long).reshape(-1, SEQ)
        vd = torch.tensor(ds.v_data.reshape(-1), dtype=torch.long).reshape(-1, SEQ)
        dl = DataLoader(TensorDataset(td[:,:-1], td[:,1:]), batch_size=BATCH, shuffle=True)
        vx, vy = vd[:,:-1].to(DEVICE), vd[:,1:].to(DEVICE)
        x_eval = next(iter(dl))[0][:8].to(DEVICE)

        print(f"\n{'='*35} SEED {seed} {'='*35}")

        for ratio in WD_RATIOS:
            torch.manual_seed(seed)
            model = GQAModel(NH, GQA_KV).to(DEVICE)
            n_p = sum(p.numel() for p in model.parameters())

            # Differentiated weight decay: higher WD on W_k, W_v
            kv_params = []
            other_params = []
            for name, param in model.named_parameters():
                if 'W_k' in name or 'W_v' in name:
                    kv_params.append(param)
                else:
                    other_params.append(param)

            opt = torch.optim.AdamW([
                {'params': other_params, 'weight_decay': BASE_WD},
                {'params': kv_params, 'weight_decay': BASE_WD * ratio},
            ], lr=3e-4)

            s = 0
            while s < STEPS:
                for x, y in dl:
                    if s >= STEPS: break
                    x, y = x.to(DEVICE), y.to(DEVICE)
                    loss = F.cross_entropy(model(x).reshape(-1, model(x).shape[-1]), y.reshape(-1))
                    opt.zero_grad(); loss.backward(); opt.step(); s += 1

            p = ppl(model, vx, vy)
            sn_vals = measure_sn_gqa(model, x_eval)
            sn_mean = float(np.mean(sn_vals)); sn_max = float(np.max(sn_vals))

            # Also measure W_k, W_v norm
            kv_norm = 0.0
            for blk in model.blocks:
                kv_norm += blk.W_k.weight.data.norm().item()**2
                kv_norm += blk.W_v.weight.data.norm().item()**2
            kv_norm = np.sqrt(kv_norm)

            result = {
                'seed': seed, 'wd_ratio': ratio, 'ppl': p,
                'sn_mean': sn_mean, 'sn_max': sn_max,
                'kv_norm': kv_norm, 'n_params': n_p,
            }
            all_results.append(result)

            print(f"  WD_kv={BASE_WD*ratio:.3f}: PPL={p:.2f} SN_mean={sn_mean:.4f} SN_max={sn_max:.4f} |W_kv|={kv_norm:.1f}")
            sys.stdout.flush()
            del model; torch.cuda.empty_cache()

        print(f"  Time: {(time.time()-t0)/60:.0f}min")

    # Analysis
    for ratio in WD_RATIOS:
        subset = [r for r in all_results if r['wd_ratio'] == ratio]
        avg_ppl = np.mean([r['ppl'] for r in subset])
        avg_sn = np.mean([r['sn_mean'] for r in subset])
        avg_norm = np.mean([r['kv_norm'] for r in subset])
        print(f"  WD_kv={BASE_WD*ratio:.3f}: PPL={avg_ppl:.2f} SN_mean={avg_sn:.4f} |W_kv|={avg_norm:.1f}")

    baseline = [r for r in all_results if r['wd_ratio'] == 1]
    best = min([r for r in WD_RATIOS if r != 1],
               key=lambda r: np.mean([x['ppl'] for x in all_results if x['wd_ratio'] == r]))
    best_subset = [r for r in all_results if r['wd_ratio'] == best]

    bl_ppls = [r['ppl'] for r in baseline]; bl_sn = [r['sn_mean'] for r in baseline]
    bt_ppls = [r['ppl'] for r in best_subset]; bt_sn = [r['sn_mean'] for r in best_subset]

    t_ppl = stats.ttest_rel(bt_ppls, bl_ppls)
    t_sn = stats.ttest_rel(bt_sn, bl_sn)

    summary = {
        'best_wd_ratio': best,
        'baseline_ppl': f"{np.mean(bl_ppls):.3f}+/-{np.std(bl_ppls):.3f}",
        'baseline_sn': f"{np.mean(bl_sn):.4f}+/-{np.std(bl_sn):.4f}",
        f'best_ppl_wd{best}': f"{np.mean(bt_ppls):.3f}+/-{np.std(bt_ppls):.3f}",
        f'best_sn_wd{best}': f"{np.mean(bt_sn):.4f}+/-{np.std(bt_sn):.4f}",
        'ppl_improvement': float(np.mean(bl_ppls) - np.mean(bt_ppls)),
        'ppl_p': float(t_ppl.pvalue),
        'sn_reduction': float(np.mean(bl_sn) - np.mean(bt_sn)),
        'sn_p': float(t_sn.pvalue),
        'works': bool(t_ppl.pvalue < 0.05 and np.mean(bt_ppls) < np.mean(bl_ppls)),
    }
    with open(f"{RESULT_DIR}/e4_diff_wd.json", 'w') as f:
        json.dump({'results': all_results, 'summary': summary}, f, indent=2, default=str)

    print(f"\n{'='*50} DIFFERENTIATED WD {'='*50}")
    print(f"Best WD_kv ratio={best}: PPL={summary[f'best_ppl_wd{best}']} vs {summary['baseline_ppl']}")
    print(f"ΔPPL={summary['ppl_improvement']:+.3f} p={summary['ppl_p']:.4f}")
    print(f"ΔSN={summary['sn_reduction']:+.4f} p={summary['sn_p']:.4f}")
    print(f"Works: {summary['works']}")

if __name__ == '__main__':
    main()
