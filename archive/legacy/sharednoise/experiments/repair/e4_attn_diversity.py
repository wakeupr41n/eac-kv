"""E4 ATTENTION DIVERSITY: SN-inspired regularizer reduces GQA coupling.

Key insight: SN measures coupling from shared KV heads. High coupling means
query heads in the same KV group produce similar attention → redundant.
We add a differentiable regularizer: penalize LOW attention diversity within KV groups.

Hypothesis: Diversity-regularized GQA → lower SN coupling → better PPL.
This is a TRAINING fix, not an architecture fix.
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
LAMBDAS = [0.0, 0.01, 0.05, 0.1, 0.5]  # diversity weight

print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"ATTENTION DIVERSITY: SN-inspired regularizer for GQA coupling")
print(f"GQA {NH}:{GQA_KV} | {STEPS} steps | λ ∈ {LAMBDAS} | {len(SEEDS)} seeds")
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

class GQABlockDiv(nn.Module):
    """GQA block that exposes per-head attention for diversity regularization."""
    def __init__(self, dm, nh, n_kv):
        super().__init__(); self.dm, self.nh, self.n_kv, self.hd = dm, nh, n_kv, dm//nh
        self.ln1 = nn.LayerNorm(dm); self.ln2 = nn.LayerNorm(dm)
        self.W_q = nn.Linear(dm, nh*self.hd, bias=False)
        self.W_k = nn.Linear(dm, n_kv*self.hd, bias=False)
        self.W_v = nn.Linear(dm, n_kv*self.hd, bias=False)
        self.W_o = nn.Linear(nh*self.hd, dm, bias=False)
        self.mlp = nn.Sequential(nn.Linear(dm, dm*4), nn.GELU(), nn.Linear(dm*4, dm))
    def forward(self, x, return_attn=False):
        B, S, D = x.shape; hd = self.hd
        q = self.W_q(self.ln1(x)).view(B, S, self.nh, hd).transpose(1,2)  # [B,nh,S,hd]
        k = self.W_k(self.ln1(x)).view(B, S, self.n_kv, hd).transpose(1,2)
        v = self.W_v(self.ln1(x)).view(B, S, self.n_kv, hd).transpose(1,2)
        r = self.nh // self.n_kv
        k = k.repeat_interleave(r, dim=1); v = v.repeat_interleave(r, dim=1)
        # Compute attention weights manually for diversity loss
        scale = hd ** -0.5
        attn_weights = F.softmax(q @ k.transpose(-2, -1) * scale, dim=-1)  # [B,nh,S,S]
        o = (attn_weights @ v).transpose(1,2).reshape(B, S, -1)
        out = x + self.W_o(o) + self.mlp(self.ln2(x))
        if return_attn:
            return out, attn_weights
        return out

class GQAModelDiv(nn.Module):
    def __init__(self, nh, n_kv, nl=NL):
        super().__init__(); self.dm, self.nh, self.nl, self.n_kv = DM, nh, nl, n_kv
        self.embed = nn.Embedding(VOCAB, DM); self.pos = nn.Embedding(512, DM)
        self.blocks = nn.ModuleList([GQABlockDiv(DM, nh, n_kv) for _ in range(nl)])
        self.ln_f = nn.LayerNorm(DM); self.head = nn.Linear(DM, VOCAB)
    def forward(self, x, return_attns=False):
        B, S = x.shape
        h = self.embed(x) + self.pos(torch.arange(S, device=x.device).unsqueeze(0))
        attns = []
        for b in self.blocks:
            if return_attns:
                h, a = b(h, return_attn=True); attns.append(a)
            else:
                h = b(h)
        out = self.head(self.ln_f(h))
        if return_attns:
            return out, attns
        return out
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

def attention_diversity_loss(attns, nh, n_kv):
    """Penalize low diversity between query heads within same KV group.
    For each KV group: compute pairwise JS divergence between attention patterns.
    Higher diversity → lower loss."""
    n_groups = n_kv; heads_per_group = nh // n_kv
    div_loss = 0.0; count = 0
    for attn in attns:  # per layer
        B, nh_, S, _ = attn.shape
        for g in range(n_groups):
            h_start = g * heads_per_group
            group_attns = attn[:, h_start:h_start+heads_per_group]  # [B, hpg, S, S]
            # Pairwise KL between attention distributions
            for i in range(heads_per_group):
                for j in range(i+1, heads_per_group):
                    p = group_attns[:, i].reshape(B, S, S)  # [B, S, S]
                    q = group_attns[:, j].reshape(B, S, S)
                    # Jensen-Shannon: (KL(p||m) + KL(q||m)) / 2
                    m = (p + q) / 2
                    kl_pm = (p * (p.log() - m.log())).sum(dim=-1).mean()  # average over query positions
                    kl_qm = (q * (q.log() - m.log())).sum(dim=-1).mean()
                    div_loss += 0.5 * (kl_pm + kl_qm)
                    count += 1
    return div_loss / max(count, 1)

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

        for lam in LAMBDAS:
            torch.manual_seed(seed)
            model = GQAModelDiv(NH, GQA_KV).to(DEVICE)
            n_p = sum(p.numel() for p in model.parameters())
            opt = torch.optim.AdamW(model.parameters(), lr=3e-4)

            s = 0
            while s < STEPS:
                for x, y in dl:
                    if s >= STEPS: break
                    x, y = x.to(DEVICE), y.to(DEVICE)
                    logits, attns = model(x, return_attns=True)
                    lm_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
                    if lam > 0:
                        div_loss = attention_diversity_loss(attns, NH, GQA_KV)
                        loss = lm_loss - lam * div_loss  # NEGATIVE: encourage diversity
                    else:
                        loss = lm_loss
                    opt.zero_grad(); loss.backward(); opt.step(); s += 1

            # Measure
            p = ppl(model, vx, vy)
            sn_vals = measure_sn_gqa(model, x_eval)
            sn_mean = float(np.mean(sn_vals)); sn_max = float(np.max(sn_vals))

            result = {
                'seed': seed, 'lambda': lam, 'ppl': p,
                'sn_mean': sn_mean, 'sn_max': sn_max, 'n_params': n_p,
            }
            all_results.append(result)

            print(f"  λ={lam:.2f}: PPL={p:.2f} SN_mean={sn_mean:.4f} SN_max={sn_max:.4f}")
            sys.stdout.flush()
            del model; torch.cuda.empty_cache()

        print(f"  Time: {(time.time()-t0)/60:.0f}min")

    # Analysis: does λ > 0 reduce SN and improve PPL?
    for lam in LAMBDAS:
        subset = [r for r in all_results if r['lambda'] == lam]
        avg_ppl = np.mean([r['ppl'] for r in subset])
        avg_sn = np.mean([r['sn_mean'] for r in subset])
        avg_snmax = np.mean([r['sn_max'] for r in subset])
        print(f"  λ={lam:.2f}: PPL={avg_ppl:.2f} SN_mean={avg_sn:.4f} SN_max={avg_snmax:.4f}")

    # Best λ vs baseline
    baseline = [r for r in all_results if r['lambda'] == 0.0]
    best_ppl = min(LAMBDAS[1:], key=lambda lam: np.mean([r['ppl'] for r in all_results if r['lambda'] == lam]))
    best_subset = [r for r in all_results if r['lambda'] == best_ppl]
    baseline_ppls = [r['ppl'] for r in baseline]
    best_ppls = [r['ppl'] for r in best_subset]
    baseline_sn = [r['sn_mean'] for r in baseline]
    best_sn = [r['sn_mean'] for r in best_subset]

    t_ppl = stats.ttest_rel(best_ppls, baseline_ppls)
    t_sn = stats.ttest_rel(best_sn, baseline_sn)

    summary = {
        'best_lambda': best_ppl,
        'baseline_ppl': f"{np.mean(baseline_ppls):.3f}+/-{np.std(baseline_ppls):.3f}",
        f'best_ppl_lambda{best_ppl}': f"{np.mean(best_ppls):.3f}+/-{np.std(best_ppls):.3f}",
        'ppl_improvement': float(np.mean(baseline_ppls) - np.mean(best_ppls)),
        'ppl_p_value': float(t_ppl.pvalue),
        'sn_reduction': float(np.mean(baseline_sn) - np.mean(best_sn)),
        'sn_p_value': float(t_sn.pvalue),
        'regularizer_works': bool(t_ppl.pvalue < 0.05 and np.mean(best_ppls) < np.mean(baseline_ppls)),
    }

    with open(f"{RESULT_DIR}/e4_attn_diversity.json", 'w') as f:
        json.dump({'results': all_results, 'summary': summary}, f, indent=2, default=str)

    print(f"\n{'='*50} ATTENTION DIVERSITY {'='*50}")
    print(f"Best λ={best_ppl}: PPL={summary[f'best_ppl_lambda{best_ppl}']} vs baseline={summary['baseline_ppl']}")
    print(f"PPL improvement: {summary['ppl_improvement']:+.3f} (p={summary['ppl_p_value']:.4f})")
    print(f"SN reduction: {summary['sn_reduction']:+.4f} (p={summary['sn_p_value']:.4f})")
    print(f"Regularizer works: {summary['regularizer_works']}")

if __name__ == '__main__':
    main()
