"""E4 EARLY PREDICTION: SN at early training predicts final model quality.

Key hypothesis: SN coupling measured early in training predicts final PPL.
Models with higher early SN → more constrained by sharing → worse final PPL.

This closes the diagnosis→outcome loop WITHOUT requiring architecture change:
SN tells you early whether your architecture is limiting performance.
"""
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np, json, os, sys, time
from torch.utils.data import DataLoader, Dataset, TensorDataset
from scipy import stats

DEVICE = torch.device("cuda"); RESULT_DIR = "/root/results"; os.makedirs(RESULT_DIR, exist_ok=True)

DM, NH, NL = 384, 12, 12
GQA_CONFIGS = [(12,1,"12:1"), (12,2,"6:1"), (12,3,"4:1"), (12,4,"3:1"), (12,6,"2:1"), (12,12,"MHA")]
TRAIN_STEPS = 2000; MEASURE_AT = 100
SEEDS = [42, 123, 456, 789, 1024]
BATCH = 16; SEQ = 128; VOCAB = 50257

print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"EARLY PREDICTION: SN at step {MEASURE_AT} → final PPL at step {TRAIN_STEPS}")
print(f"GQA ratios: {[c[2] for c in GQA_CONFIGS]} | {len(SEEDS)} seeds")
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
    model.train(); return float(np.exp(t/n))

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

        for nh, n_kv, label in GQA_CONFIGS:
            torch.manual_seed(seed)
            model = GQAModel(nh, n_kv).to(DEVICE)
            n_p = sum(p.numel() for p in model.parameters())
            opt = torch.optim.AdamW(model.parameters(), lr=3e-4)

            # Train to MEASURE_AT, then measure SN
            s = 0
            while s < MEASURE_AT:
                for x, y in dl:
                    if s >= MEASURE_AT: break
                    x, y = x.to(DEVICE), y.to(DEVICE)
                    loss = F.cross_entropy(model(x).reshape(-1, model(x).shape[-1]), y.reshape(-1))
                    opt.zero_grad(); loss.backward(); opt.step(); s += 1

            ppl_early = ppl(model, vx, vy)
            sn_vals = measure_sn_gqa(model, x_eval)
            sn_mean = float(np.mean(sn_vals)); sn_max = float(np.max(sn_vals))

            # Continue training to TRAIN_STEPS
            while s < TRAIN_STEPS:
                for x, y in dl:
                    if s >= TRAIN_STEPS: break
                    x, y = x.to(DEVICE), y.to(DEVICE)
                    loss = F.cross_entropy(model(x).reshape(-1, model(x).shape[-1]), y.reshape(-1))
                    opt.zero_grad(); loss.backward(); opt.step(); s += 1

            ppl_final = ppl(model, vx, vy)
            ppl_improvement = ppl_early - ppl_final

            result = {
                'seed': seed, 'nh': nh, 'n_kv': n_kv, 'label': label,
                'ppl_early': ppl_early, 'ppl_final': ppl_final,
                'ppl_improvement': ppl_improvement,
                'sn_mean': sn_mean, 'sn_max': sn_max,
                'n_params': n_p,
            }
            all_results.append(result)

            print(f"  {label}: PPL {ppl_early:.1f}→{ppl_final:.2f} (Δ={ppl_improvement:+.1f}) "
                  f"SN_mean@100={sn_mean:.4f} SN_max@100={sn_max:.4f}")
            sys.stdout.flush()
            del model; torch.cuda.empty_cache()

        print(f"  Time: {(time.time()-t0)/60:.0f}min")

    # ── Analysis ──
    sn_means = np.array([r['sn_mean'] for r in all_results])
    sn_maxs = np.array([r['sn_max'] for r in all_results])
    finals = np.array([r['ppl_final'] for r in all_results])
    improvements = np.array([r['ppl_improvement'] for r in all_results])

    # SN predicts final PPL?
    rho_sn_final, p_sn_final = stats.spearmanr(sn_means, finals)
    rho_max_final, p_max_final = stats.spearmanr(sn_maxs, finals)
    pearson_r, pearson_p = stats.pearsonr(sn_means, finals)

    # Per-ratio averages
    print(f"\n{'='*50} EARLY PREDICTION {'='*50}")
    for label in ['12:1', '6:1', '4:1', '3:1', '2:1', 'MHA']:
        subset = [r for r in all_results if r['label'] == label]
        avg_f = np.mean([r['ppl_final'] for r in subset])
        avg_sn = np.mean([r['sn_mean'] for r in subset])
        avg_snmax = np.mean([r['sn_max'] for r in subset])
        print(f"  {label}: Final PPL={avg_f:.2f} SN_mean@100={avg_sn:.4f} SN_max@100={avg_snmax:.4f}")

    summary = {
        'n_samples': len(all_results),
        'spearman_rho': float(rho_sn_final), 'spearman_p': float(p_sn_final),
        'sn_max_rho': float(rho_max_final), 'sn_max_p': float(p_max_final),
        'pearson_r': float(pearson_r), 'pearson_p': float(pearson_p),
        'sn_predicts_final_ppl': bool(rho_sn_final > 0.3 and p_sn_final < 0.05),
        'sn_max_predicts_final_ppl': bool(rho_max_final > 0.3 and p_max_final < 0.05),
    }

    for label in ['12:1', '6:1', '4:1', '3:1', '2:1', 'MHA']:
        subset = [r for r in all_results if r['label'] == label]
        summary[f'{label}_final_ppl'] = f"{np.mean([r['ppl_final'] for r in subset]):.2f}+/-{np.std([r['ppl_final'] for r in subset]):.2f}"
        summary[f'{label}_sn_mean'] = f"{np.mean([r['sn_mean'] for r in subset]):.4f}+/-{np.std([r['sn_mean'] for r in subset]):.4f}"
        summary[f'{label}_sn_max'] = f"{np.mean([r['sn_max'] for r in subset]):.4f}+/-{np.std([r['sn_max'] for r in subset]):.4f}"

    with open(f"{RESULT_DIR}/e4_early_prediction.json", 'w') as f:
        json.dump({'results': all_results, 'summary': summary}, f, indent=2, default=str)

    print(f"\nSN_mean → Final PPL: Spearman ρ={rho_sn_final:.3f} p={p_sn_final:.4f}")
    print(f"SN_max → Final PPL:  Spearman ρ={rho_max_final:.3f} p={p_max_final:.4f}")
    print(f"SN predicts final PPL: {summary['sn_predicts_final_ppl']} (SN_max: {summary['sn_max_predicts_final_ppl']})")

if __name__ == '__main__':
    main()
