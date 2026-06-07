"""E4 REPAIR CLOSURE: SN predicts which GQA models benefit from KV expansion.

Key hypothesis (closes diagnosis→outcome loop):
  SN coupling strength → predicts ΔPPL from KV expansion
  High-SN models benefit MORE from expanding KV heads to MHA

Design:
  3 GQA ratios (nh=12, n_kv ∈ {1,2,4}) + MHA control
  Train 2000 steps → measure SN → expand all to MHA → train 300 more → ΔPPL
  SN should rank-correlate with repair benefit
"""
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np, json, os, sys, time, copy
from torch.utils.data import DataLoader, Dataset, TensorDataset
from scipy import stats

DEVICE = torch.device("cuda"); RESULT_DIR = "/root/results"; os.makedirs(RESULT_DIR, exist_ok=True)

DM, NH, NL = 384, 12, 12
GQA_CONFIGS = [(12,1,"12:1"), (12,2,"6:1"), (12,4,"3:1"), (12,12,"MHA")]
TRAIN_STEPS = 2000; REPAIR_STEPS = 300
SEEDS = [42, 123, 456, 789, 1024]
BATCH = 16; SEQ = 128; VOCAB = 50257

print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"REPAIR CLOSURE: SN predicts KV expansion benefit")
print(f"GQA ratios: {[c[2] for c in GQA_CONFIGS]} | {TRAIN_STEPS}+{REPAIR_STEPS} steps | {len(SEEDS)} seeds")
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

def train_steps(model, dl, steps, lr=3e-4):
    model.train(); opt = torch.optim.AdamW(model.parameters(), lr=lr); s = 0
    while s < steps:
        for x, y in dl:
            if s >= steps: break
            x, y = x.to(DEVICE), y.to(DEVICE)
            loss = F.cross_entropy(model(x).reshape(-1, model(x).shape[-1]), y.reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step(); s += 1
    return model

@torch.no_grad()
def ppl(model, vx, vy, nb=10):
    model.eval(); t, n = 0, 0
    for i in range(0, min(nb*BATCH, len(vx)-BATCH), BATCH):
        x = vx[i:i+BATCH].to(DEVICE); y = vy[i:i+BATCH].to(DEVICE)
        t += F.cross_entropy(model(x).reshape(-1, model(x).shape[-1]), y.reshape(-1)).item(); n += 1
    model.train(); return float(np.exp(t/n))

@torch.no_grad()
def measure_sn_gqa(model, x_eval):
    """Per-layer SN coupling: perturb KV weights, measure output change."""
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

def expand_kv_heads(model):
    """Expand all GQA blocks to MHA: replace W_k, W_v with larger versions.
    New K,V weights initialized by repeating existing weights."""
    new_model = GQAModel(model.nh, model.nh, model.nl).to(DEVICE)
    # Copy all non-KV parameters
    new_model.embed.load_state_dict(model.embed.state_dict())
    new_model.pos.load_state_dict(model.pos.state_dict())
    new_model.ln_f.load_state_dict(model.ln_f.state_dict())
    new_model.head.load_state_dict(model.head.state_dict())
    # For each block, expand KV weights
    for l in range(model.nl):
        old_blk = model.blocks[l]; new_blk = new_model.blocks[l]
        hd = DM // NH
        # Copy W_q and W_o and MLP
        new_blk.W_q.load_state_dict(old_blk.W_q.state_dict())
        new_blk.W_o.load_state_dict(old_blk.W_o.state_dict())
        new_blk.mlp.load_state_dict(old_blk.mlp.state_dict())
        new_blk.ln1.load_state_dict(old_blk.ln1.state_dict())
        new_blk.ln2.load_state_dict(old_blk.ln2.state_dict())
        # Expand W_k: old = [n_kv*hd, dm], new = [nh*hd, dm]
        # Repeat each KV head's weights to fill the new query heads
        old_n_kv = old_blk.n_kv
        repeat_factor = NH // old_n_kv
        old_kw = old_blk.W_k.weight.data  # [n_kv*hd, dm]
        old_vw = old_blk.W_v.weight.data
        # Reshape, repeat, flatten
        new_kw = old_kw.reshape(old_n_kv, hd, DM).repeat_interleave(repeat_factor, dim=0).reshape(NH*hd, DM)
        new_vw = old_vw.reshape(old_n_kv, hd, DM).repeat_interleave(repeat_factor, dim=0).reshape(NH*hd, DM)
        new_blk.W_k.weight.data.copy_(new_kw)
        new_blk.W_v.weight.data.copy_(new_vw)
    return new_model

def main():
    ds = WikiTextData()
    all_results = []

    for seed in SEEDS:
        t0 = time.time()
        torch.manual_seed(seed); np.random.seed(seed)
        td = torch.tensor(ds.t_data.reshape(-1), dtype=torch.long).reshape(-1, SEQ)
        vd = torch.tensor(ds.v_data.reshape(-1), dtype=torch.long).reshape(-1, SEQ)
        dl = DataLoader(TensorDataset(td[:,:-1], td[:,1:]), batch_size=BATCH, shuffle=True)
        dl_iter = iter(dl)  # Reusable iterator
        vx, vy = vd[:,:-1].to(DEVICE), vd[:,1:].to(DEVICE)
        x_eval = next(iter(dl))[0][:8].to(DEVICE)

        print(f"\n{'='*35} SEED {seed} {'='*35}")

        for nh, n_kv, label in GQA_CONFIGS:
            torch.manual_seed(seed)
            model = GQAModel(nh, n_kv).to(DEVICE)
            n_pre = sum(p.numel() for p in model.parameters())

            # Phase 1: Train
            model = train_steps(model, dl, TRAIN_STEPS)
            ppl_pre = ppl(model, vx, vy)

            # Measure SN before repair
            sn_vals = measure_sn_gqa(model, x_eval)
            sn_mean = float(np.mean(sn_vals))
            sn_max = float(np.max(sn_vals))

            # Phase 2: Expand KV heads → MHA
            repaired = expand_kv_heads(model)
            n_post = sum(p.numel() for p in repaired.parameters())

            # Phase 3: Continue training
            repaired = train_steps(repaired, dl, REPAIR_STEPS, lr=1e-4)
            ppl_post = ppl(repaired, vx, vy)

            delta_ppl = ppl_pre - ppl_post  # positive = repair improved PPL
            delta_ppl_pct = 100 * delta_ppl / ppl_pre

            result = {
                'seed': seed, 'nh': nh, 'n_kv': n_kv, 'label': label,
                'ppl_pre': ppl_pre, 'ppl_post': ppl_post,
                'delta_ppl': delta_ppl, 'delta_ppl_pct': delta_ppl_pct,
                'sn_mean': sn_mean, 'sn_max': sn_max,
                'n_pre': n_pre, 'n_post': n_post,
            }
            all_results.append(result)

            print(f"  {label}: PPL {ppl_pre:.2f}→{ppl_post:.2f} (Δ={delta_ppl:+.2f}, {delta_ppl_pct:+.1f}%) "
                  f"SN_mean={sn_mean:.4f} SN_max={sn_max:.4f} params {n_pre/1e6:.1f}→{n_post/1e6:.1f}M")
            sys.stdout.flush()

            del model, repaired; torch.cuda.empty_cache()

        print(f"  Time: {(time.time()-t0)/60:.0f}min")

    # ── Analysis: does SN predict repair benefit? ──
    sn_means = np.array([r['sn_mean'] for r in all_results])
    sn_maxs = np.array([r['sn_max'] for r in all_results])
    deltas = np.array([r['delta_ppl'] for r in all_results])
    deltas_pct = np.array([r['delta_ppl_pct'] for r in all_results])

    rho_mean, p_mean = stats.spearmanr(sn_means, deltas)
    rho_max, p_max = stats.spearmanr(sn_maxs, deltas)
    pearson_r, pearson_p = stats.pearsonr(sn_means, deltas)

    # Per-GQA-ratio analysis
    print(f"\n{'='*50} REPAIR CLOSURE {'='*50}")
    for label in ['12:1', '6:1', '3:1', 'MHA']:
        subset = [r for r in all_results if r['label'] == label]
        avg_d = np.mean([r['delta_ppl'] for r in subset])
        avg_sn = np.mean([r['sn_mean'] for r in subset])
        avg_snmax = np.mean([r['sn_max'] for r in subset])
        print(f"  {label}: ΔPPL={avg_d:+.3f} SN_mean={avg_sn:.4f} SN_max={avg_snmax:.4f}")

    summary = {
        'n_samples': len(all_results),
        'spearman_rho': float(rho_mean), 'spearman_p': float(p_mean),
        'pearson_r': float(pearson_r), 'pearson_p': float(pearson_p),
        'sn_max_rho': float(rho_max), 'sn_max_p': float(p_max),
        'sn_predicts_repair': bool(rho_mean > 0.3 and p_mean < 0.05),
    }

    # Per-ratio averages
    for label in ['12:1', '6:1', '3:1', 'MHA']:
        subset = [r for r in all_results if r['label'] == label]
        summary[f'{label}_delta_ppl'] = f"{np.mean([r['delta_ppl'] for r in subset]):.3f}+/-{np.std([r['delta_ppl'] for r in subset]):.3f}"
        summary[f'{label}_sn_mean'] = f"{np.mean([r['sn_mean'] for r in subset]):.4f}+/-{np.std([r['sn_mean'] for r in subset]):.4f}"

    all_results_with_summary = {'results': all_results, 'summary': summary}
    with open(f"{RESULT_DIR}/e4_repair_closure.json", 'w') as f:
        json.dump(all_results_with_summary, f, indent=2, default=str)

    print(f"\nSpearman ρ(SN_mean, ΔPPL) = {rho_mean:.3f} p={p_mean:.4f}")
    print(f"Spearman ρ(SN_max, ΔPPL) = {rho_max:.3f} p={p_max:.4f}")
    print(f"Pearson r = {pearson_r:.3f} p={pearson_p:.4f}")
    print(f"SN predicts repair benefit: {summary['sn_predicts_repair']}")

if __name__ == '__main__':
    main()
