#!/usr/bin/env python3
"""See README.md for usage. Configure paths via environment variables or CLI args."""
"""E3b: Track d_diff and CKA from birth to convergence in GQA vs MHA.

Train GQA (4:1) and MHA (no sharing) from scratch on WikiText.
Track: d_diff (SN coupling), CKA (representational similarity), PPL.
Key prediction: GQA d_diff decays during training; CKA is constant; MHA d_diff≈0.
"""
import os
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np, json, os, sys, time
from torch.utils.data import DataLoader, Dataset, TensorDataset
from scipy import stats

DEVICE = torch.device("cuda"); RESULT_DIR = "/root/results"; os.makedirs(RESULT_DIR, exist_ok=True)

DM, NH, NL = 384, 12, 12
GQA_KV = 3  # GQA 4:1
STEPS = 5000; MEASURE_EVERY = 250
SEEDS = [42, 123, 456]
BATCH = 16; SEQ = 128; VOCAB = 50257

print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"E3b: FROM-SCRATCH TRAINING — GQA(4:1) vs MHA")
print(f"d={DM} nh={NH} nl={NL} | {STEPS} steps | measure every {MEASURE_EVERY} | {len(SEEDS)} seeds")
sys.stdout.flush()

class WikiTextData(Dataset):
    def __init__(self):
        data = np.load(os.environ.get("DATA_DIR", "") + "/wikitext_tokens_gpt2.npy")
        n_total = len(data) // SEQ; n = min(4000, n_total); s = int(n * 0.85)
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

class TransformerModel(nn.Module):
    def __init__(self, n_kv):
        super().__init__(); self.dm, self.nh, self.nl, self.n_kv = DM, NH, NL, n_kv
        self.embed = nn.Embedding(VOCAB, DM); self.pos = nn.Embedding(512, DM)
        self.blocks = nn.ModuleList([GQABlock(DM, NH, n_kv) for _ in range(NL)])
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

def train_step(model, x, y, opt):
    loss = F.cross_entropy(model(x).reshape(-1, model(x).shape[-1]), y.reshape(-1))
    opt.zero_grad(); loss.backward(); opt.step()
    return float(loss)

@torch.no_grad()
def ppl(model, vx, vy, nb=10):
    model.eval(); t, n = 0, 0
    for i in range(0, min(nb*BATCH, len(vx)-BATCH), BATCH):
        x = vx[i:i+BATCH].to(DEVICE); y = vy[i:i+BATCH].to(DEVICE)
        t += F.cross_entropy(model(x).reshape(-1, model(x).shape[-1]), y.reshape(-1)).item(); n += 1
    model.train(); return float(np.exp(t/n))

@torch.no_grad()
def measure_sn_gqa(model, x_eval):
    """Per-layer SN coupling for GQA: perturb KV weights, measure representation effect."""
    nl = model.nl; coupling = np.zeros(nl)
    for l in range(nl):
        blk = model.blocks[l]
        kw_saved = blk.W_k.weight.data.clone(); vw_saved = blk.W_v.weight.data.clone()
        hc = model.get_hs(x_eval)
        g = torch.Generator(device=DEVICE).manual_seed(l*1000)
        blk.W_k.weight.data.add_(torch.randn_like(kw_saved, generator=g) * 0.05)
        blk.W_v.weight.data.add_(torch.randn_like(vw_saved, generator=g) * 0.05)
        hp = model.get_hs(x_eval)
        coupling[l] = float((1 - F.cosine_similarity(hc[:,l+1], hp[:,l+1], dim=-1)).mean().cpu())
        blk.W_k.weight.data.copy_(kw_saved); blk.W_v.weight.data.copy_(vw_saved)
    return coupling

@torch.no_grad()
def measure_cka(model, x_eval):
    """Pairwise adjacent-layer CKA."""
    nl = model.nl
    hs = model.get_hs(x_eval)
    hs_n = F.normalize(hs[:,1:,].float(), dim=-1)  # [B, nl, d]
    # Pairwise adjacent
    cka_vals = np.zeros(nl-1)
    for l in range(nl-1):
        K = hs_n[:,l] @ hs_n[:,l+1].T  # [B, B]
        cka_vals[l] = float((K**2).mean().cpu())
    return cka_vals

def main():
    ds = WikiTextData()
    all_results = {}

    for seed in SEEDS:
        t0 = time.time()
        torch.manual_seed(seed); np.random.seed(seed)
        td = torch.tensor(ds.t_data.reshape(-1), dtype=torch.long).reshape(-1, SEQ)
        vd = torch.tensor(ds.v_data.reshape(-1), dtype=torch.long).reshape(-1, SEQ)
        dl = DataLoader(TensorDataset(td[:,:-1], td[:,1:]), batch_size=BATCH, shuffle=True)
        vx, vy = vd[:,:-1].to(DEVICE), vd[:,1:].to(DEVICE)
        x_eval = next(iter(dl))[0][:8].to(DEVICE)

        print(f"\n{'='*50} SEED {seed} {'='*50}")
        seed_results = {}

        for model_type, n_kv in [('GQA_4to1', GQA_KV), ('MHA', NH)]:
            torch.manual_seed(seed)
            model = TransformerModel(n_kv).to(DEVICE)
            n_params = sum(p.numel() for p in model.parameters())
            opt = torch.optim.AdamW(model.parameters(), lr=3e-4)

            history = {'step': [], 'ppl': [], 'sn_mean': [], 'sn_max': [],
                       'cka_mean': [], 'cka_range': []}
            dl_iter = iter(dl); s = 0

            while s < STEPS:
                try:
                    x, y = next(dl_iter)
                except StopIteration:
                    dl_iter = iter(dl)
                    x, y = next(dl_iter)
                x, y = x.to(DEVICE), y.to(DEVICE)
                loss = train_step(model, x, y, opt); s += 1

                if s == 1 or s % MEASURE_EVERY == 0:
                    model.eval()
                    sn = measure_sn_gqa(model, x_eval)
                    cka = measure_cka(model, x_eval)
                    p = ppl(model, vx, vy)
                    model.train()

                    history['step'].append(s); history['ppl'].append(p)
                    history['sn_mean'].append(float(np.mean(sn)))
                    history['sn_max'].append(float(np.max(sn)))
                    history['cka_mean'].append(float(np.mean(cka)))
                    history['cka_range'].append(float(np.max(cka) - np.min(cka)))

                    desc = "init" if s == 1 else f"step {s}"
                    print(f"  [{model_type}] {desc}: PPL={p:.2f} SN_mean={np.mean(sn):.5f} SN_max={np.max(sn):.5f} CKA_mean={np.mean(cka):.3f} CKA_range={np.max(cka)-np.min(cka):.3f}")
                    sys.stdout.flush()

            seed_results[model_type] = history
            del model; torch.cuda.empty_cache()

        # Key metrics
        gqa_init_sn = seed_results['GQA_4to1']['sn_mean'][0]
        gqa_final_sn = seed_results['GQA_4to1']['sn_mean'][-1]
        mha_init_sn = seed_results['MHA']['sn_mean'][0]
        mha_final_sn = seed_results['MHA']['sn_mean'][-1]
        gqa_sn_decay = gqa_init_sn / max(gqa_final_sn, 1e-10)
        gqa_cka_change = seed_results['GQA_4to1']['cka_mean'][-1] - seed_results['GQA_4to1']['cka_mean'][0]

        print(f"  GQA: SN {gqa_init_sn:.5f}→{gqa_final_sn:.5f} ({gqa_sn_decay:.1f}× decay)")
        print(f"  MHA: SN {mha_init_sn:.5f}→{mha_final_sn:.5f}")
        print(f"  GQA CKA Δ: {gqa_cka_change:+.4f}")
        print(f"  Time: {(time.time()-t0)/60:.0f}min")
        sys.stdout.flush()

        all_results[str(seed)] = seed_results

    # Summary
    gqa_init = [all_results[str(s)]['GQA_4to1']['sn_mean'][0] for s in SEEDS]
    gqa_final = [all_results[str(s)]['GQA_4to1']['sn_mean'][-1] for s in SEEDS]
    mha_init = [all_results[str(s)]['MHA']['sn_mean'][0] for s in SEEDS]
    mha_final = [all_results[str(s)]['MHA']['sn_mean'][-1] for s in SEEDS]
    decay_rates = [i/max(f,1e-10) for i,f in zip(gqa_init, gqa_final)]
    cka_deltas = [all_results[str(s)]['GQA_4to1']['cka_mean'][-1] - all_results[str(s)]['GQA_4to1']['cka_mean'][0] for s in SEEDS]

    summary = {
        'GQA_SN_init': f"{np.mean(gqa_init):.5f}+/-{np.std(gqa_init):.5f}",
        'GQA_SN_final': f"{np.mean(gqa_final):.5f}+/-{np.std(gqa_final):.5f}",
        'MHA_SN_init': f"{np.mean(mha_init):.5f}+/-{np.std(mha_init):.5f}",
        'MHA_SN_final': f"{np.mean(mha_final):.5f}+/-{np.std(mha_final):.5f}",
        'SN_decay_x': f"{np.mean(decay_rates):.1f}+/-{np.std(decay_rates):.1f}",
        'CKA_delta': f"{np.mean(cka_deltas):.4f}+/-{np.std(cka_deltas):.4f}",
        'SN_decay_vs_MHA_p': float(stats.ttest_ind(decay_rates, [1.0]*len(SEEDS)).pvalue),
        'GQA_vs_MHA_final_SN_p': float(stats.ttest_ind(gqa_final, mha_final).pvalue),
    }
    all_results['summary'] = summary

    with open(f"{RESULT_DIR}/e3b_from_scratch.json", 'w') as f:
        json.dump(all_results, f, indent=2, default=str)

    print(f"\n{'='*50} E3b FROM-SCRATCH TRAINING {'='*50}")
    print(f"GQA SN: {summary['GQA_SN_init']} → {summary['GQA_SN_final']}")
    print(f"MHA SN: {summary['MHA_SN_init']} → {summary['MHA_SN_final']}")
    print(f"SN decay: {summary['SN_decay_x']}×")
    print(f"CKA change: {summary['CKA_delta']}")
    print(f"GQA vs MHA final SN: p={summary['GQA_vs_MHA_final_SN_p']:.4f}")

if __name__ == '__main__':
    main()
