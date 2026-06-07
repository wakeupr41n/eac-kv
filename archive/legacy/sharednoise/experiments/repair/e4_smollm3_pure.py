"""E4: SmolLM3-3B pure repair. Real 2025 model. Freeze all but new KV heads.
GQA 4:1 → expand n_kv 4→8 in SN/CKA/Random top-K layers.
Only new KV head rows are trainable. Measure PPL improvement rate.
"""
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np, json, os, sys, copy, time
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForCausalLM
from scipy import stats

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
DEVICE = torch.device("cuda")
RESULT_DIR = "/root/results"; os.makedirs(RESULT_DIR, exist_ok=True)
MODEL_ID = "HuggingFaceTB/SmolLM3-3B"
DATA_PATH = "/root/rivermind-data/wikitext_tokens_smollm3.npy"
K, SIGMA = 3, 0.05; NEW_N_KV = 8; STEPS = 30
SEEDS = [42, 123, 456, 789, 1024]; SEQ = 256; BATCH = 1

print(f"GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB)")
print(f"Model: {MODEL_ID} | Repair: KV 4→8 in K=3 layers | {STEPS} steps | {len(SEEDS)} seeds")
sys.stdout.flush()

# ── Data ──────────────────────────────────────────────────
print("Loading pre-computed SmolLM3 tokens..."); sys.stdout.flush()
tokens = np.load(DATA_PATH)
n_samples = min(1500, len(tokens) // SEQ)
X_all = torch.tensor(tokens[:n_samples * SEQ].reshape(-1, SEQ), dtype=torch.long)
split = int(n_samples * 0.8)
X_train, X_val = X_all[:split], X_all[split:]
print(f"  {len(X_train)} train + {len(X_val)} val samples"); sys.stdout.flush()

def make_dl(data, bs=BATCH, shuffle=True):
    return DataLoader(TensorDataset(data), batch_size=bs, shuffle=shuffle)

# ── SN on SmolLM3 ─────────────────────────────────────────
@torch.no_grad()
def diagnose(model, dl):
    model.eval(); nl = model.config.num_hidden_layers
    x = next(iter(dl))[0][:2].to(DEVICE)
    coupling = np.zeros(nl)
    for l in range(nl):
        layer = model.model.layers[l]
        kp, vp = layer.self_attn.k_proj, layer.self_attn.v_proj
        ko, vo = kp.weight.data.clone(), vp.weight.data.clone()

        out_c = model(x, output_hidden_states=True)
        hc = out_c.hidden_states[l+1].detach().float()

        g = torch.Generator(device=DEVICE).manual_seed(l * 1000)
        kp.weight.data.add_(torch.randn_like(ko, generator=g) * SIGMA)
        vp.weight.data.add_(torch.randn_like(vo, generator=g) * SIGMA)

        out_p = model(x, output_hidden_states=True)
        hp = out_p.hidden_states[l+1].detach().float()
        coupling[l] = float((1 - F.cosine_similarity(
            hc.reshape(hc.shape[0], -1), hp.reshape(hp.shape[0], -1), dim=-1)).mean().cpu())
        kp.weight.data.copy_(ko); vp.weight.data.copy_(vo)
        if l % 8 == 0: print(f"  L{l}: {coupling[l]:.4f}"); sys.stdout.flush()
    return coupling

# ── Expand KV ─────────────────────────────────────────────
def expand_kv(model, layers):
    cfg = model.config; nh = cfg.num_attention_heads
    old_kv = cfg.num_key_value_heads; hd = cfg.hidden_size // nh
    dm = cfg.hidden_size

    for l in layers:
        attn = model.model.layers[l].self_attn
        nk = nn.Linear(dm, NEW_N_KV * hd, bias=hasattr(attn.k_proj, 'bias') and attn.k_proj.bias is not None,
                       device=DEVICE, dtype=attn.k_proj.weight.dtype)
        nv = nn.Linear(dm, NEW_N_KV * hd, bias=hasattr(attn.v_proj, 'bias') and attn.v_proj.bias is not None,
                       device=DEVICE, dtype=attn.v_proj.weight.dtype)
        ratio = NEW_N_KV // old_kv
        with torch.no_grad():
            for i in range(old_kv):
                ks = attn.k_proj.weight.data[i*hd:(i+1)*hd, :]
                vs = attn.v_proj.weight.data[i*hd:(i+1)*hd, :]
                for r in range(ratio):
                    ni = i * ratio + r
                    nk.weight.data[ni*hd:(ni+1)*hd, :] = ks.clone()
                    nv.weight.data[ni*hd:(ni+1)*hd, :] = vs.clone()
                    if r > 0:
                        nk.weight.data[ni*hd:(ni+1)*hd, :] += torch.randn_like(ks) * 0.01 * ks.std()
                        nv.weight.data[ni*hd:(ni+1)*hd, :] += torch.randn_like(vs) * 0.01 * vs.std()
        attn.k_proj = nk; attn.v_proj = nv
        attn.num_key_value_heads = NEW_N_KV
        attn.num_key_value_groups = nh // NEW_N_KV
    return model

# ── PPL ───────────────────────────────────────────────────
@torch.no_grad()
def ppl(model, dl, nb=8):
    model.eval(); t, n = 0, 0
    for (x,) in dl:
        if n >= nb: break
        x = x.to(DEVICE); t += model(x, labels=x).loss.item(); n += 1
    return float(np.exp(t / n))

# ── Pure Repair: only new KV heads trainable ──────────────
def pure_repair(model, expanded_layers, dl, vl, steps=STEPS):
    """Freeze all params except NEW KV head rows. Train only those."""
    # First, freeze everything
    for p in model.parameters():
        p.requires_grad = False

    # Unfreeze only attention params in expanded layers
    hd = model.config.hidden_size // model.config.num_attention_heads
    for l in expanded_layers:
        attn = model.model.layers[l].self_attn
        attn.k_proj.weight.requires_grad = True
        attn.v_proj.weight.requires_grad = True

    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"  Trainable params: {sum(p.numel() for p in trainable)}"); sys.stdout.flush()
    opt = torch.optim.AdamW(trainable, lr=5e-4)

    ppl_start = ppl(model, vl)
    model.train()
    for step in range(steps):
        for (x,) in dl:
            x = x.to(DEVICE)
            loss = model(x, labels=x).loss
            opt.zero_grad(); loss.backward()

            # Zero gradients for OLD KV rows
            for l in expanded_layers:
                attn = model.model.layers[l].self_attn
                old_kv = model.config.num_key_value_heads  # still 4 in config
                if attn.k_proj.weight.grad is not None:
                    attn.k_proj.weight.grad[:old_kv * hd, :] = 0
                    attn.v_proj.weight.grad[:old_kv * hd, :] = 0

            opt.step()
            break

    ppl_end = ppl(model, vl)
    improvement = ppl_start - ppl_end
    rate = improvement / steps
    return rate, ppl_start, ppl_end

# ── Main ──────────────────────────────────────────────────
def main():
    results = {}
    for seed in SEEDS:
        t0 = time.time()
        torch.manual_seed(seed); np.random.seed(seed)
        dl = make_dl(X_train); vl = make_dl(X_val, shuffle=False)
        print(f"\n{'='*50} SEED {seed} {'='*50}"); sys.stdout.flush()

        # Load fresh model
        print("Loading SmolLM3-3B..."); sys.stdout.flush()
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32).to(DEVICE)
        model.eval()
        bp = ppl(model, vl)
        print(f"  Base PPL: {bp:.1f} | GPU={torch.cuda.memory_allocated()/1e9:.1f}GB"); sys.stdout.flush()

        # SN + CKA
        print("SN diagnosis..."); sys.stdout.flush()
        coupling = diagnose(model, dl)
        nl = model.config.num_hidden_layers
        with torch.no_grad():
            x = next(iter(dl))[0][:2].to(DEVICE)
            out = model(x, output_hidden_states=True)
            hs = torch.stack([h.detach().float().mean(dim=1) for h in out.hidden_states[1:]], dim=1)
            hs_n = F.normalize(hs, dim=-1)
            cka_mat = (hs_n @ hs_n.transpose(1,2)).mean(0).cpu().numpy()
        cka_adj = np.array([cka_mat[i,i+1] for i in range(nl-1)])

        # LOCAL RANK normalization: rank within ±2 window removes propagation artifact
        local_rank = np.zeros(nl)
        window = 3
        for l in range(nl):
            lo, hi = max(0, l-window), min(nl, l+window+1)
            local_rank[l] = (coupling[l] - coupling[lo:hi].mean()) / max(coupling[lo:hi].std(), 1e-8)

        # Exclude first and last 2 layers (propagation-dominated)
        valid_idx = [l for l in range(nl) if 2 <= l <= nl-3]
        sn_scores = local_rank[valid_idx]
        cka_scores = cka_adj[[l for l in valid_idx if l < nl-1]]

        sn_top = [valid_idx[i] for i in np.argsort(sn_scores)[-K:]]
        cka_top = [valid_idx[i] for i in np.argsort(cka_scores)[-K:]]
        rand_top = np.random.RandomState(seed).choice(valid_idx, K, replace=False).tolist()
        print(f"  SN:{sorted(sn_top)} CKA:{sorted(cka_top)} Rand:{sorted(rand_top)}"); sys.stdout.flush()

        # Pure repair for each method
        print("SN repair (new KV heads only)..."); sys.stdout.flush()
        sn_m = copy.deepcopy(model); sn_m = expand_kv(sn_m, sn_top)
        sn_rate, sn_start, sn_end = pure_repair(sn_m, sn_top, dl, vl)
        del sn_m; torch.cuda.empty_cache()

        print("CKA repair..."); sys.stdout.flush()
        ck_m = copy.deepcopy(model); ck_m = expand_kv(ck_m, cka_top)
        ck_rate, ck_start, ck_end = pure_repair(ck_m, cka_top, dl, vl)
        del ck_m; torch.cuda.empty_cache()

        print("Rand repair..."); sys.stdout.flush()
        rd_m = copy.deepcopy(model); rd_m = expand_kv(rd_m, rand_top)
        rd_rate, rd_start, rd_end = pure_repair(rd_m, rand_top, dl, vl)
        del rd_m; torch.cuda.empty_cache()

        del model; torch.cuda.empty_cache()

        r = {'seed':seed, 'base_ppl':bp, 'sn_rate':sn_rate, 'cka_rate':ck_rate, 'rand_rate':rd_rate,
             'sn_layers':sorted(sn_top), 'cka_layers':sorted(cka_top), 'rand_layers':sorted(rand_top)}
        results[str(seed)] = r
        print(f"  SN:{sn_rate:+.4f}/step PPL:{sn_start:.1f}→{sn_end:.1f}")
        print(f"  CKA:{ck_rate:+.4f}/step PPL:{ck_start:.1f}→{ck_end:.1f}")
        print(f"  Rand:{rd_rate:+.4f}/step PPL:{rd_start:.1f}→{rd_end:.1f}")
        print(f"  Time:{(time.time()-t0)/60:.0f}min"); sys.stdout.flush()

    sn_r = [results[str(s)]['sn_rate'] for s in SEEDS]
    ck_r = [results[str(s)]['cka_rate'] for s in SEEDS]
    rd_r = [results[str(s)]['rand_rate'] for s in SEEDS]
    tsr = stats.ttest_rel(sn_r, rd_r); tsc = stats.ttest_rel(sn_r, ck_r)
    d_sr = (np.mean(sn_r) - np.mean(rd_r)) / max(np.std(rd_r, ddof=1), 1e-8)

    summary = {
        'sn_rate': f"{np.mean(sn_r):.4f}+/-{np.std(sn_r):.4f}",
        'cka_rate': f"{np.mean(ck_r):.4f}+/-{np.std(ck_r):.4f}",
        'rand_rate': f"{np.mean(rd_r):.4f}+/-{np.std(rd_r):.4f}",
        'sn_vs_rand_p': float(tsr.pvalue),
        'sn_vs_cka_p': float(tsc.pvalue),
        'cohens_d': float(d_sr),
        'sn_better': bool(np.mean(sn_r) > np.mean(rd_r)),
        'n_seeds': len(SEEDS),
    }
    results['summary'] = summary
    with open(f"{RESULT_DIR}/e4_smollm3_pure.json", 'w') as f:
        json.dump(results, f, indent=2, default=str)

    print(f"\n{'='*50} SmolLM3 PURE REPAIR {'='*50}")
    print(f"PPL improvement/step (new KV heads only, {STEPS} steps):")
    print(f"  SN:   {summary['sn_rate']}")
    print(f"  CKA:  {summary['cka_rate']}")
    print(f"  Rand: {summary['rand_rate']}")
    print(f"  SN vs Rand: p={summary['sn_vs_rand_p']:.4f} d={summary['cohens_d']:.2f}")
    print(f"  SN better: {summary['sn_better']}")

if __name__ == '__main__':
    main()
