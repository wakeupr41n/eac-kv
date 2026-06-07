"""E4: SmolLM3-3B KV expansion repair. Pre-computed data, no tokenizer blocking.
GQA 4:1→expand n_kv in SN/CKA/Random top-K layers. Fine-tune on WikiText.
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
K, SIGMA = 3, 0.05; NEW_N_KV = 8; STEPS = 200
SEEDS = [42, 123, 456]; SEQ = 128; BATCH = 2
DATA_PATH = "/root/rivermind-data/wikitext_tokens_smollm3.npy"

print(f"GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB)")
print(f"Model: {MODEL_ID} | Repair: KV 4→8 in K={K} layers | Fine-tune {STEPS} steps")
sys.stdout.flush()

# ── Load pre-computed data ────────────────────────────────
print("Loading pre-computed data..."); sys.stdout.flush()
tokens = np.load(DATA_PATH)
n_samples = len(tokens) // SEQ
X = torch.tensor(tokens[:n_samples * SEQ].reshape(-1, SEQ), dtype=torch.long)
print(f"  {n_samples} samples x{SEQ}")
sys.stdout.flush()

# Create DataLoader that resets per seed
def make_dl(seed):
    rng = torch.Generator().manual_seed(seed)
    # HF model handles label shift internally: model(x, labels=x)
    return DataLoader(TensorDataset(X), batch_size=BATCH, shuffle=True, generator=rng)

# ── Per-layer SN ──────────────────────────────────────────
@torch.no_grad()
def diagnose(model, dl):
    model.eval(); nl = model.config.num_hidden_layers
    x = next(iter(dl))[0][:2].to(DEVICE)
    coupling = np.zeros(nl)
    for l in range(nl):
        layer = model.model.layers[l]
        kp = layer.self_attn.k_proj; vp = layer.self_attn.v_proj
        ko = kp.weight.data.clone(); vo = vp.weight.data.clone()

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

        if l % 8 == 0: print(f"  l{l}: {coupling[l]:.4f}"); sys.stdout.flush()
    return coupling

# ── Expand KV ─────────────────────────────────────────────
def expand(model, layers):
    cfg = model.config; nh = cfg.num_attention_heads
    old_kv = cfg.num_key_value_heads; hd = cfg.hidden_size // nh

    for l in layers:
        attn = model.model.layers[l].self_attn
        dm = cfg.hidden_size
        nk = nn.Linear(dm, NEW_N_KV * hd, bias=hasattr(attn.k_proj, 'bias') and attn.k_proj.bias is not None, device=DEVICE, dtype=attn.k_proj.weight.dtype)
        nv = nn.Linear(dm, NEW_N_KV * hd, bias=hasattr(attn.v_proj, 'bias') and attn.v_proj.bias is not None, device=DEVICE, dtype=attn.v_proj.weight.dtype)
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
            if hasattr(attn.k_proj, 'bias') and attn.k_proj.bias is not None:
                for i in range(old_kv):
                    for r in range(ratio):
                        ni = i * ratio + r
                        nk.bias.data[ni*hd:(ni+1)*hd] = attn.k_proj.bias.data[i*hd:(i+1)*hd]
                        nv.bias.data[ni*hd:(ni+1)*hd] = attn.v_proj.bias.data[i*hd:(i+1)*hd]

        attn.k_proj = nk; attn.v_proj = nv
        attn.num_key_value_heads = NEW_N_KV
        attn.num_key_value_groups = nh // NEW_N_KV
    return model

# ── PPL ───────────────────────────────────────────────────
@torch.no_grad()
def ppl(model, dl, nb=10):
    model.eval(); t, n = 0, 0
    for (x,) in dl:
        if n >= nb: break
        x = x.to(DEVICE)
        t += model(x, labels=x).loss.item(); n += 1
    return float(np.exp(t / n))

# ── Fine-tune ─────────────────────────────────────────────
def ft(model, dl, steps, lr=1e-5):
    model.train()
    for n, p in model.named_parameters():
        p.requires_grad = 'self_attn' in n
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    s = 0
    while s < steps:
        for (x,) in dl:
            if s >= steps: break
            x = x.to(DEVICE)
            loss = model(x, labels=x).loss
            opt.zero_grad(); loss.backward(); opt.step(); s += 1
            if s % 100 == 0: print(f"  step{s} loss={loss.item():.3f}"); sys.stdout.flush()
    return model

# ── Main ──────────────────────────────────────────────────
def main():
    results = {}
    for seed in SEEDS:
        t0 = time.time()
        torch.manual_seed(seed); np.random.seed(seed)
        dl = make_dl(seed)
        print(f"\n{'='*50} SEED {seed} {'='*50}"); sys.stdout.flush()

        print("Loading SmolLM3-3B..."); sys.stdout.flush()
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32).to(DEVICE)
        model.eval()
        n = sum(p.numel() for p in model.parameters()) / 1e9
        print(f"  {n:.1f}B params, GPU={torch.cuda.memory_allocated()/1e9:.1f}GB"); sys.stdout.flush()

        bp = ppl(model, dl)
        print(f"  Base PPL: {bp:.1f}"); sys.stdout.flush()

        print("SN diagnosis..."); sys.stdout.flush()
        coupling = diagnose(model, dl)
        nl = model.config.num_hidden_layers

        with torch.no_grad():
            x = next(iter(dl))[0][:2].to(DEVICE)
            out = model(x, output_hidden_states=True)
            hs = []
            for h in out.hidden_states[1:]:
                hp = h.detach().float().reshape(h.shape[0], -1)
                hs.append(hp)
            hs = torch.stack(hs, dim=1)
            hs_n = F.normalize(hs, dim=-1)
            cka = (hs_n @ hs_n.transpose(1,2)).mean(0).cpu().numpy()
        cka_adj = np.array([cka[i,i+1] for i in range(nl-1)])

        sn_t = np.argsort(coupling)[-K:].tolist()
        ck_t = np.argsort(cka_adj)[-K:].tolist()
        rd_t = np.random.RandomState(seed).choice(nl, K, replace=False).tolist()
        print(f"  SN:{sorted(sn_t)} CKA:{sorted(ck_t)} Rand:{sorted(rd_t)}"); sys.stdout.flush()

        # Base fine-tune
        bm = copy.deepcopy(model); bm = ft(bm, dl, STEPS); bp2 = ppl(bm, dl)
        del bm; torch.cuda.empty_cache()

        # SN
        sm = copy.deepcopy(model); sm = expand(sm, sn_t); sm = ft(sm, dl, STEPS)
        sp = ppl(sm, dl); del sm; torch.cuda.empty_cache()

        # CKA
        cm = copy.deepcopy(model); cm = expand(cm, ck_t); cm = ft(cm, dl, STEPS)
        cp = ppl(cm, dl); del cm; torch.cuda.empty_cache()

        # Random
        rm = copy.deepcopy(model); rm = expand(rm, rd_t); rm = ft(rm, dl, STEPS)
        rp = ppl(rm, dl); del rm; torch.cuda.empty_cache()

        del model; torch.cuda.empty_cache()

        r = {'s':seed,'bp':bp2,'sp':sp,'cp':cp,'rp':rp,
             'sd':bp2-sp,'cd':bp2-cp,'rd':bp2-rp,
             'sl':sorted(sn_t),'cl':sorted(ck_t),'rl':sorted(rd_t)}
        results[str(seed)] = r
        print(f"  Base:{bp2:.1f} SN:{sp:.1f}(Δ{r['sd']:+.1f}) CKA:{cp:.1f}(Δ{r['cd']:+.1f}) Rand:{rp:.1f}(Δ{r['rd']:+.1f})")
        print(f"  {(time.time()-t0)/60:.0f}min"); sys.stdout.flush()

    sd=[results[str(s)]['sd'] for s in SEEDS]
    cd=[results[str(s)]['cd'] for s in SEEDS]
    rd=[results[str(s)]['rd'] for s in SEEDS]
    tsr=stats.ttest_rel(sd,rd); tsc=stats.ttest_rel(sd,cd)
    s={'sn':f"{np.mean(sd):.3f}+/-{np.std(sd):.3f}",
       'cka':f"{np.mean(cd):.3f}+/-{np.std(cd):.3f}",
       'rand':f"{np.mean(rd):.3f}+/-{np.std(rd):.3f}",
       'sn_vs_rand_p':float(tsr.pvalue),'sn_vs_cka_p':float(tsc.pvalue),
       'sn_better':bool(np.mean(sd)>np.mean(rd))}
    results['summary']=s
    with open(f"{RESULT_DIR}/e4_smollm3_repair.json",'w') as f: json.dump(results,f,indent=2,default=str)
    print(f"\n{'='*50} SUMMARY {'='*50}")
    print(f"SN:{s['sn']} CKA:{s['cka']} Rand:{s['rand']}")
    print(f"SN vs Rand: p={s['sn_vs_rand_p']:.4f} | SN better: {s['sn_better']}")

if __name__=='__main__': main()
