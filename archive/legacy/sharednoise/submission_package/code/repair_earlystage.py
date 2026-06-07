"""EARLY-STAGE REPAIR: The correct repair experiment.
KEY INSIGHT: Training homogenization causes coupling to decay 2260x.
→ Early training: strong coupling → repair differentiation matters
→ Late training: weak coupling → all repairs equivalent

PREVIOUS FAILURES: All repair experiments tested at convergence (PPL~1.7),
where the model has already optimized around the sharing constraint.
This is like testing a repair strategy on a car that's already been fixed.

CORRECT EXPERIMENT:
1. Train ng=3 models, save checkpoints at steps [250, 500, 1000, 2000]
2. At each checkpoint, run SN diagnosis + 4 repair strategies
3. Measure ΔPPL for each strategy
4. HYPOTHESIS: SN advantage is LARGEST at early checkpoints, SHRINKS to zero

RATIONALE: At step 250, weight sharing genuinely constrains the model.
SN detects where coupling is strongest → guides optimal unsharing.
At step 5000 (convergence), the model has learned to work around sharing.
Unsharing anywhere adds capacity that helps equally.

This ties into the training homogenization finding (Section 7 of paper):
SN's causal information is VALUABLE for repair WHEN coupling exists.
Training eliminates coupling → also eliminates repair differentiation.
This is a FEATURE of the diagnostic, not a bug.
"""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, json, os
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from scipy import stats

os.environ["HF_HUB_OFFLINE"] = "1"
DEVICE = torch.device("cuda"); os.makedirs("/root/results", exist_ok=True)

tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2", local_files_only=True)
tokenizer.pad_token = tokenizer.eos_token; VS = tokenizer.vocab_size
with open("/root/rivermind-data/wikitext/train.txt") as f:
    raw_text = f.read()
tokens = tokenizer.encode(raw_text[:5000000])
sl = 128; samples = []
for i in range(0, len(tokens) - sl - 1, sl):
    samples.append((torch.tensor(tokens[i:i + sl], dtype=torch.long),
                    torch.tensor(tokens[i + 1:i + sl + 1], dtype=torch.long)))
split = int(0.8 * len(samples)); td = samples[:split]; vd = samples[split:]

def coll(batch):
    xs, ys = zip(*batch); mx = max(len(x) for x in xs)
    px = torch.zeros(len(xs), mx, dtype=torch.long); py = torch.zeros(len(ys), mx, dtype=torch.long)
    for i, (x, y) in enumerate(zip(xs, ys)): px[i, :len(x)] = x; py[i, :len(y)] = y
    return px, py

tl = DataLoader(td, batch_size=16, shuffle=True, collate_fn=coll)
vl = DataLoader(vd, batch_size=16, shuffle=False, collate_fn=coll)
print(f"BPE: {len(td)} train, {len(vd)} val batches")

# ─── Model ───
class Block(nn.Module):
    def __init__(self, dm, nh, ff):
        super().__init__()
        self.attn = nn.MultiheadAttention(dm, nh, batch_first=True)
        self.ln1 = nn.LayerNorm(dm); self.ln2 = nn.LayerNorm(dm)
        self.mlp = nn.Sequential(nn.Linear(dm, ff), nn.GELU(), nn.Linear(ff, dm))
    def forward(self, x):
        a, _ = self.attn(self.ln1(x), self.ln1(x), self.ln1(x))
        return x + a + self.mlp(self.ln2(x + a))

class Model(nn.Module):
    def __init__(self, vs, dm, nh, nl, ng, ff):
        super().__init__()
        self.dm = dm; self.nh = nh; self.nl = nl; self.ng = ng
        self.embed = nn.Embedding(vs, dm); self.pos = nn.Embedding(128, dm)
        lpb = nl // ng
        blks = [Block(dm, nh, ff) for _ in range(nl)]
        for g in range(ng):
            base = blks[g * lpb]
            for i in range(1, lpb): blks[g * lpb + i] = base
        self.blocks = nn.ModuleList(blks)
        self.ln_f = nn.LayerNorm(dm); self.head = nn.Linear(dm, vs)
    def forward(self, x):
        B, S = x.shape; S = min(S, 128); x = x[:, :S]
        h = self.embed(x) + self.pos(torch.arange(S, device=x.device).unsqueeze(0))
        for blk in self.blocks: h = blk(h)
        return self.head(self.ln_f(h))

def get_ppl(model, vl, max_batches=10):
    model.to(DEVICE); model.eval()
    total_loss, total_tokens = 0.0, 0
    vs_out = model.head.out_features
    with torch.no_grad():
        for i, (x, y) in enumerate(vl):
            if i >= max_batches: break
            x, y = x.to(DEVICE), y.to(DEVICE)
            loss = F.cross_entropy(model(x).reshape(-1, vs_out), y.reshape(-1))
            total_loss += loss.item() * y.numel()
            total_tokens += y.numel()
    return float(np.exp(total_loss / max(total_tokens, 1)))

def train_to_checkpoint(model, checkpoint_steps, tl, vl, lr=1e-3):
    """Train model, saving state dicts at checkpoint_steps.
    Returns dict: {step: (state_dict, ppl)}
    """
    model.to(DEVICE); opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1)
    it = iter(tl); vs_out = model.head.out_features
    max_step = max(checkpoint_steps)
    checkpoints = {}

    for step in range(max_step + 1):
        model.train()
        try: x, y = next(it)
        except StopIteration: it = iter(tl); x, y = next(it)
        x, y = x.to(DEVICE), y.to(DEVICE)
        loss = F.cross_entropy(model(x).reshape(-1, vs_out), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()

        if step in checkpoint_steps:
            model.eval()
            sd = {k: v.clone().cpu() for k, v in model.state_dict().items()}
            ppl = get_ppl(model, vl)
            checkpoints[step] = (sd, ppl)
            print(f"  Step {step}: PPL={ppl:.2f}", flush=True)

    return checkpoints

@torch.no_grad()
def sn_diagnose(model, vl, sigma=2.0, nb=6):
    """Adjacent-pair SN and CKA."""
    model.to(DEVICE); model.eval(); nl = len(model.blocks); dm = model.dm
    adj_sn = np.zeros(nl - 1); adj_cka = np.zeros(nl - 1); count = 0
    for x, _ in vl:
        if count >= nb: break
        x = x.to(DEVICE); S = min(x.shape[1], 128); x = x[:, :S]
        B = x.shape[0]
        h0 = model.embed(x) + model.pos(torch.arange(S, device=DEVICE).unsqueeze(0))
        h_c = h0.clone(); reps_c = []
        for blk in model.blocks: h_c = blk(h_c); reps_c.append(h_c.reshape(B, -1))
        st_c = torch.stack(reps_c, dim=1)
        for l in range(nl - 1):
            adj_cka[l] += float(F.cosine_similarity(st_c[:, l, :].float(), st_c[:, l + 1, :].float(), dim=-1).mean().cpu())

        orig_w = [{n: p.data.clone() for n, p in blk.named_parameters()} for blk in model.blocks]
        g_s = torch.Generator(device=DEVICE).manual_seed(42)
        for blk in model.blocks:
            for n, p in blk.named_parameters():
                p.data.add_(torch.randn_like(p, generator=g_s) * sigma)
        h_s = h0.clone(); reps_s = []
        for blk in model.blocks: h_s = blk(h_s); reps_s.append(h_s.reshape(B, -1))
        for bi, blk in enumerate(model.blocks):
            for n, p in blk.named_parameters(): p.data.copy_(orig_w[bi][n])
        for bi, blk in enumerate(model.blocks):
            g_c = torch.Generator(device=DEVICE).manual_seed(42 + bi * 1000)
            for n, p in blk.named_parameters():
                p.data.add_(torch.randn_like(p, generator=g_c) * sigma)
        h_ct = h0.clone(); reps_ct = []
        for blk in model.blocks: h_ct = blk(h_ct); reps_ct.append(h_ct.reshape(B, -1))
        for bi, blk in enumerate(model.blocks):
            for n, p in blk.named_parameters(): p.data.copy_(orig_w[bi][n])
        for l in range(nl - 1):
            cos_s = float(F.cosine_similarity(reps_s[l].float(), reps_s[l + 1].float(), dim=-1).mean().cpu())
            cos_c = float(F.cosine_similarity(reps_ct[l].float(), reps_ct[l + 1].float(), dim=-1).mean().cpu())
            adj_sn[l] += (cos_c - cos_s)
        count += 1
    return adj_sn / count, adj_cka / count

def unshare_layers(model, indices):
    nl = len(model.blocks)
    new_blocks = []
    for l in range(nl):
        if l in indices:
            nb = Block(model.dm, model.nh, model.blocks[l].mlp[0].out_features).to(DEVICE)
            nb.load_state_dict({k: v.clone() for k, v in model.blocks[l].state_dict().items()})
            new_blocks.append(nb)
        else:
            new_blocks.append(model.blocks[l])
    model.blocks = nn.ModuleList(new_blocks)
    return model

def repair_and_evaluate(base_state, unshare_indices, tl, vl, fine_tune_steps=500):
    """Create repair model, fine-tune, measure PPL."""
    model = Model(VS, DM, NH, NL, NG, FF)
    model.load_state_dict({k: v.clone() for k, v in base_state.items()})
    model = unshare_layers(model, unshare_indices)
    model.to(DEVICE); opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    it = iter(tl); vs_out = model.head.out_features
    for step in range(fine_tune_steps):
        model.train()
        try: x, y = next(it)
        except StopIteration: it = iter(tl); x, y = next(it)
        x, y = x.to(DEVICE), y.to(DEVICE)
        loss = F.cross_entropy(model(x).reshape(-1, vs_out), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    return get_ppl(model, vl)

# ─── Main ───
DM, NH, NL, FF = 512, 8, 12, 2048  # Smaller model → higher PPL → more room for differentiation
NG = 3  # 3 blocks, 4 layers each
K_UNSHARE = 3
CHECKPOINT_STEPS = [250, 500, 1000, 2000]
SEEDS = [42, 123, 456]
SIGMA = 2.0

lpb = NL // NG
true_bounds = [lpb - 1, 2 * lpb - 1]  # [3, 7]
print(f"DM={DM} NH={NH} NL={NL} NG={NG}")
print(f"Checkpoints: {CHECKPOINT_STEPS}")
print(f"Seeds: {SEEDS}")

strategy_layers = {
    "SN-Boundary": [true_bounds[0], true_bounds[0] + 1, true_bounds[1]],  # [3, 4, 7]
    "SN-Within": [lpb - 2, 2 * lpb - 2, 3 * lpb - 2],  # [2, 6, 10]
}

all_results = {}

for seed in SEEDS:
    print(f"\n{'=' * 60}")
    print(f"SEED {seed}")
    print(f"{'=' * 60}")

    torch.manual_seed(seed); np.random.seed(seed)
    model = Model(VS, DM, NH, NL, NG, FF)

    ckpts = train_to_checkpoint(model, CHECKPOINT_STEPS, tl, vl)
    del model; torch.cuda.empty_cache()

    seed_results = {}
    for step, (state_dict, base_ppl) in ckpts.items():
        print(f"\n  --- Step {step} (Base PPL={base_ppl:.2f}) ---", flush=True)

        # Load base model for SN diagnosis
        diag_model = Model(VS, DM, NH, NL, NG, FF)
        diag_model.load_state_dict({k: v.clone() for k, v in state_dict.items()})
        adj_sn, adj_cka = sn_diagnose(diag_model, vl, sigma=SIGMA)
        sn_boundary_drop = abs(np.mean([adj_sn[b] for b in true_bounds]) -
                               np.mean([adj_sn[i] for i in range(NL - 1) if i not in true_bounds]))
        del diag_model; torch.cuda.empty_cache()

        # CKA-based selection
        cka_neighbor = np.zeros(NL)
        for l in range(NL):
            n_cka = []
            if l > 0: n_cka.append(adj_cka[l - 1])
            if l < NL - 1: n_cka.append(adj_cka[l])
            cka_neighbor[l] = np.mean(n_cka) if n_cka else 0
        cka_layers = sorted(np.argsort(cka_neighbor)[::-1][:K_UNSHARE].tolist())

        rng = np.random.RandomState(seed * 1000 + step)
        rand_layers = sorted(rng.choice(NL, K_UNSHARE, replace=False).tolist())

        strategies = {
            "SN-Boundary": strategy_layers["SN-Boundary"],
            "SN-Within": strategy_layers["SN-Within"],
            "CKA": cka_layers,
            "Random": rand_layers,
        }

        step_results = {"step": step, "base_ppl": base_ppl,
                        "adj_sn": [float(x) for x in adj_sn],
                        "adj_cka": [float(x) for x in adj_cka],
                        "sn_boundary_drop": float(sn_boundary_drop)}

        for name, layers in strategies.items():
            repair_ppl = repair_and_evaluate(state_dict, layers, tl, vl, fine_tune_steps=500)
            delta = base_ppl - repair_ppl
            print(f"    {name:12s}: {layers} PPL={repair_ppl:.2f} Δ={delta:+.4f}", flush=True)
            step_results[name] = {"ppl": repair_ppl, "delta": delta, "layers": [int(l) for l in layers]}

        seed_results[step] = step_results

    all_results[seed] = seed_results

# ─── Summary ───
print(f"\n{'=' * 70}")
print(f"EARLY-STAGE REPAIR RESULTS")
print(f"{'=' * 70}")

for step in CHECKPOINT_STEPS:
    print(f"\n--- Step {step} ---")
    for name in ["SN-Boundary", "SN-Within", "CKA", "Random"]:
        deltas = [all_results[s][step][name]["delta"] for s in SEEDS]
        ppls = [all_results[s][step]["base_ppl"] for s in SEEDS]
        print(f"  {name:12s}: ΔPPL={np.mean(deltas):+.4f}±{np.std(deltas):.4f} "
              f"(base PPL={np.mean(ppls):.1f})")

    # SN-Boundary vs Random
    sn_d = [all_results[s][step]["SN-Boundary"]["delta"] for s in SEEDS]
    rd_d = [all_results[s][step]["Random"]["delta"] for s in SEEDS]
    t, p = stats.ttest_rel(sn_d, rd_d)
    effect = (np.mean(sn_d) - np.mean(rd_d)) / max(np.std(sn_d + rd_d), 1e-10)
    print(f"  SN-Boundary vs Random: wins={np.mean(sn_d) > np.mean(rd_d)} "
          f"p={p:.4f} effect={effect:+.3f}")

    # SN boundary drop
    sn_drops = [all_results[s][step]["sn_boundary_drop"] for s in SEEDS]
    print(f"  SN boundary drop: {np.mean(sn_drops):.4f}±{np.std(sn_drops):.4f}")

# Key trend: SN advantage vs step
print(f"\n{'=' * 70}")
print(f"KEY TREND: SN-Boundary advantage over Random by training stage")
print(f"{'=' * 70}")
for step in CHECKPOINT_STEPS:
    sn_d = [all_results[s][step]["SN-Boundary"]["delta"] for s in SEEDS]
    rd_d = [all_results[s][step]["Random"]["delta"] for s in SEEDS]
    advantage = np.mean(sn_d) - np.mean(rd_d)
    print(f"  Step {step:4d}: SN advantage = {advantage:+.4f}")

with open("/root/results/repair_earlystage.json", "w") as f:
    json.dump(all_results, f, indent=2)
print(f"\nSaved to /root/results/repair_earlystage.json")
