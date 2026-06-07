"""FINAL V2: Layer-Sharing with WEIGHT-LEVEL Perturbation.
Lesson from GQA experiments: noise must be at the PARAMETER level, not hidden-state level.
For layer sharing, the causal mechanism is:
- Block 0 processes layers 0,1,2,3 when ng=3 and nl=12
- Perturb block 0's WEIGHTS → all 4 layers receive the SAME perturbation
- Within-block layer responses should be more SIMILAR under shared weight noise
- Across-block layer responses should be DIFFERENT (different blocks, different noise)

This directly tests: can d_diff detect which layers share the same block?
"""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, json, os
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer
from scipy import stats

os.environ["HF_HUB_OFFLINE"] = "1"
DEVICE = "cuda"; os.makedirs("/root/results", exist_ok=True)

tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2", local_files_only=True)
tokenizer.pad_token = tokenizer.eos_token
VS = tokenizer.vocab_size

with open("/root/rivermind-data/wikitext/train.txt") as f:
    raw_text = f.read()
tokens = tokenizer.encode(raw_text[:500000])
sl = 128; samples = []
for i in range(0, len(tokens) - sl - 1, sl):
    samples.append((torch.tensor(tokens[i:i + sl], dtype=torch.long),
                    torch.tensor(tokens[i + 1:i + sl + 1], dtype=torch.long)))
    if len(samples) >= 1000: break
split = int(0.8 * len(samples))
train_data = samples[:split]; val_data = samples[split:]


def coll(batch):
    xs, ys = zip(*batch); mx = max(len(x) for x in xs)
    px = torch.zeros(len(xs), mx, dtype=torch.long); py = torch.zeros(len(ys), mx, dtype=torch.long)
    for i, (x, y) in enumerate(zip(xs, ys)): px[i, :len(x)] = x; py[i, :len(y)] = y
    return px, py


tl = DataLoader(train_data, batch_size=8, shuffle=True, collate_fn=coll)
vl = DataLoader(val_data, batch_size=8, shuffle=False, collate_fn=coll)


class Block(nn.Module):
    def __init__(self, dm, nh, ff):
        super().__init__()
        self.attn = nn.MultiheadAttention(dm, nh, batch_first=True)
        self.ln1 = nn.LayerNorm(dm); self.ln2 = nn.LayerNorm(dm)
        self.mlp = nn.Sequential(nn.Linear(dm, ff), nn.GELU(), nn.Linear(ff, dm))

    def forward(self, x):
        a, _ = self.attn(self.ln1(x), self.ln1(x), self.ln1(x))
        return x + a + self.mlp(self.ln2(x + a))


class LayerSharedModel(nn.Module):
    def __init__(self, vs, dm, nh, nl, ng, ff):
        super().__init__()
        self.dm = dm; self.nh = nh; self.nl = nl; self.ng = ng
        self.embed = nn.Embedding(vs, dm); self.pos = nn.Embedding(128, dm)
        self.blocks = nn.ModuleList([Block(dm, nh, ff) for _ in range(ng)])
        self.ln_f = nn.LayerNorm(dm); self.head = nn.Linear(dm, vs)

    def forward(self, x):
        B, S = x.shape; S = min(S, 128); x = x[:, :S]
        h = self.embed(x) + self.pos(torch.arange(S, device=x.device).unsqueeze(0))
        for g in range(self.ng):
            for _ in range(self.nl // self.ng):
                h = self.blocks[g](h)
        return self.head(self.ln_f(h))

    @torch.no_grad()
    def get_layer_reps_with_block_noise(self, x, noise_type="clean", sigma=1.0, noise_seed=42):
        """Get layer reps with weight-level noise on blocks.
        noise_type: "clean" (no noise), "shared" (same noise to all blocks),
                     "control" (different noise per block)
        """
        B, S = x.shape; S = min(S, 128); x = x[:, :S]
        h = self.embed(x) + self.pos(torch.arange(S, device=x.device).unsqueeze(0))

        # Save original block weights
        orig_weights = []
        for blk in self.blocks:
            blk_weights = {}
            for name, param in blk.named_parameters():
                blk_weights[name] = param.data.clone()
            orig_weights.append(blk_weights)

        # Generate and apply noise
        g = torch.Generator(device=DEVICE)
        g.manual_seed(noise_seed)

        for bi, blk in enumerate(self.blocks):
            for name, param in blk.named_parameters():
                if noise_type == "shared":
                    # Same noise to ALL blocks (shared perturbation)
                    g.manual_seed(noise_seed)  # Reset seed for identical noise
                    noise = torch.randn_like(param.data, generator=g) * sigma
                elif noise_type == "control":
                    # Different noise per block (independent perturbation)
                    g.manual_seed(noise_seed + bi * 1000)  # Different per block
                    noise = torch.randn_like(param.data, generator=g) * sigma
                else:
                    noise = torch.zeros_like(param.data)
                param.data.add_(noise)

        # Forward with perturbed weights
        reps = []
        for g_idx in range(self.ng):
            for _ in range(self.nl // self.ng):
                h = self.blocks[g_idx](h)
                reps.append(h.mean(dim=1))

        # Restore original weights
        for bi, blk in enumerate(self.blocks):
            for name, param in blk.named_parameters():
                param.data.copy_(orig_weights[bi][name])

        return torch.stack(reps, dim=1)  # (B, nl, dm)


def train_model(m, tl, vl, steps=5000, lr=1e-3):
    m = m.cuda(); opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.1)
    it = iter(tl); best_v = float("inf"); bs = None; vs_out = m.head.out_features
    for step in range(steps + 1):
        m.train()
        try: x, y = next(it)
        except StopIteration: it = iter(tl); x, y = next(it)
        x, y = x.cuda(), y.cuda()
        loss = F.cross_entropy(m(x).reshape(-1, vs_out), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 1000 == 0 and step > 0:
            m.eval(); tl2, tt = 0.0, 0
            with torch.no_grad():
                for xv, yv in vl: xv, yv = xv.cuda(), yv.cuda()
                lo = m(xv); tl2 += F.cross_entropy(lo.reshape(-1, vs_out), yv.reshape(-1)).item() * yv.numel()
                tt += yv.numel()
            if tl2 / tt < best_v: best_v = tl2 / tt; bs = {k: v.clone() for k, v in m.state_dict().items()}
    if bs: m.load_state_dict(bs)
    return m, best_v


@torch.no_grad()
def compute_weight_level_dd(model, vl, nl, ng, sigma=1.0):
    """d_diff with WEIGHT-LEVEL noise. Key metric."""
    model.eval(); dm = model.dm; lpb = nl // ng

    block_of_layer = [l // lpb for l in range(nl)]
    same_block = np.zeros((nl, nl), dtype=bool)
    for l1 in range(nl):
        for l2 in range(nl):
            same_block[l1, l2] = (block_of_layer[l1] == block_of_layer[l2])

    within_dd_vals = []; across_dd_vals = []
    within_cka_vals = []; across_cka_vals = []

    for i, (x, _) in enumerate(vl):
        if i >= 8: break
        x = x.cuda()

        reps_clean = model.get_layer_reps_with_block_noise(x, "clean", sigma)
        reps_shared = model.get_layer_reps_with_block_noise(x, "shared", sigma)
        reps_control = model.get_layer_reps_with_block_noise(x, "control", sigma)

        # Cosine similarity matrices: (B, nl, nl)
        def cos_matrix(r):
            xn = F.normalize(r.float(), dim=-1)
            return xn @ xn.transpose(-2, -1)

        cos_clean = cos_matrix(reps_clean)
        cos_shared = cos_matrix(reps_shared)
        cos_control = cos_matrix(reps_control)

        for l1 in range(nl):
            for l2 in range(l1 + 1, nl):
                # d_diff for pair (l1,l2)
                dd_val = float((cos_control[:, l1, l2] - cos_shared[:, l1, l2]).mean().cpu())
                cka_val = float(cos_clean[:, l1, l2].mean().cpu())
                if same_block[l1, l2]:
                    within_dd_vals.append(dd_val)
                    within_cka_vals.append(cka_val)
                else:
                    across_dd_vals.append(dd_val)
                    across_cka_vals.append(cka_val)

    within_dd = np.array(within_dd_vals); across_dd = np.array(across_dd_vals)
    within_cka = np.array(within_cka_vals); across_cka = np.array(across_cka_vals)

    return {"within_dd": within_dd, "across_dd": across_dd,
            "within_cka": within_cka, "across_cka": across_cka}


# === MAIN ===
DM, NH, NL, FF = 768, 12, 12, 3072
SEEDS = [42, 123, 456]
SHARED_NG = [2, 3, 4, 6]
SIGMAS = [0.01, 0.05, 0.10, 0.25]

print("=" * 60)
print("FINAL V2: Weight-Level Layer Sharing")
print(f"BPE tokenizer, d={DM}, L={NL}")
print(f"ng={SHARED_NG}, sigmas={SIGMAS}, seeds={SEEDS}")
print("=" * 60)

all_results = {}

for seed in SEEDS:
    for ng in SHARED_NG:
        lpb = NL // ng
        torch.manual_seed(seed); np.random.seed(seed)
        model = LayerSharedModel(VS, DM, NH, NL, ng, FF)

        print(f"\nseed={seed} ng={ng}", end="", flush=True)
        model, ppl = train_model(model, tl, vl, steps=5000)
        print(f" PPL={ppl:.4f}", end="", flush=True)

        for sigma in SIGMAS:
            metrics = compute_weight_level_dd(model, vl, NL, ng, sigma)
            key = f"s{seed}_ng{ng}_sig{sigma}"
            all_results[key] = {
                "ppl": float(ppl),
                "ng": ng, "seed": seed, "sigma": sigma,
                "dd_within": float(metrics["within_dd"].mean()),
                "dd_across": float(metrics["across_dd"].mean()),
                "cka_within": float(metrics["within_cka"].mean()),
                "cka_across": float(metrics["across_cka"].mean()),
            }
            dd_w = all_results[key]["dd_within"]
            dd_a = all_results[key]["dd_across"]
            print(f" [{sigma}:ddΔ={dd_w-dd_a:+.4f}]", end="", flush=True)

        del model; torch.cuda.empty_cache()

# Save
with open("/root/results/layer_weight_level.json", "w") as f:
    json.dump(all_results, f, indent=2)

# Summary
print(f"\n\n=== SUMMARY: Weight-Level Layer Detection ===")
for ng in SHARED_NG:
    for sigma in SIGMAS:
        correct = 0; total = 0
        dd_seps = []; cka_seps = []
        for seed in SEEDS:
            key = f"s{seed}_ng{ng}_sig{sigma}"
            if key not in all_results: continue
            r = all_results[key]
            dd_seps.append(r["dd_within"] - r["dd_across"])
            cka_seps.append(r["cka_within"] - r["cka_across"])
            # d_diff: within > across (shared weight noise → within-block layers respond similarly)
            correct += 1 if r["dd_within"] > r["dd_across"] else 0
            total += 1

        dd_avg = np.mean(dd_seps) if dd_seps else 0
        cka_avg = np.mean(cka_seps) if cka_seps else 0
        status = "✓" if correct >= 2 else "✗"
        print(f"  ng={ng:2d} σ={sigma:.3f}: ddΔ={dd_avg:+.4f} ckaΔ={cka_avg:+.4f} "
              f"dd_correct={correct}/{total} {status}")

print(f"\nSaved to /root/results/layer_weight_level.json")
