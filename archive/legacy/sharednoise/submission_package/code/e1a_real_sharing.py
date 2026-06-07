"""E1a: Four Real Weight-Sharing Patterns — Controlled Experiment.
Replaces synthetic ng-parameter with actual weight-sharing architectures:
1. Layer-Sharing (ALBERT): K groups share 1 parameter set → nl/K distinct params
2. Head-Sharing (GQA): H query heads share K KV heads → H:K coupling
3. Embedding-Tying: Shared vs Independent input/output embeddings
4. Siamese: Two-branch network with shared vs independent parameters

d=768, nl=12, 5000 steps, 5 seeds, 6 noise levels, WikiText-2.
"""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, json, os, time
from torch.utils.data import DataLoader, Dataset
from scipy import stats

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
DEVICE = "cuda"; os.makedirs("/root/results", exist_ok=True)

# Data loading
with open("/root/rivermind-data/wikitext/train.txt") as f:
    text = f.read()
chars = sorted(list(set(text)))
vocab = {c: i + 1 for i, c in enumerate(chars)}
vocab["<unk>"] = 0
VS = len(vocab)
t1 = text[:2000000]; t2 = text[2000000:2100000]


class CDS(Dataset):
    def __init__(self, t, sl=128):
        self.t = t; self.sl = sl; self.n = len(t) // sl

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        c = self.t[i * self.sl:(i + 1) * self.sl + 1]
        ids = [vocab.get(x, 0) for x in c]
        return torch.tensor(ids[:-1], dtype=torch.long), torch.tensor(ids[1:], dtype=torch.long)


def coll(batch):
    xs, ys = zip(*batch)
    mx = max(len(x) for x in xs)
    px = torch.zeros(len(xs), mx, dtype=torch.long)
    py = torch.zeros(len(ys), mx, dtype=torch.long)
    for i, (x, y) in enumerate(zip(xs, ys)):
        px[i, :len(x)] = x; py[i, :len(y)] = y
    return px, py


# ============================================================
# Architecture 1: Layer-Sharing (ALBERT pattern)
# ============================================================
class LayerSharingBlock(nn.Module):
    def __init__(self, dm, nh, ff):
        super().__init__()
        self.attn = nn.MultiheadAttention(dm, nh, batch_first=True)
        self.ln1 = nn.LayerNorm(dm)
        self.ln2 = nn.LayerNorm(dm)
        self.mlp = nn.Sequential(nn.Linear(dm, ff), nn.GELU(), nn.Linear(ff, dm))

    def forward(self, x):
        a, _ = self.attn(self.ln1(x), self.ln1(x), self.ln1(x))
        return x + a + self.mlp(self.ln2(x + a))


class LayerSharingModel(nn.Module):
    """n_groups independent blocks, each repeated n_layers/n_groups times."""

    def __init__(self, vs, dm, nh, nl, ng, ff, ml=128):
        super().__init__()
        self.dm = dm; self.nh = nh; self.nl = nl; self.ng = ng; self._ml = ml
        self.embed = nn.Embedding(vs, dm)
        self.pos = nn.Embedding(ml, dm)
        self.blocks = nn.ModuleList([LayerSharingBlock(dm, nh, ff) for _ in range(ng)])
        self.ln_f = nn.LayerNorm(dm)
        self.head = nn.Linear(dm, vs)

    def forward(self, x):
        B, S = x.shape; S = min(S, self._ml); x = x[:, :S]
        h = self.embed(x) + self.pos(torch.arange(S, device=x.device).unsqueeze(0))
        for g in range(self.ng):
            for _ in range(self.nl // self.ng):
                h = self.blocks[g](h)
        return self.head(self.ln_f(h))


# ============================================================
# Architecture 2: GQA (Head-Sharing)
# ============================================================
class GQAAttention(nn.Module):
    def __init__(self, dm, nh, n_kv):
        super().__init__()
        self.nh = nh; self.n_kv = n_kv; self.hd = dm // nh
        self.n_rep = nh // n_kv
        self.Wq = nn.Linear(dm, nh * self.hd, bias=False)
        self.Wk = nn.Linear(dm, n_kv * self.hd, bias=False)
        self.Wv = nn.Linear(dm, n_kv * self.hd, bias=False)
        self.proj = nn.Linear(dm, dm, bias=False)

    def forward(self, x):
        B, S, E = x.shape; hd = self.hd
        q = self.Wq(x).view(B, S, self.nh, hd).transpose(1, 2)
        k = self.Wk(x).view(B, S, self.n_kv, hd).transpose(1, 2)
        v = self.Wv(x).view(B, S, self.n_kv, hd).transpose(1, 2)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)
        y = F.scaled_dot_product_attention(q, k, v)
        return self.proj(y.transpose(1, 2).reshape(B, S, E))


class GQABlock(nn.Module):
    def __init__(self, dm, nh, n_kv, ff):
        super().__init__()
        self.ln1 = nn.LayerNorm(dm)
        self.attn = GQAAttention(dm, nh, n_kv)
        self.ln2 = nn.LayerNorm(dm)
        self.mlp = nn.Sequential(nn.Linear(dm, ff), nn.GELU(), nn.Linear(ff, dm))

    def forward(self, x):
        return x + self.mlp(self.ln2(x + self.attn(self.ln1(x))))


class GQAModel(nn.Module):
    def __init__(self, vs, dm, nh, n_kv, nl, ff, ml=128):
        super().__init__()
        self.dm = dm; self.nh = nh; self.n_kv = n_kv; self.nl = nl; self._ml = ml
        self.embed = nn.Embedding(vs, dm)
        self.pos = nn.Embedding(ml, dm)
        self.layers = nn.ModuleList([GQABlock(dm, nh, n_kv, ff) for _ in range(nl)])
        self.ln_f = nn.LayerNorm(dm)
        self.head = nn.Linear(dm, vs)

    def forward(self, x):
        B, S = x.shape; S = min(S, self._ml); x = x[:, :S]
        h = self.embed(x) + self.pos(torch.arange(S, device=x.device).unsqueeze(0))
        for layer in self.layers:
            h = layer(h)
        return self.head(self.ln_f(h))


# ============================================================
# Architecture 3: Embedding-Tying
# ============================================================
class EmbedTyingBlock(nn.Module):
    def __init__(self, dm, nh, ff):
        super().__init__()
        self.attn = nn.MultiheadAttention(dm, nh, batch_first=True)
        self.ln1 = nn.LayerNorm(dm)
        self.ln2 = nn.LayerNorm(dm)
        self.mlp = nn.Sequential(nn.Linear(dm, ff), nn.GELU(), nn.Linear(ff, dm))

    def forward(self, x):
        a, _ = self.attn(self.ln1(x), self.ln1(x), self.ln1(x))
        return x + a + self.mlp(self.ln2(x + a))


class EmbedTyingModel(nn.Module):
    """Optionally share input embedding weights with output head."""

    def __init__(self, vs, dm, nh, nl, ff, tie_embeddings=True, ml=128):
        super().__init__()
        self.dm = dm; self.nh = nh; self.nl = nl; self._ml = ml
        self.tie_embeddings = tie_embeddings
        self.embed = nn.Embedding(vs, dm)
        self.pos = nn.Embedding(ml, dm)
        self.layers = nn.ModuleList([EmbedTyingBlock(dm, nh, ff) for _ in range(nl)])
        self.ln_f = nn.LayerNorm(dm)
        if tie_embeddings:
            self.head = nn.Linear(dm, vs)
            self.head.weight = self.embed.weight  # weight tying
        else:
            self.head = nn.Linear(dm, vs)

    def forward(self, x):
        B, S = x.shape; S = min(S, self._ml); x = x[:, :S]
        h = self.embed(x) + self.pos(torch.arange(S, device=x.device).unsqueeze(0))
        for layer in self.layers:
            h = layer(h)
        return self.head(self.ln_f(h))


# ============================================================
# Architecture 4: Siamese (Two-Branch)
# ============================================================
class SiameseBlock(nn.Module):
    def __init__(self, dm, nh, ff):
        super().__init__()
        self.attn = nn.MultiheadAttention(dm, nh, batch_first=True)
        self.ln1 = nn.LayerNorm(dm)
        self.ln2 = nn.LayerNorm(dm)
        self.mlp = nn.Sequential(nn.Linear(dm, ff), nn.GELU(), nn.Linear(ff, dm))

    def forward(self, x):
        a, _ = self.attn(self.ln1(x), self.ln1(x), self.ln1(x))
        return x + a + self.mlp(self.ln2(x + a))


class SiameseModel(nn.Module):
    """Two branches: shared parameters (Siamese) or independent parameters."""

    def __init__(self, vs, dm, nh, nl, ff, shared_branches=True, ml=128):
        super().__init__()
        self.dm = dm; self.nh = nh; self.nl = nl; self._ml = ml
        self.shared = shared_branches
        self.embed = nn.Embedding(vs, dm)
        self.pos = nn.Embedding(ml, dm)
        self.branch_a = nn.ModuleList([SiameseBlock(dm, nh, ff) for _ in range(nl)])
        if shared_branches:
            self.branch_b = self.branch_a  # same parameters!
        else:
            self.branch_b = nn.ModuleList([SiameseBlock(dm, nh, ff) for _ in range(nl)])
        self.ln_f = nn.LayerNorm(dm)
        self.head = nn.Linear(dm, vs)

    def forward(self, x):
        B, S = x.shape; S = min(S, self._ml); x = x[:, :S]
        h = self.embed(x) + self.pos(torch.arange(S, device=x.device).unsqueeze(0))

        # Branch A
        ha = h
        for blk in self.branch_a:
            ha = blk(ha)

        # Branch B
        hb = h
        for blk in self.branch_b:
            hb = blk(hb)

        # Combine
        h = (ha + hb) / 2
        return self.head(self.ln_f(h))


# ============================================================
# Training
# ============================================================
def ptrain(m, tl, vl, steps=5000, lr=1e-3):
    m = m.cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.1)
    it = iter(tl); best_v = float("inf")
    vs_out = m.head.out_features; bs = None
    for step in range(steps + 1):
        m.train()
        try:
            x, y = next(it)
        except StopIteration:
            it = iter(tl); x, y = next(it)
        x, y = x.cuda(), y.cuda()
        loss = F.cross_entropy(m(x).reshape(-1, vs_out), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 1000 == 0 and step > 0:
            m.eval(); tl2, tt = 0.0, 0
            with torch.no_grad():
                for xv, yv in vl:
                    xv, yv = xv.cuda(), yv.cuda()
                    lo = m(xv); tl2 += F.cross_entropy(lo.reshape(-1, vs_out), yv.reshape(-1)).item() * yv.numel()
                    tt += yv.numel()
            if tl2 / tt < best_v: best_v = tl2 / tt; bs = {k: v.clone() for k, v in m.state_dict().items()}
    if bs: m.load_state_dict(bs)
    return m, best_v


# ============================================================
# d_diff computation
# ============================================================
@torch.no_grad()
def compute_dd_layer_sharing(m, vl, nb=12, noise_levels=[0.5, 1.0, 2.0, 5.0]):
    """d_diff for layer-sharing models: measure inter-layer dissimilarity change."""
    m.eval(); nl = m.nl; dm = m.dm
    results = {s: {"bd": [], "sd": [], "cd": []} for s in noise_levels}

    for i, (x, _) in enumerate(vl):
        if i >= nb: break
        x = x.cuda(); S = min(x.shape[1], m._ml); x = x[:, :S]
        h = m.embed(x) + m.pos(torch.arange(S, device="cuda").unsqueeze(0))
        o = []
        for g in range(m.ng):
            for _ in range(nl // m.ng):
                h = m.blocks[g](h)
                o.append(h.mean(dim=1))
        st = torch.stack(o, dim=1)  # (bs, nl, dm)
        msk = torch.triu(torch.ones(nl, nl, device="cuda"), diagonal=1)
        npairs = nl * (nl - 1) / 2

        def dd(t):
            xn = F.normalize(t.float(), dim=-1)
            sim = xn @ xn.transpose(-2, -1)
            return (1.0 - (sim * msk.unsqueeze(0)).sum(dim=(1, 2)) / npairs).cpu().numpy()

        bd_val = dd(st)
        for sigma in noise_levels:
            sn = torch.randn(1, dm, device="cuda").repeat(nl, 1) * sigma
            cn = torch.randn(nl, dm, device="cuda") * sigma
            results[sigma]["bd"].extend(bd_val)
            results[sigma]["sd"].extend(dd(st + sn.unsqueeze(0)))
            results[sigma]["cd"].extend(dd(st + cn.unsqueeze(0)))

    output = {}
    for sigma in noise_levels:
        ba = np.array(results[sigma]["bd"]); sa = np.array(results[sigma]["sd"]); ca = np.array(results[sigma]["cd"])
        diff = ca - sa
        output[sigma] = {"raw_dd": float(np.mean(diff)),
                         "std_dd": float(np.mean(diff) / max(np.std(diff, ddof=1), 1e-10)),
                         "bd_dissim": float(np.mean(ba))}
    return output


@torch.no_grad()
def compute_dd_gqa(m, vl, nb=12, noise_levels=[0.5, 1.0, 2.0, 5.0], head_level=False):
    """d_diff for GQA models: layer-level (inter-layer) or head-level (inter-head)."""
    m.eval(); nl = m.nl; dm = m.dm; nh = m.nh; n_kv = m.n_kv

    if head_level:
        # Head-level: measure inter-head d_diff
        results = {s: {"bd": [], "sd": [], "cd": []} for s in noise_levels}
        for i, (x, _) in enumerate(vl):
            if i >= nb: break
            x = x.cuda(); S = min(x.shape[1], m._ml); x = x[:, :S]
            h = m.embed(x) + m.pos(torch.arange(S, device="cuda").unsqueeze(0))
            for li, layer in enumerate(m.layers):
                ln_x = layer.ln1(h)
                q = layer.attn.Wq(ln_x).view(-1, S, nh, dm // nh).transpose(1, 2)
                head_out = q.mean(dim=2)  # (B, nh, dm) - proxy for head representations
                h = layer(h)
                if li == nl - 1:  # last layer
                    ho = head_out[:, :, :dm // nh]  # (B, nh, hd)
                    msk_h = torch.triu(torch.ones(nh, nh, device="cuda"), diagonal=1)
                    npairs_h = nh * (nh - 1) / 2

                    def dd_h(t):
                        xn = F.normalize(t.float(), dim=-1)
                        sim = xn @ xn.transpose(-2, -1)
                        return (1.0 - (sim * msk_h.unsqueeze(0)).sum(dim=(1, 2)) / npairs_h).cpu().numpy()

                    bd_h = dd_h(ho)
                    for sigma in noise_levels:
                        sn = torch.randn(1, dm // nh, device="cuda").repeat(nh, 1) * sigma
                        cn = torch.randn(nh, dm // nh, device="cuda") * sigma
                        results[sigma]["bd"].extend(bd_h)
                        results[sigma]["sd"].extend(dd_h(ho + sn.unsqueeze(0)))
                        results[sigma]["cd"].extend(dd_h(ho + cn.unsqueeze(0)))
        output = {}
        for sigma in noise_levels:
            ba = np.array(results[sigma]["bd"]); sa = np.array(results[sigma]["sd"]); ca = np.array(results[sigma]["cd"])
            diff = ca - sa
            output[sigma] = {"raw_dd": float(np.mean(diff)),
                             "std_dd": float(np.mean(diff) / max(np.std(diff, ddof=1), 1e-10))}
        return output
    else:
        # Layer-level: standard inter-layer d_diff
        results = {s: {"bd": [], "sd": [], "cd": []} for s in noise_levels}
        for i, (x, _) in enumerate(vl):
            if i >= nb: break
            x = x.cuda(); S = min(x.shape[1], m._ml); x = x[:, :S]
            h = m.embed(x) + m.pos(torch.arange(S, device="cuda").unsqueeze(0))
            o = []
            for layer in m.layers:
                h = layer(h)
                o.append(h.mean(dim=1))
            st = torch.stack(o, dim=1)
            msk = torch.triu(torch.ones(nl, nl, device="cuda"), diagonal=1)
            npairs = nl * (nl - 1) / 2

            def dd(t):
                xn = F.normalize(t.float(), dim=-1)
                sim = xn @ xn.transpose(-2, -1)
                return (1.0 - (sim * msk.unsqueeze(0)).sum(dim=(1, 2)) / npairs).cpu().numpy()

            bd_val = dd(st)
            for sigma in noise_levels:
                sn = torch.randn(1, dm, device="cuda").repeat(nl, 1) * sigma
                cn = torch.randn(nl, dm, device="cuda") * sigma
                results[sigma]["bd"].extend(bd_val)
                results[sigma]["sd"].extend(dd(st + sn.unsqueeze(0)))
                results[sigma]["cd"].extend(dd(st + cn.unsqueeze(0)))
        output = {}
        for sigma in noise_levels:
            ba = np.array(results[sigma]["bd"]); sa = np.array(results[sigma]["sd"]); ca = np.array(results[sigma]["cd"])
            diff = ca - sa
            output[sigma] = {"raw_dd": float(np.mean(diff)),
                             "std_dd": float(np.mean(diff) / max(np.std(diff, ddof=1), 1e-10)),
                             "bd_dissim": float(np.mean(ba))}
        return output


@torch.no_grad()
def compute_dd_embed_tying(m, vl, nb=12, noise_levels=[0.5, 1.0, 2.0, 5.0]):
    """d_diff for embedding tying: compare embed+head representation similarity."""
    m.eval(); nl = m.nl; dm = m.dm
    results = {s: {"bd": [], "sd": [], "cd": []} for s in noise_levels}

    for i, (x, _) in enumerate(vl):
        if i >= nb: break
        x = x.cuda(); S = min(x.shape[1], m._ml); x = x[:, :S]
        # Get embedding output and head input
        h = m.embed(x) + m.pos(torch.arange(S, device="cuda").unsqueeze(0))
        for layer in m.layers:
            h = layer(h)
        h_final = m.ln_f(h)  # (B, S, dm) — head input

        # Measure similarity between embed output and head input
        e_out = m.embed(x).mean(dim=1)  # (B, dm)
        h_out = h_final.mean(dim=1)  # (B, dm)
        st = torch.stack([e_out, h_out], dim=1)  # (B, 2, dm)

        def dd_2(t):
            xn = F.normalize(t.float(), dim=-1)
            sim = xn @ xn.transpose(-2, -1)
            return (1.0 - sim[:, 0, 1]).cpu().numpy()

        bd_val = dd_2(st)
        for sigma in noise_levels:
            sn = torch.randn(1, dm, device="cuda").repeat(2, 1) * sigma
            cn = torch.randn(2, dm, device="cuda") * sigma
            results[sigma]["bd"].extend(bd_val)
            results[sigma]["sd"].extend(dd_2(st + sn.unsqueeze(0)))
            results[sigma]["cd"].extend(dd_2(st + cn.unsqueeze(0)))

    output = {}
    for sigma in noise_levels:
        ba = np.array(results[sigma]["bd"]); sa = np.array(results[sigma]["sd"]); ca = np.array(results[sigma]["cd"])
        diff = ca - sa
        output[sigma] = {"raw_dd": float(np.mean(diff)),
                         "std_dd": float(np.mean(diff) / max(np.std(diff, ddof=1), 1e-10))}
    return output


@torch.no_grad()
def compute_dd_siamese(m, vl, nb=12, noise_levels=[0.5, 1.0, 2.0, 5.0]):
    """d_diff for siamese: measure inter-branch dissimilarity change."""
    m.eval(); dm = m.dm
    results = {s: {"bd": [], "sd": [], "cd": []} for s in noise_levels}

    for i, (x, _) in enumerate(vl):
        if i >= nb: break
        x = x.cuda(); S = min(x.shape[1], m._ml); x = x[:, :S]
        h = m.embed(x) + m.pos(torch.arange(S, device="cuda").unsqueeze(0))

        # Branch A
        ha = h
        for blk in m.branch_a:
            ha = blk(ha)
        # Branch B
        hb = h
        for blk in m.branch_b:
            hb = blk(hb)

        # Inter-branch representations
        st = torch.stack([ha.mean(dim=1), hb.mean(dim=1)], dim=1)  # (B, 2, dm)

        def dd_2(t):
            xn = F.normalize(t.float(), dim=-1)
            sim = xn @ xn.transpose(-2, -1)
            return (1.0 - sim[:, 0, 1]).cpu().numpy()

        bd_val = dd_2(st)
        for sigma in noise_levels:
            sn = torch.randn(1, dm, device="cuda").repeat(2, 1) * sigma
            cn = torch.randn(2, dm, device="cuda") * sigma
            results[sigma]["bd"].extend(bd_val)
            results[sigma]["sd"].extend(dd_2(st + sn.unsqueeze(0)))
            results[sigma]["cd"].extend(dd_2(st + cn.unsqueeze(0)))

    output = {}
    for sigma in noise_levels:
        ba = np.array(results[sigma]["bd"]); sa = np.array(results[sigma]["sd"]); ca = np.array(results[sigma]["cd"])
        diff = ca - sa
        output[sigma] = {"raw_dd": float(np.mean(diff)),
                         "std_dd": float(np.mean(diff) / max(np.std(diff, ddof=1), 1e-10))}
    return output


# ============================================================
# Main experiment
# ============================================================
DM, NH, NL, FF = 768, 12, 12, 3072
SEEDS = [42, 123, 456, 789, 101112]
NOISE_LEVELS = [0.5, 1.0, 2.0, 5.0]

print("=" * 70)
print("E1a: FOUR REAL WEIGHT-SHARING PATTERNS")
print(f"DM={DM} NH={NH} NL={NL} FF={FF}, {len(SEEDS)} seeds, {len(NOISE_LEVELS)} noise levels")
print("=" * 70)

tl = DataLoader(CDS(t1), batch_size=8, shuffle=True, collate_fn=coll)
vl = DataLoader(CDS(t2), batch_size=8, shuffle=False, collate_fn=coll)

all_results = {"config": {"DM": DM, "NH": NH, "NL": NL, "FF": FF, "SEEDS": SEEDS}}

# ============================================================
# EXPERIMENT 1: Layer-Sharing (ALBERT pattern)
# ============================================================
print("\n" + "=" * 60)
print("EXPERIMENT 1: LAYER-SHARING (ng ∈ {1, 2, 3, 4, 6, 12})")
print("=" * 60)
ls_results = []
for ng in [1, 2, 3, 4, 6, 12]:
    for seed in SEEDS:
        t0 = time.time()
        torch.manual_seed(seed); np.random.seed(seed)
        m = LayerSharingModel(VS, DM, NH, NL, ng, FF, 128)
        ap = sum(p.numel() for p in m.parameters())
        print(f"\n  LayerShare ng={ng:2d}/{NL:2d} seed={seed}", end="", flush=True)
        try:
            m, ppl = ptrain(m, tl, vl, steps=5000)
            dd = compute_dd_layer_sharing(m, vl, nb=12, noise_levels=NOISE_LEVELS)
            dt = time.time() - t0
            entry = {"type": "layer_sharing", "ng": ng, "nl": NL, "seed": seed,
                     "n_params": ap, "ppl": round(ppl, 4), "min": round(dt / 60, 1),
                     "dd": {str(s): v for s, v in dd.items()}}
            ls_results.append(entry)
            dd5 = dd[5.0]["raw_dd"]
            print(f" ppl={ppl:.3f} dd5={dd5:+.2e} {dt / 60:.1f}m", flush=True)
        except Exception as e:
            print(f" ERR:{e}", flush=True)
        finally:
            del m; torch.cuda.empty_cache()

all_results["layer_sharing"] = ls_results

# ============================================================
# EXPERIMENT 2: GQA (Head-Sharing)
# ============================================================
print("\n" + "=" * 60)
print("EXPERIMENT 2: GQA HEAD-SHARING (n_kv ∈ {1, 2, 3, 4, 6, 12})")
print("=" * 60)
gqa_results = []
for n_kv in [1, 2, 3, 4, 6, 12]:
    for seed in SEEDS:
        t0 = time.time()
        torch.manual_seed(seed); np.random.seed(seed)
        m = GQAModel(VS, DM, NH, n_kv, NL, FF, 128)
        ap = sum(p.numel() for p in m.parameters())
        ratio = NH // n_kv
        print(f"\n  GQA {NH}:{n_kv}={ratio}:1 seed={seed}", end="", flush=True)
        try:
            m, ppl = ptrain(m, tl, vl, steps=5000)
            dd_layer = compute_dd_gqa(m, vl, nb=12, noise_levels=NOISE_LEVELS, head_level=False)
            dd_head = compute_dd_gqa(m, vl, nb=12, noise_levels=NOISE_LEVELS, head_level=True)
            dt = time.time() - t0
            entry = {"type": "gqa", "nh": NH, "n_kv": n_kv, "ratio": ratio, "nl": NL, "seed": seed,
                     "n_params": ap, "ppl": round(ppl, 4), "min": round(dt / 60, 1),
                     "dd_layer": {str(s): v for s, v in dd_layer.items()},
                     "dd_head": {str(s): v for s, v in dd_head.items()}}
            gqa_results.append(entry)
            dd5_l = dd_layer[5.0]["raw_dd"]
            dd5_h = dd_head[5.0]["raw_dd"]
            print(f" ppl={ppl:.3f} dd5_l={dd5_l:+.2e} dd5_h={dd5_h:+.2e} {dt / 60:.1f}m", flush=True)
        except Exception as e:
            print(f" ERR:{e}", flush=True)
        finally:
            del m; torch.cuda.empty_cache()

all_results["gqa"] = gqa_results

# ============================================================
# EXPERIMENT 3: Embedding-Tying
# ============================================================
print("\n" + "=" * 60)
print("EXPERIMENT 3: EMBEDDING-TYING (shared vs independent)")
print("=" * 60)
et_results = []
for tie in [True, False]:
    for seed in SEEDS:
        t0 = time.time()
        torch.manual_seed(seed); np.random.seed(seed)
        m = EmbedTyingModel(VS, DM, NH, NL, FF, tie_embeddings=tie, ml=128)
        ap = sum(p.numel() for p in m.parameters())
        print(f"\n  EmbedTie={'Y' if tie else 'N'} seed={seed}", end="", flush=True)
        try:
            m, ppl = ptrain(m, tl, vl, steps=5000)
            dd = compute_dd_embed_tying(m, vl, nb=12, noise_levels=NOISE_LEVELS)
            dt = time.time() - t0
            entry = {"type": "embed_tying", "tied": tie, "nl": NL, "seed": seed,
                     "n_params": ap, "ppl": round(ppl, 4), "min": round(dt / 60, 1),
                     "dd": {str(s): v for s, v in dd.items()}}
            et_results.append(entry)
            dd5 = dd[5.0]["raw_dd"]
            print(f" ppl={ppl:.3f} dd5={dd5:+.2e} {dt / 60:.1f}m", flush=True)
        except Exception as e:
            print(f" ERR:{e}", flush=True)
        finally:
            del m; torch.cuda.empty_cache()

all_results["embed_tying"] = et_results

# ============================================================
# EXPERIMENT 4: Siamese (Two-Branch)
# ============================================================
print("\n" + "=" * 60)
print("EXPERIMENT 4: SIAMESE (shared vs independent branches)")
print("=" * 60)
siamese_results = []
for shared in [True, False]:
    for seed in SEEDS:
        t0 = time.time()
        torch.manual_seed(seed); np.random.seed(seed)
        m = SiameseModel(VS, DM, NH, NL, FF, shared_branches=shared, ml=128)
        ap = sum(p.numel() for p in m.parameters())
        print(f"\n  Siamese={'Y' if shared else 'N'} seed={seed}", end="", flush=True)
        try:
            m, ppl = ptrain(m, tl, vl, steps=5000)
            dd = compute_dd_siamese(m, vl, nb=12, noise_levels=NOISE_LEVELS)
            dt = time.time() - t0
            entry = {"type": "siamese", "shared": shared, "nl": NL, "seed": seed,
                     "n_params": ap, "ppl": round(ppl, 4), "min": round(dt / 60, 1),
                     "dd": {str(s): v for s, v in dd.items()}}
            siamese_results.append(entry)
            dd5 = dd[5.0]["raw_dd"]
            print(f" ppl={ppl:.3f} dd5={dd5:+.2e} {dt / 60:.1f}m", flush=True)
        except Exception as e:
            print(f" ERR:{e}", flush=True)
        finally:
            del m; torch.cuda.empty_cache()

all_results["siamese"] = siamese_results

# ============================================================
# Save results
# ============================================================
with open("/root/results/e1a_real_sharing.json", "w") as f:
    json.dump(all_results, f, indent=2)

# ============================================================
# Summary
# ============================================================
print("\n" + "=" * 70)
print("E1a COMPLETE: Four Real Weight-Sharing Patterns")
print("=" * 70)
print(f"Layer-Sharing: {len(ls_results)} runs")
print(f"GQA: {len(gqa_results)} runs")
print(f"Embed-Tying: {len(et_results)} runs")
print(f"Siamese: {len(siamese_results)} runs")
print(f"Total: {len(ls_results) + len(gqa_results) + len(et_results) + len(siamese_results)} runs")
