"""
M24: Optimized Final — 5 fixes with adequate data
====================================================
Fixes from m23:
  - 6000+ sentences (MRPC+RTE train sets, cached) vs 199
  - d_model=512 (faster, stable training)
  - n_steps=1000 (better convergence)
  - Same GPT-2 tokenizer (50257 vocab)
  - 8 configs, param ratio reported
  - MRPC downstream validation
"""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, json, os, time
from torch.utils.data import DataLoader, Dataset
from datasets import load_dataset
from transformers import AutoTokenizer
from scipy import stats as scipy_stats

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs("/root/results", exist_ok=True)
print("Device: {}".format(DEVICE))

# ================================================================
# 1. Data: MRPC+RTE sentences as pretraining corpus (cached)
# ================================================================
print("Loading GPT-2 tokenizer...")
tokenizer = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
tokenizer.pad_token = tokenizer.eos_token
VOCAB_SIZE = tokenizer.vocab_size

def get_sentences():
    """Extract all sentences from cached GLUE datasets."""
    sentences = []
    for task in ["mrpc", "rte"]:
        try:
            ds = load_dataset("glue", task, split="train")
            for key in ["sentence1", "sentence2", "sentence"]:
                if key in ds.column_names:
                    for text in ds[key]:
                        text = text.strip()
                        if 10 < len(text) < 500:
                            sentences.append(text)
        except: pass
    return list(set(sentences))  # dedup

print("Extracting GLUE sentences...")
all_sentences = get_sentences()
print("{} unique sentences from MRPC+RTE".format(len(all_sentences)))

# Tokenize
tokenized = []
for s in all_sentences:
    tokens = tokenizer.encode(s, truncation=True, max_length=64)
    if len(tokens) >= 4:
        tokenized.append(torch.tensor(tokens, dtype=torch.long))

np.random.seed(42)
indices = np.random.permutation(len(tokenized))
split = int(0.85 * len(tokenized))
train_tok = [tokenized[i] for i in indices[:split]]
val_tok = [tokenized[i] for i in indices[split:]]
print("Train: {}, Val: {}".format(len(train_tok), len(val_tok)))

class TextDS(Dataset):
    def __init__(self, encodings): self.data = [(e[:-1], e[1:]) for e in encodings if len(e) > 2]
    def __len__(self): return len(self.data)
    def __getitem__(self, idx): return self.data[idx]

def collate_pad(batch):
    xs, ys = zip(*batch)
    mx = max(len(x) for x in xs); my = max(len(y) for y in ys)
    px = torch.zeros(len(xs), mx, dtype=torch.long)
    py = torch.zeros(len(ys), my, dtype=torch.long)
    for i, (x, y) in enumerate(zip(xs, ys)): px[i,:len(x)] = x; py[i,:len(y)] = y
    return px, py

train_ds = TextDS(train_tok); val_ds = TextDS(val_tok)

# ================================================================
# 2. Model
# ================================================================
class Block(nn.Module):
    def __init__(self, dm, nh, ff):
        super().__init__()
        self.attn = nn.MultiheadAttention(dm, nh, batch_first=True)
        self.ln1 = nn.LayerNorm(dm); self.ln2 = nn.LayerNorm(dm)
        self.mlp = nn.Sequential(nn.Linear(dm, ff), nn.GELU(), nn.Linear(ff, dm))
    def forward(self, x):
        a, _ = self.attn(self.ln1(x), self.ln1(x), self.ln1(x))
        return x + a + self.mlp(self.ln2(x + a))

class GSTransformer(nn.Module):
    def __init__(self, vs, dm=512, nh=8, nl=24, ng=1, ff=2048, ml=64):
        super().__init__()
        self.dm, self.nh, self.nl, self.ng, self._ml = dm, nh, nl, ng, ml
        self.embed = nn.Embedding(vs, dm); self.pos = nn.Embedding(ml, dm)
        self.blocks = nn.ModuleList([Block(dm, nh, ff) for _ in range(ng)])
        self.ln_f = nn.LayerNorm(dm); self.head = nn.Linear(dm, vs)
    def forward(self, x):
        B, S = x.shape; S = min(S, self._ml); x = x[:,:S]
        h = self.embed(x) + self.pos(torch.arange(S, device=x.device).unsqueeze(0))
        for g in range(self.ng):
            for _ in range(self.nl // self.ng): h = self.blocks[g](h)
        return self.head(self.ln_f(h))

class Classifier(nn.Module):
    def __init__(self, bb, dm): super().__init__(); self.bb = bb; self.cls = nn.Linear(dm, 2)
    def forward(self, x):
        B, S = x.shape; S = min(S, self.bb._ml); x = x[:,:S]
        h = self.bb.embed(x) + self.bb.pos(torch.arange(S, device=x.device).unsqueeze(0))
        for g in range(self.bb.ng):
            for _ in range(self.bb.nl // self.bb.ng): h = self.bb.blocks[g](h)
        return self.cls(self.bb.ln_f(h).mean(dim=1))

# ================================================================
# 3. Training
# ================================================================
def pretrain(m, tl, vl, steps=1000, lr=1e-3):
    m = m.to(DEVICE); opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.1)
    it = iter(tl); best = float("inf"); vs = m.head.out_features
    for step in range(steps+1):
        m.train()
        try: x, y = next(it)
        except StopIteration: it = iter(tl); x, y = next(it)
        x, y = x.to(DEVICE), y.to(DEVICE)
        loss = F.cross_entropy(m(x).reshape(-1, vs), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 250 == 0:
            m.eval(); tl2, tt = 0.0, 0
            with torch.no_grad():
                for xv, yv in vl:
                    xv, yv = xv.to(DEVICE), yv.to(DEVICE)
                    lo = m(xv); tl2 += F.cross_entropy(lo.reshape(-1, vs), yv.reshape(-1)).item()*yv.numel()
                    tt += yv.numel()
            if tl2/tt < best: best = tl2/tt; best_st = {k:v.clone() for k,v in m.state_dict().items()}
    m.load_state_dict(best_st); return m, best

@torch.no_grad()
def measure_dd(m, vl, nb=8):
    m.eval(); nl, dm = m.nl, m.dm
    torch.manual_seed(42); sn = torch.randn(1,dm).repeat(nl,1)*0.05
    torch.manual_seed(123); cn = torch.randn(nl,dm)*0.05
    bd, sd, cd = [], [], []
    for i, (x,_) in enumerate(vl):
        if i >= nb: break
        x = x.to(DEVICE); B = x.shape[0]; S = min(x.shape[1], m._ml); x = x[:,:S]
        h = m.embed(x) + m.pos(torch.arange(S, device=x.device).unsqueeze(0))
        outs = []
        for g in range(m.ng):
            for _ in range(nl//m.ng): h = m.blocks[g](h); outs.append(h.mean(dim=1))
        st = torch.stack(outs, dim=1)
        xn = F.normalize(st.float(), dim=-1); sim = xn@xn.transpose(-2,-1)
        msk = torch.triu(torch.ones(nl,nl,device=sim.device), diagonal=1)
        p = nl*(nl-1)/2
        for v in (1.0-(sim*msk.unsqueeze(0)).sum(dim=(1,2))/p).cpu(): bd.append(float(v))
        st_s = st+sn.to(DEVICE).to(st.dtype).unsqueeze(0)
        xn_s = F.normalize(st_s.float(), dim=-1); sim_s = xn_s@xn_s.transpose(-2,-1)
        for v in (1.0-(sim_s*msk.unsqueeze(0)).sum(dim=(1,2))/p).cpu(): sd.append(float(v))
        st_c = st+cn.to(DEVICE).to(st.dtype).unsqueeze(0)
        xn_c = F.normalize(st_c.float(), dim=-1); sim_c = xn_c@xn_c.transpose(-2,-1)
        for v in (1.0-(sim_c*msk.unsqueeze(0)).sum(dim=(1,2))/p).cpu(): cd.append(float(v))
    ba, sa, ca = np.array(bd), np.array(sd), np.array(cd)
    es, ec = ba-sa, ba-ca
    return float(np.mean(es-ec)/max(np.std(es-ec, ddof=1), 1e-10))

def finetune_mrpc(bb, train_ds, val_ds, epochs=5, lr=2e-5):
    m = Classifier(bb, bb.dm).to(DEVICE)
    tl = DataLoader(train_ds, batch_size=16, shuffle=True)
    vl = DataLoader(val_ds, batch_size=16)
    opt = torch.optim.AdamW(m.parameters(), lr=lr)
    best_f1 = 0; best_st = None
    for _ in range(epochs):
        m.train()
        for batch in tl:
            ids, labels = batch['input_ids'].to(DEVICE), batch['labels'].to(DEVICE)
            loss = F.cross_entropy(m(ids), labels)
            opt.zero_grad(); loss.backward(); opt.step()
        m.eval(); preds, labels = [], []
        with torch.no_grad():
            for batch in vl:
                ids = batch['input_ids'].to(DEVICE)
                preds.extend(m(ids).argmax(-1).cpu().numpy())
                labels.extend(batch['labels'].numpy())
        from sklearn.metrics import f1_score, accuracy_score
        f1 = f1_score(labels, preds, average='binary')
        if f1 > best_f1: best_f1 = f1; best_st = {k:v.clone() for k,v in m.state_dict().items()}
    if best_st: m.load_state_dict(best_st)
    del m; torch.cuda.empty_cache()
    return round(best_f1, 4)

# ================================================================
# 4. Downstream: MRPC with GPT-2 tokenizer
# ================================================================
def prep_mrpc():
    mrpc = load_dataset("glue", "mrpc")
    def tok(ex):
        s1 = tokenizer(ex['sentence1'], truncation=True, max_length=48, padding=False)
        s2 = tokenizer(ex['sentence2'], truncation=True, max_length=48, padding=False)
        ids = []
        for a, b in zip(s1['input_ids'], s2['input_ids']):
            combined = a + [tokenizer.eos_token_id] + b
            if len(combined) > 64: combined = combined[:64]
            combined += [tokenizer.eos_token_id]*(64-len(combined))
            ids.append(combined)
        return {'input_ids': ids, 'labels': ex['label']}
    enc = mrpc.map(tok, batched=True, batch_size=200)
    enc.set_format(type='torch', columns=['input_ids', 'labels'])
    return enc['train'], enc['validation']

print("Preparing MRPC...")
mrpc_tr, mrpc_val = prep_mrpc()
print("MRPC: train={}, val={}".format(len(mrpc_tr), len(mrpc_val)))

# ================================================================
# 5. MAIN
# ================================================================
def main():
    print("="*60)
    print("M24: 5 FIXES WITH ADEQUATE DATA ({} sentences)".format(len(train_ds)))
    print("="*60)

    NL, DM, NH = 24, 512, 8
    N_GROUPS = [1, 2, 3, 4, 6, 8, 12, 24]
    BASE_FFN = 512

    # Compute param-ratio-aware configs
    ref_p = sum(p.numel() for p in GSTransformer(VOCAB_SIZE, DM, NH, NL, 24, BASE_FFN, 64).parameters())
    configs = []
    for ng in N_GROUPS:
        ff = (BASE_FFN * 24) // ng
        ff = max(64, min(16384, ff))
        m = GSTransformer(VOCAB_SIZE, DM, NH, NL, ng, ff, 64)
        p = sum(p.numel() for p in m.parameters())
        configs.append((ng, ff, p/ref_p, p))
        del m
        print("  ng={:2d} ff={:4d} params={:.1f}M ratio={:.3f}".format(ng, ff, p/1e6, p/ref_p))

    seed = 42
    torch.manual_seed(seed); np.random.seed(seed)
    runs = []

    for ng, ff, ratio, npar in configs:
        t0 = time.time()
        print("\n[ng={}/{}] ".format(ng, NL), end="", flush=True)
        m = GSTransformer(VOCAB_SIZE, DM, NH, NL, ng, ff, 64)
        m, ppl = pretrain(m, DataLoader(train_ds, batch_size=16, shuffle=True, collate_fn=collate_pad),
                         DataLoader(val_ds, batch_size=16, shuffle=False, collate_fn=collate_pad),
                         steps=1000)
        dd = measure_dd(m, DataLoader(val_ds, batch_size=16, shuffle=False, collate_fn=collate_pad))
        f1 = finetune_mrpc(m, mrpc_tr, mrpc_val, epochs=5)
        dt = time.time() - t0
        runs.append({"ng": ng, "ff": ff, "ratio": round(ratio,3), "params": npar,
                     "dd": round(dd,4), "ppl": round(ppl,4), "f1": f1, "min": round(dt/60,1)})
        print("dd={:+.3f} ppl={:.3f} f1={:.3f} t={:.1f}min".format(dd, ppl, f1, dt/60), flush=True)
        del m; torch.cuda.empty_cache()

    # Results
    print("\n" + "="*60)
    print("RESULTS ({})".format(len(runs)))
    print("="*60)
    print("{:<6s} {:>10s} {:>10s} {:>10s} {:>10s}".format("ng", "d_diff", "PPL", "F1", "ratio"))
    print("-"*46)
    dd_a = np.array([r["dd"] for r in runs])
    ppl_a = np.array([r["ppl"] for r in runs])
    f1_a = np.array([r["f1"] for r in runs])
    for r in runs:
        print("{:<6d} {:>+10.4f} {:>10.4f} {:>10.4f} {:>10.3f}".format(r["ng"], r["dd"], r["ppl"], r["f1"], r["ratio"]))

    for name, vals in [("PPL", ppl_a), ("F1", f1_a)]:
        if np.std(vals) > 0:
            rho, p = scipy_stats.spearmanr(dd_a, vals)
            print("\nd_diff vs {}: rho={:.3f}, p={:.4f}".format(name, rho, p))
        else:
            print("\nd_diff vs {}: constant (no variance)".format(name))

    with open("/root/results/m24_final.json", "w") as f:
        json.dump({"n_configs": len(N_GROUPS), "d_model": DM, "n_layers": NL,
                   "n_train_sentences": len(train_ds), "vocab_size": VOCAB_SIZE,
                   "runs": runs}, f, indent=2)
    print("\nSaved. DONE")

if __name__ == "__main__":
    main()
