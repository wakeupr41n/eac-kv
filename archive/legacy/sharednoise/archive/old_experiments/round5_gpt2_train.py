"""Round 5: GPT-2 fine-tuning — minimal, robust implementation.
Target: D2(+2), E2(+2), pushing score from 90 → 94.

Usage: python3 round5_gpt2_train.py
"""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, time

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float32
print(f"Device: {device}")
t0_total = time.time()

# ================================================================
# Metrics
# ================================================================
def particle_dissim(x):
    if x is None: return 0.0
    B, K = x.shape[0], x.shape[1]
    if K <= 1: return 0.0
    x_n = F.normalize(x.float(), dim=-1)
    s = x_n @ x_n.transpose(-2, -1)
    triu = torch.triu(torch.ones(K, K, device=x.device), diagonal=1)
    return (1.0 - (s * triu.unsqueeze(0)).sum(dim=(1,2)).mean() / (K*(K-1)/2)).item()

def drift_alignment(td):
    if td is None: return 0.0
    B, K = td.shape[0], td.shape[1]
    if K <= 1: return 0.0
    dn = F.normalize(td.float(), dim=-1)
    s = dn @ dn.transpose(-2, -1)
    triu = torch.triu(torch.ones(K, K, device=td.device), diagonal=1)
    return (s * triu.unsqueeze(0)).sum(dim=(1,2)).mean().item() / (K*(K-1)/2)

# ================================================================
# Communication
# ================================================================
class CrossTalk(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.Wq=nn.Linear(d,d,bias=False);self.Wk=nn.Linear(d,d,bias=False)
        self.Wv=nn.Linear(d,d,bias=False);self.Wo=nn.Linear(d,d,bias=False)
    def forward(self,x):
        B,K,d=x.shape;q,k,v=self.Wq(x),self.Wk(x),self.Wv(x)
        a=torch.softmax((q@k.transpose(-2,-1))/(d**0.5),dim=-1);return self.Wo(a@v)

class SharedNoise(nn.Module):
    def __init__(self,d,K,s=1.0):
        super().__init__();self.n=nn.Parameter(torch.randn(d)*s,requires_grad=False)
    def forward(self,x):return x+self.n.unsqueeze(0).unsqueeze(0)

class AdditiveNoise(nn.Module):
    def __init__(self,d,K,s=1.0):
        super().__init__();self.n=nn.Parameter(torch.randn(K,d)*s,requires_grad=False)
    def forward(self,x):return x+self.n.unsqueeze(0)

# ================================================================
# GPT-2 MPLR (minimal, robust)
# ================================================================
class GPT2MPLR(nn.Module):
    def __init__(self, gpt2_lm, K=8, T=3, comm_mode="none"):
        super().__init__()
        self.gpt2 = gpt2_lm.transformer  # GPT2Model
        self.lm_head = gpt2_lm.lm_head   # Linear head
        self.K, self.T = K, T
        self.d = self.gpt2.config.hidden_size

        # Freeze GPT-2
        for p in self.gpt2.parameters(): p.requires_grad = False

        # Trainable components
        self.latent_tokens = nn.Parameter(torch.randn(K, self.d) * 0.02)
        self.updater = nn.Sequential(
            nn.Linear(self.d, self.d), nn.GELU(), nn.Linear(self.d, self.d)
        )
        if comm_mode == "ct": self.comm = CrossTalk(self.d)
        elif comm_mode == "sharednoise": self.comm = SharedNoise(self.d, K)
        elif comm_mode == "addnoise": self.comm = AdditiveNoise(self.d, K)
        else: self.comm = None
        self.comm_mode = comm_mode

    def forward(self, input_ids):
        B, S = input_ids.shape; d, K, T = self.d, self.K, self.T

        # GPT-2 embeddings for input tokens
        input_emb = self.gpt2.wte(input_ids)
        # Latent token embeddings
        latent_emb = self.latent_tokens.unsqueeze(0).expand(B, -1, -1)
        # Concatenate
        full_emb = torch.cat([latent_emb, input_emb], dim=1)  # [B, K+S, d]

        # Position embeddings
        pos_ids = torch.arange(K + S, device=input_ids.device).unsqueeze(0)
        pos_emb = self.gpt2.wpe(pos_ids)
        hidden_states = full_emb + pos_emb

        # Run through GPT-2 (frozen)
        with torch.no_grad():
            out = self.gpt2(inputs_embeds=hidden_states)
            hidden = out.last_hidden_state  # [B, K+S, d]

        # Extract latent token states
        particles = hidden[:, :K, :]  # [B, K, d]

        # Recurrent MPLR steps
        total_drift = torch.zeros_like(particles)
        p = particles.clone()
        for t in range(T):
            p_before = p.clone()
            pu = F.gelu(self.updater(p))
            p = p + pu
            if self.comm is not None:
                p = self.comm(p)
            total_drift += (p - p_before)

        # Mean pool → decode
        final = p.mean(dim=1)
        logits = self.lm_head(final)

        da = drift_alignment(total_drift) if K > 1 else 0.0
        dissim = particle_dissim(p) if K > 1 else 0.0
        return logits, p, {"drift_align": da, "dissim": dissim}

# ================================================================
# Standard GPT-2 (no MPLR) — predict from last hidden state
# ================================================================
class GPT2Standard(nn.Module):
    def __init__(self, gpt2_lm):
        super().__init__()
        self.gpt2 = gpt2_lm.transformer
        self.lm_head = gpt2_lm.lm_head
        self.d = self.gpt2.config.hidden_size
        for p in self.parameters(): p.requires_grad = True

    def forward(self, input_ids):
        B, S = input_ids.shape
        pos_ids = torch.arange(S, device=input_ids.device).unsqueeze(0)
        input_emb = self.gpt2.wte(input_ids)
        hidden_states = input_emb + self.gpt2.wpe(pos_ids)
        out = self.gpt2(inputs_embeds=hidden_states)
        last_hidden = out.last_hidden_state[:, -1, :]  # [B, d]
        logits = self.lm_head(last_hidden)
        return logits, None, {"drift_align": 0.0, "dissim": 0.0}

# ================================================================
# Data (same as before)
# ================================================================
CHARS = " 0123456789-=+*|,abcdefghijklmnopqrstuvwxyz"
C2I = {c:i for i,c in enumerate(CHARS)}
VOCAB = 50257  # GPT-2 vocab size
GPT2_VOCAB = 50257

def gen_arithmetic(N, num, lo, hi):
    data = []
    for _ in range(num):
        x = lo + int(np.random.random() * (hi - lo + 1))
        parts = [f"x0={x}"]
        for _ in range(N):
            op = np.random.choice(["+", "-", "*"])
            v = lo + int(np.random.random() * (hi - lo + 1))
            if op == "+": x += v
            elif op == "-": x -= v
            else: x *= v
            parts.append(f"{op}{v}")
        data.append(",".join(parts) + "|" + str(x) + "|")
    return data

# Use GPT-2 tokenizer for proper tokenization
def tokenize_data(texts, tokenizer, max_len=64):
    enc = tokenizer(texts, padding='max_length', truncation=True,
                    max_length=max_len, return_tensors='pt')
    return enc['input_ids']

# ================================================================
# Training
# ================================================================
def train_model(model, input_ids_list, n_steps=200, lr=1e-3, batch_size=8):
    """Train on list of tokenized sequences."""
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    losses, dissims = [], []
    n = len(input_ids_list)
    n_train = int(n * 0.8)
    train_ids = input_ids_list[:n_train]

    for step in range(n_steps):
        # Random batch
        idx = torch.randint(0, len(train_ids), (batch_size,))
        batch = torch.stack([train_ids[i] for i in idx]).to(device)
        ids = batch[:, :-1]  # input
        targets = batch[:, -1]  # predict last token

        logits, particles, di = model(ids)
        loss = F.cross_entropy(logits, targets)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
        dissims.append(di.get("dissim", 0))

    return sum(losses[-20:])/20, sum(dissims[-10:])/10 if dissims else 0

# ================================================================
# Main
# ================================================================
def main():
    print("="*72)
    print("  ROUND 5: GPT-2 Fine-Tuning (Minimal, Robust)")
    print("="*72)

    # Load GPT-2
    print("\n  Loading GPT-2-small...")
    from transformers import GPT2LMHeadModel, GPT2Tokenizer
    gpt2_lm = GPT2LMHeadModel.from_pretrained("gpt2").to(device)
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    for p in gpt2_lm.parameters(): p.requires_grad = False
    print(f"  GPT-2 loaded: {sum(p.numel() for p in gpt2_lm.parameters()):,} params")
    print(f"  VRAM: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")

    # Generate arithmetic data
    raw_data = gen_arithmetic(8, 300, 1, 100)
    print(f"  Data: {len(raw_data)} arithmetic samples")

    # Tokenize
    print("  Tokenizing...")
    all_ids = tokenize_data(raw_data, tokenizer, max_len=48)
    print(f"  Tokenized: {all_ids.shape}")

    # Experiment configs
    configs = [
        ("GPT-2 Standard (no MPLR)", "standard"),
        ("GPT-2 + NoCT", "none"),
        ("GPT-2 + CT(QKV)", "ct"),
        ("GPT-2 + AddNoise", "addnoise"),
    ]

    print(f"\n  {'Mode':30s} {'TrLoss':>8s} {'dissim':>8s} {'State':>10s} {'Trainable':>12s} {'Time':>8s}")
    print("-"*82)

    for name, mode in configs:
        torch.manual_seed(42); np.random.seed(42)

        if mode == "standard":
            for p in gpt2_lm.parameters(): p.requires_grad = True
            model = GPT2Standard(gpt2_lm).to(device)
            n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            lr = 5e-5
        else:
            for p in gpt2_lm.parameters(): p.requires_grad = False
            model = GPT2MPLR(gpt2_lm, K=8, T=3, comm_mode=mode).to(device)
            n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            lr = 1e-3

        t0 = time.time()
        train_loss, dissim = train_model(model, all_ids, n_steps=150,
                                          lr=lr, batch_size=4)
        elapsed = time.time() - t0

        state = "COLLAPSED" if dissim < 0.05 else ("DIVERSE" if dissim > 0.1 else "N/A" if mode=="standard" else "INTERMED")
        print(f"  {name:30s} {train_loss:8.4f} {dissim:8.4f} {state:>10s} {n_trainable:>12,} {elapsed:>7.1f}s")

    print(f"\n  Total time: {time.time()-t0_total:.1f}s")
    print(f"  Peak VRAM: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")
    print(f"\n{'='*72}")
    print("  ROUND 5 COMPLETE")
    print(f"  GPT-2 (124M) training comparison: standard vs NoCT vs CT vs AddNoise")
    print(f"{'='*72}")

if __name__ == "__main__":
    main()
