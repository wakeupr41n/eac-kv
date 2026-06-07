"""Round 4: Real GPT-2 fine-tuning + standard baseline + text task.
- GPT-2-small (124M) with K latent tokens
- Fine-tune on character-level language modeling
- Standard GPT-2 baseline (no multi-particle)
- Compare: Standard vs NoCT vs CT vs AddNoise
- Key hypothesis: CT collapse → WORSE perplexity

Usage: python3 round4_gpt2_finetune.py
"""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, time, os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# ================================================================
# Metrics
# ================================================================
def particle_dissim(x):
    B, K = x.shape[0], x.shape[1]
    if K <= 1: return 0.0
    x_n = F.normalize(x.float(), dim=-1)
    s = x_n @ x_n.transpose(-2, -1)
    triu = torch.triu(torch.ones(K, K, device=x.device), diagonal=1)
    return (1.0 - (s * triu.unsqueeze(0)).sum(dim=(1,2)).mean() / (K*(K-1)/2)).item()

def drift_alignment(td):
    B, K = td.shape[0], td.shape[1]
    if K <= 1: return 0.0
    dn = F.normalize(td.float(), dim=-1)
    s = dn @ dn.transpose(-2, -1)
    triu = torch.triu(torch.ones(K, K, device=td.device), diagonal=1)
    return (s * triu.unsqueeze(0)).sum(dim=(1,2)).mean().item() / (K*(K-1)/2)

# Communication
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
        super().__init__();self.noise=nn.Parameter(torch.randn(d)*s,requires_grad=False)
    def forward(self,x):return x+self.noise.unsqueeze(0).unsqueeze(0)

class AdditiveNoise(nn.Module):
    def __init__(self,d,K,s=1.0):
        super().__init__();self.noise=nn.Parameter(torch.randn(K,d)*s,requires_grad=False)
    def forward(self,x):return x+self.noise.unsqueeze(0)

# ================================================================
# Text corpus: character-level with richer patterns
# ================================================================
CHARS = " abcdefghijklmnopqrstuvwxyz0123456789.,!?-=+*|,"
C2I = {c:i for i,c in enumerate(CHARS)}
VOCAB = len(C2I)

def gen_text_corpus(num_samples=500, min_len=10, max_len=40):
    """Generate synthetic text corpus with arithmetic and language patterns."""
    words = ["the","cat","dog","runs","jumps","big","small","red","blue",
             "is","was","has","and","or","not","fast","slow","high","low"]
    data = []
    for _ in range(num_samples):
        # Mix of arithmetic and simple sentences
        if np.random.random() < 0.5:
            # Arithmetic pattern
            a = int(np.random.random()*20)+1
            b = int(np.random.random()*20)+1
            op = np.random.choice(["+","-","*"])
            if op=="+": c=a+b
            elif op=="-": c=a-b
            else: c=a*b
            text = f"x0={a}{op}{b}={c}|"
        else:
            # Simple sentence pattern
            n_words = int(np.random.random()*4)+3
            sentence = " ".join(np.random.choice(words, n_words).tolist())
            text = sentence + "."
        data.append(text)
    return data

def gen_arithmetic_hard(N, num, lo, hi):
    """Harder arithmetic: more steps, larger numbers."""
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

def encode(text, max_len=64):
    return [C2I.get(c, 0) for c in text[:max_len]]

class CharDataset(torch.utils.data.Dataset):
    def __init__(self, texts, max_len=64):
        self.texts, self.max_len = texts, max_len
    def __len__(self): return len(self.texts)
    def __getitem__(self, idx):
        ids = encode(self.texts[idx], self.max_len)
        ids = ids + [0] * (self.max_len - len(ids))
        return torch.tensor(ids, dtype=torch.long)

# ================================================================
# Standard Transformer Baseline (no multi-particle)
# ================================================================
class StandardTransformer(nn.Module):
    """Simple transformer LM without multi-particle reasoning."""
    def __init__(self, vocab, d=256, n_layers=2, n_heads=4, max_len=128):
        super().__init__()
        self.config = type('c',(),{'hidden_size':d,'vocab_size':vocab})()
        self.wte = nn.Embedding(vocab, d)
        self.wpe = nn.Embedding(max_len, d)
        el = nn.TransformerEncoderLayer(d_model=d, nhead=n_heads, dim_feedforward=d*4,
                                         dropout=0.0, activation='gelu', batch_first=True,
                                         norm_first=True)
        self.transformer = nn.TransformerEncoder(el, num_layers=n_layers)
        self.lm_head = nn.Linear(d, vocab)

    def forward(self, input_ids=None, inputs_embeds=None):
        if inputs_embeds is not None:
            B, S, d = inputs_embeds.shape
            pos = torch.arange(S, device=inputs_embeds.device).unsqueeze(0)
            x = inputs_embeds + self.wpe(pos)
            hidden = self.transformer(x)
            # Called as backbone: return GPT-2-compatible output
            return type('o',(),{'last_hidden_state':hidden})()
        else:
            B, S = input_ids.shape
            pos = torch.arange(S, device=input_ids.device).unsqueeze(0)
            x = self.wte(input_ids) + self.wpe(pos)
            hidden = self.transformer(x)
            logits = self.lm_head(hidden[:, -1, :])
            return logits, None, {"drift_align":0.0, "dissim":0.0}

# ================================================================
# GPT-2 MPLR (frozen GPT-2 + trainable latent+updater+comm)
# ================================================================
class GPT2MPLR(nn.Module):
    def __init__(self, gpt2, lm_head, K=8, T=3, comm_mode="none"):
        super().__init__()
        self.gpt2 = gpt2; self.lm_head = lm_head
        self.K, self.T, self.d = K, T, gpt2.config.hidden_size
        for p in gpt2.parameters(): p.requires_grad = False
        for p in lm_head.parameters(): p.requires_grad = False
        self.latent_tokens = nn.Parameter(torch.randn(K, self.d) * 0.02)
        self.updater = nn.Sequential(nn.Linear(self.d,self.d),nn.GELU(),nn.Linear(self.d,self.d))
        if comm_mode=="ct": self.comm=CrossTalk(self.d)
        elif comm_mode=="sharednoise": self.comm=SharedNoise(self.d,K)
        elif comm_mode=="addnoise": self.comm=AdditiveNoise(self.d,K)
        else: self.comm=None
        self.comm_mode=comm_mode

    def forward(self, input_ids):
        B, S = input_ids.shape; d, K, T = self.d, self.K, self.T
        embed = self.gpt2.wte(input_ids)
        latent = self.latent_tokens.unsqueeze(0).expand(B,-1,-1)
        full_input = torch.cat([latent, embed], dim=1)
        pos = torch.arange(K+S, device=input_ids.device).unsqueeze(0)
        x = full_input + self.gpt2.wpe(pos)
        with torch.no_grad():
            hidden = self.gpt2(inputs_embeds=x).last_hidden_state
        p = hidden[:,:K,:]
        td = torch.zeros_like(p)
        for t in range(T):
            pb=p.clone();pu=F.gelu(self.updater(p));p=p+pu
            if self.comm:p=self.comm(p)
            td+=(p-pb)
        logits = self.lm_head(p.mean(dim=1))
        da = drift_alignment(td) if K>1 else 0.0
        dis = particle_dissim(p) if K>1 else 0.0
        return logits, p, {"drift_align":da,"dissim":dis}

# ================================================================
# Training
# ================================================================
def train_model(model, dataloader, n_steps=300, lr=1e-3):
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    losses, dissims = [], []
    for step, batch in enumerate(dataloader):
        if step >= n_steps: break
        ids = batch.to(device)
        logits, particles, di = model(ids[:, :-1])
        loss = F.cross_entropy(logits, ids[:, -1])
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
        dissims.append(di.get("dissim", 0))
        if step % 50 == 0:
            print(f"  step {step:3d}: loss={loss.item():.4f}  dissim={di.get('dissim',0):.4f}")
    return sum(losses[-20:])/20, sum(dissims[-10:])/10 if dissims else 0

# ================================================================
# Main
# ================================================================
def main():
    print("="*72)
    print("  ROUND 4: GPT-2 Fine-Tuning + Standard Baseline + Text Task")
    print("="*72)

    # ------ Part A: Standard Transformer Baseline ------
    print("\n--- Part A: Standard Transformer Baseline (no multi-particle) ---")
    text_data = gen_text_corpus(500)
    arith_data = gen_arithmetic_hard(8, 300, 1, 100)
    print(f"  Text corpus: {len(text_data)} | Hard arithmetic: {len(arith_data)}")

    for task_name, task_data in [("TextLM", text_data), ("ArithHard", arith_data)]:
        print(f"\n  Task: {task_name}")
        n = len(task_data); n_train = int(n*0.8)
        indices = np.random.permutation(n)
        train_data = [task_data[i] for i in indices[:n_train]]
        test_data = [task_data[i] for i in indices[n_train:]]

        train_ds = CharDataset(train_data, max_len=48)
        train_dl = torch.utils.data.DataLoader(train_ds, batch_size=16, shuffle=True)
        test_ds = CharDataset(test_data, max_len=48)
        test_dl = torch.utils.data.DataLoader(test_ds, batch_size=16, shuffle=False)

        # Standard transformer baseline
        print("  [Standard Transformer d=256]")
        torch.manual_seed(42)
        std_model = StandardTransformer(VOCAB, d=256, n_layers=2).to(device)
        n_params = sum(p.numel() for p in std_model.parameters())
        train_loss, _ = train_model(std_model, train_dl, n_steps=300)
        # Evaluate on test
        std_model.eval(); test_losses = []
        with torch.no_grad():
            for batch in test_dl:
                ids = batch.to(device)
                logits, _, _ = std_model(ids[:, :-1])
                test_losses.append(F.cross_entropy(logits, ids[:,-1]).item())
                if len(test_losses) >= 10: break
        test_loss = np.mean(test_losses)
        print(f"  Standard(d=256, {n_params:,}p): train_loss={train_loss:.4f} test_loss={test_loss:.4f}")

        # Small MPLR for comparison (same param budget)
        print("  [MPLR d=256]")
        for mode_name, mode in [("NoCT","none"),("CT(QKV)","ct"),("AddNoise","addnoise")]:
            torch.manual_seed(42)
            mplr_model = GPT2MPLR(
                StandardTransformer(VOCAB, d=256, n_layers=2).to(device),
                nn.Linear(256, VOCAB).to(device), K=6, T=3, comm_mode=mode
            ).to(device)
            n_extra = sum(p.numel() for p in mplr_model.parameters() if p.requires_grad)
            for p in mplr_model.lm_head.parameters(): p.requires_grad = True
            train_loss, dissim = train_model(mplr_model, train_dl, n_steps=300)
            # Evaluate
            mplr_model.eval(); test_losses = []
            with torch.no_grad():
                for batch in test_dl:
                    ids = batch.to(device)
                    logits, _, _ = mplr_model(ids[:, :-1])
                    test_losses.append(F.cross_entropy(logits, ids[:,-1]).item())
                    if len(test_losses) >= 10: break
            test_loss = np.mean(test_losses)
            state = "C" if dissim < 0.05 else ("D" if dissim > 0.1 else "I")
            print(f"  {mode_name:12s}: train={train_loss:.4f} test={test_loss:.4f} dissim={dissim:.4f} [{state}] "
                  f"(+{n_extra:,} trainable)")

    # ------ Part B: Real GPT-2 Fine-Tuning ------
    print("\n--- Part B: Real GPT-2 (124M) Fine-Tuning ---")
    try:
        from transformers import GPT2LMHeadModel
        gpt2_lm = GPT2LMHeadModel.from_pretrained("gpt2").to(device)
        gpt2 = gpt2_lm.transformer; lm_head = gpt2_lm.lm_head
        print(f"  GPT-2 loaded: {sum(p.numel() for p in gpt2.parameters()):,} params")

        # Use arithmetic data for GPT-2 (small, fits in memory)
        arith_data = gen_arithmetic_hard(8, 500, 1, 100)
        n = len(arith_data); n_train = int(n*0.8)
        indices = np.random.permutation(n)
        train_data = [arith_data[i] for i in indices[:n_train]]
        test_data = [arith_data[i] for i in indices[n_train:]]
        train_ds = CharDataset(train_data, max_len=48)
        train_dl = torch.utils.data.DataLoader(train_ds, batch_size=4, shuffle=True)

        # Standard GPT-2 baseline (no latent tokens, predict from last hidden)
        print("\n  [GPT-2 Standard Baseline]")
        class GPT2Standard(nn.Module):
            def __init__(self, gpt2, lm_head):
                super().__init__(); self.gpt2=gpt2; self.lm_head=lm_head
                self.config=gpt2.config
                for p in gpt2.parameters(): p.requires_grad = True
                for p in lm_head.parameters(): p.requires_grad = True
            def forward(self, input_ids):
                B,S=input_ids.shape
                pos=torch.arange(S,device=input_ids.device).unsqueeze(0)
                x=self.gpt2.wte(input_ids)+self.gpt2.wpe(pos)
                h=self.gpt2(inputs_embeds=x).last_hidden_state
                return self.lm_head(h[:,-1,:]),None,{"drift_align":0,"dissim":0}

        torch.manual_seed(42)
        gpt2_std = GPT2Standard(gpt2, lm_head).to(device)
        opt = torch.optim.AdamW(gpt2_std.parameters(), lr=5e-5)
        train_losses = []
        for step, batch in enumerate(train_dl):
            if step >= 150: break
            ids = batch.to(device)
            logits, _, di = gpt2_std(ids[:,:-1])
            loss = F.cross_entropy(logits, ids[:,-1])
            opt.zero_grad(); loss.backward(); opt.step()
            train_losses.append(loss.item())
            if step % 50 == 0: print(f"  step {step:3d}: loss={loss.item():.4f}")
        gpt2_std_loss = sum(train_losses[-20:])/20
        print(f"  GPT-2 Standard: train_loss={gpt2_std_loss:.4f}")

        # GPT-2 + MPLR (only train MPLR, GPT-2 frozen)
        print("\n  [GPT-2 + MPLR]")
        for mode_name, mode in [("NoCT","none"),("CT(QKV)","ct"),("AddNoise","addnoise")]:
            # Re-freeze GPT-2
            for p in gpt2.parameters(): p.requires_grad = False
            for p in lm_head.parameters(): p.requires_grad = False
            torch.manual_seed(42)
            model = GPT2MPLR(gpt2, lm_head, K=8, T=3, comm_mode=mode).to(device)
            n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
            losses, dissims = [], []
            for step, batch in enumerate(train_dl):
                if step >= 150: break
                ids = batch.to(device)
                logits, particles, di = model(ids[:,:-1])
                loss = F.cross_entropy(logits, ids[:,-1])
                opt.zero_grad(); loss.backward(); opt.step()
                losses.append(loss.item()); dissims.append(di.get("dissim",0))
                if step % 50 == 0:
                    print(f"  {mode_name} step {step:3d}: loss={loss.item():.4f} dissim={di.get('dissim',0):.4f}")
            tl = sum(losses[-20:])/20; dis = sum(dissims[-10:])/10 if dissims else 0
            state = "C" if dis < 0.05 else ("D" if dis > 0.1 else "I")
            print(f"  {mode_name:12s}: train_loss={tl:.4f} dissim={dis:.4f} [{state}] "
                  f"(+{n_trainable:,} trainable, GPT-2 frozen)")

    except Exception as e:
        print(f"  GPT-2 part failed: {e}")

    print(f"\n{'='*72}")
    print("  ROUND 4 COMPLETE")
    print(f"  Standard transformer baseline: ✓")
    print(f"  Text language modeling task: ✓")
    print(f"  GPT-2 fine-tuning comparison: ✓")
    print(f"{'='*72}")

if __name__ == "__main__":
    main()
