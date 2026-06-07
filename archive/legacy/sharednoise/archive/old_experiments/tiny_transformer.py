"""
Tiny Transformer with Multi-Particle CrossTalk (Pure Python, CPU).
Architecture: 2-layer transformer, d=32, 2 heads, FFN 32→64→32.
Tests: CT vs NoCT → does collapse happen in a real transformer architecture?

Usage: /Users/liqiulin/.pyenv/versions/3.11.6/bin/python3 tiny_transformer.py
"""
import sys

# ================================================================
# PRNG + Math
# ================================================================
_state = 123456789
def seed(s):
    global _state; _state = s & 0xFFFFFFFF
def rand():
    global _state
    _state ^= (_state << 13) & 0xFFFFFFFF; _state ^= (_state >> 17)
    _state ^= (_state << 5) & 0xFFFFFFFF; return _state / 4294967296.0
def randn(m=0.0, s=1.0): return m + (sum(rand() for _ in range(12)) - 6.0) * s
def randint(a, b): return int(a + rand() * (b - a + 1))
def choice(s): return s[randint(0, len(s)-1)]
def _exp(x):
    if x > 20: return 485165195.0
    if x < -20: return 0.0
    r, t, n = 1.0, 1.0, 1
    for _ in range(30):
        t *= x / n; r += t; n += 1
        if abs(t) < 1e-12: break
    return max(r, 0.0)
def _ln(x):
    if x <= 0: return -1e10
    y = x - 1.0
    for _ in range(20):
        ey = _exp(y);
        if ey < 1e-10: break
        y = y - (ey - x) / max(ey, 1e-10)
    return y
def _sqrt(x):
    if x <= 0: return 0.0
    y = x
    for _ in range(20): y = (y + x / max(y, 1e-15)) * 0.5
    return y

# ================================================================
# Matrix ops
# ================================================================
def zeros(*dims):
    if len(dims) == 1:
        return [[0.0] for _ in range(dims[0])]
    elif len(dims) == 2:
        return [[0.0]*dims[1] for _ in range(dims[0])]
    elif len(dims) == 3:
        return [[[0.0]*dims[2] for _ in range(dims[1])] for _ in range(dims[0])]
    elif len(dims) == 4:
        return [[[[0.0]*dims[3] for _ in range(dims[2])] for _ in range(dims[1])] for _ in range(dims[0])]
    else:
        raise ValueError(f"zeros: unsupported {len(dims)}D")
def clone(m):
    if not isinstance(m[0], list): return [v for v in m]
    if not isinstance(m[0][0], list): return [[v for v in row] for row in m]
    if not isinstance(m[0][0][0], list): return [[[v for v in col] for col in row] for row in m]
    return [[[[v for v in cell] for cell in col] for col in row] for row in m]
def matvec(W, x):
    return [sum(W[i][j]*x[j] for j in range(len(W[0]))) for i in range(len(W))]
def matmul(A, B):
    r, c, o = len(A), len(A[0]), len(B[0])
    return [[sum(A[i][k]*B[k][j] for k in range(c)) for j in range(o)] for i in range(r)]
def transpose(M):
    r, c = len(M), len(M[0])
    return [[M[i][j] for i in range(r)] for j in range(c)]

# ================================================================
# Data
# ================================================================
OPS = [("+",0),("-",1),("*",2)]
C2I = {c:i for i,c in enumerate(" 0123456789-=+*,")}
VOCAB = len(C2I)

def gen_data(N, num, lo, hi):
    data = []
    for _ in range(num):
        x = randint(lo, hi); parts = [f"x0={x}"]; steps = []
        for _ in range(N):
            op, oi = choice(OPS); v = randint(lo, hi)
            if oi == 0: x += v
            elif oi == 1: x -= v
            else: x *= v
            parts.append(f"{op}{v}"); steps.append(oi)
        data.append((",".join(parts), str(x), steps))
    return data

def encode(text, ml=30):
    return [C2I.get(c, 0) for c in text[:ml]]

# ================================================================
# Transformer Components
# ================================================================

class LayerNorm:
    """LayerNorm for [B, S, d]"""
    def __init__(self, d, eps=1e-5):
        self.g = [1.0]*d; self.b = [0.0]*d; self.eps = eps

    def forward(self, x):
        """x: [B, S, d]"""
        B, S, d = len(x), len(x[0]), len(x[0][0])
        self.x = clone(x)
        self.mu = zeros(B, S); self.rstd = zeros(B, S)
        out = zeros(B, S, d)
        for b in range(B):
            for s in range(S):
                row = x[b][s]
                mu = sum(row)/d
                var = sum((v-mu)**2 for v in row)/d
                rstd = 1.0/_sqrt(var+self.eps)
                self.mu[b][s] = mu; self.rstd[b][s] = rstd
                for i in range(d):
                    out[b][s][i] = self.g[i]*(row[i]-mu)*rstd + self.b[i]
        return out

class Linear:
    def __init__(self, in_d, out_d, bias=True):
        s = _sqrt(2.0/(in_d+out_d))
        self.W = [[randn(0,s) for _ in range(in_d)] for _ in range(out_d)]
        self.b = [0.0]*out_d if bias else None

    def forward(self, x):
        """x: [B, in_d]. Returns [B, out_d]"""
        return [matvec(self.W, row) for row in x]

    def forward_3d(self, x):
        """x: [B, S, in_d]. Returns [B, S, out_d]"""
        B, S = len(x), len(x[0])
        out = zeros(B, S, len(self.W))
        for b in range(B):
            for s in range(S):
                out[b][s] = matvec(self.W, x[b][s])
        return out

class Embedding:
    def __init__(self, vocab_size, d):
        s = _sqrt(2.0/vocab_size)
        self.W = [[randn(0,s) for _ in range(d)] for _ in range(vocab_size)]

    def forward(self, ids):
        """ids: [B, S] ints. Returns [B, S, d]"""
        B, S = len(ids), len(ids[0])
        d = len(self.W[0])
        out = zeros(B, S, d)
        for b in range(B):
            for s in range(S):
                tok = ids[b][s]
                for j in range(d):
                    out[b][s][j] = self.W[tok][j]
        return out

class MultiHeadAttention:
    """Causal multi-head self-attention."""
    def __init__(self, d, n_heads):
        self.d = d; self.n_heads = n_heads; self.hd = d // n_heads
        s = _sqrt(2.0/d)
        self.Wq = [[randn(0,s) for _ in range(d)] for _ in range(d)]
        self.Wk = [[randn(0,s) for _ in range(d)] for _ in range(d)]
        self.Wv = [[randn(0,s) for _ in range(d)] for _ in range(d)]
        self.Wo = [[randn(0,s) for _ in range(d)] for _ in range(d)]

    def _split_heads(self, x):
        """x: [B, S, d] -> [B, n_heads, S, hd]"""
        B, S, d = len(x), len(x[0]), len(x[0][0])
        out = zeros(B, self.n_heads, S, self.hd)
        for b in range(B):
            for h in range(self.n_heads):
                for s in range(S):
                    for i in range(self.hd):
                        out[b][h][s][i] = x[b][s][h*self.hd + i]
        return out

    def _merge_heads(self, x):
        """x: [B, n_heads, S, hd] -> [B, S, d]"""
        B = len(x)
        S = len(x[0][0])
        out = zeros(B, S, self.d)
        for b in range(B):
            for h in range(self.n_heads):
                for s in range(S):
                    for i in range(self.hd):
                        out[b][s][h*self.hd + i] = x[b][h][s][i]
        return out

    def _softmax(self, scores, mask=None):
        """scores: [S, S] with optional causal mask"""
        S = len(scores)
        out = zeros(S, S)
        for i in range(S):
            mx = -1e10
            for j in range(S):
                if mask is None or mask[i][j] > 0:
                    if scores[i][j] > mx: mx = scores[i][j]
            exps = [0.0]*S; total = 0.0
            for j in range(S):
                if mask is None or mask[i][j] > 0:
                    e = _exp(scores[i][j] - mx)
                else:
                    e = 0.0
                exps[j] = e; total += e
            if total < 1e-15: total = 1.0
            for j in range(S):
                out[i][j] = exps[j]/total
        return out

    def forward(self, x):
        """x: [B, S, d]. Returns [B, S, d]"""
        B, S, d = len(x), len(x[0]), len(x[0][0])
        self.x = x; self.B, self.S = B, S

        # QKV projections
        q = zeros(B, S, d); k = zeros(B, S, d); v = zeros(B, S, d)
        for b in range(B):
            for s in range(S):
                q[b][s] = matvec(self.Wq, x[b][s])
                k[b][s] = matvec(self.Wk, x[b][s])
                v[b][s] = matvec(self.Wv, x[b][s])
        self.q, self.k, self.v = q, k, v

        # Split heads
        qh = self._split_heads(q); kh = self._split_heads(k); vh = self._split_heads(v)

        # Causal mask
        causal = zeros(S, S)
        for i in range(S):
            for j in range(S):
                causal[i][j] = 1.0 if j <= i else 0.0

        # Attention per head
        scale = _sqrt(float(self.hd))
        attn_out_h = zeros(B, self.n_heads, S, self.hd)
        self.attn_weights = zeros(B, self.n_heads, S, S)
        for b in range(B):
            for h in range(self.n_heads):
                # Compute scores
                scores = zeros(S, S)
                for i in range(S):
                    for j in range(S):
                        if causal[i][j] > 0:
                            s = 0.0
                            for t in range(self.hd):
                                s += qh[b][h][i][t] * kh[b][h][j][t]
                            scores[i][j] = s / scale
                        else:
                            scores[i][j] = -1e10
                # Softmax
                attn = self._softmax(scores, causal)
                for i in range(S):
                    for j in range(S):
                        self.attn_weights[b][h][i][j] = attn[i][j]
                # Weighted V sum
                for i in range(S):
                    for t in range(self.hd):
                        s = 0.0
                        for j in range(S):
                            s += attn[i][j] * vh[b][h][j][t]
                        attn_out_h[b][h][i][t] = s

        # Merge heads
        y = self._merge_heads(attn_out_h)

        # Output projection
        out = zeros(B, S, d)
        for b in range(B):
            for s in range(S):
                out[b][s] = matvec(self.Wo, y[b][s])
        self.out = out
        return out

class FFN:
    """Feed-forward network: d -> 4*d -> d with GELU."""
    def __init__(self, d):
        self.d = d; self.hidden = d * 2  # smaller for speed
        s1 = _sqrt(2.0/(d+self.hidden))
        s2 = _sqrt(2.0/(self.hidden+d))
        self.W1 = [[randn(0,s1) for _ in range(d)] for _ in range(self.hidden)]
        self.W2 = [[randn(0,s2) for _ in range(self.hidden)] for _ in range(d)]

    def forward(self, x):
        """x: [B, S, d]"""
        B, S, d = len(x), len(x[0]), len(x[0][0])
        self.x = x
        out = zeros(B, S, d)
        for b in range(B):
            for s in range(S):
                # W1 @ x + GELU
                h = matvec(self.W1, x[b][s])
                h_gelu = [v/(1.0+_exp(-1.702*v)) for v in h]
                # W2 @ h_gelu
                out[b][s] = matvec(self.W2, h_gelu)
        self.out = out
        return out

class TransformerBlock:
    """Pre-LN transformer block: LN -> Attn -> +residual -> LN -> FFN -> +residual."""
    def __init__(self, d, n_heads):
        self.ln1 = LayerNorm(d)
        self.attn = MultiHeadAttention(d, n_heads)
        self.ln2 = LayerNorm(d)
        self.ffn = FFN(d)

    def forward(self, x):
        """x: [B, S, d] -> [B, S, d]"""
        # Self-attention sublayer
        x_norm = self.ln1.forward(x)
        attn_out = self.attn.forward(x_norm)
        B, S, d = len(x), len(x[0]), len(x[0][0])
        x_mid = zeros(B, S, d)
        for b in range(B):
            for s in range(S):
                for i in range(d):
                    x_mid[b][s][i] = x[b][s][i] + attn_out[b][s][i]
        # FFN sublayer
        x_norm2 = self.ln2.forward(x_mid)
        ffn_out = self.ffn.forward(x_norm2)
        out = zeros(B, S, d)
        for b in range(B):
            for s in range(S):
                for i in range(d):
                    out[b][s][i] = x_mid[b][s][i] + ffn_out[b][s][i]
        self.out = out
        return out

# ================================================================
# CrossTalk for Transformer (cross-particle attention per position)
# ================================================================
class CrossTalkTransformer:
    """Cross-particle attention: for each token position, K particles attend to each other."""
    def __init__(self, d):
        s = _sqrt(2.0/d)
        self.Wq = [[randn(0,s) for _ in range(d)] for _ in range(d)]
        self.Wk = [[randn(0,s) for _ in range(d)] for _ in range(d)]
        self.Wv = [[randn(0,s) for _ in range(d)] for _ in range(d)]
        self.Wo = [[randn(0,s) for _ in range(d)] for _ in range(d)]
        self.ln = LayerNorm(d)

    def forward(self, particles):
        """particles: [K, B, S, d] -> [K, B, S, d]"""
        K, B, S, d = len(particles), len(particles[0]), len(particles[0][0]), len(particles[0][0][0])
        self.K, self.B, self.S, self.d = K, B, S, d

        # LayerNorm per particle
        p_norm = zeros(K, B, S, d)
        for k in range(K):
            p_norm[k] = self.ln.forward(particles[k])
        self.p_norm = p_norm

        # QKV projections per particle, per position
        self.Q = zeros(K, B, S, d); self.Kp = zeros(K, B, S, d); self.V = zeros(K, B, S, d)
        for k in range(K):
            for b in range(B):
                for s in range(S):
                    self.Q[k][b][s] = matvec(self.Wq, p_norm[k][b][s])
                    self.Kp[k][b][s] = matvec(self.Wk, p_norm[k][b][s])
                    self.V[k][b][s] = matvec(self.Wv, p_norm[k][b][s])

        # Cross-particle attention per batch, per position
        scale = _sqrt(float(d))
        self.attn = zeros(K, B, S, K)  # [k, b, s, j] = attn of particle k to j at (b,s)
        for k in range(K):
            for b in range(B):
                for s in range(S):
                    scores = [sum(self.Q[k][b][s][t]*self.Kp[j][b][s][t] for t in range(d))/scale for j in range(K)]
                    mx = max(scores)
                    exps = [_exp(sc-mx) for sc in scores]; total = sum(exps) or 1.0
                    for j in range(K):
                        self.attn[k][b][s][j] = exps[j]/total

        # Attention output
        out = zeros(K, B, S, d)
        for k in range(K):
            for b in range(B):
                for s in range(S):
                    # Weighted V sum
                    oi = [0.0]*d
                    for j in range(K):
                        a = self.attn[k][b][s][j]
                        for t in range(d):
                            oi[t] += a * self.V[j][b][s][t]
                    # Output projection + residual
                    oi_proj = matvec(self.Wo, oi)
                    for t in range(d):
                        out[k][b][s][t] = particles[k][b][s][t] + oi_proj[t]
        self.out = out
        return out

# ================================================================
# Multi-Particle Transformer
# ================================================================
class MultiParticleTransformer:
    def __init__(self, K=3, d=32, n_heads=2, n_layers=2, vocab_size=VOCAB, ct=True):
        self.K, self.d, self.n_layers = K, d, n_layers
        self.ct = ct

        self.embedding = Embedding(vocab_size, d)
        self.blocks = [TransformerBlock(d, n_heads) for _ in range(n_layers)]
        if ct:
            self.ct_layers = [CrossTalkTransformer(d) for _ in range(n_layers)]
        else:
            self.ct_layers = [None]*n_layers
        self.ln_f = LayerNorm(d)
        self.lm_head_W = [[randn(0,_sqrt(2.0/(d+vocab_size))) for _ in range(d)] for _ in range(vocab_size)]

    def forward(self, input_ids):
        """input_ids: [B, S]. Returns logits [B, S, V]."""
        B, S = len(input_ids), len(input_ids[0])
        K, d = self.K, self.d

        # Embed tokens
        emb = self.embedding.forward(input_ids)  # [B, S, d]

        # Initialize K particles from embedding + noise
        particles = zeros(K, B, S, d)  # [K, B, S, d]
        for k in range(K):
            for b in range(B):
                for s in range(S):
                    for i in range(d):
                        particles[k][b][s][i] = emb[b][s][i] + randn(0, 0.02)

        # Process through transformer blocks
        for layer_idx in range(self.n_layers):
            # Each particle through the shared transformer block
            for k in range(K):
                particles[k] = self.blocks[layer_idx].forward(particles[k])
            # CrossTalk between particles
            if self.ct_layers[layer_idx] is not None:
                particles = self.ct_layers[layer_idx].forward(particles)

        # Decode: mean particle -> logits
        final = zeros(B, S, d)  # mean over particles
        for b in range(B):
            for s in range(S):
                for i in range(d):
                    s_val = 0.0
                    for k in range(K):
                        s_val += particles[k][b][s][i]
                    final[b][s][i] = s_val / K

        # LayerNorm + LM head
        final_norm = self.ln_f.forward(final)
        logits = zeros(B, S, VOCAB)
        for b in range(B):
            for s in range(S):
                logits[b][s] = matvec(self.lm_head_W, final_norm[b][s])

        return logits, particles

# ================================================================
# Particle dissimilarity (cosine distance, averaged over batch & seq)
# ================================================================
def particle_dissim(particles):
    """particles: [K, B, S, d]"""
    K, B, S, d = len(particles), len(particles[0]), len(particles[0][0]), len(particles[0][0][0])
    if K <= 1: return 0.0
    # Average each particle over batch and sequence -> [K, d]
    avg_p = zeros(K, d)
    for k in range(K):
        for i in range(d):
            s_val = 0.0
            for b in range(B):
                for si in range(S):
                    s_val += particles[k][b][si][i]
            avg_p[k][i] = s_val / (B*S)
    # Pairwise cosine similarity
    sims = []
    for ki in range(K):
        for kj in range(ki+1, K):
            dot = sum(avg_p[ki][i]*avg_p[kj][i] for i in range(d))
            n1 = _sqrt(max(sum(v*v for v in avg_p[ki]), 1e-15))
            n2 = _sqrt(max(sum(v*v for v in avg_p[kj]), 1e-15))
            sim = max(-1.0, min(1.0, dot/(n1*n2)))
            sims.append(sim)
    return 1.0 - sum(sims)/len(sims) if sims else 0.0

# ================================================================
# Loss and training
# ================================================================
def cross_entropy_loss_softmax(logits, targets):
    """logits: [B, S, V], targets: [B, S]"""
    B, S, V = len(logits), len(logits[0]), len(logits[0][0])
    loss = 0.0; count = 0
    for b in range(B):
        for s in range(S):
            row = logits[b][s]
            mx = max(row)
            exps = [_exp(v-mx) for v in row]; total = sum(exps) or 1.0
            t = targets[b][s]
            if 0 <= t < V:
                prob = max(exps[t]/total, 1e-15)
                loss -= _ln(prob)
                count += 1
    return loss / max(count, 1)

# ================================================================
# Main experiment
# ================================================================
if __name__ == "__main__":
    out = open("/Users/liqiulin/desktop/late_reasoning/mplr/transformer_results.txt", "w")
    def p(*args, **kw):
        print(*args, **kw)
        print(*args, **kw, file=out)

    p("="*60)
    p("  Tiny Transformer: Multi-Particle Collapse Test")
    p("  d=32, 2 layers, 2 heads, K=3 particles")
    p("="*60)

    seed(42)
    data = gen_data(5, 60, 1, 50)
    p(f"Data: {len(data)} N=5 chains")

    for label, ct in [("CT_CrossTalk", True), ("NoCT", False)]:
        seed(42)
        model = MultiParticleTransformer(K=3, d=32, n_heads=2, n_layers=2, ct=ct)

        losses = []; dissims = []
        n_steps = 20  # fewer steps for larger model
        for step in range(n_steps):
            idx = step % len(data)
            text = data[idx][0] + "|" + data[idx][1] + "|"
            ids = encode(text, 20)

            # Forward: B=1, S=len(ids)
            B = 1; S = len(ids)
            input_ids = [[ids[s] for s in range(S)]]
            targets = [[ids[s] for s in range(S)]]

            logits, particles = model.forward(input_ids)
            loss = cross_entropy_loss_softmax(logits, targets)
            losses.append(loss)
            dissims.append(particle_dissim(particles))

            if step % 5 == 0 or step == n_steps-1:
                p(f"  {label} step {step:3d}: loss={loss:.4f} dissim={dissims[-1]:.4f}")

        avg_loss = sum(losses[-5:])/5
        avg_dissim = sum(dissims[-5:])/5
        p(f"  {label} FINAL: loss={avg_loss:.4f} dissim={avg_dissim:.4f}")
        p("")

    p("="*60)
    p("  KEY FINDINGS (Tiny Transformer):")
    p("  - Does CT cause collapse in transformer architecture?")
    p("  - Does NoCT maintain differentiation?")
    p("  - This is the bridge between d=6 linear and GPT-2 124M")
    p("="*60)
    out.close()
    p("\nResults saved to transformer_results.txt")
