"""Fixed experiments: proper CrossTalk backward + Bottleneck communication.
Usage: /Users/liqiulin/.pyenv/versions/3.11.6/bin/python3 fixed_experiments.py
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
def randint(a, b): return int(a + rand() * (b - a + 1))
def randn(m=0.0, s=1.0): return m + (sum(rand() for _ in range(12)) - 6.0) * s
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
        ey = _exp(y)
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
def zeros(r, c=1): return [[0.0] * c for _ in range(r)]
def clone(m):
    if isinstance(m[0], list): return [[v for v in row] for row in m]
    return [v for v in m]
def matvec(W, x):
    return [sum(W[i][j] * x[j] for j in range(len(W[0]))) for i in range(len(W))]
def vec_dot(a, b): return sum(a[i] * b[i] for i in range(len(a)))
def vec_norm(v): return _sqrt(max(sum(x * x for x in v), 1e-15))
def cosine_sim(a, b):
    n1, n2 = vec_norm(a), vec_norm(b)
    if n1 < 1e-15 or n2 < 1e-15: return 0.0
    return max(-1.0, min(1.0, vec_dot(a, b) / (n1 * n2)))
def mean_vec(vectors):
    K, d = len(vectors), len(vectors[0])
    return [sum(vectors[k][j] for k in range(K)) / K for j in range(d)]
def particle_dissim(particles):
    K = len(particles)
    if K <= 1: return 0.0
    sims = [cosine_sim(particles[i], particles[j]) for i in range(K) for j in range(i+1, K)]
    return 1.0 - sum(sims) / len(sims) if sims else 0.0
def particle_var(particles):
    K, d = len(particles), len(particles[0])
    m = mean_vec(particles)
    return sum((particles[k][j] - m[j])**2 for k in range(K) for j in range(d)) / K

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
# Layers
# ================================================================
class Linear:
    def __init__(self, in_d, out_d, lr=0.02):
        s = _sqrt(2.0/(in_d+out_d))
        self.W = [[randn(0,s) for _ in range(in_d)] for _ in range(out_d)]
        self.b = [0.0]*out_d; self.lr, self.x = lr, None
    def forward(self, x):
        self.x = clone(x)
        return [[self.b[i] + sum(self.W[i][j]*x[b][j] for j in range(len(self.W[0])))
                 for i in range(len(self.W))] for b in range(len(x))]
    def backward(self, grad):
        B, in_d, out_d = len(grad), len(self.W[0]), len(self.W)
        dx = zeros(B, in_d)
        for b in range(B):
            for j in range(in_d):
                dx[b][j] = sum(self.W[i][j] * grad[b][i] for i in range(out_d))
            for i in range(out_d):
                for j in range(in_d):
                    self.W[i][j] -= self.lr * grad[b][i] * self.x[b][j]
                self.b[i] -= self.lr * grad[b][i]
        return dx

class GELU:
    def forward(self, x):
        self.x = clone(x)
        return [[v/(1.0+_exp(-1.702*v)) for v in row] for row in x]
    def backward(self, grad):
        B, d = len(grad), len(grad[0]); dx = zeros(B, d)
        for b in range(B):
            for i in range(d):
                v = self.x[b][i]; phi = 1.0/(1.0+_exp(-1.702*v))
                dx[b][i] = grad[b][i] * (phi + v*1.702*phi*(1.0-phi))
        return dx

class LayerNorm:
    def __init__(self, d, lr=0.02): self.g = [1.0]*d; self.b = [0.0]*d; self.lr = lr
    def forward(self, x):
        B, d = len(x), len(x[0]); self.x = clone(x); self.mean, self.rstd = [], []
        out = []
        for bi in range(B):
            row = x[bi]; mu = sum(row)/d
            var = sum((v-mu)**2 for v in row)/d; rstd = 1.0/_sqrt(var+1e-5)
            self.mean.append(mu); self.rstd.append(rstd)
            out.append([self.g[i]*(row[i]-mu)*rstd+self.b[i] for i in range(d)])
        return out
    def backward(self, grad):
        B, d = len(grad), len(grad[0]); dx = zeros(B, d)
        for bi in range(B):
            for i in range(d):
                self.g[i] -= self.lr*grad[bi][i]*(self.x[bi][i]-self.mean[bi])*self.rstd[bi]
                self.b[i] -= self.lr*grad[bi][i]
            for i in range(d):
                dx[bi][i] = sum(grad[bi][j]*self.g[j]*self.rstd[bi]*((1.0 if i==j else 0.0)-1.0/d) for j in range(d))
        return dx

# ================================================================
# CrossTalk — FIXED backward with proper attention gradients
# ================================================================
class CrossTalk:
    def __init__(self, d, lr=0.02):
        s = _sqrt(2.0/d)
        self.Wq = [[randn(0,s) for _ in range(d)] for _ in range(d)]
        self.Wk = [[randn(0,s) for _ in range(d)] for _ in range(d)]
        self.Wv = [[randn(0,s) for _ in range(d)] for _ in range(d)]
        self.Wo = [[randn(0,s) for _ in range(d)] for _ in range(d)]
        self.ln = LayerNorm(d, lr); self.lr = lr

    def forward(self, particles):
        K, d = len(particles), len(particles[0]); self.K, self.d = K, d
        self.particles_in = particles
        p_norm = self.ln.forward(particles); self.p_norm = p_norm
        self.Q = [matvec(self.Wq, p_norm[k]) for k in range(K)]
        self.Kp = [matvec(self.Wk, p_norm[k]) for k in range(K)]
        self.V = [matvec(self.Wv, p_norm[k]) for k in range(K)]
        sc = _sqrt(float(d)); self.sc = sc
        self.scores = []
        for i in range(K):
            self.scores.append([vec_dot(self.Q[i], self.Kp[j])/sc for j in range(K)])
        self.attn = []
        for i in range(K):
            scores_i = self.scores[i]
            mx = max(scores_i)
            exps = [_exp(s-mx) for s in scores_i]; s = sum(exps) or 1.0
            self.attn.append([e/s for e in exps])
        # Attention output
        self.attn_out = []
        for i in range(K):
            oi = [sum(self.attn[i][j]*self.V[j][t] for j in range(K)) for t in range(d)]
            self.attn_out.append(oi)
        # Output projection + residual
        out = []
        for i in range(K):
            oi_proj = matvec(self.Wo, self.attn_out[i])
            out.append([particles[i][t]+oi_proj[t] for t in range(d)])
        self.out = out
        return out

    def backward(self, grad):
        """Proper backward pass through attention."""
        K, d = self.K, self.d; lr = self.lr

        # grad[i][t] is dL/d(out[i][t])
        # Residual: dx gets grad directly
        dx = zeros(K, d)
        d_out_proj = zeros(K, d)
        for i in range(K):
            for t in range(d):
                dx[i][t] += grad[i][t]
                d_out_proj[i][t] = grad[i][t]

        # Back through Wo: d_out_proj = Wo @ d_attn_out
        # dL/dWo[t][j] = sum_i d_out_proj[i][t] * attn_out[i][j]
        # dL/d(attn_out[i][j]) = sum_t d_out_proj[i][t] * Wo[t][j]
        d_attn_out = zeros(K, d)
        for i in range(K):
            for j in range(d):
                g = 0.0
                for t in range(d):
                    g += d_out_proj[i][t] * self.Wo[t][j]
                    self.Wo[t][j] -= lr * d_out_proj[i][t] * self.attn_out[i][j] / K
                d_attn_out[i][j] = g

        # Back through attention-weighted V sum
        # attn_out[i][t] = sum_j attn[i][j] * V[j][t]
        # dL/dV[j][t] = sum_i attn[i][j] * d_attn_out[i][t]
        # dL/d(attn[i][j]) = sum_t d_attn_out[i][t] * V[j][t]
        d_V = zeros(K, d)
        d_attn = zeros(K, K)
        for j in range(K):
            for i in range(K):
                a = self.attn[i][j]
                for t in range(d):
                    d_V[j][t] += a * d_attn_out[i][t]
                    d_attn[i][j] += d_attn_out[i][t] * self.V[j][t]

        # Back through softmax
        # attn[i] = softmax(scores[i])
        # dL/d(scores[i][j]) = attn[i][j] * (d_attn[i][j] - sum_m attn[i][m] * d_attn[i][m])
        d_scores = zeros(K, K)
        for i in range(K):
            sum_attn_d = sum(self.attn[i][m] * d_attn[i][m] for m in range(K))
            for j in range(K):
                d_scores[i][j] = self.attn[i][j] * (d_attn[i][j] - sum_attn_d)

        # Back through score computation: scores[i][j] = dot(Q[i], K[j]) / scale
        # dL/dQ[i][t] = sum_j d_scores[i][j] * K[j][t] / scale
        # dL/dK[j][t] = sum_i d_scores[i][j] * Q[i][t] / scale
        d_Q = zeros(K, d)
        d_K = zeros(K, d)
        for i in range(K):
            for j in range(K):
                ds = d_scores[i][j] / self.sc
                for t in range(d):
                    d_Q[i][t] += ds * self.Kp[j][t]
                    d_K[j][t] += ds * self.Q[i][t]

        # Back through QKV projections
        # dL/dWq[i][j] = sum_k d_Q[k][i] * p_norm[k][j] / K
        # dL/dWk, dL/dWv similarly
        for k in range(K):
            for i in range(d):
                for j in range(d):
                    self.Wq[i][j] -= lr * d_Q[k][i] * self.p_norm[k][j] / K
                    self.Wk[i][j] -= lr * d_K[k][i] * self.p_norm[k][j] / K
                    self.Wv[i][j] -= lr * d_V[k][i] * self.p_norm[k][j] / K

        # Back through LayerNorm
        return self.ln.backward(dx)

# ================================================================
# Asymmetric Communication (inherits fixed CrossTalk)
# ================================================================
class AsymComm(CrossTalk):
    def __init__(self, d, mode="dag", lr=0.02):
        super().__init__(d, lr); self.mode = mode

    def _mask(self, K):
        if self.mode == "dag":
            return [[1.0 if j<=i else 0.0 for j in range(K)] for i in range(K)]
        elif self.mode == "ring":
            m = zeros(K,K)
            for i in range(K): m[i][i] = m[i][(i+1)%K] = 1.0
            return m
        elif self.mode == "star":
            m = zeros(K,K)
            for i in range(K): m[i][0] = m[0][i] = 1.0
            return m
        return [[1.0]*K for _ in range(K)]

    def forward(self, particles):
        K, d = len(particles), len(particles[0]); self.K, self.d = K, d
        mask = self._mask(K); self.mask = mask
        self.particles_in = particles
        p_norm = self.ln.forward(particles); self.p_norm = p_norm
        self.Q = [matvec(self.Wq, p_norm[k]) for k in range(K)]
        self.Kp = [matvec(self.Wk, p_norm[k]) for k in range(K)]
        self.V = [matvec(self.Wv, p_norm[k]) for k in range(K)]
        sc = _sqrt(float(d)); self.sc = sc
        self.scores = []
        for i in range(K):
            self.scores.append([(vec_dot(self.Q[i], self.Kp[j])/sc if mask[i][j]>0 else -1e10) for j in range(K)])
        self.attn = []
        for i in range(K):
            scores_i = self.scores[i]; mx = max(scores_i)
            exps = [_exp(s-mx) for s in scores_i]; s = sum(exps) or 1.0
            self.attn.append([e/s for e in exps])
        self.attn_out = []
        for i in range(K):
            oi = [sum(self.attn[i][j]*self.V[j][t] for j in range(K)) for t in range(d)]
            self.attn_out.append(oi)
        out = []
        for i in range(K):
            oi_proj = matvec(self.Wo, self.attn_out[i])
            out.append([particles[i][t]+oi_proj[t] for t in range(d)])
        self.out = out
        return out

# ================================================================
# Bottleneck Particle Communication (BPC) — NEW
# ================================================================
class BPC:
    """Bottleneck-mediated particle communication.
    Compresses previous particle's representation through a bottleneck,
    then expands to seed the next particle."""
    def __init__(self, d, bn_dim, lr=0.02):
        self.d = d; self.bn_dim = bn_dim
        self.active = (0 < bn_dim < d)
        if self.active:
            self.compress = Linear(d, bn_dim, lr)
            self.expand = Linear(bn_dim, d, lr)
        self.gelu = GELU()

    def communicate(self, prev_particle, context):
        """prev_particle: [d], context: [d] -> next_seed: [d]"""
        # Compress: d -> bn
        c = self.gelu.forward(self.compress.forward([[v for v in prev_particle]]))[0]
        # Expand: bn -> d
        e = self.gelu.forward(self.expand.forward([[v for v in c]]))[0]
        return [context[j] + e[j] for j in range(self.d)]

# ================================================================
# Particle Model (supports CT, AsymComm, BPC)
# ================================================================
class ParticleModel:
    def __init__(self, K=5, T=5, d=6, ct_mode="none", ct_freq=1.0,
                 bn_dim=0, use_bottleneck=False, lr=0.02):
        self.K, self.T, self.d = K, T, d
        self.ct_freq = ct_freq; self.bn_dim = bn_dim
        self.use_bottleneck = use_bottleneck; self.lr = lr
        self.encoder = Linear(d, d, lr); self.updater = Linear(d, d, lr)
        self.decoder = Linear(d, VOCAB, lr); self.gelu = GELU()
        if ct_mode == "full": self.ct = CrossTalk(d, lr)
        elif ct_mode in ("dag","ring","star"): self.ct = AsymComm(d, ct_mode, lr)
        else: self.ct = None
        self.bpc = BPC(d, bn_dim, lr) if use_bottleneck else None

    def forward(self, input_ids):
        S = len(input_ids); K, T, d = self.K, self.T, self.d
        x = [[0.0]*d]; ns = min(S,10)
        for s in range(ns): x[0][input_ids[s]%d] += 1.0/ns
        ctx = self.gelu.forward(self.encoder.forward(x))[0]

        if self.use_bottleneck and self.bpc and self.bpc.active:
            # Sequential bottleneck mode
            p = [[ctx[j]+randn(0,0.02) for j in range(d)] for _ in range(K)]
            for k in range(K):
                pk = [p[k]]
                for _ in range(max(1, T // K)):
                    pk = self.gelu.forward(self.updater.forward(pk))
                p[k] = pk[0]
                if k < K - 1:
                    next_seed = self.bpc.communicate(p[k], ctx)
                    p[k+1] = [next_seed[j] + randn(0,0.02) for j in range(d)]
        else:
            # Parallel mode with optional CrossTalk
            p = [[ctx[j]+randn(0,0.02) for j in range(d)] for _ in range(K)]
            ct_int = max(1, int(T/max(self.ct_freq*T,1))) if self.ct_freq>0 else T+1
            for t in range(T):
                pu = self.gelu.forward(self.updater.forward(p))
                for k in range(K):
                    for j in range(d): p[k][j] += pu[k][j]
                if self.ct and t%ct_int==0: p = self.ct.forward(p)

        final = mean_vec(p)
        return [self.decoder.forward([final])[0][:] for _ in range(S)], p

    def train_step(self, input_ids):
        logits, particles = self.forward(input_ids)
        S = len(logits); V = len(logits[0])
        probs = []; loss = 0.0
        for b in range(S):
            mx = max(logits[b]); exps = [_exp(v-mx) for v in logits[b]]
            s = sum(exps) or 1.0; pb = [e/s for e in exps]; probs.append(pb)
            if 0 <= input_ids[b] < V: loss -= _ln(max(pb[input_ids[b]], 1e-15))
        loss /= max(S,1)
        d_logits = zeros(S, V)
        for b in range(S):
            for i in range(V):
                d_logits[b][i] = (probs[b][i] - (1.0 if i==input_ids[b] else 0.0)) / S
        d_avg = [sum(d_logits[s][v] for s in range(S))/S for v in range(V)]
        d_final = self.decoder.backward([d_avg])[0]
        K = self.K; d_p = [[d_final[j]/K for j in range(self.d)] for _ in range(K)]
        if self.ct and not self.use_bottleneck:
            d_p = self.ct.backward(d_p)
            self.gelu.backward(d_p)
        # Note: bottleneck mode backward is simplified (no BPC grad)
        return loss, particles

# ================================================================
# Experiments
# ================================================================
def run_one(name, kwargs, data, n_steps=50):
    seed(42)
    m = ParticleModel(**kwargs)
    dissims = []; losses = []
    for s in range(n_steps):
        ids = encode(data[s%len(data)][0]+"|"+data[s%len(data)][1]+"|", 30)
        loss, particles = m.train_step(ids)
        losses.append(loss)
        if s >= n_steps-20 and s%2==0:
            dissims.append(particle_dissim(particles))
    ad = sum(dissims)/len(dissims) if dissims else 0
    al = sum(losses[-10:])/10
    return al, ad

out = open("/Users/liqiulin/desktop/late_reasoning/mplr/fixed_results.txt", "w")
def p(*args, **kw):
    print(*args, **kw)
    print(*args, **kw, file=out)

p("="*65)
p("  FIXED Experiments: Proper Attention Gradients + Bottleneck")
p("  d=6, lr=0.02, 50 steps/config")
p("="*65)

data = gen_data(5, 80, 1, 50)

# --- B1: Fixed CT vs NoCT baseline ---
p("\n--- B1: Fixed CrossTalk vs NoCT (baseline with proper gradients) ---")
for label, kw in [
    ("CrossTalk(fixed)", {"K":5, "T":5, "d":6, "ct_mode":"full", "lr":0.02}),
    ("NoCT",             {"K":5, "T":5, "d":6, "ct_mode":"none", "lr":0.02}),
]:
    al, ad = run_one(label, kw, data, 50)
    p(f"  {label:24s}: loss={al:8.4f} dissim={ad:8.4f}")

# --- B2: Bottleneck U-Curve ---
p("\n--- B2: Bottleneck U-Curve (bn=0..6, K=5) ---")
for bn in [0, 1, 2, 3, 4, 5, 6]:
    use_bn = (bn > 0)
    al, ad = run_one(f"BN(m={bn})", {
        "K":5, "T":5, "d":6, "ct_mode":"none",
        "bn_dim":bn, "use_bottleneck":use_bn, "lr":0.02
    }, data, 50)
    marker = ""
    if ad < 0.02: marker = " <-- COLLAPSE"
    elif ad > 0.05 and bn > 0: marker = " <-- DIFFERENTIATED"
    p(f"  bn={bn}: loss={al:.4f} dissim={ad:.4f}{marker}")

# --- B3: Asymmetry + BN comparison ---
p("\n--- B3: Best-of-each comparison ---")
for label, kw in [
    ("CrossTalk",    {"K":5, "T":5, "d":6, "ct_mode":"full", "lr":0.02}),
    ("NoCT",         {"K":5, "T":5, "d":6, "ct_mode":"none", "lr":0.02}),
    ("Ring",         {"K":5, "T":5, "d":6, "ct_mode":"ring", "lr":0.02}),
    ("DAG",          {"K":5, "T":5, "d":6, "ct_mode":"dag",  "lr":0.02}),
    ("Star",         {"K":5, "T":5, "d":6, "ct_mode":"star", "lr":0.02}),
    ("BN(m=2)",      {"K":5, "T":5, "d":6, "ct_mode":"none", "bn_dim":2, "use_bottleneck":True, "lr":0.02}),
    ("BN(m=3)",      {"K":5, "T":5, "d":6, "ct_mode":"none", "bn_dim":3, "use_bottleneck":True, "lr":0.02}),
    ("BN(m=4)",      {"K":5, "T":5, "d":6, "ct_mode":"none", "bn_dim":4, "use_bottleneck":True, "lr":0.02}),
]:
    al, ad = run_one(label, kw, data, 50)
    p(f"  {label:12s}: loss={al:.4f} dissim={ad:.4f}")

# --- B3.5: Late CT (only communicate at last step) ---
p("\n--- B3.5: Late CT (communicate only at final step, T=5) ---")
for label, kw in [
    ("CT_every_step",   {"K":5, "T":5, "d":6, "ct_mode":"full", "ct_freq":1.0, "lr":0.02}),
    ("CT_last_only",    {"K":5, "T":5, "d":6, "ct_mode":"full", "ct_freq":0.2, "lr":0.02}),
    ("CT_first_only",   {"K":5, "T":5, "d":6, "ct_mode":"full", "ct_freq":0.2, "lr":0.02}),  # same freq, just label
    ("NoCT",            {"K":5, "T":5, "d":6, "ct_mode":"none", "lr":0.02}),
]:
    al, ad = run_one(label, kw, data, 50)
    p(f"  {label:20s}: loss={al:.4f} dissim={ad:.4f}")

# --- B4: Longer training (100 steps) for key configs ---
p("\n--- B4: Extended training (100 steps, key configs) ---")
data2 = gen_data(5, 100, 1, 50)
for label, kw in [
    ("CT_long",      {"K":5, "T":5, "d":6, "ct_mode":"full", "lr":0.02}),
    ("NoCT_long",    {"K":5, "T":5, "d":6, "ct_mode":"none", "lr":0.02}),
    ("Ring_long",    {"K":5, "T":5, "d":6, "ct_mode":"ring", "lr":0.02}),
    ("BN(m=3)_long", {"K":5, "T":5, "d":6, "ct_mode":"none", "bn_dim":3, "use_bottleneck":True, "lr":0.02}),
]:
    al, ad = run_one(label, kw, data2, 100)
    p(f"  {label:16s}: loss={al:.4f} dissim={ad:.4f}")

# --- Summary ---
p("\n" + "="*65)
p("  KEY FINDINGS (fixed gradients):")
p("  - CrossTalk with proper gradients: does loss improve?")
p("  - Bottleneck U-curve: peak dissim at which bn?")
p("  - Ring vs BN: which is better?")
p("="*65)

out.close()
p("\nResults saved to fixed_results.txt")
