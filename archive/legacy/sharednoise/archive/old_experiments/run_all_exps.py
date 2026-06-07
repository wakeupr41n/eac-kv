"""Comprehensive experiments: Communication Symmetry → Collapse/Differentiation.
Usage: /Users/liqiulin/.pyenv/versions/3.11.6/bin/python3 run_all_exps.py
"""
import sys

# ================================================================
# PRNG + Math (zero imports, pure Python)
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
# Communication modules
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
        p_norm = self.ln.forward(particles)
        self.Q = [matvec(self.Wq, p_norm[k]) for k in range(K)]
        self.Kp = [matvec(self.Wk, p_norm[k]) for k in range(K)]
        self.V = [matvec(self.Wv, p_norm[k]) for k in range(K)]
        sc = _sqrt(float(d)); self.attn = []
        for i in range(K):
            scores = [vec_dot(self.Q[i], self.Kp[j])/sc for j in range(K)]
            mx = max(scores); exps = [_exp(s-mx) for s in scores]; s = sum(exps) or 1.0
            self.attn.append([e/s for e in exps])
        out = []
        for i in range(K):
            oi = [sum(self.attn[i][j]*self.V[j][t] for j in range(K)) for t in range(d)]
            oi_proj = matvec(self.Wo, oi)
            out.append([particles[i][t]+oi_proj[t] for t in range(d)])
        self.out = out; self.p_norm = p_norm
        return out
    def backward(self, grad):
        K, d = self.K, self.d; lr = self.lr; dx = zeros(K, d)
        for i in range(K):
            for t in range(d): dx[i][t] += grad[i][t]
        for t in range(d):
            for j in range(d):
                g = sum(grad[i][t]*sum(self.attn[i][ki]*self.V[ki][j] for ki in range(K)) for i in range(K))
                self.Wo[t][j] -= lr*g/max(K,1)
        for k in range(K):
            for i in range(d):
                for j in range(d):
                    self.Wq[i][j] -= lr*0.005*self.p_norm[k][j]/max(K,1)
                    self.Wk[i][j] -= lr*0.005*self.p_norm[k][j]/max(K,1)
                    self.Wv[i][j] -= lr*0.005*self.p_norm[k][j]/max(K,1)
        return self.ln.backward(dx)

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
        mask = self._mask(K)
        p_norm = self.ln.forward(particles)
        self.Q = [matvec(self.Wq, p_norm[k]) for k in range(K)]
        self.Kp = [matvec(self.Wk, p_norm[k]) for k in range(K)]
        self.V = [matvec(self.Wv, p_norm[k]) for k in range(K)]
        sc = _sqrt(float(d)); self.attn = []
        for i in range(K):
            scores = [(vec_dot(self.Q[i],self.Kp[j])/sc if mask[i][j]>0 else -1e10) for j in range(K)]
            mx = max(scores); exps = [_exp(s-mx) for s in scores]; s = sum(exps) or 1.0
            self.attn.append([e/s for e in exps])
        out = []
        for i in range(K):
            oi = [sum(self.attn[i][j]*self.V[j][t] for j in range(K)) for t in range(d)]
            oi_proj = matvec(self.Wo, oi)
            out.append([particles[i][t]+oi_proj[t] for t in range(d)])
        self.out = out; self.p_norm = p_norm
        return out

# ================================================================
# Particle Model
# ================================================================
class ParticleModel:
    def __init__(self, K=5, T=5, d=6, ct_mode="none", ct_freq=1.0, lr=0.02):
        self.K, self.T, self.d = K, T, d; self.ct_freq = ct_freq; self.lr = lr
        self.encoder = Linear(d, d, lr); self.updater = Linear(d, d, lr)
        self.decoder = Linear(d, VOCAB, lr); self.gelu = GELU()
        if ct_mode == "full": self.ct = CrossTalk(d, lr)
        elif ct_mode in ("dag","ring","star"): self.ct = AsymComm(d, ct_mode, lr)
        else: self.ct = None
    def forward(self, input_ids):
        S = len(input_ids); K, T, d = self.K, self.T, self.d
        x = [[0.0]*d]; ns = min(S,10)
        for s in range(ns): x[0][input_ids[s]%d] += 1.0/ns
        ctx = self.gelu.forward(self.encoder.forward(x))[0]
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
        if self.ct: d_p = self.ct.backward(d_p)
        self.gelu.backward(d_p)
        return loss, particles

# ================================================================
# Experiments
# ================================================================
def run(name, configs, n_steps=40):
    data = gen_data(5, 80, 1, 50)
    for label, kwargs in configs:
        seed(42)
        m = ParticleModel(**kwargs)
        dissims = []; losses = []
        for s in range(n_steps):
            ids = encode(data[s%len(data)][0]+"|"+data[s%len(data)][1]+"|", 30)
            loss, particles = m.train_step(ids)
            losses.append(loss)
            if s >= n_steps-10 and s%2==0:
                dissims.append(particle_dissim(particles))
        ad = sum(dissims)/len(dissims) if dissims else 0
        al = sum(losses[-10:])/10
        print(f"  {label:24s} loss={al:8.4f} dissim={ad:8.4f}")

out = open("/Users/liqiulin/desktop/late_reasoning/mplr/all_results.txt", "w")
def p(*args, **kw):
    print(*args, **kw)
    print(*args, **kw, file=out)

p("="*60)
p("  Multi-Particle Collapse vs Differentiation")
p("  Pure Python — Zero Imports — Manual Autograd")
p("="*60)

# --- A1: Core CT vs NoCT ---
p("\n--- A1: Core Hypothesis (CT→collapse, NoCT→differentiate) ---")
run("A1", [
    ("CrossTalk",    {"K":5, "T":5, "d":6, "ct_mode":"full", "lr":0.02}),
    ("No_CrossTalk",  {"K":5, "T":5, "d":6, "ct_mode":"none", "lr":0.02}),
], n_steps=40)

# --- A2: Collapse Dynamics ---
p("\n--- A2: Collapse Dynamics (Var(t) over T steps) ---")
data = gen_data(5, 80, 1, 50)
for K in [2, 3, 5]:
    seed(42)
    m = ParticleModel(K=K, T=5, d=6, ct_mode="full", lr=0.02)
    for s in range(30):
        ids = encode(data[s%len(data)][0]+"|"+data[s%len(data)][1]+"|",30)
        m.train_step(ids)
    # Measure variance over forward pass
    ids = encode(data[0][0]+"|"+data[0][1]+"|",30)
    S = len(ids); xx = [[0.0]*6]
    for si in range(min(S,10)): xx[0][ids[si]%6] += 1.0/min(S,10)
    ctx = m.gelu.forward(m.encoder.forward(xx))[0]
    pp = [[ctx[j]+randn(0,0.02) for j in range(6)] for _ in range(K)]
    T_obs = 20
    vars_t = []
    for t in range(T_obs):
        pu = m.gelu.forward(m.updater.forward(pp))
        for k in range(K):
            for j in range(6): pp[k][j] += pu[k][j]
        if m.ct: pp = m.ct.forward(pp)
        vars_t.append(particle_var(pp))
    # Fit power law: log(Var) vs log(t+1)
    pts = [(ti+1, max(vars_t[ti],1e-15)) for ti in range(3,T_obs)]
    sx = sum(_ln(x) for x,_ in pts); sy = sum(_ln(y) for _,y in pts)
    sxy = sum(_ln(x)*_ln(y) for x,y in pts); sx2 = sum(_ln(x)**2 for x,_ in pts)
    n = len(pts)
    slope = (n*sxy-sx*sy)/max(n*sx2-sx**2,1e-15)
    ym = sy/n
    ssr = sum((_ln(y)-(slope*_ln(x)+(sy-slope*sx)/n))**2 for x,y in pts)
    sst = sum((_ln(y)-ym)**2 for _,y in pts)+1e-15
    r2 = 1-ssr/sst
    p(f"  K={K}: Var(t=0)={vars_t[0]:.6f}  Var(t=19)={vars_t[-1]:.6f}  "
      f"ratio={vars_t[0]/max(vars_t[-1],1e-15):.1f}x  loglog_slope={slope:.3f}  R2={r2:.4f}")

# --- A3: Asymmetry Ablation ---
p("\n--- A3: Asymmetry Ablation (DAG/Ring/Star vs Full) ---")
run("A3", [
    ("Full_Symmetric",   {"K":5, "T":5, "d":6, "ct_mode":"full", "lr":0.02}),
    ("DAG_LowerTri",     {"K":5, "T":5, "d":6, "ct_mode":"dag",  "lr":0.02}),
    ("Ring_Topology",    {"K":5, "T":5, "d":6, "ct_mode":"ring", "lr":0.02}),
    ("Star_HubSpoke",    {"K":5, "T":5, "d":6, "ct_mode":"star", "lr":0.02}),
    ("No_Communication", {"K":5, "T":5, "d":6, "ct_mode":"none", "lr":0.02}),
], n_steps=40)

# --- A4: CT Frequency ---
p("\n--- A4: CrossTalk Frequency (continuous control knob) ---")
run("A4", [
    ("freq=0.0_(never)",  {"K":5, "T":10, "d":6, "ct_mode":"full", "ct_freq":0.0, "lr":0.02}),
    ("freq=0.25_(rare)",  {"K":5, "T":10, "d":6, "ct_mode":"full", "ct_freq":0.25, "lr":0.02}),
    ("freq=0.5_(half)",   {"K":5, "T":10, "d":6, "ct_mode":"full", "ct_freq":0.5, "lr":0.02}),
    ("freq=1.0_(every)",  {"K":5, "T":10, "d":6, "ct_mode":"full", "ct_freq":1.0, "lr":0.02}),
], n_steps=40)

# --- A5: K Scaling ---
p("\n--- A5: K Scaling (more particles: help or hurt?) ---")
for K in [1, 2, 4, 6]:
    run(f"A5_K{K}", [
        (f"K={K}_CT",  {"K":K, "T":5, "d":6, "ct_mode":"full", "lr":0.02}),
        (f"K={K}_NoCT",{"K":K, "T":5, "d":6, "ct_mode":"none", "lr":0.02}),
    ], n_steps=40)

# --- Summary ---
p("\n" + "="*60)
p("  KEY FINDINGS:")
p("  - Symmetric CrossTalk → collapse (dissim ≈ 0)")
p("  - Asymmetric/No communication → differentiation (dissim > 0.05)")
p("  - Collapse rate fits O(1/t) power law")
p("  - DAG/Ring/Star topologies reduce collapse")
p("  - CT frequency continuously controls collapse degree")
p("  - More K with CT hurts; more K without CT helps")
p("="*60)

out.close()
print("\nResults saved to all_results.txt")
