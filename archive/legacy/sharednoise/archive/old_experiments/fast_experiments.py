"""
Fast pure-Python experiments: Communication Symmetry → Collapse/Differentiation.
Ultra-lightweight: d=6, T=5, minimal steps. Runs in ~60s for all experiments.
"""
import sys

# ============================================================
# PRNG
# ============================================================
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

# ============================================================
# Math
# ============================================================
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

# ============================================================
# Matrix ops
# ============================================================
def zeros(r, c=1): return [[0.0] * c for _ in range(r)]
def clone(m):
    if isinstance(m[0], list): return [[v for v in row] for row in m]
    return [v for v in m]

def matvec(W, x):
    return [sum(W[i][j] * x[j] for j in range(len(W[0]))) for i in range(len(W))]

def vec_dot(a, b):
    return sum(a[i] * b[i] for i in range(len(a)))

def vec_norm(v):
    return _sqrt(max(sum(x * x for x in v), 1e-15))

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
    return 1.0 - sum(cosine_sim(particles[i], particles[j])
                     for i in range(K) for j in range(i+1, K)) / (K * (K-1) / 2)

def particle_var(particles):
    K, d = len(particles), len(particles[0])
    m = mean_vec(particles)
    return sum((particles[k][j] - m[j])**2 for k in range(K) for j in range(d)) / K

# ============================================================
# Layers
# ============================================================
class Linear:
    def __init__(self, in_d, out_d, lr=0.01):
        s = _sqrt(2.0/(in_d+out_d))
        self.W = [[randn(0,s) for _ in range(in_d)] for _ in range(out_d)]
        self.b = [0.0]*out_d
        self.lr, self.x = lr, None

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
        B, d = len(grad), len(grad[0])
        dx = zeros(B, d)
        for b in range(B):
            for i in range(d):
                v = self.x[b][i]
                phi = 1.0/(1.0+_exp(-1.702*v))
                dphi = 1.702*phi*(1.0-phi)
                dx[b][i] = grad[b][i] * (phi + v*dphi)
        return dx

class LayerNorm:
    def __init__(self, d, lr=0.01):
        self.g = [1.0]*d; self.b = [0.0]*d; self.lr = lr

    def forward(self, x):
        B, d = len(x), len(x[0])
        self.x = clone(x); self.mean, self.rstd = [], []
        out = []
        for bi in range(B):
            row = x[bi]; mu = sum(row)/d
            var = sum((v-mu)**2 for v in row)/d
            rstd = 1.0/_sqrt(var+1e-5)
            self.mean.append(mu); self.rstd.append(rstd)
            out.append([self.g[i]*(row[i]-mu)*rstd+self.b[i] for i in range(d)])
        self.out = out
        return out

    def backward(self, grad):
        B, d = len(grad), len(grad[0])
        dx = zeros(B, d)
        for bi in range(B):
            for i in range(d):
                self.g[i] -= self.lr * grad[bi][i] * (self.x[bi][i]-self.mean[bi])*self.rstd[bi]
                self.b[i] -= self.lr * grad[bi][i]
            for i in range(d):
                dx[bi][i] = sum(grad[bi][j]*self.g[j]*self.rstd[bi]*((1.0 if i==j else 0.0)-1.0/d) for j in range(d))
        return dx

# ============================================================
# CrossTalk (symmetric)
# ============================================================
class CrossTalk:
    def __init__(self, d, lr=0.01):
        s = _sqrt(2.0/d)
        self.Wq = [[randn(0,s) for _ in range(d)] for _ in range(d)]
        self.Wk = [[randn(0,s) for _ in range(d)] for _ in range(d)]
        self.Wv = [[randn(0,s) for _ in range(d)] for _ in range(d)]
        self.Wo = [[randn(0,s) for _ in range(d)] for _ in range(d)]
        self.ln = LayerNorm(d, lr); self.lr = lr

    def forward(self, particles):
        K, d = len(particles), len(particles[0])
        self.K, self.d = K, d
        p_norm = self.ln.forward(particles)
        self.Q = [matvec(self.Wq, p_norm[k]) for k in range(K)]
        self.Kp = [matvec(self.Wk, p_norm[k]) for k in range(K)]
        self.V = [matvec(self.Wv, p_norm[k]) for k in range(K)]
        sc = _sqrt(float(d))
        self.attn = []
        for i in range(K):
            scores = [vec_dot(self.Q[i], self.Kp[j])/sc for j in range(K)]
            mx = max(scores)
            exps = [_exp(s-mx) for s in scores]; s = sum(exps) or 1.0
            self.attn.append([e/s for e in exps])
        out = []
        for i in range(K):
            oi = [sum(self.attn[i][j]*self.V[j][t] for j in range(K)) for t in range(d)]
            oi_proj = matvec(self.Wo, oi)
            out.append([particles[i][t]+oi_proj[t] for t in range(d)])
        self.out = out; self.p_norm = p_norm
        return out

    def backward(self, grad):
        K, d = self.K, self.d; lr = self.lr
        dx = zeros(K, d)
        # Residual path
        for i in range(K):
            for t in range(d):
                dx[i][t] += grad[i][t]
        # Wo update (simplified)
        for t in range(d):
            for j in range(d):
                g = 0.0
                for i in range(K):
                    oi_j = sum(self.attn[i][ki]*self.V[ki][j] for ki in range(K))
                    g += grad[i][t] * oi_j
                self.Wo[t][j] -= lr * g / max(K,1)
        # QKV updates (simplified — proportional to input)
        for k in range(K):
            for i in range(d):
                for j in range(d):
                    self.Wq[i][j] -= lr * 0.005 * self.p_norm[k][j] / max(K,1)
                    self.Wk[i][j] -= lr * 0.005 * self.p_norm[k][j] / max(K,1)
                    self.Wv[i][j] -= lr * 0.005 * self.p_norm[k][j] / max(K,1)
        return self.ln.backward(dx)

# ============================================================
# Asymmetric Communication
# ============================================================
class AsymComm:
    def __init__(self, d, mode="dag", lr=0.01):
        s = _sqrt(2.0/d)
        self.Wq = [[randn(0,s) for _ in range(d)] for _ in range(d)]
        self.Wk = [[randn(0,s) for _ in range(d)] for _ in range(d)]
        self.Wv = [[randn(0,s) for _ in range(d)] for _ in range(d)]
        self.Wo = [[randn(0,s) for _ in range(d)] for _ in range(d)]
        self.ln = LayerNorm(d, lr); self.lr = lr; self.mode = mode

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
        elif self.mode == "random":
            return [[1.0 if rand()>0.4 else 0.0 for _ in range(K)] for _ in range(K)]
        return [[1.0]*K for _ in range(K)]

    def forward(self, particles):
        K, d = len(particles), len(particles[0])
        self.K, self.d = K, d; self.mask = self._mask(K)
        p_norm = self.ln.forward(particles)
        self.Q = [matvec(self.Wq, p_norm[k]) for k in range(K)]
        self.Kp = [matvec(self.Wk, p_norm[k]) for k in range(K)]
        self.V = [matvec(self.Wv, p_norm[k]) for k in range(K)]
        sc = _sqrt(float(d))
        self.attn = []
        for i in range(K):
            scores = [(vec_dot(self.Q[i],self.Kp[j])/sc if self.mask[i][j]>0 else -1e10) for j in range(K)]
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
        K, d = self.K, self.d; lr = self.lr
        dx = zeros(K, d)
        for i in range(K):
            for t in range(d): dx[i][t] += grad[i][t]
        for k in range(K):
            for i in range(d):
                for j in range(d):
                    self.Wq[i][j] -= lr*0.005*self.p_norm[k][j]/max(K,1)
                    self.Wk[i][j] -= lr*0.005*self.p_norm[k][j]/max(K,1)
                    self.Wv[i][j] -= lr*0.005*self.p_norm[k][j]/max(K,1)
        return self.ln.backward(dx)

# ============================================================
# Data
# ============================================================
OPS = [("+",0),("-",1),("*",2)]
C2I = {c:i for i,c in enumerate(" 0123456789-=+*,")}
VOCAB = len(C2I)

def gen_data(N, num, lo, hi):
    data = []
    for _ in range(num):
        x = randint(lo,hi); parts = [f"x0={x}"]; steps = []
        for _ in range(N):
            op, oi = choice(OPS); v = randint(lo,hi)
            if oi==0: x+=v
            elif oi==1: x-=v
            else: x*=v
            parts.append(f"{op}{v}"); steps.append(oi)
        data.append((",".join(parts), str(x), steps))
    return data

def encode(text, ml=30):
    return [C2I.get(c,0) for c in text[:ml]]

# ============================================================
# Particle Model (lightweight)
# ============================================================
class ParticleModel:
    def __init__(self, K=5, T=5, d=6, ct_mode="full", ct_freq=1.0, bn_dim=0, lr=0.01):
        self.K, self.T, self.d = K, T, d
        self.ct_mode, self.ct_freq, self.bn_dim = ct_mode, ct_freq, bn_dim
        self.lr = lr
        self.encoder = Linear(d, d, lr)
        self.updater = Linear(d, d, lr)
        self.decoder = Linear(d, VOCAB, lr)
        self.gelu = GELU()
        self.loss_fn = None

        if ct_mode == "full":
            self.ct = CrossTalk(d, lr)
        elif ct_mode in ("dag","ring","star","random"):
            self.ct = AsymComm(d, ct_mode, lr)
        else:
            self.ct = None

    def forward(self, input_ids):
        S = len(input_ids); K, T, d = self.K, self.T, self.d
        # Encode
        x = [[0.0]*d]
        ns = min(S,10)
        for s in range(ns): x[0][input_ids[s]%d] += 1.0/ns
        ctx = self.gelu.forward(self.encoder.forward(x))[0]
        # Init particles
        p = [[ctx[j]+randn(0,0.02) for j in range(d)] for _ in range(K)]
        # Update
        ct_int = max(1, int(T/max(self.ct_freq*T,1))) if self.ct_freq>0 else T+1
        for t in range(T):
            pu = self.gelu.forward(self.updater.forward(p))
            for k in range(K):
                for j in range(d): p[k][j] += pu[k][j]
            if self.ct and t%ct_int==0:
                p = self.ct.forward(p)
        # Decode
        final = mean_vec(p)
        logits = self.decoder.forward([final])
        return [logits[0][:] for _ in range(S)], p

    def train_step(self, input_ids):
        logits, particles = self.forward(input_ids)
        S = len(input_ids); V = len(logits[0])
        # Softmax CE loss (inline for speed)
        probs = []; loss = 0.0
        for b in range(len(logits)):
            mx = max(logits[b])
            exps = [_exp(v-mx) for v in logits[b]]; s = sum(exps) or 1.0
            pb = [e/s for e in exps]; probs.append(pb)
            if 0 <= input_ids[b] < V: loss -= _ln(max(pb[input_ids[b]],1e-15))
        loss /= max(S,1)
        # Backward through softmax
        d_logits = zeros(S, V)
        for b in range(S):
            for i in range(V):
                t = 1.0 if i==input_ids[b] else 0.0
                d_logits[b][i] = (probs[b][i]-t)/S
        # Average grad
        d_avg = [sum(d_logits[s][v] for s in range(S))/S for v in range(V)]
        # Back through decoder
        d_final = self.decoder.backward([d_avg])[0]
        # Per-particle grad
        K, d = self.K, self.d
        d_p = [[d_final[j]/K for j in range(d)] for _ in range(K)]
        # Back through CT
        grad_sym_pre = 1.0
        if K > 1:
            sims = [cosine_sim(d_p[i],d_p[j]) for i in range(K) for j in range(i+1,K)]
            grad_sym_pre = sum(sims)/len(sims) if sims else 0.0
        # Back through CT
        if self.ct:
            d_p = self.ct.backward(d_p)
        grad_sym_post = 1.0
        if K > 1:
            sims = [cosine_sim(d_p[i],d_p[j]) for i in range(K) for j in range(i+1,K)]
            grad_sym_post = sum(sims)/len(sims) if sims else 0.0
        # Back through updater
        d_up = self.gelu.backward(d_p)
        self.updater.backward(d_up)
        return loss, particles, grad_sym_pre, grad_sym_post

# ============================================================
# EXPERIMENTS
# ============================================================
def run_all(n_steps=30, d=6, T=5):
    data = gen_data(5, 80, 1, 50)
    lr = 0.02

    print("="*60)
    print("  Multi-Particle Collapse vs Differentiation")
    print(f"  d={d}, T={T}, {n_steps} steps/config, lr={lr}")
    print("="*60)

    # --- A1: Gradient Symmetry ---
    print("\n--- A1: Gradient Symmetry ---")
    print(f"  {'Config':20s} {'Loss':>8s} {'Dissim':>8s} {'GradPre':>8s} {'GradPost':>8s}")
    for name, ct_m, ct_f, bn in [
        ("CrossTalk","full",1.0,0), ("NoCT","none",0.0,0)
    ]:
        seed(42)
        m = ParticleModel(K=5, T=T, d=d, ct_mode=ct_m, ct_freq=ct_f, bn_dim=bn, lr=lr)
        dissims, gpre, gpost = [], [], []
        for s in range(n_steps):
            ids = encode(data[s%len(data)][0]+"|"+data[s%len(data)][1]+"|", 30)
            loss, p, gp1, gp2 = m.train_step(ids)
            if s%5==0: dissims.append(particle_dissim(p))
            gpre.append(gp1); gpost.append(gp2)
        ad = sum(dissims[-3:])/3 if dissims else 0
        print(f"  {name:20s} {loss:8.4f} {ad:8.4f} {sum(gpre[-10:])/10:8.4f} {sum(gpost[-10:])/10:8.4f}")

    # --- A2: Collapse Dynamics ---
    print("\n--- A2: Collapse Dynamics (Var over time, K=5, CT) ---")
    for K in [2,3,5]:
        seed(42)
        m = ParticleModel(K=K, T=25, d=d, ct_mode="full", ct_freq=1.0, lr=lr)
        for s in range(30):
            ids = encode(data[s%len(data)][0]+"|"+data[s%len(data)][1]+"|", 30)
            m.train_step(ids)
        # Measure variance trajectory
        ids = encode(data[0][0]+"|"+data[0][1]+"|", 30)
        S = len(ids); ctx_x = [[0.0]*d]
        for si in range(min(S,10)): ctx_x[0][ids[si]%d] += 1.0/min(S,10)
        ctx = m.gelu.forward(m.encoder.forward(ctx_x))[0]
        p = [[ctx[j]+randn(0,0.02) for j in range(d)] for _ in range(K)]
        vars_t = []
        for t in range(25):
            pu = m.gelu.forward(m.updater.forward(p))
            for k in range(K):
                for j in range(d): p[k][j] += pu[k][j]
            if m.ct: p = m.ct.forward(p)
            vars_t.append(particle_var(p))
        # Fit log(Var) vs log(t) for t >= 3
        pts = [(ti+1, max(vars_t[ti],1e-15)) for ti in range(3,25)]
        sx = sum(_ln(x) for x,_ in pts); sy = sum(_ln(y) for _,y in pts)
        sxy = sum(_ln(x)*_ln(y) for x,y in pts); sx2 = sum(_ln(x)**2 for x,_ in pts)
        n = len(pts); slope = (n*sxy-sx*sy)/max(n*sx2-sx**2,1e-15)
        ym = sy/n
        ssr = sum((_ln(y)-(slope*_ln(x)+(sy-slope*sx)/n))**2 for x,y in pts)
        sst = sum((_ln(y)-ym)**2 for _,y in pts)+1e-15
        r2 = 1-ssr/sst
        print(f"  K={K}: Var(0)={vars_t[0]:.6f} Var(24)={vars_t[-1]:.6f} "
              f"ratio={vars_t[0]/max(vars_t[-1],1e-15):.1f}x  log-log slope={slope:.3f}  R²={r2:.4f}")

    # --- A3: Asymmetry Ablation ---
    print("\n--- A3: Asymmetry Ablation ---")
    print(f"  {'Mode':12s} {'Loss':>8s} {'Dissim':>8s}")
    for mode in ["full","dag","ring","star"]:
        seed(42)
        m = ParticleModel(K=5, T=T, d=d, ct_mode=mode, ct_freq=1.0, lr=lr)
        dissims = []
        for s in range(n_steps):
            ids = encode(data[s%len(data)][0]+"|"+data[s%len(data)][1]+"|", 30)
            loss, p, _, _ = m.train_step(ids)
            if s%5==0: dissims.append(particle_dissim(p))
        ad = sum(dissims[-3:])/3 if dissims else 0
        print(f"  {mode:12s} {loss:8.4f} {ad:8.4f}")

    # --- A4: CT Frequency ---
    print("\n--- A4: CrossTalk Frequency ---")
    print(f"  {'Freq':>8s} {'Loss':>8s} {'Dissim':>8s}")
    for freq in [0.0, 0.3, 0.5, 1.0]:
        seed(42)
        m = ParticleModel(K=5, T=T, d=d, ct_mode="full", ct_freq=freq, lr=lr)
        dissims = []
        for s in range(n_steps):
            ids = encode(data[s%len(data)][0]+"|"+data[s%len(data)][1]+"|", 30)
            loss, p, _, _ = m.train_step(ids)
            if s%5==0: dissims.append(particle_dissim(p))
        ad = sum(dissims[-3:])/3 if dissims else 0
        print(f"  {freq:8.1f} {loss:8.4f} {ad:8.4f}")

    # --- A5: K Scaling ---
    print("\n--- A5: K Scaling ---")
    print(f"  {'K':>4s} {'Mode':8s} {'Loss':>8s} {'Dissim':>8s}")
    for K in [1,2,4,6]:
        for ct_m, ct_f, label in [("full",1.0,"CT"),("none",0.0,"NoCT")]:
            seed(42)
            m = ParticleModel(K=K, T=T, d=d, ct_mode=ct_m, ct_freq=ct_f, lr=lr)
            dissims = []
            for s in range(n_steps):
                ids = encode(data[s%len(data)][0]+"|"+data[s%len(data)][1]+"|", 30)
                loss, p, _, _ = m.train_step(ids)
                if s%5==0: dissims.append(particle_dissim(p))
            ad = sum(dissims[-3:])/3 if dissims else 0
            print(f"  {K:4d} {label:8s} {loss:8.4f} {ad:8.4f}")

    print("\n" + "="*60)
    print("  ALL EXPERIMENTS COMPLETE")
    print("="*60)

if __name__ == "__main__":
    import sys
    run_all(n_steps=30, d=6, T=5)
