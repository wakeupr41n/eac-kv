"""Minimal test: one CT vs one NoCT config, write results to file."""
import sys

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
    for _ in range(30): t *= x / n; r += t; n += 1
    return max(r, 0.0) if abs(t) >= 1e-12 else max(r, 0.0)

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
        B, d = len(grad), len(grad[0])
        dx = zeros(B, d)
        for b in range(B):
            for i in range(d):
                v = self.x[b][i]
                phi = 1.0/(1.0+_exp(-1.702*v))
                dx[b][i] = grad[b][i] * (phi + v*1.702*phi*(1.0-phi))
        return dx

class LayerNorm:
    def __init__(self, d, lr=0.02): self.g = [1.0]*d; self.b = [0.0]*d; self.lr = lr
    def forward(self, x):
        B, d = len(x), len(x[0]); self.x = clone(x); self.mean, self.rstd = [], []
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
        B, d = len(grad), len(grad[0]); dx = zeros(B, d)
        for bi in range(B):
            for i in range(d):
                self.g[i] -= self.lr*grad[bi][i]*(self.x[bi][i]-self.mean[bi])*self.rstd[bi]
                self.b[i] -= self.lr*grad[bi][i]
            for i in range(d):
                dx[bi][i] = sum(grad[bi][j]*self.g[j]*self.rstd[bi]*((1.0 if i==j else 0.0)-1.0/d) for j in range(d))
        return dx

class CrossTalk:
    def __init__(self, d, lr=0.02):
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

class ParticleModel:
    def __init__(self, K=5, T=5, d=6, ct=True, lr=0.02):
        self.K, self.T, self.d = K, T, d; self.lr = lr
        self.encoder = Linear(d, d, lr); self.updater = Linear(d, d, lr)
        self.decoder = Linear(d, VOCAB, lr); self.gelu = GELU()
        self.ct = CrossTalk(d, lr) if ct else None
    def forward(self, input_ids):
        S = len(input_ids); K, T, d = self.K, self.T, self.d
        x = [[0.0]*d]; ns = min(S,10)
        for s in range(ns): x[0][input_ids[s]%d] += 1.0/ns
        ctx = self.gelu.forward(self.encoder.forward(x))[0]
        p = [[ctx[j]+randn(0,0.02) for j in range(d)] for _ in range(K)]
        for t in range(T):
            pu = self.gelu.forward(self.updater.forward(p))
            for k in range(K):
                for j in range(d): p[k][j] += pu[k][j]
            if self.ct: p = self.ct.forward(p)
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

with open("/Users/liqiulin/desktop/late_reasoning/mplr/results.txt", "w") as f:
    f.write("Multi-Particle Experiment Results\n")
    f.write("="*50 + "\n")
    f.flush()

    seed(42)
    data = gen_data(5, 80, 1, 50)
    f.write(f"Data: {len(data)} N=5 chains\n")
    f.flush()

    for label, ct in [("CT_CrossTalk", True), ("NoCT", False)]:
        seed(42)
        m = ParticleModel(K=5, T=5, d=6, ct=ct, lr=0.02)
        dissims = []
        for s in range(30):
            ids = encode(data[s%len(data)][0]+"|"+data[s%len(data)][1]+"|", 30)
            loss, particles = m.train_step(ids)
            if s%5 == 0: dissims.append(particle_dissim(particles))
        ad = sum(dissims[-3:])/3 if dissims else 0
        f.write(f"{label}: loss={loss:.4f} dissim={ad:.4f}\n")
        f.flush()

    f.write("DONE\n")
    f.flush()

print("DONE - see results.txt")
