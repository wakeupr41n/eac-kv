"""Final experiments: isolate QKV harm from symmetry harm.
Usage: /Users/liqiulin/.pyenv/versions/3.11.6/bin/python3 final_experiments.py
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
def grad_similarity(per_particle_grads):
    """Mean pairwise cosine similarity of per-particle gradients."""
    K = len(per_particle_grads)
    if K <= 1: return 0.0
    sims = [cosine_sim(per_particle_grads[i], per_particle_grads[j])
            for i in range(K) for j in range(i+1, K)]
    return sum(sims) / len(sims) if sims else 0.0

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
# Layers (Linear, GELU, LayerNorm — identical to fixed_experiments)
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
# Communication Modes
# ================================================================

# --- Mode 1: Standard CrossTalk (QKV + softmax, symmetric) ---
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

    def backward(self, grad):
        K, d = self.K, self.d; lr = self.lr
        dx = zeros(K, d); d_out_proj = zeros(K, d)
        for i in range(K):
            for t in range(d):
                dx[i][t] += grad[i][t]
                d_out_proj[i][t] = grad[i][t]
        d_attn_out = zeros(K, d)
        for i in range(K):
            for j in range(d):
                g = 0.0
                for t in range(d):
                    g += d_out_proj[i][t] * self.Wo[t][j]
                    self.Wo[t][j] -= lr * d_out_proj[i][t] * self.attn_out[i][j] / K
                d_attn_out[i][j] = g
        d_V = zeros(K, d); d_attn = zeros(K, K)
        for j in range(K):
            for i in range(K):
                a = self.attn[i][j]
                for t in range(d):
                    d_V[j][t] += a * d_attn_out[i][t]
                    d_attn[i][j] += d_attn_out[i][t] * self.V[j][t]
        d_scores = zeros(K, K)
        for i in range(K):
            sum_attn_d = sum(self.attn[i][m] * d_attn[i][m] for m in range(K))
            for j in range(K):
                d_scores[i][j] = self.attn[i][j] * (d_attn[i][j] - sum_attn_d)
        d_Q = zeros(K, d); d_K = zeros(K, d)
        for i in range(K):
            for j in range(K):
                ds = d_scores[i][j] / self.sc
                for t in range(d):
                    d_Q[i][t] += ds * self.Kp[j][t]
                    d_K[j][t] += ds * self.Q[i][t]
        for k in range(K):
            for i in range(d):
                for j in range(d):
                    self.Wq[i][j] -= lr * d_Q[k][i] * self.p_norm[k][j] / K
                    self.Wk[i][j] -= lr * d_K[k][i] * self.p_norm[k][j] / K
                    self.Wv[i][j] -= lr * d_V[k][i] * self.p_norm[k][j] / K
        return self.ln.backward(dx)

# --- Mode 2: Asymmetric QKV (Ring, DAG, Star) ---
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

# --- Mode 3: MeanPool-CT (symmetric, NO QKV) ---
# p_mean = avg(p_k), then p_k += Linear(p_mean) for all k
# Tests: is QKV necessary for collapse, or any symmetric mixing does it?
class MeanPoolCT:
    def __init__(self, d, lr=0.02):
        self.proj = Linear(d, d, lr)
        self.ln = LayerNorm(d, lr); self.lr = lr

    def forward(self, particles):
        K, d = len(particles), len(particles[0]); self.K, self.d = K, d
        self.p_in = particles
        p_norm = self.ln.forward(particles)
        self.p_norm = p_norm
        self.p_mean = [sum(p_norm[k][j] for k in range(K)) / K for j in range(d)]
        self.proj_out = self.proj.forward([[v for v in self.p_mean]])[0]
        return [[particles[k][j] + self.proj_out[j] for j in range(d)] for k in range(K)]

    def backward(self, grad):
        K, d = self.K, self.d
        dx = [[grad[k][j] for j in range(d)] for k in range(K)]
        d_proj = [sum(grad[k][j] for k in range(K)) for j in range(d)]
        d_p_mean = self.proj.backward([d_proj])[0]
        d_p_norm = [[dx[k][j] + d_p_mean[j] / K for j in range(d)] for k in range(K)]
        return self.ln.backward(d_p_norm)

# --- Mode 4: LinearAttn-CT (QKV, NO softmax) ---
# Same Q,K,V but alpha = shifted_L1_norm(scores) instead of softmax
# Tests: is softmax the culprit, or the QK interaction itself?
class LinearAttnCT:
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
        # Linear normalization (no exponential): shift to non-negative, L1 normalize
        self.attn = []
        for i in range(K):
            scores_i = self.scores[i]
            mn = min(scores_i)
            shifted = [s - mn + 1e-8 for s in scores_i]
            ssum = sum(shifted) or 1.0
            self.attn.append([s / ssum for s in shifted])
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

    def backward(self, grad):
        K, d = self.K, self.d; lr = self.lr
        dx = zeros(K, d); d_out_proj = zeros(K, d)
        for i in range(K):
            for t in range(d):
                dx[i][t] += grad[i][t]
                d_out_proj[i][t] = grad[i][t]
        d_attn_out = zeros(K, d)
        for i in range(K):
            for j in range(d):
                g = 0.0
                for t in range(d):
                    g += d_out_proj[i][t] * self.Wo[t][j]
                    self.Wo[t][j] -= lr * d_out_proj[i][t] * self.attn_out[i][j] / K
                d_attn_out[i][j] = g
        d_V = zeros(K, d); d_attn = zeros(K, K)
        for j in range(K):
            for i in range(K):
                a = self.attn[i][j]
                for t in range(d):
                    d_V[j][t] += a * d_attn_out[i][t]
                    d_attn[i][j] += d_attn_out[i][t] * self.V[j][t]
        # Backward through linear normalization
        # alpha_j = (s_j - min + eps) / S  where S = sum_l (s_l - min + eps)
        # d(alpha_j)/d(s_j) depends on whether s_j is the min or not
        d_scores = zeros(K, K)
        for i in range(K):
            scores_i = self.scores[i]
            n = len(scores_i)
            mn = min(scores_i)
            shifted = [s - mn + 1e-8 for s in scores_i]
            S = sum(shifted)
            # For each score, gradient through L1 norm + shift
            for j in range(K):
                # d(alpha_l)/d(s_j): alpha_l = shifted_l / S
                # If j is not the argmin: d(shifted_l)/d(s_j) = 1 if l==j else 0
                #   d(alpha_j)/d(s_j) = 1/S - shifted_j/S^2
                #   d(alpha_l)/d(s_j) = -shifted_l/S^2  for l != j
                # If j IS the argmin: d(shifted_l)/d(s_j) = -1 for all l (since min changes)
                # This makes the backward more complex. For simplicity, ignore min-gradient.
                d_alpha = 0.0
                for l in range(K):
                    if l == j:
                        d_alpha += d_attn[i][l] * (1.0/S - shifted[l]/(S*S))
                    else:
                        d_alpha += d_attn[i][l] * (-shifted[l]/(S*S))
                d_scores[i][j] = d_alpha
        d_Q = zeros(K, d); d_K = zeros(K, d)
        for i in range(K):
            for j in range(K):
                ds = d_scores[i][j] / self.sc
                for t in range(d):
                    d_Q[i][t] += ds * self.Kp[j][t]
                    d_K[j][t] += ds * self.Q[i][t]
        for k in range(K):
            for i in range(d):
                for j in range(d):
                    self.Wq[i][j] -= lr * d_Q[k][i] * self.p_norm[k][j] / K
                    self.Wk[i][j] -= lr * d_K[k][i] * self.p_norm[k][j] / K
                    self.Wv[i][j] -= lr * d_V[k][i] * self.p_norm[k][j] / K
        return self.ln.backward(dx)

# --- Mode 5: GatedSum-CT (V-only, no QK interaction) ---
# p_k += Wo @ mean_j(Wv @ p_j)  — symmetric V pooling, no Q or K
# Tests: is the QK dot-product the harmful component?
class GatedSumCT:
    def __init__(self, d, lr=0.02):
        s = _sqrt(2.0/d)
        self.Wv = [[randn(0,s) for _ in range(d)] for _ in range(d)]
        self.Wo = [[randn(0,s) for _ in range(d)] for _ in range(d)]
        self.ln = LayerNorm(d, lr); self.lr = lr

    def forward(self, particles):
        K, d = len(particles), len(particles[0]); self.K, self.d = K, d
        self.p_in = particles
        p_norm = self.ln.forward(particles); self.p_norm = p_norm
        self.V = [matvec(self.Wv, p_norm[k]) for k in range(K)]
        self.V_mean = [sum(self.V[k][j] for k in range(K)) / K for j in range(d)]
        self.out_proj = matvec(self.Wo, self.V_mean)
        return [[particles[k][j] + self.out_proj[j] for j in range(d)] for k in range(K)]

    def backward(self, grad):
        K, d = self.K, self.d; lr = self.lr
        dx = [[grad[k][j] for j in range(d)] for k in range(K)]
        d_proj = [sum(grad[k][j] for k in range(K)) for j in range(d)]
        d_V_mean = [0.0] * d
        for i in range(d):
            for j in range(d):
                self.Wo[i][j] -= lr * d_proj[i] * self.V_mean[j] / K
                d_V_mean[j] += d_proj[i] * self.Wo[i][j]
        d_V = [[d_V_mean[j] / K for j in range(d)] for _ in range(K)]
        d_p_norm = [[dx[k][j] for j in range(d)] for k in range(K)]
        for k in range(K):
            for i in range(d):
                for j in range(d):
                    self.Wv[i][j] -= lr * d_V[k][i] * self.p_norm[k][j] / K
                    d_p_norm[k][j] += d_V[k][i] * self.Wv[i][j]
        return self.ln.backward(d_p_norm)

# --- Mode 6: AdditiveNoise — independent frozen noise per particle ---
# Tests: does BN work just by injecting independent noise?
class AdditiveNoise:
    def __init__(self, d, K, sigma=0.1):
        self.d, self.K = d, K
        self.noise = [[randn(0, sigma) for _ in range(d)] for _ in range(K)]
    def forward(self, particles):
        K = len(particles)
        return [[particles[k][j] + self.noise[k][j] for j in range(len(particles[0]))] for k in range(K)]
    def backward(self, grad):
        return grad

# --- Mode 7: SharedNoise — same frozen noise to all particles ---
# Tests: does symmetric non-learned perturbation also cause collapse?
class SharedNoise:
    def __init__(self, d, K, sigma=0.1):
        self.d, self.K = d, K
        self.noise = [randn(0, sigma) for _ in range(d)]
    def forward(self, particles):
        K = len(particles)
        d = len(particles[0])
        return [[particles[k][j] + self.noise[j] for j in range(d)] for k in range(K)]
    def backward(self, grad):
        return grad

# --- Mode 8: BPC (Bottleneck Particle Communication) — parallel, learnable ---
# Compress each particle, mean-pool in compressed space, expand, broadcast
# This is the PROPER bottleneck with backward pass
class BPC:
    def __init__(self, d, bn_dim, lr=0.02):
        self.d, self.bn_dim = d, bn_dim
        self.compress = Linear(d, bn_dim, lr)
        self.expand = Linear(bn_dim, d, lr)
        self.ln = LayerNorm(d, lr); self.lr = lr

    def forward(self, particles):
        K, d = len(particles), len(particles[0])
        self.K, self.d = K, d
        self.p_in = particles
        p_norm = self.ln.forward(particles)
        self.p_norm = p_norm
        self.compressed = self.compress.forward(p_norm)
        bn = self.bn_dim
        self.c_mean = [sum(self.compressed[k][j] for k in range(K)) / K for j in range(bn)]
        self.expanded = self.expand.forward([[v for v in self.c_mean]])[0]
        return [[particles[k][j] + self.expanded[j] for j in range(d)] for k in range(K)]

    def backward(self, grad):
        K, d = self.K, self.d; bn = self.bn_dim
        dx = [[grad[k][j] for j in range(d)] for k in range(K)]
        d_expanded = [sum(grad[k][j] for k in range(K)) for j in range(d)]
        d_c_mean = self.expand.backward([d_expanded])[0]
        d_compressed = [[d_c_mean[j] / K for j in range(bn)] for _ in range(K)]
        d_p_norm_compress = self.compress.backward(d_compressed)
        d_p_norm = [[dx[k][j] + d_p_norm_compress[k][j] for j in range(d)] for k in range(K)]
        return self.ln.backward(d_p_norm)

# --- Mode 9: FixedBPC — BPC with frozen random weights (current BN baseline) ---
class FixedBPC:
    def __init__(self, d, bn_dim):
        self.d, self.bn_dim = d, bn_dim
        s = _sqrt(2.0/(d+bn_dim))
        self.W_down = [[randn(0,s) for _ in range(d)] for _ in range(bn_dim)]
        self.W_up = [[randn(0,s) for _ in range(bn_dim)] for _ in range(d)]

    def forward(self, particles):
        K, d = len(particles), len(particles[0])
        self.K, self.d = K, d
        self.p_in = particles
        bn = self.bn_dim
        self.compressed = []
        for k in range(K):
            self.compressed.append([sum(self.W_down[i][j] * particles[k][j] for j in range(d)) for i in range(bn)])
        self.c_mean = [sum(self.compressed[k][j] for k in range(K)) / K for j in range(bn)]
        self.expanded = [sum(self.W_up[i][j] * self.c_mean[j] for j in range(bn)) for i in range(d)]
        return [[particles[k][j] + self.expanded[j] for j in range(d)] for k in range(K)]

    def backward(self, grad):
        return grad  # no learning

# ================================================================
# Particle Model
# ================================================================
COMM_MAP = {}  # filled below

class ParticleModel:
    def __init__(self, K=5, T=5, d=6, comm_mode="none", bn_dim=2, lr=0.02):
        self.K, self.T, self.d = K, T, d
        self.comm_mode = comm_mode; self.bn_dim = bn_dim; self.lr = lr
        self.encoder = Linear(d, d, lr); self.updater = Linear(d, d, lr)
        self.decoder = Linear(d, VOCAB, lr); self.gelu = GELU()
        # Communication module
        if comm_mode == "ct":           self.comm = CrossTalk(d, lr)
        elif comm_mode in ("ring","dag","star"): self.comm = AsymComm(d, comm_mode, lr)
        elif comm_mode == "meanpool":   self.comm = MeanPoolCT(d, lr)
        elif comm_mode == "linearattn": self.comm = LinearAttnCT(d, lr)
        elif comm_mode == "gatedsum":   self.comm = GatedSumCT(d, lr)
        elif comm_mode == "addnoise":   self.comm = AdditiveNoise(d, K, 0.1)
        elif comm_mode == "sharednoise": self.comm = SharedNoise(d, K, 0.1)
        elif comm_mode == "bpc":        self.comm = BPC(d, bn_dim, lr)
        elif comm_mode == "fixedbpc":   self.comm = FixedBPC(d, bn_dim)
        else:                           self.comm = None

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
            if self.comm: p = self.comm.forward(p)
        final = mean_vec(p)
        return [self.decoder.forward([final])[0][:] for _ in range(S)], p

    def train_step(self, input_ids, track_grad=False):
        logits, particles = self.forward(input_ids)
        S = len(logits); V = len(logits[0])
        probs = []; loss = 0.0
        for b in range(S):
            mx = max(logits[b]); exps = [_exp(v-mx) for v in logits[b]]
            s = sum(exps) or 1.0; pb = [e/s for e in exps]; probs.append(pb)
            if 0 <= input_ids[b] < V: loss -= _ln(max(pb[input_ids[b]], 1e-15))
        loss /= max(S,1)
        # Backward
        d_logits = zeros(S, V)
        for b in range(S):
            for i in range(V):
                d_logits[b][i] = (probs[b][i] - (1.0 if i==input_ids[b] else 0.0)) / S
        d_avg = [sum(d_logits[s][v] for s in range(S))/S for v in range(V)]
        d_final = self.decoder.backward([d_avg])[0]
        K = self.K; d_p = [[d_final[j]/K for j in range(self.d)] for _ in range(K)]
        # Track gradient similarity before communication backward
        grad_sim = 0.0
        if track_grad:
            grad_sim = grad_similarity(d_p)
        if self.comm: d_p = self.comm.backward(d_p)
        # Back through updater and GELU (approximate — grad flows through residual)
        for k in range(K):
            for j in range(self.d):
                d_p[k][j] += 0.0  # updater backward would be here
        return loss, particles, grad_sim

# ================================================================
# Experiment Runner
# ================================================================
def run_one(name, kwargs, data, n_steps=50, seeds=(42,)):
    """Run one config, optionally across multiple seeds. Returns (loss_mean, loss_std, dissim_mean, dissim_std, grad_sim_mean)."""
    all_loss, all_dissim, all_gs = [], [], []
    for s_idx, sd in enumerate(seeds):
        seed(sd)
        m = ParticleModel(**kwargs)
        dissims, losses, gsims = [], [], []
        for step in range(n_steps):
            ids = encode(data[step%len(data)][0]+"|"+data[step%len(data)][1]+"|", 30)
            loss, particles, gs = m.train_step(ids, track_grad=(s_idx==0))
            losses.append(loss)
            if s_idx == 0: gsims.append(gs)
            if step >= n_steps-20 and step%2==0:
                dissims.append(particle_dissim(particles))
        all_loss.append(sum(losses[-10:])/10)
        all_dissim.append(sum(dissims)/len(dissims) if dissims else 0)
        if gsims: all_gs.append(sum(gsims[-10:])/10 if len(gsims)>=10 else sum(gsims)/max(len(gsims),1))
    def mean_std(vals):
        m = sum(vals)/len(vals)
        s = _sqrt(max(sum((v-m)**2 for v in vals)/len(vals), 0))
        return m, s
    lm, ls = mean_std(all_loss)
    dm, ds = mean_std(all_dissim)
    gm = sum(all_gs)/len(all_gs) if all_gs else 0.0
    return lm, ls, dm, ds, gm

# ================================================================
# Main
# ================================================================
out = open("/Users/liqiulin/desktop/late_reasoning/mplr/final_results.txt", "w")
def p(*args, **kw):
    print(*args, **kw)
    print(*args, **kw, file=out)

p("="*72)
p("  FINAL EXPERIMENTS: Isolating QKV Harm from Symmetry Harm")
p("  d=6, K=5, T=5, lr=0.02, 50 steps/config, 3 seeds")
p("="*72)

data = gen_data(5, 100, 1, 50)
SEEDS = (42, 123, 456)

# ================================================================
# GROUP 0: Baselines
# ================================================================
p("\n" + "-"*72)
p("  GROUP 0: BASELINES")
p("-"*72)

for label, kw in [
    ("NoCT",           {"K":5, "T":5, "d":6, "comm_mode":"none", "lr":0.02}),
    ("CT(symmetric)",   {"K":5, "T":5, "d":6, "comm_mode":"ct", "lr":0.02}),
    ("Ring",            {"K":5, "T":5, "d":6, "comm_mode":"ring", "lr":0.02}),
    ("DAG",             {"K":5, "T":5, "d":6, "comm_mode":"dag", "lr":0.02}),
    ("Star",            {"K":5, "T":5, "d":6, "comm_mode":"star", "lr":0.02}),
]:
    lm, ls, dm, ds, gs = run_one(label, kw, data, 50, SEEDS)
    p(f"  {label:18s}: loss={lm:.4f}+-{ls:.4f}  dissim={dm:.4f}+-{ds:.4f}  grad_sim={gs:.4f}")

# ================================================================
# GROUP 1: Kill H1 — Symmetry vs QKV
# ================================================================
p("\n" + "-"*72)
p("  GROUP 1: ISOLATE SYMMETRY FROM QKV")
p("  H1: Any symmetric communication collapses (QKV is innocent)")
p("-"*72)

for label, kw in [
    ("MeanPool(sym,noQKV)", {"K":5, "T":5, "d":6, "comm_mode":"meanpool", "lr":0.02}),
    ("LinearAttn(noSoftmax)", {"K":5, "T":5, "d":6, "comm_mode":"linearattn", "lr":0.02}),
    ("GatedSum(V-only,noQK)", {"K":5, "T":5, "d":6, "comm_mode":"gatedsum", "lr":0.02}),
]:
    lm, ls, dm, ds, gs = run_one(label, kw, data, 50, SEEDS)
    p(f"  {label:24s}: loss={lm:.4f}+-{ls:.4f}  dissim={dm:.4f}+-{ds:.4f}  grad_sim={gs:.4f}")

# ================================================================
# GROUP 2: Kill H2/H4 — Noise vs Bottleneck
# ================================================================
p("\n" + "-"*72)
p("  GROUP 2: ISOLATE NOISE FROM COMMUNICATION")
p("  H2: BN works via noise injection, not communication")
p("  H4: Learned BN reintroduces collapse")
p("-"*72)

for label, kw in [
    ("AddNoise(indep)",   {"K":5, "T":5, "d":6, "comm_mode":"addnoise", "lr":0.02}),
    ("SharedNoise(sym)",  {"K":5, "T":5, "d":6, "comm_mode":"sharednoise", "lr":0.02}),
    ("FixedBPC(bn=2)",   {"K":5, "T":5, "d":6, "comm_mode":"fixedbpc", "bn_dim":2, "lr":0.02}),
    ("FixedBPC(bn=3)",   {"K":5, "T":5, "d":6, "comm_mode":"fixedbpc", "bn_dim":3, "lr":0.02}),
    ("LearnedBPC(bn=2)", {"K":5, "T":5, "d":6, "comm_mode":"bpc", "bn_dim":2, "lr":0.02}),
    ("LearnedBPC(bn=3)", {"K":5, "T":5, "d":6, "comm_mode":"bpc", "bn_dim":3, "lr":0.02}),
]:
    lm, ls, dm, ds, gs = run_one(label, kw, data, 50, SEEDS)
    p(f"  {label:20s}: loss={lm:.4f}+-{ls:.4f}  dissim={dm:.4f}+-{ds:.4f}  grad_sim={gs:.4f}")

# ================================================================
# GROUP 3: Bottleneck Dimension Sweep (learned)
# ================================================================
p("\n" + "-"*72)
p("  GROUP 3: LEARNED BOTTLENECK DIMENSION SWEEP")
p("-"*72)

for bn in [0, 1, 2, 3, 4, 5, 6]:
    if bn == 0:
        lm, ls, dm, ds, gs = run_one(f"BN(m=0=NoCT)", {"K":5, "T":5, "d":6, "comm_mode":"none", "lr":0.02}, data, 50, SEEDS)
    else:
        lm, ls, dm, ds, gs = run_one(f"LearnedBN(m={bn})", {"K":5, "T":5, "d":6, "comm_mode":"bpc", "bn_dim":bn, "lr":0.02}, data, 50, SEEDS)
    p(f"  m={bn}: loss={lm:.4f}+-{ls:.4f}  dissim={dm:.4f}+-{ds:.4f}  grad_sim={gs:.4f}")

# ================================================================
# GROUP 4: K Scaling
# ================================================================
p("\n" + "-"*72)
p("  GROUP 4: K SCALING (NoCT vs CT vs MeanPool vs LearnedBN)")
p("-"*72)

for K in [2, 3, 5, 8]:
    p(f"  --- K={K} ---")
    for label, kw in [
        ("NoCT",       {"K":K, "T":5, "d":6, "comm_mode":"none", "lr":0.02}),
        ("CT",         {"K":K, "T":5, "d":6, "comm_mode":"ct", "lr":0.02}),
        ("MeanPool",   {"K":K, "T":5, "d":6, "comm_mode":"meanpool", "lr":0.02}),
        ("LearnedBN",  {"K":K, "T":5, "d":6, "comm_mode":"bpc", "bn_dim":2, "lr":0.02}),
    ]:
        lm, ls, dm, ds, gs = run_one(f"  {label}", kw, data, 50, (42,))
        p(f"    {label:10s}: loss={lm:.4f}  dissim={dm:.4f}  grad_sim={gs:.4f}")

# ================================================================
# GROUP 5: Extended Training (100 steps)
# ================================================================
p("\n" + "-"*72)
p("  GROUP 5: EXTENDED TRAINING (100 steps)")
p("-"*72)

data_long = gen_data(5, 150, 1, 50)
for label, kw in [
    ("CT(100)",            {"K":5, "T":5, "d":6, "comm_mode":"ct", "lr":0.02}),
    ("NoCT(100)",          {"K":5, "T":5, "d":6, "comm_mode":"none", "lr":0.02}),
    ("MeanPool(100)",      {"K":5, "T":5, "d":6, "comm_mode":"meanpool", "lr":0.02}),
    ("LinearAttn(100)",    {"K":5, "T":5, "d":6, "comm_mode":"linearattn", "lr":0.02}),
    ("GatedSum(100)",      {"K":5, "T":5, "d":6, "comm_mode":"gatedsum", "lr":0.02}),
    ("LearnedBN(m=2,100)", {"K":5, "T":5, "d":6, "comm_mode":"bpc", "bn_dim":2, "lr":0.02}),
]:
    lm, ls, dm, ds, gs = run_one(label, kw, data_long, 100, (42,))
    p(f"  {label:20s}: loss={lm:.4f}  dissim={dm:.4f}  grad_sim={gs:.4f}")

# ================================================================
# Summary
# ================================================================
p("\n" + "="*72)
p("  EXPERIMENTS COMPLETE")
p("="*72)
p("\n  Decision Tree:")
p("  H1 (symmetry vs QKV): MeanPool vs LinearAttn vs GatedSum")
p("    - All 3 collapse+bad_loss   -> any symmetric mixing harmful")
p("    - Only QKV modes collapse   -> QKV specifically harmful")
p("  H2 (noise vs communication): AddNoise vs FixedBPC vs LearnedBPC")
p("    - AddNoise ~ BPC            -> BN is just noise injection")
p("    - BPC < AddNoise in loss    -> BN does real communication")
p("  H4 (learned reintroduces collapse): FixedBPC vs LearnedBPC")
p("    - LearnedBPC collapses      -> learning kills BN, need explicit anti-symmetry reg")
p("    - LearnedBPC stays diverse  -> BN is a robust solution")
p("="*72)

p("\nResults saved to final_results.txt")
out.close()
