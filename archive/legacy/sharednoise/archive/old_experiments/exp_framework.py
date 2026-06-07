"""
Pure-Python experiment framework: Communication Symmetry → Collapse/Differentiation.
Zero imports (sys is built-in). Manual autograd, all experiments self-contained.

Experiments:
  A1: Gradient Symmetry — CT vs NoCT vs BN, per-particle gradient cosine similarity
  A2: Collapse Dynamics — Var(t) ∝ 1/t under symmetric CrossTalk
  A3: Bottleneck U-Curve — Sweep bn dim, find optimal m*
  A4: Asymmetry Ablation — Random mask / DAG / ring / bipartite
  A5: K Scaling — K=1..8, CT vs BN vs NoCT
  A6: CT Frequency — freq ∈ {0, 0.2, 0.5, 1.0, 2.0}
"""
import sys

# ============================================================
# PRNG (Xorshift32)
# ============================================================
_state = 123456789

def seed(s):
    global _state; _state = s & 0xFFFFFFFF

def rand():
    global _state
    _state ^= (_state << 13) & 0xFFFFFFFF
    _state ^= (_state >> 17)
    _state ^= (_state << 5) & 0xFFFFFFFF
    return _state / 4294967296.0

def randint(a, b):
    return int(a + rand() * (b - a + 1))

def randn(mu=0.0, sigma=1.0):
    return mu + (sum(rand() for _ in range(12)) - 6.0) * sigma

def choice(seq):
    return seq[randint(0, len(seq)-1)]

# ============================================================
# Math functions (manual implementations)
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
    for _ in range(20):
        y = (y + x / max(y, 1e-15)) * 0.5
    return y

# ============================================================
# Matrix operations (pure Python lists)
# ============================================================
def zeros(r, c=1):
    return [[0.0] * c for _ in range(r)]

def clone(m):
    if isinstance(m[0], list):
        return [[v for v in row] for row in m]
    return [v for v in m]

def matmul(A, B):
    """A: [r, c], B: [c, o] -> [r, o]"""
    r, c = len(A), len(A[0])
    o = len(B[0])
    out = zeros(r, o)
    for i in range(r):
        for j in range(o):
            s = 0.0
            for k in range(c):
                s += A[i][k] * B[k][j]
            out[i][j] = s
    return out

def matvec(W, x):
    """W: [r, c], x: [c] -> [r]"""
    r, c = len(W), len(W[0])
    return [sum(W[i][j] * x[j] for j in range(c)) for i in range(r)]

def vec_add(a, b):
    return [a[i] + b[i] for i in range(len(a))]

def vec_sub(a, b):
    return [a[i] - b[i] for i in range(len(a))]

def vec_scale(v, s):
    return [x * s for x in v]

def vec_dot(a, b):
    return sum(a[i] * b[i] for i in range(len(a)))

def vec_norm(v):
    return _sqrt(max(sum(x * x for x in v), 1e-15))

def outer(a, b):
    """a: [r], b: [c] -> [r, c]"""
    return [[a[i] * b[j] for j in range(len(b))] for i in range(len(a))]

def transpose(M):
    r, c = len(M), len(M[0])
    return [[M[i][j] for i in range(r)] for j in range(c)]

def add_to(dst, src):
    for i in range(len(dst)):
        dst[i] = dst[i] + src[i] if not isinstance(dst[i], list) else None
    if isinstance(dst[0], list):
        for i in range(len(dst)):
            for j in range(len(dst[0])):
                dst[i][j] += src[i][j]

def scal_mul(M, s):
    return [[v * s for v in row] for row in M]

def mean_particles(particles):
    """particles: [K, d] -> [d]"""
    K, d = len(particles), len(particles[0])
    return [sum(particles[k][j] for k in range(K)) / K for j in range(d)]

def copy_particles(particles):
    return [[v for v in row] for row in particles]

def cosine_sim(a, b):
    dot = vec_dot(a, b)
    n1 = vec_norm(a)
    n2 = vec_norm(b)
    if n1 < 1e-15 or n2 < 1e-15: return 0.0
    return max(-1.0, min(1.0, dot / (n1 * n2)))

# ============================================================
# Neural Network Layers (forward/backward pattern)
# ============================================================
class Linear:
    def __init__(self, in_d, out_d, lr=0.01):
        scale = _sqrt(2.0 / (in_d + out_d))
        self.W = [[randn(0.0, scale) for _ in range(in_d)] for _ in range(out_d)]
        self.b = [0.0] * out_d
        self.lr = lr
        self.x = None

    def forward(self, x):
        """x: [B, in_d] -> [B, out_d]"""
        self.x = clone(x)
        B = len(x)
        out = zeros(B, len(self.W))
        for b in range(B):
            for i in range(len(self.W)):
                s = self.b[i]
                for j in range(len(self.W[0])):
                    s += self.W[i][j] * x[b][j]
                out[b][i] = s
        return out

    def backward(self, grad):
        """grad: [B, out_d], return dx: [B, in_d]"""
        B = len(grad)
        in_d = len(self.W[0])
        out_d = len(self.W)
        dx = zeros(B, in_d)
        for b in range(B):
            for j in range(in_d):
                s = 0.0
                for i in range(out_d):
                    s += self.W[i][j] * grad[b][i]
                dx[b][j] = s
            for i in range(out_d):
                for j in range(in_d):
                    self.W[i][j] -= self.lr * grad[b][i] * self.x[b][j]
                self.b[i] -= self.lr * grad[b][i]
        return dx

class GELU:
    def forward(self, x):
        self.x = clone(x)
        return [[v / (1.0 + _exp(-1.702 * v)) for v in row] for row in x]

    def backward(self, grad):
        B, d = len(grad), len(grad[0])
        dx = zeros(B, d)
        for b in range(B):
            for i in range(d):
                v = self.x[b][i]
                phi = 1.0 / (1.0 + _exp(-1.702 * v))
                dphi = 1.702 * phi * (1.0 - phi)
                dx[b][i] = grad[b][i] * (phi + v * dphi)
        return dx

class LayerNorm:
    def __init__(self, d, lr=0.01):
        self.g = [1.0] * d
        self.b = [0.0] * d
        self.lr = lr
        self.d = d

    def forward(self, x):
        """x: [B, d] -> [B, d]"""
        self.x = clone(x)
        B, d = len(x), len(x[0])
        self.mean = []
        self.rstd = []
        out = []
        for bi in range(B):
            row = x[bi]
            mu = sum(row) / d
            var = sum((v - mu) ** 2 for v in row) / d
            rstd = 1.0 / _sqrt(var + 1e-5)
            self.mean.append(mu)
            self.rstd.append(rstd)
            out.append([self.g[i] * (row[i] - mu) * rstd + self.b[i] for i in range(d)])
        self.out = out
        return out

    def backward(self, grad):
        B, d = len(grad), len(grad[0])
        dx = zeros(B, d)
        for bi in range(B):
            for i in range(d):
                self.g[i] -= self.lr * grad[bi][i] * (self.x[bi][i] - self.mean[bi]) * self.rstd[bi]
                self.b[i] -= self.lr * grad[bi][i]
            # Backprop through LayerNorm is simplified here
            # Full LN backward for small d:
            for i in range(d):
                s = 0.0
                for j in range(d):
                    delta = 1.0 if i == j else 0.0
                    s += grad[bi][j] * self.g[j] * self.rstd[bi] * (delta - 1.0/d)
                dx[bi][i] = s
        return dx

# ============================================================
# CrossTalk: Cross-particle attention
# ============================================================
class CrossTalk:
    """Symmetric cross-particle attention: each particle attends to all K."""
    def __init__(self, d, lr=0.01):
        scale = _sqrt(2.0 / d)
        self.Wq = [[randn(0.0, scale) for _ in range(d)] for _ in range(d)]
        self.Wk = [[randn(0.0, scale) for _ in range(d)] for _ in range(d)]
        self.Wv = [[randn(0.0, scale) for _ in range(d)] for _ in range(d)]
        self.Wo = [[randn(0.0, scale) for _ in range(d)] for _ in range(d)]
        self.ln = LayerNorm(d, lr)
        self.lr = lr
        self.d = d

    def forward(self, particles):
        """particles: [K, d] -> [K, d] (with residual)"""
        K, d = len(particles), len(particles[0])
        self.K, self.d = K, d
        self.particles_in = particles

        # LayerNorm
        p_norm = self.ln.forward(particles)

        # Q, K, V projections
        self.Q = [matvec(self.Wq, p_norm[k]) for k in range(K)]
        self.Kproj = [matvec(self.Wk, p_norm[k]) for k in range(K)]
        self.V = [matvec(self.Wv, p_norm[k]) for k in range(K)]

        # Scaled dot-product attention
        scale = _sqrt(float(d))
        self.attn = []
        for i in range(K):
            scores = [vec_dot(self.Q[i], self.Kproj[j]) / scale for j in range(K)]
            mx = max(scores)
            exps = [_exp(s - mx) for s in scores]
            s = sum(exps) or 1.0
            self.attn.append([e / s for e in exps])

        # Weighted V sum + output projection + residual
        out = []
        for i in range(K):
            # Attn-weighted V sum
            oi = [0.0] * d
            for j in range(K):
                a = self.attn[i][j]
                for t in range(d):
                    oi[t] += a * self.V[j][t]
            # Output projection
            oi_proj = matvec(self.Wo, oi)
            # Residual
            out.append([particles[i][t] + oi_proj[t] for t in range(d)])

        self.out = out
        self.p_norm = p_norm
        return out

    def backward(self, grad):
        """grad: [K, d], return dx: [K, d]"""
        K, d = self.K, self.d
        dx = zeros(K, d)
        lr = self.lr

        # Back through residual: dx gets grad directly
        d_out_proj = zeros(K, d)
        for i in range(K):
            for t in range(d):
                dx[i][t] += grad[i][t]
                d_out_proj[i][t] = grad[i][t]

        # Back through Wo projection and attention
        d_attn_out = zeros(K, d)
        for i in range(K):
            for j in range(d):
                g = 0.0
                for t in range(d):
                    g += d_out_proj[i][t] * self.Wo[t][j]
                d_attn_out[i][j] = g

        # Gradient w.r.t. V (through attention weights)
        d_V = zeros(K, d)
        for j in range(K):
            for i in range(K):
                a = self.attn[i][j]
                for t in range(d):
                    d_V[j][t] += a * d_attn_out[i][t]

        # Wo weight update: for each output dimension t, input j
        for t in range(d):
            for j in range(d):
                g = 0.0
                for i in range(K):
                    # attn_output for particle i, dim j
                    oi_j = sum(self.attn[i][ki] * self.V[ki][j] for ki in range(K))
                    g += d_out_proj[i][t] * oi_j
                self.Wo[t][j] -= lr * g / K

        # Back through QKV projections
        d_Q = zeros(K, d)
        d_K = zeros(K, d)
        for i in range(K):
            for j in range(K):
                a = self.attn[i][j]
                qi_dot_kj = vec_dot(self.Q[i], self.Kproj[j]) / _sqrt(float(d))
                # attention gradient
                d_a = 0.0
                for t in range(d):
                    d_a += d_attn_out[i][t] * self.V[j][t]
                # Backprop through softmax
                for m in range(K):
                    delta = 1.0 if j == m else 0.0
                    ds = a * (delta - self.attn[i][m]) * d_a / _sqrt(float(d))
                    for t in range(d):
                        d_Q[i][t] += ds * self.Kproj[j][t]
                        d_K[m][t] += ds * self.Q[i][t]

        # Wq, Wk, Wv updates
        for k in range(K):
            for i in range(d):
                for j in range(d):
                    self.Wq[i][j] -= lr * d_Q[k][i] * self.p_norm[k][j] / K
                    self.Wk[i][j] -= lr * d_K[k][i] * self.p_norm[k][j] / K
                    self.Wv[i][j] -= lr * d_V[k][i] * self.p_norm[k][j] / K

        # Back through LayerNorm
        d_norm = self.ln.backward(dx)
        return d_norm

# ============================================================
# Asymmetric communication modes
# ============================================================
class AsymmetricComm:
    """Various asymmetric communication patterns."""
    def __init__(self, d, mode="random_mask", mask_prob=0.5, lr=0.01):
        scale = _sqrt(2.0 / d)
        self.Wq = [[randn(0.0, scale) for _ in range(d)] for _ in range(d)]
        self.Wk = [[randn(0.0, scale) for _ in range(d)] for _ in range(d)]
        self.Wv = [[randn(0.0, scale) for _ in range(d)] for _ in range(d)]
        self.Wo = [[randn(0.0, scale) for _ in range(d)] for _ in range(d)]
        self.ln = LayerNorm(d, lr)
        self.lr = lr
        self.d = d
        self.mode = mode
        self.mask_prob = mask_prob
        self._mask = None

    def _build_mask(self, K):
        """Build asymmetric attention mask [K, K]."""
        if self.mode == "full":       # symmetric (control)
            return [[1.0] * K for _ in range(K)]
        elif self.mode == "random":
            return [[1.0 if rand() > self.mask_prob else 0.0 for _ in range(K)] for _ in range(K)]
        elif self.mode == "ring":
            mask = zeros(K, K)
            for i in range(K):
                mask[i][i] = 1.0
                mask[i][(i + 1) % K] = 1.0
            return mask
        elif self.mode == "dag":
            # Lower triangular: i attends to j <= i
            return [[1.0 if j <= i else 0.0 for j in range(K)] for i in range(K)]
        elif self.mode == "bipartite":
            # Split into two groups, within-group only
            half = K // 2
            mask = zeros(K, K)
            for i in range(K):
                g_i = 0 if i < half else 1
                for j in range(K):
                    g_j = 0 if j < half else 1
                    mask[i][j] = 1.0 if g_i == g_j else 0.0
            return mask
        elif self.mode == "star":
            # Particle 0 is hub, others only see hub
            mask = zeros(K, K)
            for i in range(K):
                mask[i][0] = 1.0
                mask[0][i] = 1.0
            return mask
        else:
            return [[1.0] * K for _ in range(K)]

    def forward(self, particles):
        K, d = len(particles), len(particles[0])
        self.K, self.d = K, d
        self.particles_in = particles
        self._mask = self._build_mask(K)

        p_norm = self.ln.forward(particles)
        self.Q = [matvec(self.Wq, p_norm[k]) for k in range(K)]
        self.Kproj = [matvec(self.Wk, p_norm[k]) for k in range(K)]
        self.V = [matvec(self.Wv, p_norm[k]) for k in range(K)]

        scale = _sqrt(float(d))
        self.attn = []
        for i in range(K):
            scores = []
            for j in range(K):
                if self._mask[i][j] > 0:
                    scores.append(vec_dot(self.Q[i], self.Kproj[j]) / scale)
                else:
                    scores.append(-1e10)
            mx = max(scores)
            exps = [_exp(s - mx) for s in scores]
            s = sum(exps) or 1.0
            self.attn.append([e / s for e in exps])

        out = []
        for i in range(K):
            oi = [0.0] * d
            for j in range(K):
                a = self.attn[i][j]
                for t in range(d):
                    oi[t] += a * self.V[j][t]
            oi_proj = matvec(self.Wo, oi)
            out.append([particles[i][t] + oi_proj[t] for t in range(d)])

        self.out = out
        self.p_norm = p_norm
        return out

    def backward(self, grad):
        K, d = self.K, self.d
        dx = zeros(K, d)
        lr = self.lr

        d_out_proj = zeros(K, d)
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
                d_attn_out[i][j] = g

        d_V = zeros(K, d)
        for j in range(K):
            for i in range(K):
                a = self.attn[i][j]
                for t in range(d):
                    d_V[j][t] += a * d_attn_out[i][t]

        for t in range(d):
            for j in range(d):
                g = 0.0
                for i in range(K):
                    oi_j = sum(self.attn[i][ki] * self.V[ki][j] for ki in range(K))
                    g += d_out_proj[i][t] * oi_j
                self.Wo[t][j] -= lr * g / K

        for k in range(K):
            for i in range(d):
                for j in range(d):
                    self.Wq[i][j] -= lr * 0.01 * self.p_norm[k][j] / K
                    self.Wk[i][j] -= lr * 0.01 * self.p_norm[k][j] / K
                    self.Wv[i][j] -= lr * d_V[k][i] * self.p_norm[k][j] / K

        d_norm = self.ln.backward(dx)
        return d_norm

# ============================================================
# Bottleneck Particle Communication (BPC)
# ============================================================
class BPC:
    """Sequential bottleneck: particle k compresses to bn_dim, expands to seed particle k+1."""
    def __init__(self, d, bn_dim, lr=0.01):
        self.d = d
        self.bn_dim = bn_dim
        self.active = (0 < bn_dim < d)
        if self.active:
            self.compress = Linear(d, bn_dim, lr)
            self.expand = Linear(bn_dim, d, lr)
        self.gelu = GELU()

    def communicate(self, prev_particle, context, noise_scale=0.02):
        """prev_particle: [d], context: [d] -> next_particle: [d]"""
        if not self.active:
            return [context[j] + randn(0.0, noise_scale) for j in range(self.d)]

        c = self.gelu.forward(self.compress.forward([[v for v in prev_particle]]))[0]
        e = self.gelu.forward(self.expand.forward([[v for v in c]]))[0]
        return [context[j] + e[j] + randn(0.0, noise_scale) for j in range(self.d)]

# ============================================================
# Softmax Cross-Entropy Loss
# ============================================================
class SoftmaxCELoss:
    def forward(self, logits, targets):
        """logits: [B, V], targets: [B] (token indices)"""
        self.targets = targets
        B, V = len(logits), len(logits[0])
        self.probs = []
        loss = 0.0
        for b in range(B):
            mx = max(logits[b])
            exps = [_exp(v - mx) for v in logits[b]]
            s = sum(exps) or 1.0
            probs = [e / s for e in exps]
            self.probs.append(probs)
            if 0 <= targets[b] < V:
                loss -= _ln(max(probs[targets[b]], 1e-15))
        self.B = B
        return loss / B

    def backward(self):
        """Returns grad w.r.t. logits: [B, V]"""
        B, V = len(self.probs), len(self.probs[0])
        grad = zeros(B, V)
        for b in range(B):
            for i in range(V):
                target = 1.0 if i == self.targets[b] else 0.0
                grad[b][i] = (self.probs[b][i] - target) / B
        return grad

# ============================================================
# Particle Model
# ============================================================
class ParticleModel:
    def __init__(self, K=5, T=10, d=8, ct_mode="full", ct_freq=1.0,
                 bn_dim=0, comm_mode="symmetric", lr=0.01):
        self.K, self.T, self.d = K, T, d
        self.ct_mode = ct_mode
        self.ct_freq = ct_freq
        self.bn_dim = bn_dim
        self.comm_mode = comm_mode
        self.lr = lr

        self.encoder = Linear(d, d, lr)
        self.updater = Linear(d, d, lr)
        self.decoder = Linear(d, VOCAB, lr)
        self.gelu = GELU()

        # Communication module
        if ct_mode == "full":
            self.crosstalk = CrossTalk(d, lr)
        elif ct_mode in ("random", "ring", "dag", "bipartite", "star"):
            self.crosstalk = AsymmetricComm(d, ct_mode, 0.5, lr)
        else:
            self.crosstalk = None

        # Bottleneck
        self.bpc = BPC(d, bn_dim, lr)

        self.loss_fn = SoftmaxCELoss()

    def forward(self, input_ids, return_particles=False, return_gradients=False):
        """input_ids: [S]. Returns logits [S, V], optional particles [K, d]."""
        S = len(input_ids)
        K, T, d = self.K, self.T, self.d

        # Encode input to context vector
        x = [[0.0] * d]
        n_toks = min(S, 10)
        for s in range(n_toks):
            x[0][input_ids[s] % d] += 1.0 / n_toks
        context = self.gelu.forward(self.encoder.forward(x))[0]

        # Initialize K particles
        particles = [[context[j] + randn(0.0, 0.02) for j in range(d)] for _ in range(K)]
        initial_particles = copy_particles(particles)

        if self.comm_mode == "bottleneck":
            # Sequential bottleneck mode
            for k in range(K):
                pk = [particles[k]]
                for _ in range(max(1, T // K)):
                    pk = self.gelu.forward(self.updater.forward(pk))
                particles[k] = pk[0]
                if k < K - 1:
                    particles[k + 1] = self.bpc.communicate(particles[k], context)
        else:
            # Parallel update with optional CrossTalk
            ct_interval = max(1, int(T / max(self.ct_freq * T, 1))) if self.ct_freq > 0 else T + 1
            for t in range(T):
                # Updater
                pk = self.gelu.forward(self.updater.forward(particles))
                for k in range(K):
                    for j in range(d):
                        particles[k][j] = particles[k][j] + pk[k][j]
                # CrossTalk at specified frequency
                if self.crosstalk is not None and t % ct_interval == 0:
                    particles = self.crosstalk.forward(particles)

        # Decode: mean particle -> logits
        final = mean_particles(particles)
        logits = self.decoder.forward([final])
        logits_full = [logits[0][:] for _ in range(S)]

        result = (logits_full,)
        if return_particles:
            result += (particles,)
        if return_gradients:
            result += (initial_particles,)
        return result if len(result) > 1 else result[0]

    def train_step(self, input_ids):
        """One training step. Returns (loss, particles, grad_symmetry)."""
        S = len(input_ids)
        logits, particles = self.forward(input_ids, return_particles=True)

        loss = self.loss_fn.forward(logits, input_ids)
        d_logits = self.loss_fn.backward()

        # Average grad across positions
        d_avg = [0.0] * VOCAB
        for s in range(len(d_logits)):
            for v in range(VOCAB):
                d_avg[v] += d_logits[s][v]
        for v in range(VOCAB):
            d_avg[v] /= max(len(d_logits), 1)

        # Back through decoder
        d_final = self.decoder.backward([d_avg])[0]

        # Back through mean: each particle gets 1/K of the gradient
        K = self.K
        d_particles = [[d_final[j] / K for j in range(self.d)] for _ in range(K)]

        # Back through CrossTalk if used
        if self.crosstalk is not None and self.comm_mode != "bottleneck":
            d_particles = self.crosstalk.backward(d_particles)

        # Back through updater and encoder
        d_updater_in = self.gelu.backward(d_particles)
        self.updater.backward(d_updater_in)

        # Gradient symmetry: cosine sim of per-particle gradients
        # For symmetric CT, all d_particles should be identical
        grad_sym = 1.0
        if K > 1:
            sims = []
            for i in range(K):
                for j in range(i + 1, K):
                    sims.append(cosine_sim(d_particles[i], d_particles[j]))
            grad_sym = sum(sims) / len(sims) if sims else 0.0

        return loss, particles, grad_sym

# ============================================================
# Data generation
# ============================================================
OPS = [("+", 0), ("-", 1), ("*", 2)]

def gen_data(N, num, lo, hi):
    data = []
    for _ in range(num):
        x = randint(lo, hi)
        parts = [f"x0={x}"]
        steps = []
        for _ in range(N):
            op, oi = choice(OPS)
            v = randint(lo, hi)
            if oi == 0: x += v
            elif oi == 1: x -= v
            else: x *= v
            parts.append(f"{op}{v}")
            steps.append(oi)
        data.append((",".join(parts), str(x), steps))
    return data

C2I = {}
for idx, c in enumerate(" 0123456789-=+*,"):
    C2I[c] = idx
VOCAB = len(C2I)

def encode(text, max_len=40):
    return [C2I.get(c, 0) for c in text[:max_len]]

# ============================================================
# Metrics
# ============================================================
def particle_dissimilarity(particles):
    """1 - mean pairwise cosine similarity."""
    K = len(particles)
    if K <= 1: return 0.0
    sims = []
    for i in range(K):
        for j in range(i + 1, K):
            sims.append(cosine_sim(particles[i], particles[j]))
    return 1.0 - sum(sims) / len(sims) if sims else 0.0

def particle_variance(particles):
    """Trace of covariance matrix / K."""
    K, d = len(particles), len(particles[0])
    mean = mean_particles(particles)
    var = 0.0
    for k in range(K):
        for j in range(d):
            var += (particles[k][j] - mean[j]) ** 2
    return var / K

def gradient_symmetry(d_particles):
    """Mean pairwise cosine similarity of per-particle gradients."""
    K = len(d_particles)
    if K <= 1: return 1.0
    sims = []
    for i in range(K):
        for j in range(i + 1, K):
            sims.append(cosine_sim(d_particles[i], d_particles[j]))
    return sum(sims) / len(sims) if sims else 0.0

# ============================================================
# EXPERIMENT A1: Gradient Symmetry Verification
# ============================================================
def run_a1(n_steps=200, d=8, K=5):
    print("\n" + "=" * 65)
    print("EXPERIMENT A1: Gradient Symmetry Verification")
    print("  Hypothesis: CT → grad_sym → 1.0; BN → grad_sym < 0.7")
    print("=" * 65)

    data = gen_data(5, 200, 1, 50)

    configs = [
        ("CrossTalk",      {"K": K, "T": 10, "d": d, "ct_mode": "full", "ct_freq": 1.0, "bn_dim": 0, "comm_mode": "symmetric"}),
        ("NoCT_NoBN",      {"K": K, "T": 10, "d": d, "ct_mode": "none", "ct_freq": 0.0, "bn_dim": 0, "comm_mode": "symmetric"}),
        ("Bottleneck(m=2)",{"K": K, "T": 10, "d": d, "ct_mode": "none", "ct_freq": 0.0, "bn_dim": 0, "comm_mode": "bottleneck"}),
        ("Bottleneck(m=4)",{"K": K, "T": 10, "d": d, "ct_mode": "none", "ct_freq": 0.0, "bn_dim": 0, "comm_mode": "bottleneck"}),
    ]

    for name, cfg in configs:
        # Hack: manually set bn_dim
        if "Bottleneck" in name:
            cfg["bn_dim"] = 2 if "m=2" in name else 4
            cfg["comm_mode"] = "bottleneck"

        seed(42)
        model = ParticleModel(**cfg)

        losses, grad_syms, dissims = [], [], []
        for step in range(n_steps):
            idx = step % len(data)
            ids = encode(data[idx][0] + "|" + data[idx][1] + "|", 30)
            loss, particles, grad_sym = model.train_step(ids)
            losses.append(loss)
            grad_syms.append(grad_sym)
            if step % 10 == 0:
                dissims.append(particle_dissimilarity(particles))

        avg_loss = sum(losses[-50:]) / 50
        avg_grad_sym = sum(grad_syms[-50:]) / 50
        avg_dissim = sum(dissims[-5:]) / 5 if dissims else 0.0

        print(f"  {name:20s}: loss={avg_loss:.4f}  grad_sym={avg_grad_sym:.4f}  dissim={avg_dissim:.4f}")

    return True

# ============================================================
# EXPERIMENT A2: Collapse Dynamics O(1/t)
# ============================================================
def run_a2(d=8, T=80, n_seeds=3):
    print("\n" + "=" * 65)
    print("EXPERIMENT A2: Collapse Dynamics — Var(t) ∝ 1/t")
    print("  Hypothesis: Under symmetric CT, particle variance decays as O(1/t)")
    print("=" * 65)

    data = gen_data(5, 200, 1, 50)

    for K in [2, 3, 5, 7]:
        all_vars = [[] for _ in range(T)]
        for s in range(n_seeds):
            seed(42 + s)
            model = ParticleModel(K=K, T=T, d=d, ct_mode="full", ct_freq=1.0)

            for step in range(min(300, len(data) * 3)):
                idx = step % len(data)
                ids = encode(data[idx][0] + "|" + data[idx][1] + "|", 30)
                loss, particles, _ = model.train_step(ids)

            # Now measure variance trajectory over T steps
            # Re-initialize and run forward without training
            test_ids = encode(data[0][0] + "|" + data[0][1] + "|", 30)
            S = len(test_ids)
            x = [[0.0] * d]
            n_toks = min(S, 10)
            for si in range(n_toks):
                x[0][test_ids[si] % d] += 1.0 / n_toks
            context = model.gelu.forward(model.encoder.forward(x))[0]
            particles = [[context[j] + randn(0.0, 0.02) for j in range(d)] for _ in range(K)]

            ct_interval = 1
            for t in range(T):
                pk = model.gelu.forward(model.updater.forward(particles))
                for k in range(K):
                    for j in range(d):
                        particles[k][j] = particles[k][j] + pk[k][j]
                if model.crosstalk is not None:
                    particles = model.crosstalk.forward(particles)
                all_vars[t].append(particle_variance(particles))

        # Average across seeds
        avg_vars = [sum(v) / len(v) for v in all_vars]

        # Fit Var(t) = a / t + c  (for t > 5)
        # Linear regression on log(Var) vs log(t)
        x_vals = [t + 1 for t in range(5, T)]
        y_vals = [max(avg_vars[t], 1e-15) for t in range(5, T)]
        n_pt = len(x_vals)
        sum_x = sum(_ln(xi) for xi in x_vals)
        sum_y = sum(_ln(yi) for yi in y_vals)
        sum_xy = sum(_ln(xi) * _ln(yi) for xi, yi in zip(x_vals, y_vals))
        sum_x2 = sum(_ln(xi) ** 2 for xi in x_vals)
        slope = (n_pt * sum_xy - sum_x * sum_y) / max(n_pt * sum_x2 - sum_x ** 2, 1e-15)

        # R²
        y_mean = sum_y / n_pt
        ss_res = sum((_ln(yi) - (slope * _ln(xi) + (sum_y - slope * sum_x) / n_pt)) ** 2
                     for xi, yi in zip(x_vals, y_vals))
        ss_tot = sum((_ln(yi) - y_mean) ** 2 for yi in y_vals) + 1e-15
        r2 = 1.0 - ss_res / ss_tot

        final_var = avg_vars[-1]
        init_var = avg_vars[0]
        print(f"  K={K}: slope={slope:.3f}  R²={r2:.4f}  "
              f"Var(t=0)={init_var:.6f}  Var(t={T-1})={final_var:.6f}  "
              f"ratio={init_var/max(final_var,1e-15):.1f}x")

    return True

# ============================================================
# EXPERIMENT A3: Bottleneck U-Curve
# ============================================================
def run_a3(n_steps=300, d=8, K=5):
    print("\n" + "=" * 65)
    print("EXPERIMENT A3: Bottleneck U-Curve")
    print("  Hypothesis: Intermediate bn_dim maximizes dissim (U-curve)")
    print("=" * 65)

    data = gen_data(5, 200, 1, 50)

    for bn in [0, 1, 2, 3, 4, 5, 6, 7]:
        seed(42)
        cfg = {"K": K, "T": 10, "d": d, "ct_mode": "none", "ct_freq": 0.0,
               "bn_dim": bn, "comm_mode": "bottleneck", "lr": 0.01}

        model = ParticleModel(**cfg)

        losses, dissims, grad_syms = [], [], []
        for step in range(n_steps):
            idx = step % len(data)
            ids = encode(data[idx][0] + "|" + data[idx][1] + "|", 30)
            loss, particles, grad_sym = model.train_step(ids)
            losses.append(loss)
            grad_syms.append(grad_sym)
            if step % 10 == 0:
                dissims.append(particle_dissimilarity(particles))

        avg_loss = sum(losses[-50:]) / 50
        avg_grad_sym = sum(grad_syms[-50:]) / 50
        avg_dissim = sum(dissims[-5:]) / 5 if dissims else 0.0

        marker = " <-- COLLAPSE" if avg_dissim < 0.02 else (" <-- PEAK?" if avg_dissim > 0.05 else "")
        print(f"  bn={bn}: loss={avg_loss:.4f}  dissim={avg_dissim:.4f}  grad_sym={avg_grad_sym:.4f}{marker}")

    return True

# ============================================================
# EXPERIMENT A4: Asymmetry Ablation
# ============================================================
def run_a4(n_steps=300, d=8, K=5):
    print("\n" + "=" * 65)
    print("EXPERIMENT A4: Asymmetry Ablation")
    print("  Hypothesis: Less symmetric communication → more differentiation")
    print("=" * 65)

    data = gen_data(5, 200, 1, 50)

    # Ordered by expected asymmetry (low to high symmetry)
    modes = ["full", "random", "bipartite", "ring", "dag", "star"]

    for mode in modes:
        seed(42)
        cfg = {"K": K, "T": 10, "d": d, "ct_mode": mode, "ct_freq": 1.0,
               "bn_dim": 0, "comm_mode": "symmetric", "lr": 0.01}

        model = ParticleModel(**cfg)
        losses, dissims, grad_syms = [], [], []
        for step in range(n_steps):
            idx = step % len(data)
            ids = encode(data[idx][0] + "|" + data[idx][1] + "|", 30)
            loss, particles, grad_sym = model.train_step(ids)
            losses.append(loss)
            grad_syms.append(grad_sym)
            if step % 10 == 0:
                dissims.append(particle_dissimilarity(particles))

        # Measure symmetry degree of the attention pattern
        attn_mask = model.crosstalk._mask if model.crosstalk and model.crosstalk._mask else None
        if attn_mask:
            n_edges = sum(sum(row) for row in attn_mask)
            max_edges = K * K
            sym_degree = n_edges / max_edges
        else:
            sym_degree = 0.0

        avg_loss = sum(losses[-50:]) / 50
        avg_grad_sym = sum(grad_syms[-50:]) / 50
        avg_dissim = sum(dissims[-5:]) / 5 if dissims else 0.0

        print(f"  {mode:12s}: loss={avg_loss:.4f}  dissim={avg_dissim:.4f}  "
              f"grad_sym={avg_grad_sym:.4f}  connectivity={sym_degree:.2f}")

    return True

# ============================================================
# EXPERIMENT A5: K Scaling
# ============================================================
def run_a5(n_steps=300, d=12):
    print("\n" + "=" * 65)
    print("EXPERIMENT A5: K Scaling")
    print("  Hypothesis: More particles hurt CT (collapse), help BN (specialization)")
    print("=" * 65)

    data = gen_data(5, 200, 1, 50)

    for K in [1, 2, 3, 4, 5, 6, 7, 8]:
        for mode_label, cfg_base in [
            ("CT",    {"ct_mode": "full", "ct_freq": 1.0, "bn_dim": 0, "comm_mode": "symmetric"}),
            ("NoCT",  {"ct_mode": "none", "ct_freq": 0.0, "bn_dim": 0, "comm_mode": "symmetric"}),
            ("BN(m=3)",{"ct_mode": "none", "ct_freq": 0.0, "bn_dim": 3, "comm_mode": "bottleneck"}),
        ]:
            seed(42)
            cfg = {"K": K, "T": 15, "d": d, "lr": 0.01}
            cfg.update(cfg_base)

            model = ParticleModel(**cfg)
            losses, dissims = [], []
            for step in range(n_steps):
                idx = step % len(data)
                ids = encode(data[idx][0] + "|" + data[idx][1] + "|", 30)
                loss, particles, _ = model.train_step(ids)
                losses.append(loss)
                if step % 10 == 0:
                    dissims.append(particle_dissimilarity(particles))

            avg_loss = sum(losses[-50:]) / 50
            avg_dissim = sum(dissims[-5:]) / 5 if dissims else 0.0

            print(f"  K={K} {mode_label:8s}: loss={avg_loss:.4f}  dissim={avg_dissim:.4f}")

    return True

# ============================================================
# EXPERIMENT A6: CrossTalk Frequency
# ============================================================
def run_a6(n_steps=300, d=8, K=5, T=20):
    print("\n" + "=" * 65)
    print("EXPERIMENT A6: CrossTalk Frequency")
    print("  Hypothesis: More frequent CT → more collapse (continuous knob)")
    print("=" * 65)

    data = gen_data(5, 200, 1, 50)

    for freq in [0.0, 0.2, 0.5, 1.0, 2.0]:
        seed(42)
        cfg = {"K": K, "T": T, "d": d, "ct_mode": "full", "ct_freq": freq,
               "bn_dim": 0, "comm_mode": "symmetric", "lr": 0.01}

        model = ParticleModel(**cfg)
        losses, dissims, grad_syms = [], [], []
        for step in range(n_steps):
            idx = step % len(data)
            ids = encode(data[idx][0] + "|" + data[idx][1] + "|", 30)
            loss, particles, grad_sym = model.train_step(ids)
            losses.append(loss)
            grad_syms.append(grad_sym)
            if step % 10 == 0:
                dissims.append(particle_dissimilarity(particles))

        avg_loss = sum(losses[-50:]) / 50
        avg_grad_sym = sum(grad_syms[-50:]) / 50
        avg_dissim = sum(dissims[-5:]) / 5 if dissims else 0.0

        marker = " <-- NO COLLAPSE" if avg_dissim > 0.05 else (" <-- COLLAPSE" if avg_dissim < 0.02 else "")
        print(f"  freq={freq:.1f}: loss={avg_loss:.4f}  dissim={avg_dissim:.4f}  "
              f"grad_sym={avg_grad_sym:.4f}{marker}")

    return True

# ============================================================
# Main: Run all experiments
# ============================================================
if __name__ == "__main__":
    print("=" * 65)
    print("  Multi-Particle Latent Reasoning: Collapse vs Differentiation")
    print("  Pure Python — Zero Imports — Manual Autograd")
    print("=" * 65)
    print(f"  Python: {sys.version.split()[0]}")
    print(f"  VOCAB_SIZE={VOCAB}, d=8-12, K=1-8, T=10-80")
    print("=" * 65)

    # Run all 6 experiments (no timing available due to sandbox)
    run_a1(n_steps=150)
    run_a2(T=60, n_seeds=2)
    run_a3(n_steps=150)
    run_a4(n_steps=150)
    run_a5(n_steps=150)
    run_a6(n_steps=150)

    print(f"\n{'=' * 65}")
    print(f"  ALL EXPERIMENTS COMPLETE")
    print(f"{'=' * 65}")
