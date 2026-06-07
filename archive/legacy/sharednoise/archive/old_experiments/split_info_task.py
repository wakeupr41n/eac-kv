"""Split-information task: each particle gets partial input.
Tests whether asymmetric communication provides real coordination benefit.
Usage: /Users/liqiulin/.pyenv/versions/3.11.6/bin/python3 split_info_task.py
"""
import sys

# ================================================================
# PRNG + Math (identical to previous experiments)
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
def zeros(r, c=1): return [[0.0] * c for _ in range(r)]
def clone(m):
    if isinstance(m[0], list): return [[v for v in row] for row in m]
    return [v for v in m]
def matvec(W, x):
    return [sum(W[i][j] * x[j] for j in range(len(W[0]))) for i in range(len(W))]
def vec_dot(a, b): return sum(a[i] * b[i] for i in range(len(a)))
def vec_norm(v): return _sqrt(max(sum(x * x for x in v), 1e-15))
def mean_vec(vectors):
    K, d = len(vectors), len(vectors[0])
    return [sum(vectors[k][j] for k in range(K)) / K for j in range(d)]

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
# Layers (compact)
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
# Communication (same as before)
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
        self.scores = [[vec_dot(self.Q[i], self.Kp[j])/sc for j in range(K)] for i in range(K)]
        self.attn = []
        for i in range(K):
            scores_i = self.scores[i]; mx = max(scores_i)
            exps = [_exp(s-mx) for s in scores_i]; s = sum(exps) or 1.0
            self.attn.append([e/s for e in exps])
        self.attn_out = [[sum(self.attn[i][j]*self.V[j][t] for j in range(K)) for t in range(d)] for i in range(K)]
        return [[particles[i][t] + matvec(self.Wo, self.attn_out[i])[t] for t in range(d)] for i in range(K)]
    def backward(self, grad):
        K, d = self.K, self.d; lr = self.lr
        dx = zeros(K, d); d_out_proj = zeros(K, d)
        for i in range(K):
            for t in range(d):
                dx[i][t] += grad[i][t]; d_out_proj[i][t] = grad[i][t]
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
                    d_Q[i][t] += ds * self.Kp[j][t]; d_K[j][t] += ds * self.Q[i][t]
        for k in range(K):
            for i in range(d):
                for j in range(d):
                    self.Wq[i][j] -= lr * d_Q[k][i] * self.p_norm[k][j] / K
                    self.Wk[i][j] -= lr * d_K[k][i] * self.p_norm[k][j] / K
                    self.Wv[i][j] -= lr * d_V[k][i] * self.p_norm[k][j] / K
        return self.ln.backward(dx)

class SharedNoise:
    def __init__(self, d, K, sigma=0.1):
        self.d, self.K = d, K
        self.noise = [randn(0, sigma) for _ in range(d)]
    def forward(self, particles):
        return [[particles[k][j] + self.noise[j] for j in range(len(particles[0]))] for k in range(len(particles))]
    def backward(self, grad): return grad

class AdditiveNoise:
    def __init__(self, d, K, sigma=0.1):
        self.d, self.K = d, K
        self.noise = [[randn(0, sigma) for _ in range(d)] for _ in range(K)]
    def forward(self, particles):
        return [[particles[k][j] + self.noise[k][j] for j in range(len(particles[0]))] for k in range(len(particles))]
    def backward(self, grad): return grad

class RingBPC:
    def __init__(self, d, bn_dim, lr=0.02):
        self.d, self.bn_dim = d, bn_dim
        self.compress = Linear(d, bn_dim, lr)
        self.expand = Linear(bn_dim, d, lr)
        self.ln = LayerNorm(d, lr); self.lr = lr
    def forward(self, particles):
        K, d = len(particles), len(particles[0]); self.K, self.d = K, d
        self.p_in = particles
        p_norm = self.ln.forward(particles); self.p_norm = p_norm
        self.compressed = self.compress.forward(p_norm)
        bn = self.bn_dim
        out = []
        for k in range(K):
            prev = self.compressed[(k - 1) % K]
            expanded_k = self.expand.forward([[v for v in prev]])[0]
            out.append([particles[k][j] + expanded_k[j] for j in range(d)])
        return out
    def backward(self, grad):
        K, d = self.K, self.d; bn = self.bn_dim
        dx = [[grad[k][j] for j in range(d)] for k in range(K)]
        d_compressed = zeros(K, bn)
        for k in range(K):
            d_exp_k = [grad[k][j] for j in range(d)]
            d_c_prev = self.expand.backward([d_exp_k])[0]
            prev_idx = (k - 1) % K
            for j in range(bn):
                d_compressed[prev_idx][j] += d_c_prev[j]
        d_p_norm_compress = self.compress.backward(d_compressed)
        d_p_norm = [[dx[k][j] + d_p_norm_compress[k][j] for j in range(d)] for k in range(K)]
        return self.ln.backward(d_p_norm)

# ================================================================
# Model with SPLIT INPUT initialization
# ================================================================
class SplitParticleModel:
    def __init__(self, K=5, T=5, d=6, comm_mode="none", bn_dim=2, noise_sigma=0.1, lr=0.02):
        self.K, self.T, self.d = K, T, d
        self.comm_mode = comm_mode; self.bn_dim = bn_dim; self.noise_sigma = noise_sigma; self.lr = lr
        self.encoder = Linear(d, d, lr); self.updater = Linear(d, d, lr)
        self.decoder = Linear(d, VOCAB, lr); self.gelu = GELU()
        if comm_mode == "ct":           self.comm = CrossTalk(d, lr)
        elif comm_mode == "sharednoise": self.comm = SharedNoise(d, K, noise_sigma)
        elif comm_mode == "addnoise":   self.comm = AdditiveNoise(d, K, noise_sigma)
        elif comm_mode == "ringbpc":    self.comm = RingBPC(d, bn_dim, lr)
        else:                           self.comm = None

    def forward_with_metrics(self, input_ids):
        """Each particle k gets dimensions [k*d/K : (k+1)*d/K] of full context, rest zeroed."""
        S = len(input_ids); K, T, d = self.K, self.T, self.d
        # Full context (shared encoder)
        x = [[0.0]*d]; ns = min(S,10)
        for s in range(ns): x[0][input_ids[s]%d] += 1.0/ns
        full_ctx = self.gelu.forward(self.encoder.forward(x))[0]

        # Split: particle k gets chunk k of full_ctx
        chunk_size = max(1, d // K)
        p = []
        for k in range(K):
            pk = [randn(0, 0.02) for _ in range(d)]  # small noise baseline
            start = k * chunk_size
            end = min((k+1)*chunk_size, d)
            for j in range(start, end):
                pk[j] = full_ctx[j] + randn(0, 0.02)
            p.append(pk)

        total_drift = [[0.0]*d for _ in range(K)]
        for t in range(T):
            p_before = clone(p)
            pu = self.gelu.forward(self.updater.forward(p))
            for k in range(K):
                for j in range(d): p[k][j] += pu[k][j]
            if self.comm: p = self.comm.forward(p)
            for k in range(K):
                for j in range(d):
                    total_drift[k][j] += p[k][j] - p_before[k][j]

        final = mean_vec(p)

        # Drift alignment
        da = 0.0; cnt = 0
        for i in range(K):
            for j in range(i+1, K):
                ni = vec_norm(total_drift[i]); nj = vec_norm(total_drift[j])
                if ni > 1e-15 and nj > 1e-15:
                    da += sum(total_drift[i][t2]*total_drift[j][t2] for t2 in range(d)) / (ni * nj)
                cnt += 1
        da = da / max(cnt, 1)

        # Dissimilarity
        cs = []
        for i in range(K):
            for j in range(i+1, K):
                ni = vec_norm(p[i]); nj = vec_norm(p[j])
                if ni > 1e-15 and nj > 1e-15:
                    cs.append(sum(p[i][t2]*p[j][t2] for t2 in range(d)) / (ni * nj))
        dissim = 1.0 - (sum(cs)/len(cs) if cs else 0)

        # Info completeness: how well does the mean capture the full context?
        info_gap = sum((final[j] - full_ctx[j])**2 for j in range(d))

        return [self.decoder.forward([final])[0][:] for _ in range(S)], p, {
            "drift_align": da, "dissim": dissim, "info_gap": info_gap
        }

    def train_step(self, input_ids):
        logits, particles, di = self.forward_with_metrics(input_ids)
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
        if self.comm: d_p = self.comm.backward(d_p)
        return loss, particles, di

# ================================================================
# Runner
# ================================================================
def run_split(name, kwargs, data, n_steps=80, seed_val=42):
    seed(seed_val)
    m = SplitParticleModel(**kwargs)
    di = None; losses = []
    for s in range(n_steps):
        ids = encode(data[s%len(data)][0]+"|"+data[s%len(data)][1]+"|", 30)
        loss, particles, di_s = m.train_step(ids)
        losses.append(loss)
        if s == n_steps - 1: di = di_s
    al = sum(losses[-10:])/10
    return al, di

# ================================================================
# Main
# ================================================================
out = open("/Users/liqiulin/desktop/late_reasoning/mplr/split_info_results.txt", "w")
def p(*args, **kw):
    print(*args, **kw)
    print(*args, **kw, file=out)

p("="*72)
p("  SPLIT-INFORMATION TASK")
p("  Each particle k gets dimensions [k*d/K : (k+1)*d/K] of input")
p("  Task requires combining info across particles via communication")
p("="*72)

data = gen_data(5, 100, 1, 50)

p("\n--- d=6, K=6 (each particle gets 1 dimension!) ---")
p(f"  {'Mode':18s} {'Loss':>8s} {'drift_align':>12s} {'dissim':>8s} {'info_gap':>10s} {'State':>14s}")
p("-"*72)

for name, kw in [
    ("NoCT",            {"K":6, "T":5, "d":6, "comm_mode":"none", "lr":0.02}),
    ("CT(QKV)",         {"K":6, "T":5, "d":6, "comm_mode":"ct", "lr":0.02}),
    ("SharedNoise",     {"K":6, "T":5, "d":6, "comm_mode":"sharednoise", "noise_sigma":0.1, "lr":0.02}),
    ("AddNoise",        {"K":6, "T":5, "d":6, "comm_mode":"addnoise", "noise_sigma":0.1, "lr":0.02}),
    ("RingBPC(bn=2)",   {"K":6, "T":5, "d":6, "comm_mode":"ringbpc", "bn_dim":2, "lr":0.02}),
    ("RingBPC(bn=3)",   {"K":6, "T":5, "d":6, "comm_mode":"ringbpc", "bn_dim":3, "lr":0.02}),
]:
    al, di = run_split(name, kw, data, 80, 42)
    if di:
        state = "COLLAPSED" if di["dissim"] < 0.05 else ("DIVERSE" if di["dissim"] > 0.1 else "INTERMED")
        note = ""
        if name == "NoCT": note = " <<< No communication: should FAIL"
        elif "RingBPC" in name and di["dissim"] > 0.1: note = " <<< Asymmetric works?"
        p(f"  {name:18s} {al:8.4f} {di['drift_align']:12.4f} {di['dissim']:8.4f} {di['info_gap']:10.4f} {state:>14s}{note}")

p("\n" + "="*72)
p("  KEY QUESTION:")
p("  With split input: NoCT should FAIL (can't share missing dims)")
p("  RingBPC should succeed (ring passes missing info) AND stay diverse")
p("  CT should succeed at task BUT collapse (dissim->0)")
p("  If RingBPC loss < NoCT loss AND dissim > 0.1: ASYMMETRIC COMMUNICATION")
p("  provides real coordination benefit without collapse.")
p("  info_gap measures how well the mean particle captures the full input")
p("  (lower info_gap = better information integration across particles)")
p("="*72)

p("\nResults saved to split_info_results.txt")
out.close()
