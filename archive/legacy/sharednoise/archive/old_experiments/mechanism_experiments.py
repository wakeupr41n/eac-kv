"""Mechanism verification: test nonlinear amplification hypothesis.
Key experiment: SharedNoise + Linear(no GELU) vs SharedNoise + GELU(Linear)
If nonlinear amplification is the mechanism:
  - Linear updater + SharedNoise: particles should NOT collapse
  - GELU updater + SharedNoise: particles SHOULD collapse
Usage: /Users/liqiulin/.pyenv/versions/3.11.6/bin/python3 mechanism_experiments.py
"""
import sys

# ================================================================
# PRNG + Math (same as final_experiments)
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
def pairwise_euclidean(particles):
    """Mean pairwise Euclidean distance."""
    K = len(particles); total = 0.0; count = 0
    for i in range(K):
        for j in range(i+1, K):
            total += _sqrt(sum((particles[i][t]-particles[j][t])**2 for t in range(len(particles[0]))))
            count += 1
    return total / max(count, 1)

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
# Communication Modes (from final_experiments)
# ================================================================

class AdditiveNoise:
    def __init__(self, d, K, sigma=0.1):
        self.d, self.K = d, K
        self.noise = [[randn(0, sigma) for _ in range(d)] for _ in range(K)]
    def forward(self, particles):
        return [[particles[k][j] + self.noise[k][j] for j in range(len(particles[0]))] for k in range(len(particles))]
    def backward(self, grad):
        return grad

class SharedNoise:
    def __init__(self, d, K, sigma=0.1):
        self.d, self.K = d, K
        self.noise = [randn(0, sigma) for _ in range(d)]
    def forward(self, particles):
        K = len(particles); d = len(particles[0])
        return [[particles[k][j] + self.noise[j] for j in range(d)] for k in range(K)]
    def backward(self, grad):
        return grad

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
        out = []
        for i in range(K):
            oi_proj = matvec(self.Wo, self.attn_out[i])
            out.append([particles[i][t]+oi_proj[t] for t in range(d)])
        return out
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

# Ring-structured BPC: asymmetric bottleneck (each particle only gets info from predecessor)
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
        self.compressed = self.compress.forward(p_norm)  # [K, bn]
        bn = self.bn_dim
        out = []
        for k in range(K):
            # Particle k gets compressed info from particle (k-1) only (asymmetric!)
            prev = self.compressed[(k - 1) % K]
            self.expanded_k = self.expand.forward([[v for v in prev]])[0]
            out.append([particles[k][j] + self.expanded_k[j] for j in range(d)])
        self.out = out
        return out
    def backward(self, grad):
        K, d = self.K, self.d; bn = self.bn_dim; lr = self.lr
        dx = [[grad[k][j] for j in range(d)] for k in range(K)]
        # Grad through expand: each particle k's expand uses compressed[k-1]
        d_compressed = zeros(K, bn)
        for k in range(K):
            d_exp_k = [grad[k][j] for j in range(d)]
            d_c_prev = self.expand.backward([d_exp_k])[0]  # [1, bn]
            prev_idx = (k - 1) % K
            for j in range(bn):
                d_compressed[prev_idx][j] += d_c_prev[j]
        d_p_norm_compress = self.compress.backward(d_compressed)
        d_p_norm = [[dx[k][j] + d_p_norm_compress[k][j] for j in range(d)] for k in range(K)]
        return self.ln.backward(d_p_norm)

# ================================================================
# Particle Model — with updater_type option
# ================================================================
class ParticleModel:
    def __init__(self, K=5, T=5, d=6, comm_mode="none", updater_type="gelu",
                 bn_dim=2, noise_sigma=0.1, lr=0.02):
        self.K, self.T, self.d = K, T, d
        self.comm_mode = comm_mode; self.updater_type = updater_type
        self.bn_dim = bn_dim; self.noise_sigma = noise_sigma; self.lr = lr
        self.encoder = Linear(d, d, lr); self.updater = Linear(d, d, lr)
        self.decoder = Linear(d, VOCAB, lr)
        if updater_type == "gelu": self.gelu = GELU()
        else: self.gelu = None
        if comm_mode == "ct":           self.comm = CrossTalk(d, lr)
        elif comm_mode == "addnoise":   self.comm = AdditiveNoise(d, K, noise_sigma)
        elif comm_mode == "sharednoise": self.comm = SharedNoise(d, K, noise_sigma)
        elif comm_mode == "ringbpc":    self.comm = RingBPC(d, bn_dim, lr)
        else:                           self.comm = None

    def forward(self, input_ids, track_trajectory=False):
        S = len(input_ids); K, T, d = self.K, self.T, self.d
        x = [[0.0]*d]; ns = min(S,10)
        for s in range(ns): x[0][input_ids[s]%d] += 1.0/ns
        ctx = self.gelu.forward(self.encoder.forward(x))[0] if self.gelu else self.encoder.forward(x)[0]
        p = [[ctx[j]+randn(0,0.02) for j in range(d)] for _ in range(K)]
        trajectory = []  # (step, pairwise_euclidean, dissim)
        for t in range(T):
            pu = self.updater.forward(p)
            if self.gelu: pu = self.gelu.forward(pu)
            for k in range(K):
                for j in range(d): p[k][j] += pu[k][j]
            if self.comm: p = self.comm.forward(p)
            if track_trajectory:
                trajectory.append((t, pairwise_euclidean(p), particle_dissim(p)))
        final = mean_vec(p)
        return [self.decoder.forward([final])[0][:] for _ in range(S)], p, trajectory

    def train_step(self, input_ids, track_trajectory=False):
        logits, particles, trajectory = self.forward(input_ids, track_trajectory)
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
        return loss, particles, trajectory

# ================================================================
# Runner
# ================================================================
def run_with_tracking(name, kwargs, data, n_steps=50, seed_val=42):
    seed(seed_val)
    m = ParticleModel(**kwargs)
    dissims, losses, all_traj = [], [], []
    for s in range(n_steps):
        track_this = (s >= n_steps-10 and s%2==0)  # track last 10 steps
        ids = encode(data[s%len(data)][0]+"|"+data[s%len(data)][1]+"|", 30)
        loss, particles, trajectory = m.train_step(ids, track_trajectory=track_this)
        losses.append(loss)
        if s >= n_steps-20 and s%2==0:
            dissims.append(particle_dissim(particles))
        if track_this and trajectory:
            all_traj.append(trajectory)
    # Average trajectory across tracked steps
    avg_traj = []
    if all_traj:
        for t_idx in range(len(all_traj[0])):
            euc_avg = sum(all_traj[s][t_idx][1] for s in range(len(all_traj)))/len(all_traj)
            dis_avg = sum(all_traj[s][t_idx][2] for s in range(len(all_traj)))/len(all_traj)
            avg_traj.append((all_traj[0][t_idx][0], euc_avg, dis_avg))
    al = sum(losses[-10:])/10
    ad = sum(dissims)/len(dissims) if dissims else 0
    return al, ad, avg_traj

# ================================================================
# Main
# ================================================================
out = open("/Users/liqiulin/desktop/late_reasoning/mplr/mechanism_results.txt", "w")
def p(*args, **kw):
    print(*args, **kw)
    print(*args, **kw, file=out)

p("="*72)
p("  MECHANISM VERIFICATION EXPERIMENTS")
p("  Testing the nonlinear amplification hypothesis")
p("="*72)

data = gen_data(5, 100, 1, 50)

# ===== P0: Linear vs GELU updater (THE critical test) =====
p("\n" + "-"*72)
p("  P0: LINEAR vs GELU UPDATER")
p("  Hypothesis: nonlinear amplification causes collapse")
p("  Prediction: Linear+SharedNoise should NOT collapse")
p("-"*72)

for label, kw in [
    # GELU updater (original)
    ("GELU+SharedNoise",     {"K":5, "T":5, "d":6, "comm_mode":"sharednoise", "updater_type":"gelu", "noise_sigma":0.1, "lr":0.02}),
    ("GELU+AddNoise",        {"K":5, "T":5, "d":6, "comm_mode":"addnoise", "updater_type":"gelu", "noise_sigma":0.1, "lr":0.02}),
    ("GELU+NoCT",            {"K":5, "T":5, "d":6, "comm_mode":"none", "updater_type":"gelu", "lr":0.02}),
    # Linear updater (NO GELU)
    ("LINEAR+SharedNoise",   {"K":5, "T":5, "d":6, "comm_mode":"sharednoise", "updater_type":"linear", "noise_sigma":0.1, "lr":0.02}),
    ("LINEAR+AddNoise",      {"K":5, "T":5, "d":6, "comm_mode":"addnoise", "updater_type":"linear", "noise_sigma":0.1, "lr":0.02}),
    ("LINEAR+NoCT",          {"K":5, "T":5, "d":6, "comm_mode":"none", "updater_type":"linear", "lr":0.02}),
    # CT with both
    ("GELU+CT",              {"K":5, "T":5, "d":6, "comm_mode":"ct", "updater_type":"gelu", "lr":0.02}),
    ("LINEAR+CT",            {"K":5, "T":5, "d":6, "comm_mode":"ct", "updater_type":"linear", "lr":0.02}),
]:
    al, ad, traj = run_with_tracking(label, kw, data, 50, 42)
    # Key metric: for SharedNoise, LINEAR should have HIGH dissim, GELU should have LOW
    verdict = ""
    if "SharedNoise" in label:
        if "LINEAR" in label:
            verdict = " <<< KEY: LINEAR+SharedNoise should NOT collapse if nonlinear amp is mechanism"
        else:
            verdict = " <<< KEY: GELU+SharedNoise should collapse"
    p(f"  {label:22s}: loss={al:.4f}  dissim={ad:.4f}{verdict}")
    # Print trajectory
    if traj:
        p(f"    Trajectory (t, pairwise_euclidean, dissim):")
        for t, euc, dis in traj:
            p(f"      t={t}: euc={euc:.4f}  dissim={dis:.4f}")

# ===== P1: Noise Magnitude Sweep =====
p("\n" + "-"*72)
p("  P1: NOISE MAGNITUDE SWEEP (SharedNoise)")
p("  Hypothesis: larger noise -> faster drift -> faster collapse")
p("-"*72)

for sigma in [0.01, 0.05, 0.1, 0.2, 0.5]:
    al, ad, traj = run_with_tracking(f"sigma={sigma:.2f}", {
        "K":5, "T":5, "d":6, "comm_mode":"sharednoise",
        "updater_type":"gelu", "noise_sigma":sigma, "lr":0.02
    }, data, 50, 42)
    p(f"  sigma={sigma:.2f}: loss={al:.4f}  dissim={ad:.4f}")
    if traj:
        p(f"    t=0:  euc={traj[0][1]:.4f}  ->  t=T-1: euc={traj[-1][1]:.4f}")

# ===== P2: Asymmetric Bottleneck (Ring-BPC) =====
p("\n" + "-"*72)
p("  P2: ASYMMETRIC BOTTLENECK (Ring-BPC)")
p("  Hypothesis: asymmetric communication should avoid collapse")
p("-"*72)

for label, kw in [
    ("RingBPC(bn=2,GELU)",  {"K":5, "T":5, "d":6, "comm_mode":"ringbpc", "updater_type":"gelu", "bn_dim":2, "lr":0.02}),
    ("RingBPC(bn=3,GELU)",  {"K":5, "T":5, "d":6, "comm_mode":"ringbpc", "updater_type":"gelu", "bn_dim":3, "lr":0.02}),
    ("RingBPC(bn=2,LINEAR)",{"K":5, "T":5, "d":6, "comm_mode":"ringbpc", "updater_type":"linear", "bn_dim":2, "lr":0.02}),
    ("NoCT(GELU,baseline)", {"K":5, "T":5, "d":6, "comm_mode":"none", "updater_type":"gelu", "lr":0.02}),
    ("CT(GELU,baseline)",   {"K":5, "T":5, "d":6, "comm_mode":"ct", "updater_type":"gelu", "lr":0.02}),
]:
    al, ad, traj = run_with_tracking(label, kw, data, 50, 42)
    verdict = ""
    if "RingBPC" in label and ad > 0.05: verdict = " <<< ASYMMETRIC WORKS"
    p(f"  {label:22s}: loss={al:.4f}  dissim={ad:.4f}{verdict}")
    if traj:
        p(f"    t=0:  euc={traj[0][1]:.4f}  ->  t=T-1: euc={traj[-1][1]:.4f}")

# ===== Summary =====
p("\n" + "="*72)
p("  MECHANISM VERIFICATION COMPLETE")
p("="*72)
p("  P0: If LINEAR+SharedNoise has HIGH dissim -> nonlinear amp CONFIRMED")
p("     If LINEAR+SharedNoise has LOW dissim  -> mechanism is different")
p("  P1: If dissim decreases with sigma -> drift magnitude controls collapse")
p("  P2: If RingBPC avoids collapse -> asymmetric communication is the solution")
p("="*72)

p("\nResults saved to mechanism_results.txt")
out.close()
