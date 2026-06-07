"""
Minimal experiment using random perturbation training (ZERO imports, O(1) per step).

Question: When K particles communicate via CrossTalk, do they naturally
develop DISSIMILAR representations?

Method:
- K particle vectors of dimension d, trained on N-step arithmetic
- CrossTalk: each particle's update uses info from all particles
- Measure: average pairwise cosine dissimilarity after training
- If dissimilarity > 0 (baseline: random init), particles differentiate
"""
# Only sys (built-in module, no FileFinder needed)
import sys

# ============================================================
# PRNG (Xorshift, self-contained)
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
def randint(lo, hi):
    return int(lo + rand() * (hi - lo + 1))
def randn():
    """CLT: sum of 12 uniforms -> approx Gaussian(0,1)."""
    s = sum(rand() for _ in range(12)) - 6.0
    return s * 0.5  # scaled to ~N(0, 0.25)

def _exp(x):
    """Compute exp(x) via Taylor series with range limiting."""
    if x > 20: return 485165195.0
    if x < -20: return 0.0
    result, term, n = 1.0, 1.0, 1
    for _ in range(30):
        term *= x / n; result += term; n += 1
        if abs(term) < 1e-10: break
    return max(result, 0.0)

def _ln(x):
    """Compute ln(x) for x > 0 using Newton's method."""
    if x <= 0: return -1e10
    y = x - 1.0
    for _ in range(20):
        ey = _exp(y)
        if ey < 1e-10: break
        y = y - (ey - x) / max(ey, 1e-10)
    return y

# ============================================================
# Tiny model: K particle vectors (d-dim), linear encoder/decoder
# ============================================================
class TinyModel:
    def __init__(self, K=5, d=8, T=10, ct=True):
        self.K, self.d, self.T = K, d, T
        self.ct = ct
        # Particle states: [K, d]
        self.P = [[randn()*0.1 for _ in range(d)] for _ in range(K)]
        # Encoder: input -> shared context [d]
        self.W_enc = [[randn()*0.1 for _ in range(d)] for _ in range(d)]
        # Updater: particle state update [d, d]
        self.W_upd = [[randn()*0.1 for _ in range(d)] for _ in range(d)]
        # CrossTalk weights: query, key, value [d, d]
        self.W_q = [[randn()*0.1 for _ in range(d)] for _ in range(d)]
        self.W_k = [[randn()*0.1 for _ in range(d)] for _ in range(d)]
        self.W_v = [[randn()*0.1 for _ in range(d)] for _ in range(d)]
        # Decoder: [d, vocab]
        self.W_out = [[randn()*0.1 for _ in range(d)] for _ in range(18)]
        # Collect all parameters
        self._param_list = [self.P, self.W_enc, self.W_upd, self.W_q,
                           self.W_k, self.W_v, self.W_out]

    def n_params(self):
        return sum(len(m)*len(m[0]) for m in self._param_list)

    def clone_params(self):
        return [[[v for v in row] for row in m] for m in self._param_list]

    def restore_params(self, saved):
        for m, s in zip(self._param_list, saved):
            for i in range(len(m)):
                for j in range(len(m[0])):
                    m[i][j] = s[i][j]

    def perturb(self, scale=0.01):
        saved = self.clone_params()
        for m in self._param_list:
            for i in range(len(m)):
                for j in range(len(m[0])):
                    m[i][j] += randn() * scale
        return saved

    def matvec(self, W, x):
        """W: [r, c], x: [c] -> [r]"""
        r, c = len(W), len(W[0])
        return [sum(W[i][j] * x[j] for j in range(c)) for i in range(r)]

    def softmax(self, x):
        mx = max(x)
        exps = [_exp(v - mx) for v in x]
        s = sum(exps) or 1.0
        return [e/s for e in exps]

    def crosstalk(self, particles):
        """Cross-particle attention: each particle attends to all others."""
        K, d = len(particles), len(particles[0])
        new_particles = []
        for i in range(K):
            q_i = self.matvec(self.W_q, particles[i])
            # Attend to all particles
            scores = []
            for j in range(K):
                k_j = self.matvec(self.W_k, particles[j])
                scores.append(sum(q_i[t] * k_j[t] for t in range(d)) / (d**0.5))
            attn = self.softmax(scores)
            # Weighted value sum
            out = [0.0]*d
            for j in range(K):
                v_j = self.matvec(self.W_v, particles[j])
                for t in range(d):
                    out[t] += attn[j] * v_j[t]
            new_particles.append(out)
        return new_particles

    def forward(self, input_vec, targets):
        """input_vec: [d] (encoded input), targets: list of token indices"""
        K, d, T = self.K, self.d, self.T

        # Encode input to shared context
        context = self.matvec(self.W_enc, input_vec)

        # Initialize K particles from context + noise
        particles = [[context[j] + randn()*0.02 for j in range(d)] for _ in range(K)]

        # Recurrent update
        for t in range(T):
            new_p = []
            for k in range(K):
                pk = self.matvec(self.W_upd, particles[k])
                # Residual update
                new_p.append([particles[k][j] + pk[j] for j in range(d)])
            particles = new_p
            # CrossTalk every step
            if self.ct:
                particles = self.crosstalk(particles)

        # Decode: mean particle -> logits
        final = [0.0]*d
        for k in range(K):
            for j in range(d):
                final[j] += particles[k][j] / K

        logits = self.matvec(self.W_out, final)
        probs = self.softmax(logits)

        # Cross-entropy loss (avg over targets)
        loss = 0.0
        for t in targets:
            if t >= 0 and t < len(probs):
                loss -= _ln(max(probs[t], 1e-10))
        return loss / max(len(targets), 1), particles

# ============================================================
# Data
# ============================================================
def gen_data(N, num, lo, hi):
    samples = []
    for _ in range(num):
        x = randint(lo, hi); parts = [f"x0={x}"]; steps = []
        for _ in range(N):
            op = randint(0, 2); v = randint(lo, hi)
            if op == 0: x += v
            elif op == 1: x -= v
            else: x *= v
            parts.append("+-*"[op] + str(v)); steps.append(op)
        samples.append((",".join(parts), str(x), steps))
    return samples

C2I = {}
for idx, c in enumerate(" 0123456789-=+*,"):
    C2I[c] = idx

def encode(text, max_len=30):
    return [C2I.get(c, 0) for c in text[:max_len]]

# ============================================================
# Training via random perturbation
# ============================================================
def train(model, samples, steps=200, lr=0.01):
    """Perturbation-based training: try random changes, keep if loss improves."""
    best_loss = 1e10
    for s in range(steps):
        # Random sample
        idx = randint(0, len(samples)-1)
        text = samples[idx][0] + "|" + samples[idx][1] + "|"
        ids = encode(text, 30)
        # Simple input representation: bag-of-tokens
        input_vec = [0.0]*model.d
        for t in ids[:10]:
            input_vec[t % model.d] += 1.0 / 10.0

        # Current loss
        cur_loss, _ = model.forward(input_vec, ids)

        # Perturb and test
        saved = model.perturb(lr * max(0.5, 1.0 - s/steps))
        new_loss, particles = model.forward(input_vec, ids)

        if new_loss < cur_loss:
            best_loss = min(best_loss, new_loss)
        else:
            model.restore_params(saved)

    return best_loss

# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    seed(42)
    print("Minimal experiment: do particles differentiate with CrossTalk?")
    print("=" * 50)

    samples = gen_data(5, 100, 1, 50)
    print(f"Data: {len(samples)} N=5 chains (no imports, pure Python)")

    # Test K values with and without CrossTalk
    for K in [3, 5, 7]:
        for ct in [True, False]:
            label = f"K={K} ct={'Y' if ct else 'N'}"
            model = TinyModel(K=K, d=8, T=K*2, ct=ct)
            np = model.n_params()
            loss = train(model, samples, steps=500, lr=0.03)

            # Measure particle dissimilarity (cosine distance)
            if K == 1:
                dissim = 0.0  # single particle, no comparison
            else:
                _, particles = model.forward([0.0]*8, [0])
                K_act = len(particles)
                sims = []
                for i in range(K_act):
                    for j in range(i+1, K_act):
                        dot = sum(particles[i][dd]*particles[j][dd] for dd in range(8))
                        n1 = max(sum(v*v for v in particles[i]), 1e-15) ** 0.5
                        n2 = max(sum(v*v for v in particles[j]), 1e-15) ** 0.5
                        sim = max(-1.0, min(1.0, dot / max(n1*n2, 1e-15)))
                        sims.append(sim)
                avg_sim = sum(sims)/len(sims) if sims else 0.0
                dissim = 1.0 - avg_sim
            print(f"  {label}: loss={loss:.4f} dissim={dissim:.4f} params={np}")

    print("\nDone.")
    print("dissim > 0.05 = particles have differentiated representations")
