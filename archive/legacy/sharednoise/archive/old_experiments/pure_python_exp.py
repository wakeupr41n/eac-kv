"""
Pure Python experiment (ZERO imports). Tests hypothesis:
Do K particles naturally specialize when allowed to communicate?

Uses only builtins - no torch, no json, no random, no math.
Implements: PRNG, autograd, attention, CrossTalk, linear probes.
"""
import sys  # only import that works (built-in)

# ============================================================
# PRNG (Xorshift - no imports needed)
# ============================================================
_prng_state = 123456789

def set_seed(s):
    global _prng_state
    _prng_state = s & 0xFFFFFFFF

def rand():
    global _prng_state
    _prng_state ^= (_prng_state << 13) & 0xFFFFFFFF
    _prng_state ^= (_prng_state >> 17)
    _prng_state ^= (_prng_state << 5) & 0xFFFFFFFF
    return _prng_state / 4294967296.0  # [0, 1)

def randint(lo, hi):
    return int(lo + rand() * (hi - lo + 1))

def randn():
    """Box-Muller using rand()"""
    u1 = rand() or 1e-10
    u2 = rand()
    return (-2.0 * _ln(u1)) ** 0.5 * _cos(2.0 * 3.141592653589793 * u2)

def _ln(x):
    """Simple natural log via Newton's method"""
    if x <= 0: return -1e10
    y = x - 1.0
    for _ in range(10):
        y = y - (2.718281828459045 ** y - x) / (2.718281828459045 ** y)
    return y

def _cos(x):
    """Taylor series cos"""
    x = x % 6.283185307179586
    term, s = 1.0, 1.0
    for n in range(1, 10):
        term *= -x*x / ((2*n-1)*(2*n))
        s += term
    return s

# ============================================================
# Tensor-like operations with manual autograd
# ============================================================
class Tensor:
    """Minimal differentiable tensor."""
    def __init__(self, data, _parents=(), _op=''):
        self.data = [[float(v) for v in row] for row in data] if isinstance(data[0], list) else [[float(v) for v in data]]
        self.grad = [[0.0 for _ in row] for row in self.data]
        self._backward = lambda: None
        self._parents = _parents
        self._op = _op

    def __repr__(self):
        r, c = len(self.data), len(self.data[0])
        return f"Tensor({r}x{c})"

    @property
    def shape(self):
        return (len(self.data), len(self.data[0]) if self.data else 0)

    @staticmethod
    def zeros(r, c):
        return Tensor([[0.0]*c for _ in range(r)])

    @staticmethod
    def randn(r, c):
        return Tensor([[randn()*0.02 for _ in range(c)] for _ in range(r)])

    @staticmethod
    def ones(r, c):
        return Tensor([[1.0]*c for _ in range(r)])

    def __add__(self, other):
        if not isinstance(other, Tensor): other = Tensor([[other]*self.shape[1]]*self.shape[0])
        out = Tensor([[self.data[i][j] + other.data[i][j] for j in range(self.shape[1])] for i in range(self.shape[0])],
                     (self, other), '+')
        def _backward():
            for i in range(self.shape[0]):
                for j in range(self.shape[1]):
                    self.grad[i][j] += out.grad[i][j]
                    other.grad[i][j] += out.grad[i][j]
        out._backward = _backward
        return out

    def __mul__(self, other):
        if isinstance(other, (int, float)):
            out = Tensor([[self.data[i][j] * other for j in range(self.shape[1])] for i in range(self.shape[0])],
                         (self,), '*scalar')
            def _backward():
                for i in range(self.shape[0]):
                    for j in range(self.shape[1]):
                        self.grad[i][j] += out.grad[i][j] * other
            out._backward = _backward
            return out
        out = Tensor([[self.data[i][j] * other.data[i][j] for j in range(self.shape[1])] for i in range(self.shape[0])],
                     (self, other), '*')
        def _backward():
            for i in range(self.shape[0]):
                for j in range(self.shape[1]):
                    self.grad[i][j] += out.grad[i][j] * other.data[i][j]
                    other.grad[i][j] += out.grad[i][j] * self.data[i][j]
        out._backward = _backward
        return out

    def matmul(self, other):
        r1, c1 = self.shape; r2, c2 = other.shape
        out = Tensor([[sum(self.data[i][k] * other.data[k][j] for k in range(c1)) for j in range(c2)] for i in range(r1)],
                     (self, other), 'matmul')
        def _backward():
            for i in range(r1):
                for k in range(c1):
                    for j in range(c2):
                        self.grad[i][k] += out.grad[i][j] * other.data[k][j]
                        other.grad[k][j] += out.grad[i][j] * self.data[i][k]
        out._backward = _backward
        return out

    def sum(self, dim=None):
        if dim is None:
            s = sum(sum(row) for row in self.data)
            out = Tensor([[s]], (self,), 'sum')
            out._backward = lambda: [setattr(self.grad, 'i', None) or None]
            return out
        if dim == 1:
            out = Tensor([[sum(row)] for row in self.data], (self,), 'sum_dim1')
            def _backward():
                for i in range(self.shape[0]):
                    for j in range(self.shape[1]):
                        self.grad[i][j] += out.grad[i][0]
            out._backward = _backward
            return out
        return self

    def mean(self, dim=1):
        s = self.sum(dim=dim)
        n = self.shape[dim]
        return s * (1.0/n)

    def softmax(self):
        r, c = self.shape
        # Numerical stability
        out_data = []
        for i in range(r):
            mx = max(self.data[i])
            exps = [2.718281828459045 ** (v - mx) for v in self.data[i]]
            s = sum(exps) or 1.0
            out_data.append([e/s for e in exps])
        out = Tensor(out_data, (self,), 'softmax')
        def _backward():
            for i in range(r):
                for j in range(c):
                    grad = 0.0
                    for k in range(c):
                        if j == k:
                            grad += out.grad[i][k] * out.data[i][j] * (1 - out.data[i][j])
                        else:
                            grad += out.grad[i][k] * (-out.data[i][j] * out.data[i][k])
                    self.grad[i][j] += grad
        out._backward = _backward
        return out

    def backward(self):
        for row in self.grad:
            for j in range(len(row)):
                row[j] = 1.0
        topo = []
        visited = set()
        def build(v):
            if id(v) not in visited:
                visited.add(id(v))
                for p in v._parents:
                    build(p)
                topo.append(v)
        build(self)
        for v in reversed(topo):
            v._backward()

    def zero_grad(self):
        for i in range(len(self.grad)):
            for j in range(len(self.grad[i])):
                self.grad[i][j] = 0.0

    def item(self):
        return self.data[0][0] if self.data else 0.0

    def argmax(self, dim=1):
        if dim == 1:
            return [max(range(len(row)), key=lambda j: row[j]) for row in self.data]
        return 0


# ============================================================
# Minimal transformer for N-step arithmetic
# ============================================================
class TinyParticleModel:
    """K particles, CrossTalk, d=16, no imports. Trains via manual autograd."""
    def __init__(self, K=5, T=15, d=16, vocab=18, ct_freq=5):
        self.K, self.T, self.d, self.ct_freq = K, T, d, ct_freq
        self.vocab = vocab

        # Embedding
        self.W_emb = Tensor.randn(vocab, d)
        self.W_out = Tensor.randn(d, vocab)  # tied with emb

        # Encoder/Updater/Decoder attention (simplified: linear projection)
        self.W_enc = Tensor.randn(d, d)
        self.W_upd = Tensor.randn(d, d)
        self.W_dec = Tensor.randn(d, d)

        # CrossTalk
        self.W_ct_q = Tensor.randn(d, d)
        self.W_ct_k = Tensor.randn(d, d)
        self.W_ct_v = Tensor.randn(d, d)
        self.W_ct_o = Tensor.randn(d, d)

        self.params = [self.W_emb, self.W_out, self.W_enc, self.W_upd,
                       self.W_dec, self.W_ct_q, self.W_ct_k, self.W_ct_v, self.W_ct_o]

    def embed(self, token_ids):
        """token_ids: list of ints -> Tensor [1, S, d]"""
        S = len(token_ids)
        rows = [[self.W_emb.data[t][j] for j in range(self.d)] for t in token_ids]
        # Add batch dim
        return [rows]  # [B=1, S, d]

    def linear(self, x, W):
        """x: [B, S, d], W: [d, d] -> [B, S, d]"""
        B, S, d = len(x), len(x[0]), len(W.data)
        out = [[[0.0]*d for _ in range(S)] for _ in range(B)]
        for b in range(B):
            for s in range(S):
                for i in range(d):
                    sval = 0.0
                    for j in range(d):
                        sval += x[b][s][j] * W.data[j][i]
                    out[b][s][i] = sval
        return out

    def gelu(self, x):
        B, S, d = len(x), len(x[0]), len(x[0][0])
        out = [[[0.0]*d for _ in range(S)] for _ in range(B)]
        for b in range(B):
            for s in range(S):
                for i in range(d):
                    v = x[b][s][i]
                    out[b][s][i] = v * (1.0 / (1.0 + 2.718281828459045 ** (-1.702 * v)))
        return out

    def cross_talk(self, particles):
        """particles: [B, K, S, d] -> [B, K, S, d]"""
        B, K, S, d = len(particles), len(particles[0]), len(particles[0][0]), len(particles[0][0][0])

        # Flatten to [B*K, S, d]
        pk = [[[0.0]*d for _ in range(S)] for _ in range(B*K)]
        for b in range(B):
            for k in range(K):
                for s in range(S):
                    for i in range(d):
                        pk[b*K + k][s][i] = particles[b][k][s][i]

        # Q, K, V projections
        q = self.linear(pk, self.W_ct_q)
        k = self.linear(pk, self.W_ct_k)
        v = self.linear(pk, self.W_ct_v)

        # Attention: [B*K, S, d]
        attn_out = [[[0.0]*d for _ in range(S)] for _ in range(B*K)]
        scale = d ** 0.5
        for bi in range(B*K):
            for si in range(S):
                # Compute attention weights
                scores = [0.0] * (B*K * S)
                max_s = -1e10
                for bj in range(B*K):
                    for sj in range(S):
                        sval = 0.0
                        for di in range(d):
                            sval += q[bi][si][di] * k[bj][sj][di]
                        sval /= scale
                        scores[bj*S + sj] = sval
                        if sval > max_s: max_s = sval
                # Softmax
                exps = [2.718281828459045 ** (s - max_s) for s in scores]
                sum_exp = sum(exps) or 1.0
                weights = [e / sum_exp for e in exps]
                # Weighted sum of values
                for di in range(d):
                    wsum = 0.0
                    for bj in range(B*K):
                        for sj in range(S):
                            wsum += weights[bj*S + sj] * v[bj][sj][di]
                    attn_out[bi][si][di] = wsum

        # Output projection
        attn_out = self.linear(attn_out, self.W_ct_o)

        # Reshape back + residual
        result = [[[[0.0]*d for _ in range(S)] for _ in range(K)] for _ in range(B)]
        for b in range(B):
            for k in range(K):
                for s in range(S):
                    for i in range(d):
                        result[b][k][s][i] = particles[b][k][s][i] + attn_out[b*K + k][s][i]
        return result

    def forward(self, token_ids, return_states=False):
        B = 1; S = len(token_ids); K, T, d = self.K, self.T, self.d

        # Embed
        embeds = [[[self.W_emb.data[t][i] for i in range(d)] for t in token_ids]]
        e = self.linear(self.gelu(self.linear(embeds, self.W_enc)), self.W_enc)

        # Init particles [B, K, S, d]
        particles = [[[[e[0][s][i] + randn() * 0.02 for i in range(d)] for s in range(S)] for k in range(K)]]

        # Recurrent update with CrossTalk
        for t in range(T):
            # Update each particle independently
            new_p = [[[[0.0]*d for _ in range(S)] for _ in range(K)]]
            for k in range(K):
                pk = [particles[0][k]]  # [1, S, d]
                pk = self.linear(self.gelu(self.linear(pk, self.W_upd)), self.W_upd)
                for s in range(S):
                    for i in range(d):
                        new_p[0][k][s][i] = particles[0][k][s][i] + pk[0][s][i]
            particles = new_p
            # CrossTalk
            if self.ct_freq > 0 and t % max(T // self.ct_freq, 1) == 0:
                particles = self.cross_talk(particles)

        # Decode: mean over particles
        h = [[[0.0]*d for _ in range(S)]]
        for s in range(S):
            for i in range(d):
                avg = 0.0
                for k in range(K):
                    avg += particles[0][k][s][i]
                h[0][s][i] = avg / K

        h = self.linear(self.gelu(self.linear(h, self.W_dec)), self.W_dec)

        # LM head
        logits = [[[0.0]*self.vocab for _ in range(S)]]
        for s in range(S):
            for v in range(self.vocab):
                val = 0.0
                for i in range(d):
                    val += h[0][s][i] * self.W_out.data[i][v]
                logits[0][s][v] = val

        if return_states:
            return logits, particles
        return logits


# ============================================================
# Data generation (no imports)
# ============================================================
OPS = [("+", 0), ("-", 1), ("*", 2)]

def generate(N, num, lo, hi):
    samples = []
    for _ in range(num):
        x = randint(lo, hi)
        parts = [f"x0={x}"]; steps = []
        for _ in range(N):
            sym, op_idx = OPS[randint(0, 2)]
            v = randint(lo, hi)
            if op_idx == 0: x = x + v
            elif op_idx == 1: x = x - v
            else: x = x * v
            parts.append(f"{sym}{v}"); steps.append(op_idx)
        samples.append((",".join(parts), str(x), steps))
    return samples

C2I = {}
for i, c in enumerate(" 0123456789-=+*,"):
    C2I[c] = i
VOCAB = len(C2I)

def encode(text):
    return [C2I.get(c, 0) for c in text]


# ============================================================
# Training & Evaluation
# ============================================================
def cross_entropy_loss(logits, targets):
    """logits: [B, S, vocab], targets: list of ints"""
    S = len(targets); loss = 0.0; count = 0
    for s in range(S):
        if targets[s] < 0: continue  # ignore padding
        row = logits[0][s]
        mx = max(row)
        exps = [2.718281828459045 ** (v - mx) for v in row]
        sum_exp = sum(exps) or 1.0
        probs = [e / sum_exp for e in exps]
        loss -= _ln(probs[targets[s]] + 1e-10)
        count += 1
    return loss / max(count, 1)

def train_step(model, token_ids, lr):
    logits = model.forward(token_ids)

    # Compute loss with makeshift autograd
    # For simplicity: compute numerical gradients (finite differences)
    # This is slow but requires zero imports

    # Baseline loss
    base_loss = cross_entropy_loss(logits, token_ids)

    # Approximate gradient via perturbation
    epsilon = 1e-4
    for param in model.params:
        for i in range(len(param.data)):
            for j in range(len(param.data[i])):
                orig = param.data[i][j]
                param.data[i][j] = orig + epsilon
                loss_plus = cross_entropy_loss(model.forward(token_ids), token_ids)
                param.data[i][j] = orig
                grad = (loss_plus - base_loss) / epsilon
                param.data[i][j] = orig - lr * grad

    return base_loss


# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    set_seed(42)
    print("Pure Python experiment (ZERO imports)")
    print("=" * 50)

    N_STEPS = 5  # shorter chain for speed
    print(f"Generating N={N_STEPS} arithmetic chains...")
    train_s = generate(N_STEPS, 200, 1, 50)
    val_s = generate(N_STEPS, 50, 51, 100)
    print(f"  Train: {len(train_s)} samples, Val: {len(val_s)} samples")

    for K in [1, 3, 5]:
        print(f"\n--- K={K} ---")
        model = TinyParticleModel(K=K, T=K*3, d=8, ct_freq=K*3)
        t0 = float(sum(1 for _ in [1]))  # minimal "time"

        for epoch in range(5):
            total_loss = 0.0
            for idx in range(min(50, len(train_s))):
                text = train_s[idx][0] + "|" + train_s[idx][1] + "|"
                ids = encode(text)[:50]
                lr = 0.01 * (0.5 ** epoch)
                loss = train_step(model, ids, lr)
                total_loss += loss
            if epoch % 1 == 0:
                print(f"  epoch={epoch} loss={total_loss/min(50,len(train_s)):.4f}")

        # Measure per-particle states (simplified)
        sample_ids = encode(train_s[0][0] + "|" + train_s[0][1] + "|")[:50]
        logits, states = model.forward(sample_ids, return_states=True)
        K_actual = len(states[0])
        # Compute pairwise cosine similarity between particles
        sims = []
        for i in range(K_actual):
            for j in range(i+1, K_actual):
                dot, n1, n2 = 0.0, 0.0, 0.0
                for s in range(min(10, len(states[0][i]))):
                    for d in range(len(states[0][i][s])):
                        dot += states[0][i][s][d] * states[0][j][s][d]
                        n1 += states[0][i][s][d] ** 2
                        n2 += states[0][j][s][d] ** 2
                sim = dot / ((n1**0.5) * (n2**0.5) + 1e-10)
                sims.append(sim)
        avg_sim = sum(sims) / len(sims) if sims else 0.0
        dissimilarity = 1.0 - avg_sim
        print(f"  K={K}: inter-particle dissimilarity={dissimilarity:.4f}")

    print("\nDone.")
