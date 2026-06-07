"""Block-diagonal updater: forces communication to be the only cross-dimension channel.
Each particle can only process its own chunk of dimensions through the updater.
Communication is the ONLY path for cross-chunk information flow.
Usage: /Users/liqiulin/.pyenv/versions/3.11.6/bin/python3 bd_updater_test.py
"""
import sys

# Load all infrastructure from split_info_task
with open('/Users/liqiulin/desktop/late_reasoning/mplr/split_info_task.py') as f:
    code = f.read()
# Execute everything before Main
exec(code[:code.index("\n# Main")])

# ================================================================
# Block-Diagonal Linear: each chunk processed independently
# ================================================================
class BlockDiagLinear:
    def __init__(self, d, K, lr=0.02):
        self.d, self.K, self.lr = d, K, lr
        self.chunk = max(1, d // K)
        s = _sqrt(2.0/(self.chunk+self.chunk))
        self.W_chunks = []
        for _ in range(K):
            W = [[randn(0,s) for _ in range(self.chunk)] for _ in range(self.chunk)]
            b = [0.0]*self.chunk
            self.W_chunks.append((W, b))
        self.x = None

    def forward(self, x):
        self.x = clone(x)
        B, d = len(x), len(x[0])
        out = zeros(B, d)
        for b in range(B):
            for k in range(self.K):
                start = k * self.chunk
                if start >= d: break
                end = min((k+1)*self.chunk, d)
                sz = end - start
                W, b_vec = self.W_chunks[k]
                for i in range(sz):
                    s_val = b_vec[i]
                    for j in range(sz):
                        s_val += W[i][j] * x[b][start+j]
                    out[b][start+i] = s_val
        return out

    def backward(self, grad):
        B, d = len(grad), len(grad[0])
        dx = zeros(B, d)
        for b in range(B):
            for k in range(self.K):
                start = k * self.chunk
                if start >= d: break
                end = min((k+1)*self.chunk, d)
                sz = end - start
                W, b_vec = self.W_chunks[k]
                # dx from W^T @ grad
                for j in range(sz):
                    s_val = 0.0
                    for i in range(sz):
                        s_val += W[i][j] * grad[b][start+i]
                    dx[b][start+j] = s_val
                # Update W and b
                for i in range(sz):
                    for j in range(sz):
                        W[i][j] -= self.lr * grad[b][start+i] * self.x[b][start+j]
                    b_vec[i] -= self.lr * grad[b][start+i]
        return dx

# ================================================================
# Model with block-diagonal updater + split input
# ================================================================
class BDModel:
    def __init__(self, K=6, T=5, d=6, comm_mode="none", bn_dim=2, noise_sigma=0.1, lr=0.02):
        self.K, self.T, self.d = K, T, d
        self.comm_mode = comm_mode; self.bn_dim = bn_dim; self.noise_sigma = noise_sigma; self.lr = lr
        self.encoder = Linear(d, d, lr)
        self.updater = BlockDiagLinear(d, K, lr)  # KEY: block-diagonal
        self.decoder = Linear(d, VOCAB, lr); self.gelu = GELU()
        if comm_mode == "ct":           self.comm = CrossTalk(d, lr)
        elif comm_mode == "sharednoise": self.comm = SharedNoise(d, K, noise_sigma)
        elif comm_mode == "addnoise":   self.comm = AdditiveNoise(d, K, noise_sigma)
        elif comm_mode == "ringbpc":    self.comm = RingBPC(d, bn_dim, lr)
        else:                           self.comm = None

    def forward_with_metrics(self, input_ids):
        S = len(input_ids); K, T, d = self.K, self.T, self.d
        x = [[0.0]*d]; ns = min(S,10)
        for s in range(ns): x[0][input_ids[s]%d] += 1.0/ns
        full_ctx = self.gelu.forward(self.encoder.forward(x))[0]
        chunk_size = max(1, d // K)
        p = []
        for k in range(K):
            pk = [randn(0, 0.02) for _ in range(d)]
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
        da = 0.0; cnt = 0
        for i in range(K):
            for j in range(i+1, K):
                ni = vec_norm(total_drift[i]); nj = vec_norm(total_drift[j])
                if ni > 1e-15 and nj > 1e-15:
                    da += sum(total_drift[i][t2]*total_drift[j][t2] for t2 in range(d)) / (ni * nj)
                cnt += 1
        da = da / max(cnt, 1)
        cs = []
        for i in range(K):
            for j in range(i+1, K):
                ni = vec_norm(p[i]); nj = vec_norm(p[j])
                if ni > 1e-15 and nj > 1e-15:
                    cs.append(sum(p[i][t2]*p[j][t2] for t2 in range(d)) / (ni * nj))
        dissim = 1.0 - (sum(cs)/len(cs) if cs else 0)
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
def run_bd(name, kwargs, data, n_steps=80, seed_val=42):
    seed(seed_val)
    m = BDModel(**kwargs)
    di = None; losses = []
    for s in range(n_steps):
        ids = encode(data[s%len(data)][0]+"|"+data[s%len(data)][1]+"|", 30)
        loss, particles, di_s = m.train_step(ids)
        losses.append(loss)
        if s == n_steps - 1: di = di_s
    return sum(losses[-10:])/10, di

# ================================================================
# Main
# ================================================================
out = open("/Users/liqiulin/desktop/late_reasoning/mplr/bd_updater_results.txt", "w")
def p(*args, **kw):
    print(*args, **kw)
    print(*args, **kw, file=out)

p("="*72)
p("  BLOCK-DIAGONAL UPDATER + SPLIT INPUT")
p("  Updater: each particle can only process its own chunk of dimensions")
p("  Communication is the ONLY path for cross-chunk information flow")
p("  NoCT should FAIL (no way to share missing info)")
p("  RingBPC should SUCCEED (ring passes missing info) and stay diverse")
p("="*72)

data = gen_data(5, 100, 1, 50)

p(f"\n  {'Mode':18s} {'Loss':>8s} {'drift_align':>12s} {'dissim':>8s} {'info_gap':>10s} {'State':>14s}")
p("-"*72)

for name, kw in [
    ("NoCT",            {"K":6, "T":5, "d":6, "comm_mode":"none", "lr":0.02}),
    ("CT(QKV)",         {"K":6, "T":5, "d":6, "comm_mode":"ct", "lr":0.02}),
    ("SharedNoise",     {"K":6, "T":5, "d":6, "comm_mode":"sharednoise", "noise_sigma":0.1, "lr":0.02}),
    ("AddNoise",        {"K":6, "T":5, "d":6, "comm_mode":"addnoise", "noise_sigma":0.1, "lr":0.02}),
    ("RingBPC(bn=2)",   {"K":6, "T":5, "d":6, "comm_mode":"ringbpc", "bn_dim":2, "lr":0.02}),
    ("RingBPC(bn=3)",   {"K":6, "T":5, "d":6, "comm_mode":"ringbpc", "bn_dim":3, "lr":0.02}),
]:
    al, di = run_bd(name, kw, data, 80, 42)
    if di:
        state = "COLLAPSED" if di["dissim"] < 0.05 else ("DIVERSE" if di["dissim"] > 0.1 else "INTERMED")
        note = ""
        if name == "NoCT": note = " <<< NO COMM: should fail"
        elif "RingBPC" in name: note = " <<< ASYMM COMM: should help"
        p(f"  {name:18s} {al:8.4f} {di['drift_align']:12.4f} {di['dissim']:8.4f} {di['info_gap']:10.4f} {state:>14s}{note}")

# Compare: full updater vs block-diag for key modes
p("\n--- COMPARISON: SplitParticleModel (full updater) vs BDModel (block-diag) ---")
p(f"  {'Mode':22s} {'BD_loss':>8s} {'BD_dissim':>10s} {'Full_loss':>8s} {'Full_dissim':>10s}")
p("-"*72)

for name, kw in [
    ("NoCT",            {"K":6, "T":5, "d":6, "comm_mode":"none", "lr":0.02}),
    ("RingBPC(bn=2)",   {"K":6, "T":5, "d":6, "comm_mode":"ringbpc", "bn_dim":2, "lr":0.02}),
]:
    # BD version (already computed above, but let me re-run)
    al_bd, di_bd = run_bd(name+"_BD", kw, data, 80, 42)
    # Full updater version (using SplitParticleModel from earlier)
    m_full = SplitParticleModel(**kw)
    losses_full = []
    seed(42)
    for s in range(80):
        ids_f = encode(data[s%len(data)][0]+"|"+data[s%len(data)][1]+"|", 30)
        loss_f, _, di_f = m_full.train_step(ids_f)
        losses_full.append(loss_f)
    al_full = sum(losses_full[-10:])/10
    # Get dissim from final step
    _, _, di_full = m_full.train_step(ids_f)
    p(f"  {name:22s} {al_bd:8.4f} {di_bd['dissim'] if di_bd else 0:10.4f} {al_full:8.4f} {di_full['dissim'] if di_full else 0:10.4f}")

p("\n" + "="*72)
p("  KEY: With block-diagonal updater, NoCT CANNOT share info")
p("  across chunks -> should have HIGH loss.")
p("  RingBPC can pass info through ring -> should have LOWER loss.")
p("  If confirmed: first evidence of useful asymmetric communication.")
p("="*72)

out.close()
p("\nResults saved to bd_updater_results.txt")
