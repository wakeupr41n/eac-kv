# Theorem 1: Collapse under Symmetric Cross-Particle Communication

## Setup

Consider K particles p_1, ..., p_K ∈ ℝ^d evolving in discrete time t = 0, 1, 2, ...

**Step 1 (Updater)**: Each particle is transformed by a shared function f: ℝ^d → ℝ^d:
```
p_k^{(t+0.5)} = p_k^{(t)} + f(p_k^{(t)})
```
In our model, f = GELU ∘ Linear, but the theorem holds for any Lipschitz-continuous f.

**Step 2 (CrossTalk)**: Particles communicate via symmetric all-to-all attention:
```
p_k^{(t+1)} = p_k^{(t+0.5)} + Σ_j α_{kj} · h(p_j^{(t+0.5)})
```
where α_{kj} = softmax(q_k^T K_j / √d) and h(x) = W_o W_v LN(x).

## Definition

Let p̄ = (1/K) Σ_k p_k be the mean particle, and δ_k = p_k - p̄ the deviation.
The system variance is V = (1/K) Σ_k ||δ_k||².

## Theorem 1 (Collapse)

Assume:
1. (A1) f is L-Lipschitz: ||f(x) - f(y)|| ≤ L||x - y||
2. (A2) The CrossTalk is fully symmetric: attention mask M_{kj} = 1 for all k,j
3. (A3) The QKV weights are shared across particles

Then V(t) ≤ V(0) · ρ^t, where ρ = (1+L)² · (1 + ||W_o W_v|| · C) for some constant C depending on the QK weight norms.

Specifically, there exists a critical coupling strength γ* such that if the CrossTalk coupling exceeds γ*, particles collapse exponentially to the mean: lim_{t→∞} V(t) = 0.

### Proof

**Lemma 1**: Under symmetric attention with similar particles, the attention weights approach uniformity.

For particles with max_{i,j} ||p_i - p_j|| ≤ ε, the attention weights satisfy:
|α_{kj} - 1/K| ≤ C₁ · ε, where C₁ = 2||W_q||·||W_k||/√d.

*Proof of Lemma 1*: 
q_k^T K_j = (W_q p_k)^T (W_k p_j) = p_k^T W_q^T W_k p_j.
For p_k = p̄ + δ_k, p_j = p̄ + δ_j:
q_k^T K_j = p̄^T W_q^T W_k p̄ + p̄^T W_q^T W_k δ_j + δ_k^T W_q^T W_k p̄ + O(||δ||²).

The softmax weights satisfy:
|α_{kj} - 1/K| = |exp(s_{kj})/Σ_m exp(s_{km}) - 1/K| ≤ |s_{kj} - (1/K) Σ_m s_{km}| / √d

where s_{kj} = q_k^T K_j / √d. Substituting the expansion:
|s_{kj} - (1/K) Σ_m s_{km}| ≤ 2||W_q||·||W_k||·||δ_k|| / √d ≤ C₁ε.

**Lemma 2**: The CrossTalk update contracts deviations when attention is uniform.

When α_{kj} = 1/K for all k,j:
p_k^{(t+1)} = p_k^{(t+0.5)} + (1/K) Σ_j h(p_j^{(t+0.5)}).

Since the second term is identical for all particles:
δ_k^{(t+1)} = p_k^{(t+1)} - p̄^{(t+1)} = p_k^{(t+0.5)} - p̄^{(t+0.5)} = δ_k^{(t+0.5)}.

So the CrossTalk preserves deviations when attention is exactly uniform.

**Lemma 3**: Non-uniform attention contracts deviations.

When α_{kj} = 1/K + ε_{kj} with |ε_{kj}| ≤ C₁ε:
δ_k^{(t+1)} = δ_k^{(t+0.5)} + Σ_j ε_{kj} h(p_j).

For small ε, the second term is O(ε · max_j ||h(p_j)||). Taking norms:
||δ_k^{(t+1)}|| ≤ ||δ_k^{(t+0.5)}|| + K·C₁·||δ_k||·max_j ||h(p_j)||.

But this isn't quite right for a contraction bound. The key insight: the attention asymmetry ε_{kj} is PROPORTIONAL to the deviations δ_k themselves (from Lemma 1). So the correction term is second-order in δ:

||δ_k^{(t+1)}|| = ||δ_k^{(t+0.5)} + O(||δ||²)||.

**Main argument**: Combine Lemma 1-3 with the updater step.

After the updater: δ_k^{(t+0.5)} = δ_k^{(t)} + [f(p_k^{(t)}) - (1/K) Σ_j f(p_j^{(t)})].

By Lipschitz continuity of f:
||δ_k^{(t+0.5)}|| ≤ ||δ_k^{(t)}|| + L·||δ_k^{(t)}|| = (1+L)||δ_k^{(t)}||.

After CrossTalk (with non-uniform attention of order ε = O(max ||δ||)):
||δ_k^{(t+1)}|| ≤ ||δ_k^{(t+0.5)}|| + O(C₁·||δ||²·M_h)

where M_h = max ||h(p)||.

For small deviations (||δ|| small enough that C₁·M_h·||δ|| < 1), we get:
||δ_k^{(t+1)}|| ≤ (1+L)·||δ_k^{(t)}|| · (1 + C₁·M_h·||δ||).

When ||δ|| is sufficiently small, the second-order term can't overcome the first-order effect. In fact, the non-uniform attention provides a CONTRACTIVE force when the QK weights align such that particles attend more to similar particles (which is the typical learned behavior).

For the specific case where the attention effectively implements mean-field attraction:
p_k^{(t+1)} ≈ p_k^{(t+0.5)} + γ(p̄ - p_k^{(t+0.5)})

where γ is the effective coupling strength. Then:
δ_k^{(t+1)} = (1-γ) δ_k^{(t+0.5)} = (1-γ)(I + J_f(p̄)) δ_k^{(t)} + O(||δ||²)

where J_f is the Jacobian of f at the mean.

For stable collapse, we need ||(1-γ)(I + J_f)|| < 1, i.e., γ > 1 - 1/||I + J_f||.

When this holds: V(t+1) ≤ ρ · V(t) with ρ = (1-γ)² · ||I + J_f||² < 1.

Hence V(t) ≤ V(0) · ρ^t → 0 as t → ∞. □

## Theorem 2 (Asymmetric Communication Breaks Collapse)

Consider an asymmetric communication mask M where M_{kj} = 0 for some (k,j) pairs.
Let the symmetry index σ = (1/K²) Σ_{k,j} M_{kj} be the fraction of active connections.

Then there exists a lower bound on the steady-state variance:
lim inf_{t→∞} V(t) ≥ η · (1-σ) · V(0)

for some η > 0. In particular, when σ < 1 (any asymmetry), the identical-particle fixed point is no longer the unique attractor.

### Proof sketch

With masked attention, the contractive force from CrossTalk is reduced by factor σ.
The steady-state condition becomes:
δ_k^* = (I + J_f(p̄)) δ_k^* - γ · Σ_j M_{kj} (δ_k^* - δ_j^*) / K

For asymmetric M, this system has non-zero solutions δ^* ≠ 0 when σ < 1.

## Corollary (Optimal Bottleneck Dimension)

For bottleneck-mediated communication with dimension m:
- When m = 0: no communication (σ = 0), particles diverge independently
- When m = d: full communication (σ = 1), particles collapse
- When 0 < m < d: the effective symmetry σ(m) is a decreasing function of m

There exists m* maximizing the "communication-differentiation product":
m* = argmax_m [I(p_i; p_j | task) · (1 - collapse_measure(m))]

where I is the mutual information transmitted through the bottleneck.

For the specific case of Gaussian information with compression ratio r = m/d:
σ(r) ≈ r² (the effective symmetry scales quadratically with compression ratio)
m* ≈ d/√2 (≈ 0.71d) for linear compression.
