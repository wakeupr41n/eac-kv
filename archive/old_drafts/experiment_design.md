# Experiment Design: Communication Symmetry Controls Multi-Particle Differentiation

## Core Claim

**Communication symmetry determines gradient symmetry, which determines whether multi-particle latent reasoning systems collapse or differentiate.**

- Symmetric communication (CrossTalk) → identical gradients across particles → representational collapse (dissimilarity → 0)
- Asymmetric communication (bottleneck, sparse, DAG) → divergent gradients → functional specialization (dissimilarity > 0)
- There exists an optimal bottleneck dimension m* that maximizes differentiation while preserving coordination

## Theoretical Basis

- Theorem 1 (Collapse): Under fully symmetric CrossTalk with K particles, pairwise variance decays as O(1/t), and all particles converge to the mean representation.
- Theorem 2 (Differentiation): Any asymmetry in the communication graph (bottleneck, random mask, sparse attention) breaks gradient symmetry, maintaining finite inter-particle variance at convergence.
- Corollary (Optimal Bottleneck): There exists m* ∈ (0, d) that maximizes task performance by balancing information compression (forcing specialization) against capacity (preserving task-relevant information).

## Experiment Matrix

### Part A: Synthetic Verification (No GPU — Pure Python, d=8-16)

| ID | Name | Conditions | Key Metric | Hypothesis |
|----|------|-----------|------------|------------|
| A1 | Gradient Symmetry | K=5, d=8, {CT, NoCT, BN(m=2), BN(m=4)} | Cosine similarity of per-particle gradients | CT: grad_sim → 1.0; BN: grad_sim < 0.5 |
| A2 | Collapse Dynamics | K={2,3,5,7}, d=8, CT, T=100 | Var(t) = mean pairwise variance over time | Var(t) ∝ 1/t, fit R² > 0.90 |
| A3 | Bottleneck U-Curve | K=5, d=8, bn={0,1,2,3,4,5,6,7} | Final dissimilarity, loss | U-shaped: peak dissim at intermediate bn |
| A4 | Asymmetry Ablation | K=5, d=8, {full CT, random mask, DAG, ring, bipartite} | Dissimilarity vs symmetry index | Monotonic: less symmetry → more dissim |
| A5 | K Scaling | K={1..8}, d=12, {CT, BN(m=3), NoCT} | Loss, dissim, effective capacity | CT loss worsens with K; BN improves with K |
| A6 | CT Frequency | K=5, d=8, freq={0, 0.2, 0.5, 1.0, 2.0} | Dissimilarity vs freq | Continuous control: freq ↑ → dissim ↓ |

### Part B: Real Model Verification (Needs GPU)

| ID | Name | Model | Key Metric | Hypothesis |
|----|------|-------|------------|------------|
| B1 | GPT-2 + CT Collapse | GPT-2-small (124M) with K=4 particles | Linear probe accuracy per particle | CT particles become redundant; BN particles specialize |
| B2 | MoE Expert Collapse | MoE Transformer, K=8 experts | Expert utilization entropy | Our theory predicts MoE collapse conditions |
| B3 | Downstream Impact | GSM8K/MATH with CT vs BN | Task accuracy | BN > CT > NoCT on complex reasoning |

## Metrics

- **Dissimilarity**: 1 - mean pairwise cosine similarity of particle representations
- **Gradient Symmetry**: mean pairwise cosine similarity of per-particle gradients
- **Variance**: trace of covariance matrix of K particle vectors
- **Linear Probe Accuracy**: per-particle ability to decode task-specific information
- **Specialization Std**: standard deviation of per-particle probe accuracies
- **Loss**: cross-entropy on held-out data

## Success Criteria

1. A1: Gradient cosine sim > 0.9 for CT, < 0.5 for BN (clear separation)
2. A2: Var(t) fits O(1/t) with R² > 0.90
3. A3: Clear U-curve with peak dissim at 2 ≤ m* ≤ 5
4. A4: Monotonic relationship between symmetry and dissimilarity
5. A5: CT loss increases with K; BN loss decreases with K
6. A6: Smooth monotonic: more CT → less dissim
7. B1-B3: Real model reproduces synthetic findings

## Implementation Notes

- Part A: Pure Python, zero imports (sandbox constraint). All ops manually implemented.
- Part B: PyTorch, requires GPU (A100/H100). Uses GPT-2-small for feasibility.
- All experiments use fixed seed (42) for reproducibility.
- Synthetic experiments use N-step arithmetic task (same as Huginn pretraining).
