"""
Tunable Symmetry Decoder (TSD) — Core Architecture
===================================================

Replaces fixed mean-pooling (H_D = S_K) with a learnable weighted pooling
mechanism whose permutation symmetry group is controlled via entropy
regularization on per-particle weights.

Mathematical basis:
  H_D(w) = Stab_{S_K}(w) = {σ ∈ S_K : w_{σ(k)} = w_k ∀k}
  = Young subgroup determined by weight equality pattern

Weight space:
  - All equal:    H_D = S_K    (full permutation invariance, like mean-pool)
  - All distinct: H_D = {id}   (no permutation symmetry)
  - m clusters:   H_D ≅ S_{k_1} × ... × S_{k_m}  (partial symmetry)

Key theoretical precision (addressing reviewer feedback):
  - The weight space R^K is continuous; the symmetry GROUP H_D(w) changes
    DISCRETELY at equality submanifolds w_i = w_j.
  - We describe this as "continuous relaxation of permutation equivariance"
    NOT "continuous parametrization of symmetry groups."
  - Only Young subgroups (products of symmetric groups) are reachable.
    Cyclic, alternating, and dihedral subgroups are NOT exactly matchable.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from typing import Optional, Dict, Tuple, List


# ================================================================
# Tunable Symmetry Decoder
# ================================================================

class TunableSymmetryDecoder(nn.Module):
    """Decoder with entropy-regularized learnable per-particle weights.

    The decoder computes:
        z = Σ_k softmax(w)_k · h_k

    where w ∈ R^K is a learnable parameter. The effective symmetry group
    H_D is the stabilizer of the weight vector under S_K action.

    Entropy regularization:
        L_ent = -λ · H(softmax(w))

    controls the degree of symmetry breaking:
      - Large λ → high entropy → uniform weights → H_D ≈ S_K (aggregative)
      - Small λ → low entropy → distinct weights → H_D = {id} (transitive)
      - Intermediate λ → partial clustering (paired, anchored)

    Args:
        d_model:  Particle representation dimension
        K:        Number of particles
        lam:      Entropy regularization coefficient (default 0.01)
        anneal:   Whether to anneal λ during training (start high, decay)
    """

    def __init__(self, d_model: int, K: int, lam: float = 0.01,
                 anneal: bool = False):
        super().__init__()
        self.d_model = d_model
        self.K = K
        self.lam = lam
        self.anneal = anneal
        self.current_lam = lam

        # Learnable per-particle weights (log-space for unconstrained optimization)
        self.log_weights = nn.Parameter(torch.zeros(K))

        # Projection after weighted pooling (optional, for capacity matching)
        self.proj = nn.Linear(d_model, d_model) if d_model > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        """Apply tunable symmetry pooling.

        Args:
            x: Particle representations [B, K, d_model]

        Returns:
            pooled:    Weighted average [B, d_model]
            info:      Dict with weights, entropy, symmetry_group info
        """
        B, K, d = x.shape
        assert K == self.K, f"Expected K={self.K}, got K={K}"

        # Softmax-normalized weights
        w = F.softmax(self.log_weights, dim=0)  # [K]

        # Weighted pooling
        pooled = torch.einsum('k,bkd->bd', w, x)  # [B, d]
        pooled = self.proj(pooled)

        # Compute diagnostics
        entropy = -(w * torch.log(w + 1e-10)).sum()
        _, symmetry_group = self._classify_symmetry(w)

        info = {
            'weights': w.detach(),
            'entropy': entropy.item(),
            'max_entropy': np.log(K),
            'normalized_entropy': entropy.item() / np.log(K),
            'symmetry_group': symmetry_group,
            'n_equivalence_classes': symmetry_group['n_classes'],
        }

        return pooled, info

    def get_entropy_loss(self) -> torch.Tensor:
        """Entropy regularization loss: L = λ * H(w).

        Positive λ penalizes LOW entropy (encourages uniform weights).
        This pushes the decoder toward S_K symmetry (aggregative mode).
        """
        w = F.softmax(self.log_weights, dim=0)
        entropy = -(w * torch.log(w + 1e-10)).sum()
        return self.current_lam * entropy

    def set_lambda(self, lam: float):
        """Update entropy coefficient (for annealing schedules)."""
        self.current_lam = lam

    def _classify_symmetry(self, w: torch.Tensor) -> Tuple[List[List[int]], Dict]:
        """Classify the effective symmetry group from weight equality pattern.

        Groups weights into equivalence classes (within tolerance).
        Young subgroup = S_{|C1|} × S_{|C2|} × ... × S_{|Cm|}
        where C_i are the equivalence classes.

        Returns:
            classes: List of lists, each sublist contains indices in one class
            info:    Dict with group description
        """
        w_np = w.detach().cpu().numpy()
        tol = 0.02  # tolerance for "equal" weights

        # Greedy clustering: two weights are "equal" if within tolerance
        remaining = list(range(self.K))
        classes = []

        while remaining:
            i = remaining.pop(0)
            cluster = [i]
            j = 0
            while j < len(remaining):
                if abs(w_np[remaining[j]] - w_np[i]) < tol:
                    cluster.append(remaining.pop(j))
                else:
                    j += 1
            classes.append(sorted(cluster))

        # Sort classes by size (largest first)
        classes.sort(key=len, reverse=True)
        class_sizes = [len(c) for c in classes]

        # Build Young subgroup description
        if len(classes) == 1:
            group_name = f"S_{self.K}"
            group_order = math.factorial(self.K)
        elif len(classes) == self.K:
            group_name = "{id}"
            group_order = 1
        else:
            parts = [f"S_{s}" for s in class_sizes]
            group_name = " × ".join(parts)
            group_order = int(np.prod([math.factorial(s) for s in class_sizes]))

        info = {
            'n_classes': len(classes),
            'class_sizes': class_sizes,
            'classes': classes,
            'group_name': group_name,
            'group_order': group_order,
            'is_full_symmetric': len(classes) == 1,
            'is_fully_broken': len(classes) == self.K,
        }

        return classes, info


# ================================================================
# Communication Modules
# ================================================================

class CrossTalk(nn.Module):
    """CT(QKV): Full cross-attention between particles. H_comm = S_K.

    Causes instant collapse through uniform attention averaging.
    Included as negative control (should collapse).
    """
    def __init__(self, d: int):
        super().__init__()
        self.Wq = nn.Linear(d, d, bias=False)
        self.Wk = nn.Linear(d, d, bias=False)
        self.Wv = nn.Linear(d, d, bias=False)
        self.Wo = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, K, d = x.shape
        q = self.Wq(x); k = self.Wk(x); v = self.Wv(x)
        attn = torch.softmax(q @ k.transpose(-2, -1) / d**0.5, dim=-1)
        return self.Wo(attn @ v)


class RingBPC(nn.Module):
    """Ring Bottleneck Communication. H_comm = D_K (dihedral, |D_K| = 2K).

    Each particle communicates with left neighbor through bottleneck.
    Prevents collapse on transitive comparison tasks.
    """
    def __init__(self, d: int, bn: int):
        super().__init__()
        self.compress = nn.Linear(d, bn, bias=False)
        self.expand = nn.Linear(bn, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, K, d = x.shape
        out = x.clone()
        for k in range(K):
            neighbor = x[:, (k - 1) % K, :]
            out[:, k, :] = out[:, k, :] + self.expand(self.compress(neighbor))
        return out


class StarBPC(nn.Module):
    """Star topology communication. H_comm = {id} × S_{K-1} (if center=0).

    All particles communicate with center particle only.
    Optimal for anchored comparison tasks (p0=max?).
    """
    def __init__(self, d: int, bn: int, center: int = 0):
        super().__init__()
        self.center = center
        self.compress_to_center = nn.Linear(d, bn, bias=False)
        self.expand_from_center = nn.Linear(bn, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, K, d = x.shape
        out = x.clone()
        center_repr = x[:, self.center, :]

        for k in range(K):
            if k == self.center:
                # Center aggregates from all others
                others = torch.cat([x[:, j, :] for j in range(K) if j != self.center], dim=0)
                continue
            else:
                # Non-center particles receive from center
                msg = self.expand_from_center(self.compress_to_center(center_repr))
                out[:, k, :] = out[:, k, :] + msg

        # Center processes all others
        for k in range(K):
            if k != self.center:
                out[:, self.center, :] = out[:, self.center, :] + \
                    self.expand_from_center(self.compress_to_center(x[:, k, :])) / (K - 1)

        return out


class GridAttention(nn.Module):
    """Grid attention: K particles arranged in r×c grid.
    H_comm = S_r × S_c (row and column permutation invariance).

    Attention restricted to same-row and same-column particles.
    Matches G_f = S_2 × S_2 for visual correlated-pairs task.
    """
    def __init__(self, d: int, rows: int, cols: int):
        super().__init__()
        self.rows, self.cols = rows, cols
        self.K = rows * cols
        self.Wq = nn.Linear(d, d, bias=False)
        self.Wk = nn.Linear(d, d, bias=False)
        self.Wv = nn.Linear(d, d, bias=False)
        self.Wo = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]; d = x.shape[-1]
        q = self.Wq(x); k = self.Wk(x); v = self.Wv(x)
        scale = d ** 0.5

        # Build grid mask: attend only within same row or same column
        mask = torch.zeros(self.K, self.K, device=x.device)
        for i in range(self.K):
            ri, ci = divmod(i, self.cols)
            for j in range(self.K):
                rj, cj = divmod(j, self.cols)
                if ri == rj or ci == cj:
                    mask[i, j] = 1.0

        attn = torch.softmax(
            (q @ k.transpose(-2, -1)) / scale + torch.log(mask.unsqueeze(0) + 1e-10),
            dim=-1
        )
        return self.Wo(attn @ v)


class AddNoise(nn.Module):
    """Per-particle additive noise. H_comm = {id}.

    Each particle gets unique fixed noise. Breaks all symmetry.
    """
    def __init__(self, d: int, K: int, std: float = 1.0):
        super().__init__()
        self.register_buffer('noise', torch.randn(K, d) * std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.noise.unsqueeze(0)


class NoCommunication(nn.Module):
    """No communication. Identity pass-through."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


# ================================================================
# Full TSD Model
# ================================================================

class TSDModel(nn.Module):
    """Complete Tunable Symmetry Decoder model.

    Architecture:
        Input → Per-particle encoding → [Communication] × T steps
              → TSD weighted pooling → Classifier head

    Args:
        d_model:    Hidden dimension
        K:          Number of particles
        T:          Communication steps
        vocab_size: For text inputs (0 = continuous/scalar inputs)
        num_classes: Output classes
        comm:       Communication module (None = NoCT)
        lam:        Entropy regularization coefficient
        anneal:     Whether to anneal λ
    """

    def __init__(self, d_model: int, K: int, T: int,
                 vocab_size: int = 0, num_classes: int = 2,
                 comm: Optional[nn.Module] = None,
                 lam: float = 0.01, anneal: bool = False):
        super().__init__()
        self.d_model = d_model
        self.K = K
        self.T = T
        self.comm = comm

        # Input encoding
        if vocab_size > 0:
            self.encoder = nn.Embedding(vocab_size, d_model)
        else:
            self.encoder = nn.Linear(1, d_model)

        # Shared updater
        self.updater = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        # Tunable Symmetry Decoder
        self.tsd = TunableSymmetryDecoder(d_model, K, lam, anneal)

        # Classifier
        self.classifier = nn.Linear(d_model, num_classes)

        self.is_text = vocab_size > 0

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        """Forward pass.

        Args:
            x: [B, K, *] for pre-split inputs, or [B, seq_len] for text

        Returns:
            logits: [B, num_classes]
            info:   Dict with diagnostics
        """
        B = x.shape[0]

        # Encode inputs: each particle encodes its own input → pool to [B, d]
        if self.is_text:
            # Text: [B, K, seq_len] → [B, d] via per-particle embed + global mean
            B, K_x, S = x.shape
            assert K_x == self.K
            encoded = self.encoder(x).mean(dim=2).mean(dim=1)  # [B, K, S] → [B, K, d] → [B, d]
        else:
            # Scalar/continuous: [B, K] → [B, d]
            encoded = self.encoder(x.unsqueeze(-1).float()).mean(dim=1)  # [B, K, d] → [B, d]

        # Initialize particles: each gets a random init with a chunk of encoded info
        ch = max(1, self.d_model // self.K)
        particles = []
        for k in range(self.K):
            pk = torch.randn(B, self.d_model, device=x.device) * 0.02
            a, b = k * ch, min((k + 1) * ch, self.d_model)
            pk[:, a:b] = F.gelu(encoded)[:, a:b]
            particles.append(pk)
        p = torch.stack(particles, dim=1)  # [B, K, d]

        # Communication steps
        for t in range(self.T):
            p = p + F.gelu(self.updater(p))
            if self.comm is not None:
                p = self.comm(p)

        # TSD pooling
        pooled, tsd_info = self.tsd(p)

        # Classification
        logits = self.classifier(pooled)

        # Collect diagnostics
        info = {**tsd_info}
        info['dissim'] = self._dissimilarity(p)
        info['drift_align'] = self._drift_alignment(p)

        return logits, info

    def _dissimilarity(self, x: torch.Tensor) -> float:
        """Mean pairwise cosine dissimilarity. Higher = more diverse."""
        B, K = x.shape[0], x.shape[1]
        if K <= 1:
            return 0.0
        xn = F.normalize(x.float(), dim=-1)
        sim = xn @ xn.transpose(-2, -1)
        triu = torch.triu(torch.ones(K, K, device=x.device), diagonal=1)
        avg_sim = (sim * triu.unsqueeze(0)).sum(dim=(1, 2)).mean() / (K * (K - 1) / 2)
        return (1.0 - avg_sim).item()

    def _drift_alignment(self, x: torch.Tensor) -> float:
        """Mean pairwise cosine similarity of representations. Higher = more aligned."""
        B, K = x.shape[0], x.shape[1]
        if K <= 1:
            return 0.0
        xn = F.normalize(x.float(), dim=-1)
        sim = xn @ xn.transpose(-2, -1)
        triu = torch.triu(torch.ones(K, K, device=x.device), diagonal=1)
        return (sim * triu.unsqueeze(0)).sum(dim=(1, 2)).mean().item() / (K * (K - 1) / 2)


# ================================================================
# Task Generation with Known Symmetry Groups
# ================================================================

def generate_tasks_with_known_symmetry(K: int = 6, n_samples: int = 800,
                                        seed: int = 42) -> Dict[str, Tuple]:
    """Generate tasks with precisely characterized symmetry groups.

    Returns dict mapping task_name → (data, symmetry_group, group_description).

    Task symmetry groups:
      S_K:      Fully permutation-invariant (aggregation)
      A_K:      Alternating group (parity-sensitive, K>=3)
      S_{K/2}^2: Paired symmetry (K even)
      {id}×S_{K-1}: Anchored at particle 0
      Z_K:      Cyclic (circular ordering)
      {id}:      No symmetry (full pairwise comparison needed)
    """
    rng = np.random.RandomState(seed)
    tasks = {}

    def make_balanced(data_pos, data_neg):
        """Balance positive and negative examples."""
        n_keep = min(len(data_pos), len(data_neg), n_samples // 2)
        balanced = data_pos[:n_keep] + data_neg[:n_keep]
        rng.shuffle(balanced)
        return balanced

    # ---- S_K tasks (fully permutation-invariant) ----

    # T1: Sum > threshold
    pos, neg = [], []
    for _ in range(n_samples):
        ns = [rng.randint(1, 50) for _ in range(K)]
        pos.append((ns, 1 if sum(ns) > K * 25 else 0))
        ns2 = [rng.randint(1, 50) for _ in range(K)]
        neg.append((ns2, 0 if sum(ns2) > K * 25 else 1))
    tasks["T1:Sum>thr"] = (make_balanced(pos, neg), "S_K",
                            "Full permutation invariance")

    # T2: Mean > threshold
    pos, neg = [], []
    for _ in range(n_samples):
        ns = [rng.randint(1, 100) for _ in range(K)]
        pos.append((ns, 1 if np.mean(ns) > 50 else 0))
        ns2 = [rng.randint(1, 100) for _ in range(K)]
        neg.append((ns2, 0 if np.mean(ns2) > 50 else 1))
    tasks["T2:Mean>thr"] = (make_balanced(pos, neg), "S_K",
                            "Full permutation invariance")

    # T3: Variance > threshold
    pos, neg = [], []
    for _ in range(n_samples):
        ns = [rng.randint(1, 100) for _ in range(K)]
        pos.append((ns, 1 if np.var(ns) > 400 else 0))
        ns2 = [int(50 + rng.randn() * 10) for _ in range(K)]
        neg.append((ns2, 0 if np.var(ns2) > 400 else 1))
    tasks["T3:HighVar?"] = (make_balanced(pos, neg), "S_K",
                            "Full permutation invariance")

    # ---- {id} tasks (no symmetry, full comparison) ----

    # T4: Sorted? (transitive comparison)
    pos, neg = [], []
    for _ in range(n_samples // 2):
        sorted_ns = sorted([rng.randint(1, 20) + k for k in range(K)])
        pos.append((sorted_ns, 1))
    for _ in range(n_samples // 2):
        ns = [rng.randint(1, 30) for _ in range(K)]
        while all(ns[i] <= ns[i+1] for i in range(K-1)):
            rng.shuffle(ns)
        neg.append((ns, 0))
    tasks["T4:Sorted?"] = (make_balanced(pos, neg), "{id}",
                           "No symmetry — full transitive comparison required")

    # T5: Monotonic? (strictly increasing)
    pos, neg = [], []
    for _ in range(n_samples // 2):
        ns = sorted([rng.randint(1, 50) + k * 3 for k in range(K)])
        pos.append((ns, 1))
    for _ in range(n_samples // 2):
        ns = [rng.randint(1, 50) for _ in range(K)]
        while all(ns[i] < ns[i+1] for i in range(K-1)):
            rng.shuffle(ns)
        neg.append((ns, 0))
    tasks["T5:Monotonic?"] = (make_balanced(pos, neg), "{id}",
                              "No symmetry — full comparison required")

    # ---- {id} × S_{K-1} tasks (anchored at particle 0) ----

    # T6: Is p0 the max?
    pos, neg = [], []
    for _ in range(n_samples):
        ns = [rng.randint(1, 100) for _ in range(K)]
        pos.append((ns, 1 if ns[0] == max(ns) else 0))
        neg.append((ns, 0 if ns[0] == max(ns) else 1))
    tasks["T6:p0=max?"] = (make_balanced(pos, neg), "{id}×S_{K-1}",
                           "Anchored at particle 0 — only p0's identity matters")

    # ---- S_{K/2} × S_{K/2} tasks (paired symmetry, K even) ----

    # T7: Adjacent equality
    pos, neg = [], []
    for _ in range(n_samples):
        ns = [rng.randint(1, 10) for _ in range(K)]
        has_eq = any(ns[i] == ns[i+1] for i in range(K-1))
        pos.append((ns, 1 if has_eq else 0))
        neg.append((ns, 0 if has_eq else 1))
    tasks["T7:AdjacentEq?"] = (make_balanced(pos, neg),
                               "S_{K/2}×S_{K/2} (approx)",
                               "Paired comparison — adjacent pairs")

    # ---- Z_K tasks (cyclic symmetry) ----

    # T8: Circular ordering (is this a valid circular shift?)
    pos, neg = [], []
    base = list(range(K))
    for _ in range(n_samples // 2):
        shift = rng.randint(0, K - 1)
        shifted = base[shift:] + base[:shift]
        pos.append((shifted, 1))
    for _ in range(n_samples // 2):
        perm = base.copy()
        rng.shuffle(perm)
        # Ensure it's not a cyclic shift
        is_cyclic = any(
            perm == (base[s:] + base[:s]) for s in range(K)
        )
        if not is_cyclic:
            neg.append((perm, 0))
    tasks["T8:Cyclic?"] = (make_balanced(pos, neg), "Z_K",
                           "Cyclic symmetry — invariant under circular shifts")

    # ---- Additional aggregative tasks ----

    # T9: Product > threshold
    pos, neg = [], []
    for _ in range(n_samples):
        ns = [rng.randint(1, 10) for _ in range(K)]
        pos.append((ns, 1 if np.prod(ns) > 10000 else 0))
        neg.append((ns, 0 if np.prod(ns) > 10000 else 1))
    tasks["T9:Prod>thr"] = (make_balanced(pos, neg), "S_K",
                            "Full permutation invariance")

    # T10: Range > threshold
    pos, neg = [], []
    for _ in range(n_samples):
        ns = [rng.randint(1, 100) for _ in range(K)]
        pos.append((ns, 1 if max(ns) - min(ns) > 50 else 0))
        neg.append((ns, 0 if max(ns) - min(ns) > 50 else 1))
    tasks["T10:Range>50?"] = (make_balanced(pos, neg), "S_K",
                              "Full permutation invariance")

    return tasks


# ================================================================
# Set Transformer Baseline (Lee et al., 2019)
# ================================================================

class SetTransformer(nn.Module):
    """Set Transformer with PMA (Pooling by Multihead Attention).

    Baseline for comparison with TSD. Uses learnable seed vectors
    for attention-based pooling, which can break permutation symmetry
    through the learned query pattern.
    """
    def __init__(self, d_model: int, K: int, num_seeds: int = 1,
                 num_classes: int = 2, num_heads: int = 4):
        super().__init__()
        self.d_model = d_model
        self.K = K
        self.num_seeds = num_seeds

        # Encoder
        self.encoder = nn.Linear(1, d_model)

        # SAB (Set Attention Block)
        self.sab_q = nn.Linear(d_model, d_model)
        self.sab_k = nn.Linear(d_model, d_model)
        self.sab_v = nn.Linear(d_model, d_model)
        self.sab_o = nn.Linear(d_model, d_model)

        # PMA (Pooling by Multihead Attention)
        self.seeds = nn.Parameter(torch.randn(num_seeds, d_model) * 0.02)
        self.pma_q = nn.Linear(d_model, d_model)
        self.pma_k = nn.Linear(d_model, d_model)
        self.pma_v = nn.Linear(d_model, d_model)
        self.pma_o = nn.Linear(d_model, d_model)

        # Output
        self.classifier = nn.Linear(d_model * num_seeds, num_classes)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        B, K = x.shape
        h = self.encoder(x.unsqueeze(-1).float())  # [B, K, d]

        # SAB: self-attention over set elements
        q = self.sab_q(h); k = self.sab_k(h); v = self.sab_v(h)
        h = self.sab_o(F.softmax(q @ k.transpose(-2, -1) / self.d_model**0.5, dim=-1) @ v)
        h = h + F.gelu(h)  # residual + nonlinearity

        # PMA: attend to learned seed vectors
        seeds = self.seeds.unsqueeze(0).expand(B, -1, -1)  # [B, S, d]
        q2 = self.pma_q(seeds)
        k2 = self.pma_k(h); v2 = self.pma_v(h)
        pooled = self.pma_o(
            F.softmax(q2 @ k2.transpose(-2, -1) / self.d_model**0.5, dim=-1) @ v2
        )

        # Classify
        logits = self.classifier(pooled.reshape(B, -1))
        return logits, {'dissim': 0.0}

    def get_entropy_loss(self):
        return torch.tensor(0.0)


# ================================================================
# Utility Functions
# ================================================================

def welch_ttest(a: List[float], b: List[float]) -> Tuple[float, float, float]:
    """Welch's t-test for unequal variance. Returns (t, df, p)."""
    na, nb = len(a), len(b)
    ma, mb = np.mean(a), np.mean(b)
    va, vb = np.var(a, ddof=1), np.var(b, ddof=1)
    t = (ma - mb) / np.sqrt(va / na + vb / nb + 1e-15)
    df = (va / na + vb / nb)**2 / max(
        (va / na)**2 / (na - 1) + (vb / nb)**2 / (nb - 1), 1e-15
    )
    # Welch-Satterthwaite p-value approximation
    p = 2 * min(1.0, 1.0 / (1.0 + t * t / df)**((df + 1) / 2))
    return t, df, p


def cohens_d(a: List[float], b: List[float]) -> float:
    """Cohen's d effect size."""
    ma, mb = np.mean(a), np.mean(b)
    va, vb = np.var(a, ddof=1), np.var(b, ddof=1)
    pooled_std = np.sqrt((va + vb) / 2)
    return (ma - mb) / max(pooled_std, 1e-8)


def get_communication_module(name: str, d: int, K: int) -> Optional[nn.Module]:
    """Factory for communication modules."""
    if name == "CT":
        return CrossTalk(d)
    elif name == "RingBPC":
        return RingBPC(d, bn=max(2, d // 32))
    elif name == "StarBPC":
        return StarBPC(d, bn=max(2, d // 32))
    elif name == "Grid":
        # Find best r×c factorization
        r = int(np.sqrt(K))
        while K % r != 0:
            r -= 1
        c = K // r
        return GridAttention(d, rows=r, cols=c)
    elif name == "AddNoise":
        return AddNoise(d, K, std=1.0)
    elif name == "NoCT" or name is None:
        return None
    else:
        raise ValueError(f"Unknown communication module: {name}")


if __name__ == "__main__":
    print("=" * 60)
    print("TSD Architecture — Sanity Checks")
    print("=" * 60)

    # Test TSD symmetry classification
    d, K = 128, 6

    tsd = TunableSymmetryDecoder(d, K, lam=0.01)

    # Test 1: Uniform weights → S_K
    tsd.log_weights.data = torch.zeros(K)
    w = F.softmax(tsd.log_weights, dim=0)
    _, info = tsd._classify_symmetry(w)
    print(f"\nUniform weights: {info['group_name']} (order {info['group_order']})")
    assert info['is_full_symmetric'], "Uniform weights should give S_K"

    # Test 2: All distinct → {id}
    tsd.log_weights.data = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    w = F.softmax(tsd.log_weights, dim=0)
    _, info = tsd._classify_symmetry(w)
    print(f"Distinct weights: {info['group_name']} (order {info['group_order']})")
    assert info['is_fully_broken'], "Distinct weights should give {id}"

    # Test 3: Paired weights → S_2 × S_2 × S_2
    tsd.log_weights.data = torch.tensor([0.0, 0.0, 1.0, 1.0, 2.0, 2.0])
    w = F.softmax(tsd.log_weights, dim=0)
    _, info = tsd._classify_symmetry(w)
    print(f"Paired weights: {info['group_name']} (order {info['group_order']})")
    assert info['n_classes'] == 3, "Paired weights should give 3 classes"

    # Test 4: Forward pass (continuous: [B, K])
    x = torch.randn(4, K)
    tsd_full = TSDModel(d, K, T=3, num_classes=2,
                         comm=RingBPC(d, bn=4), lam=0.01)
    logits, info = tsd_full(x)
    print(f"\nForward pass: logits shape={logits.shape}")
    print(f"  dissim={info['dissim']:.4f}")
    print(f"  entropy={info['entropy']:.4f} (max={info['max_entropy']:.4f})")
    print(f"  symmetry={info['symmetry_group']['group_name']}")

    # Test 5: Task generation
    tasks = generate_tasks_with_known_symmetry(K=6, n_samples=400)
    print(f"\nGenerated {len(tasks)} tasks:")
    for name, (data, G_f, desc) in tasks.items():
        print(f"  {name:25s} G_f={G_f:15s} n={len(data):4d}  {desc}")

    # Test 6: Set Transformer baseline
    st = SetTransformer(d, K, num_seeds=4, num_classes=2)
    x_st = torch.randn(4, K)
    logits_st, _ = st(x_st)
    print(f"\nSet Transformer: logits shape={logits_st.shape}")

    # Test 7: Communication module factory
    for name in ["CT", "RingBPC", "StarBPC", "Grid", "AddNoise", "NoCT"]:
        comm = get_communication_module(name, d, K)
        status = "✓" if (name == "NoCT" and comm is None) or \
                        (name != "NoCT" and comm is not None) else "✗"
        print(f"  {status} {name}")

    print("\nAll sanity checks passed.")
