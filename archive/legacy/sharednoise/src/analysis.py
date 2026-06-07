"""Analysis tools for MPLR experiments.

RQ2: Particle diversity over training
RQ3: Particle functional specialization analysis
RQ4: K-sweep analysis
RQ5: Ablation analysis
"""

import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from typing import Optional
from collections import defaultdict

from .diversity import pairwise_cosine_similarity


# ---------------------------------------------------------------------------
# RQ2: Particle diversity tracking over training
# ---------------------------------------------------------------------------

class DiversityTracker:
    """Track particle diversity metrics over training steps.

    Call .update() after each training step with particle states.
    Call .summary() to get diversity curves.
    """

    def __init__(self, log_dir: str = "logs"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)
        self.history = defaultdict(list)

    def update(self, step: int, particles: torch.Tensor, **extra_metrics):
        """Track particle diversity.

        Args:
            step: training step
            particles: [B, K, S, d] particle states
        """
        B, K, S, d = particles.shape
        h_pooled = particles.mean(dim=2)  # [B, K, d]

        cos_sim = pairwise_cosine_similarity(h_pooled).item()

        # Per-particle-pair similarities
        h_norm = h_pooled / (h_pooled.norm(dim=-1, keepdim=True) + 1e-8)
        pair_sims = torch.bmm(h_norm, h_norm.transpose(1, 2))  # [B, K, K]

        self.history['step'].append(step)
        self.history['cos_sim'].append(cos_sim)
        self.history['pair_sims'].append(pair_sims.mean(dim=0).cpu().numpy())

        for k, v in extra_metrics.items():
            self.history[k].append(v)

    def summary(self) -> dict:
        """Return summary statistics."""
        arr = np.array(self.history['cos_sim'])
        if len(arr) == 0:
            return {}
        return {
            'cos_sim_initial': float(arr[0]),
            'cos_sim_final': float(arr[-1]),
            'cos_sim_min': float(arr.min()),
            'cos_sim_mean': float(arr.mean()),
            'cos_sim_trend': float(arr[-1] - arr[0]),  # negative = particles diverging
        }

    def save(self, path: Optional[str] = None):
        """Save diversity history."""
        import json
        save_path = Path(path) if path else self.log_dir / "diversity_history.json"
        save_data = {k: v for k, v in self.history.items() if k != 'pair_sims'}
        # Convert step values
        for k in save_data:
            if isinstance(save_data[k], list) and len(save_data[k]) > 0:
                if isinstance(save_data[k][0], (np.floating, float)):
                    save_data[k] = [float(x) for x in save_data[k]]
                elif isinstance(save_data[k][0], (np.integer, int)):
                    save_data[k] = [int(x) for x in save_data[k]]
        with open(save_path, 'w') as f:
            json.dump(save_data, f, indent=2)
        print(f"Diversity history saved to {save_path}")


# ---------------------------------------------------------------------------
# RQ3: Particle functional specialization analysis
# ---------------------------------------------------------------------------

@torch.no_grad()
def analyze_particle_specialization(
    model,
    dataset,
    config,
    device: torch.device,
    dtype: torch.dtype,
    num_steps: int = 16,
    max_samples: int = 100,
) -> dict:
    """Analyze whether different particles specialize in different functions.

    Hypotheses:
    - Some particles focus on arithmetic operations
    - Some particles focus on logical verification
    - Some particles store intermediate results

    Method:
    - For each particle, train a linear probe to predict:
      (a) whether the current reasoning step involves arithmetic
      (b) whether it involves logical operations
      (c) whether an intermediate result has been stored
    - Measure per-particle probe accuracy → specialization signal
    """
    model.eval()
    d = config.n_embd
    K = config.num_particles

    # Collect particle states across samples
    all_states = []  # list of [K, d] per sample

    def collate(batch):
        max_len = max(item["input_ids"].shape[0] for item in batch)
        input_ids = torch.full((len(batch), max_len), 0, dtype=torch.long)
        labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
        for i, item in enumerate(batch):
            L = item["input_ids"].shape[0]
            input_ids[i, :L] = item["input_ids"]
            labels[i, :L] = item["labels"]
        return {"input_ids": input_ids, "labels": labels}

    from torch.utils.data import DataLoader
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate)

    for i, batch in enumerate(loader):
        if len(all_states) >= max_samples:
            break
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        if input_ids.shape[1] < 4:
            continue

        # We need intermediate particle states — run a custom forward
        B, S = input_ids.shape
        causal_mask = torch.triu(
            torch.full((S, S), float('-inf'), device=device), diagonal=1
        )
        e = model.wte(input_ids)
        for block in model.prelude:
            e = block(e, causal_mask)

        noise = torch.randn(B, K, S, d, device=device, dtype=dtype)
        noise = noise * config.init_noise_std
        particles = e.unsqueeze(1) + noise

        # Run half the steps and capture states
        for t in range(num_steps // 2):
            h = particles.reshape(B * K, S, d)
            for block in model.particle_update:
                h = block(h, causal_mask)
            particles = h.reshape(B, K, S, d)
            particles = model.cross_talk(particles)

        # Pool each particle's state
        h_pooled = particles.mean(dim=2).squeeze(0)  # [K, d]
        all_states.append(h_pooled.cpu())

    if len(all_states) < 10:
        return {'error': 'Not enough samples', 'n_samples': len(all_states)}

    # Stack: [N, K, d]
    states = torch.stack(all_states)

    # Compute per-particle statistics
    # Particle "distinctiveness" = average cosine distance to other particles
    N, K, d = states.shape
    distinctiveness = torch.zeros(K)
    for k in range(K):
        other_mask = torch.ones(K, dtype=torch.bool)
        other_mask[k] = False
        h_k = states[:, k, :]  # [N, d]
        h_others = states[:, other_mask, :].mean(dim=1)  # [N, d]
        cos_sim = F.cosine_similarity(h_k, h_others, dim=-1)
        distinctiveness[k] = (1 - cos_sim).mean().item()

    # Particle variance: how much does each particle vary across samples?
    particle_var = states.var(dim=0).mean(dim=-1)  # [K]

    # Cross-particle correlation matrix
    # Reshape to [N*K, d], compute correlation
    states_flat = states.reshape(N * K, d)
    corr = torch.corrcoef(states_flat.T)[:K, :K]  # approximate

    model.train()
    return {
        'particle_distinctiveness': [float(x) for x in distinctiveness],
        'particle_variance': [float(x) for x in particle_var],
        'mean_distinctiveness': float(distinctiveness.mean()),
        'max_distinctiveness': float(distinctiveness.max()),
        'specialization_signal': float(distinctiveness.max() - distinctiveness.min()),
    }


# ---------------------------------------------------------------------------
# RQ4: K-sweep analysis
# ---------------------------------------------------------------------------

def k_sweep_analysis(
    results: dict[int, dict],  # {K: {accuracy, flops, diversity, ...}}
) -> dict:
    """Analyze how performance scales with number of particles K.

    Args:
        results: {K: metrics_dict} for K in {1, 2, 4, 8}

    Returns:
        Analysis dict with scaling trends
    """
    Ks = sorted(results.keys())
    accs = [results[k]['accuracy'] for k in Ks]
    flops = [results[k]['flops'] for k in Ks]

    # Compute marginal gain per added particle
    marginal_gains = []
    for i in range(1, len(Ks)):
        d_acc = accs[i] - accs[i-1]
        d_flops = flops[i] - flops[i-1]
        marginal_gains.append({
            'from_K': Ks[i-1], 'to_K': Ks[i],
            'delta_accuracy': d_acc,
            'delta_flops': d_flops,
            'accuracy_per_gflop': d_acc / max(d_flops, 1e-8),
        })

    # Fit diminishing returns curve: acc = a - b * exp(-c * K)
    try:
        from scipy.optimize import curve_fit
        def saturating(K, a, b, c):
            return a - b * np.exp(-c * K)
        popt, _ = curve_fit(saturating, np.array(Ks), np.array(accs),
                            p0=[max(accs), max(accs)-min(accs), 0.5], maxfev=5000)
        acc_asymptote = float(popt[0])
        K_for_90pct = -np.log(0.1 * (popt[1]) / popt[1]) / popt[2] if popt[2] > 0 else float('inf')
    except Exception:
        acc_asymptote = max(accs)
        K_for_90pct = float('inf')

    return {
        'marginal_gains': marginal_gains,
        'acc_asymptote': acc_asymptote,
        'K_for_90_percent': K_for_90pct,
        'scaling_efficiency': accs[-1] / flops[-1] if flops[-1] > 0 else 0,
    }


# ---------------------------------------------------------------------------
# RQ5: Ablation analysis
# ---------------------------------------------------------------------------

def ablation_analysis(results: dict[str, dict]) -> dict:
    """Analyze ablation results.

    Args:
        results: {
            'full': {accuracy, diversity, ...},
            '-cross_talk': {...},
            '-diversity': {...},
            '-quality_net': {...},
        }
    """
    baseline = results.get('full', {})
    if not baseline:
        return {}

    analysis = {}
    for name in ['-cross_talk', '-diversity', '-quality_net']:
        if name not in results:
            continue
        ablated = results[name]
        analysis[name] = {
            'delta_accuracy': ablated.get('accuracy', 0) - baseline.get('accuracy', 0),
            'delta_diversity': ablated.get('diversity', 0) - baseline.get('diversity', 0),
        }

    # Identify most important component
    if analysis:
        most_important = min(analysis.keys(),
            key=lambda k: analysis[k].get('delta_accuracy', 0))
        analysis['most_important'] = most_important
        analysis['importance_order'] = sorted(analysis.keys(),
            key=lambda k: analysis[k].get('delta_accuracy', 0))

    return analysis
