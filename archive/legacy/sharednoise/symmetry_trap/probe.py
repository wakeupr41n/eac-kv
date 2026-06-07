"""
Probe module: injects SharedNoise and ControlNoise probes into any
PyTorch model with multi-component structure. Forward-pass only.
No training. No gradients.

Core idea: SharedNoise (identical noise to all components) tests
symmetry-induced collapse. ControlNoise (independent per-component
noise) provides the asymmetry baseline. The RATIO between their
effects is the collapse vulnerability score.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple, Callable
from contextlib import contextmanager
import warnings


class SharedNoiseProbe:
    """Injects identical noise to all components. Tests symmetry-induced collapse.

    A frozen random vector is added identically to all K component representations
    during forward propagation. If this causes representations to converge, the
    system is vulnerable to symmetry-induced collapse.

    This is a ZERO-PARAMETER, ZERO-GRADIENT probe. It cannot learn. It cannot
    adapt. If it causes collapse, forward-pass symmetry is the cause.
    """

    def __init__(self, d_model: int, K: int, noise_std: float = 0.1,
                 seed: int = 42):
        self.d_model = d_model
        self.K = K
        self.noise_std = noise_std

        # Frozen random noise — same for ALL components
        generator = torch.Generator()
        generator.manual_seed(seed)
        self.shared_noise = torch.randn(d_model, generator=generator) * noise_std

        self.hooks = []
        self.recorded = {}

    def _hook_fn(self, module, input, output, component_name: str):
        """Add identical noise to all components in the output tensor."""
        # output shape: [B, K, d_model]
        noise = self.shared_noise.to(output.device).unsqueeze(0).unsqueeze(0)
        modified = output + noise
        self.recorded[f"{component_name}_before"] = output.detach()
        self.recorded[f"{component_name}_after"] = modified.detach()
        return modified

    def attach(self, model: nn.Module, target_module: nn.Module,
               component_name: str = "particles"):
        """Attach probe to a specific module via forward hook."""
        hook = target_module.register_forward_hook(
            lambda m, inp, out: self._hook_fn(m, inp, out, component_name)
        )
        self.hooks.append(hook)

    def remove(self):
        """Remove all hooks."""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []

    @contextmanager
    def during(self, model: nn.Module, target_module: nn.Module,
               component_name: str = "particles"):
        """Context manager for temporary probe attachment."""
        self.attach(model, target_module, component_name)
        try:
            yield self
        finally:
            self.remove()


class ControlNoiseProbe:
    """Injects independent noise per component. Baseline for comparison.

    Each component receives DIFFERENT random noise. This breaks symmetry.
    If SharedNoise causes collapse but ControlNoise does not, symmetry is
    the definitive cause.
    """

    def __init__(self, d_model: int, K: int, noise_std: float = 0.1,
                 seed: int = 123):
        self.d_model = d_model
        self.K = K
        self.noise_std = noise_std

        # Per-component different noise
        generator = torch.Generator()
        generator.manual_seed(seed)
        self.per_component_noise = torch.randn(K, d_model,
                                                generator=generator) * noise_std

        self.hooks = []
        self.recorded = {}

    def _hook_fn(self, module, input, output, component_name: str):
        noise = self.per_component_noise.to(output.device).unsqueeze(0)
        modified = output + noise
        self.recorded[f"{component_name}_before"] = output.detach()
        self.recorded[f"{component_name}_after"] = modified.detach()
        return modified

    def attach(self, model: nn.Module, target_module: nn.Module,
               component_name: str = "particles"):
        hook = target_module.register_forward_hook(
            lambda m, inp, out: self._hook_fn(m, inp, out, component_name)
        )
        self.hooks.append(hook)

    def remove(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks = []

    @contextmanager
    def during(self, model: nn.Module, target_module: nn.Module,
               component_name: str = "particles"):
        self.attach(model, target_module, component_name)
        try:
            yield self
        finally:
            self.remove()


class DiagnosticProbe:
    """Main diagnostic probe combining SharedNoise + ControlNoise analysis.

    Usage:
        probe = DiagnosticProbe(model, component_dim_name="experts")
        report = probe.run(dataloader, target_module=model.router)
        # report contains: vulnerability_score, regime, recommendations
    """

    def __init__(self, model: nn.Module,
                 component_dim_name: str = "particles",
                 K: Optional[int] = None,
                 noise_std: float = 0.1):
        self.model = model
        self.component_dim_name = component_dim_name
        self.K = K or self._infer_K(model)
        self.noise_std = noise_std
        self.d_model = self._infer_d_model(model)

    def _infer_K(self, model: nn.Module) -> int:
        """Try to infer number of components from model structure.

        Checks: model.K, model.num_experts, model.num_particles, model.n_agents.
        """
        for attr in ['K', 'num_experts', 'num_particles', 'n_agents',
                      'num_components', 'num_heads']:
            if hasattr(model, attr):
                val = getattr(model, attr)
                if isinstance(val, int) and val > 1:
                    return val
        warnings.warn(f"Could not infer K from model. Defaulting to 4. "
                      f"Set K explicitly if this is wrong.")
        return 4

    def _infer_d_model(self, model: nn.Module) -> int:
        """Try to infer model dimension."""
        for attr in ['d_model', 'hidden_size', 'dim', 'embed_dim',
                      'model_dim', 'n_embd']:
            if hasattr(model, attr):
                val = getattr(model, attr)
                if isinstance(val, int) and val > 0:
                    return val
        # Try to find first Linear layer
        for m in model.modules():
            if isinstance(m, nn.Linear):
                return m.out_features
        warnings.warn("Could not infer d_model. Defaulting to 128.")
        return 128

    @torch.no_grad()
    def run(self, dataloader, target_module: Optional[nn.Module] = None,
            n_batches: int = 10) -> Dict:
        """Run full diagnostic: SharedNoise + ControlNoise + baseline.

        Args:
            dataloader: Any iterable yielding (inputs, ...) batches
            target_module: Module to attach probes to. Auto-detected if None.
            n_batches: Number of batches to analyze.

        Returns:
            Dict with vulnerability_score, regime, metric_trajectories,
            and actionable recommendations.
        """
        target = target_module or self._find_target_module()

        from symmetry_trap.metrics import (
            dissimilarity, drift_alignment, attention_entropy,
            gram_condition_number, classify_regime
        )

        # Phase 1: Baseline (no probe)
        baseline_metrics = self._collect_metrics(
            dataloader, target, n_batches, probe=None
        )

        # Phase 2: SharedNoise probe
        shared_probe = SharedNoiseProbe(
            self.d_model, self.K, self.noise_std, seed=42
        )
        shared_metrics = self._collect_metrics(
            dataloader, target, n_batches, probe=shared_probe
        )

        # Phase 3: ControlNoise probe
        control_probe = ControlNoiseProbe(
            self.d_model, self.K, self.noise_std, seed=123
        )
        control_metrics = self._collect_metrics(
            dataloader, target, n_batches, probe=control_probe
        )

        # Compute vulnerability score with baseline normalization
        # score = 1 - (shared_effect) / (control_effect)
        # where effect = delta from baseline (captures probe-specific impact)
        shared_dissim = shared_metrics.get('dissim_mean', shared_metrics.get('dissim', 1.0))
        control_dissim = control_metrics.get('dissim_mean', control_metrics.get('dissim', 1.0))
        baseline_dissim = baseline_metrics.get('dissim_mean', baseline_metrics.get('dissim', 1.0))

        shared_effect = baseline_dissim - shared_dissim  # positive = collapse caused
        control_effect = baseline_dissim - control_dissim

        # Check applicability
        warnings_list = []
        if baseline_dissim < 0.05:
            warnings_list.append(
                "Baseline already collapsed (dissim={:.4f} < 0.05). "
                "Vulnerability score may be unreliable — system is already "
                "collapsed before probe injection.".format(baseline_dissim))

        if abs(control_effect) < 0.001:
            vulnerability = 0.5  # indeterminate
            warnings_list.append(
                "ControlNoise has negligible effect. Cannot establish "
                "causal baseline. Score set to 0.5 (indeterminate).")
        else:
            ratio = shared_effect / max(control_effect, 0.0001)
            vulnerability = max(0.0, min(1.0, ratio))

        # Per-batch variance (if trajectory data available)
        shared_traj = shared_metrics.get('dissim_trajectory', [shared_dissim])
        control_traj = control_metrics.get('dissim_trajectory', [control_dissim])
        if len(shared_traj) > 1 and len(control_traj) > 1:
            import numpy as np
            ratios_per_batch = []
            for s, c in zip(shared_traj, control_traj):
                se = baseline_dissim - s
                ce = baseline_dissim - c
                if abs(ce) > 0.001:
                    ratios_per_batch.append(max(0.0, min(1.0, se / ce)))
            if ratios_per_batch:
                vuln_std = float(np.std(ratios_per_batch))
            else:
                vuln_std = 0.0
        else:
            vuln_std = 0.0

        # Classify regime
        regime = classify_regime(shared_metrics)

        # Generate recommendations
        recommendations = self._generate_recommendations(
            vulnerability, regime, shared_metrics, baseline_metrics
        )

        return {
            'vulnerability_score': vulnerability,
            'vulnerability_std': vuln_std,
            'vulnerability_level': (
                'CRITICAL' if vulnerability > 0.8 else
                'HIGH' if vulnerability > 0.5 else
                'MEDIUM' if vulnerability > 0.2 else
                'LOW'
            ),
            'regime': regime,
            'baseline': baseline_metrics,
            'shared_noise': shared_metrics,
            'control_noise': control_metrics,
            'recommendations': recommendations,
            'warnings': warnings_list,
            'K': self.K,
            'd_model': self.d_model,
            'noise_std': self.noise_std,
        }

    def _find_target_module(self) -> nn.Module:
        """Auto-detect the module where components interact.

        Looks for: attention layers, communication modules, router/gate modules,
        or the last module before pooling.
        """
        # Priority: named submodules containing key words
        keywords = ['comm', 'router', 'gate', 'attention', 'cross_talk',
                     'interaction', 'message', 'aggregate']
        for name, module in self.model.named_modules():
            if any(kw in name.lower() for kw in keywords):
                return module
        # Fallback: last non-Identity module
        modules = list(self.model.modules())
        for m in reversed(modules):
            if not isinstance(m, (nn.Identity, nn.Dropout, nn.ReLU, nn.GELU)):
                return m
        return modules[-1] if modules else self.model

    def _collect_metrics(self, dataloader, target_module, n_batches,
                         probe=None) -> Dict:
        """Collect metrics over n_batches with optional probe attached."""
        from symmetry_trap.metrics import (
            dissimilarity, drift_alignment, attention_entropy,
            gram_condition_number
        )

        all_dissim, all_da, all_entropy, all_gram = [], [], [], []
        all_outputs = []

        model_was_training = self.model.training
        self.model.eval()

        if probe:
            probe.attach(self.model, target_module)

        try:
            for i, batch in enumerate(dataloader):
                if i >= n_batches:
                    break
                # Handle different batch formats
                if isinstance(batch, (list, tuple)):
                    inputs = batch[0]
                else:
                    inputs = batch

                if isinstance(inputs, torch.Tensor):
                    inputs = inputs.to(next(self.model.parameters()).device)

                try:
                    output = self.model(inputs)
                except Exception:
                    # If forward fails with probe, skip this batch
                    continue

                # Extract component representations
                if isinstance(output, tuple):
                    hidden = output[0]
                elif isinstance(output, dict):
                    hidden = output.get('hidden_states', output.get('logits'))
                else:
                    hidden = output

                all_outputs.append(hidden.detach())

        finally:
            if probe:
                probe.remove()
            if model_was_training:
                self.model.train()

        if not all_outputs:
            return {'dissim': 1.0, 'da': 0.0, 'entropy': 0.0,
                    'gram_kappa': 1.0, 'error': 'No valid batches',
                    'dissim_trajectory': [], 'da_trajectory': []}

        # Compute per-batch trajectories AND batch-averaged means
        dissim_traj, da_traj, entropy_traj, gram_traj = [], [], [], []
        for hidden in all_outputs:
            # Reshape to [B, K, d] if possible
            B = hidden.shape[0]
            d_total = hidden.shape[-1]
            K = self.K
            if hidden.dim() == 2 and d_total % K == 0:
                h_reshaped = hidden.view(B, K, -1)
            elif hidden.dim() == 3 and hidden.shape[1] == K:
                h_reshaped = hidden
            else:
                h_reshaped = hidden.unsqueeze(1).expand(B, K, -1) if hidden.dim() == 2 else hidden

            dissim_traj.append(dissimilarity(h_reshaped))
            da_traj.append(drift_alignment(h_reshaped))
            entropy_traj.append(attention_entropy(h_reshaped))
            gram_traj.append(gram_condition_number(h_reshaped))

        return {
            'dissim_mean': float(np.mean(dissim_traj)),
            'dissim_std': float(np.std(dissim_traj)),
            'dissim_trajectory': [float(x) for x in dissim_traj],
            'da_mean': float(np.mean(da_traj)),
            'da_std': float(np.std(da_traj)),
            'da_trajectory': [float(x) for x in da_traj],
            'entropy_mean': float(np.mean(entropy_traj)),
            'entropy_trajectory': [float(x) for x in entropy_traj],
            'gram_kappa_mean': float(np.mean(gram_traj)),
            'gram_kappa_trajectory': [float(x) for x in gram_traj],
            'n_batches': len(all_outputs),
        }

    def _generate_recommendations(self, vulnerability, regime,
                                   shared_metrics, baseline_metrics) -> List[str]:
        """Generate actionable recommendations based on diagnostic results."""
        recs = []

        if vulnerability > 0.8:
            recs.append("CRITICAL: System is highly vulnerable to symmetry-"
                        "induced collapse. SharedNoise (identical input to all "
                        "components) reduces diversity to near zero.")
            if regime == 'Collapse':
                recs.append("IMMEDIATE: Add per-component noise (σ > {:.3f}) "
                           "or break shared updater symmetry.".format(
                               self.noise_std * 2))
                recs.append("Consider replacing symmetric communication (CT) "
                           "with asymmetric topology (ring, star, or grid).")
            elif regime == 'Concentrated':
                recs.append("System is in concentrated regime. Reduce "
                           "interaction strength (β) via LayerNorm placement "
                           "or attention temperature scaling.")
        elif vulnerability > 0.5:
            recs.append("HIGH: Moderate vulnerability detected. Monitor da "
                       "metric during training. If da > 0.9, collapse is "
                       "imminent.")
        elif vulnerability > 0.2:
            recs.append("MEDIUM: Some vulnerability exists. Current "
                       "architecture may be acceptable but baseline diversity "
                       "should be monitored.")
        else:
            recs.append("LOW: System shows resilience to symmetry-induced "
                       "collapse. Current architecture is well-designed for "
                       "multi-component diversity.")

        # Specific metric-based recommendations
        if shared_metrics.get('gram_kappa', 1.0) > 50:
            recs.append("Gram matrix is poorly conditioned (κ={:.1f}). "
                       "Consider: orthogonal initialization, increasing d_model "
                       "relative to K (target: d > K² log K).".format(
                           shared_metrics['gram_kappa']))

        da_val = shared_metrics.get('da', 0)
        if da_val > 0.9:
            recs.append("Drift alignment da={:.3f} > 0.9 threshold. Collapse "
                       "imminent within 5-10 steps. Intervene NOW.".format(da_val))
        elif da_val > 0.7:
            recs.append("Drift alignment da={:.3f} is elevated. Risk of "
                       "collapse within 20-50 steps.".format(da_val))

        return recs


__all__ = [
    'SharedNoiseProbe',
    'ControlNoiseProbe',
    'DiagnosticProbe',
]
