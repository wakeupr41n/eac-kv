"""
Report module: generates human-readable diagnostic reports.

Outputs:
  - Regime classification with confidence
  - Vulnerability score (0-1) with severity level
  - Metric trajectories across communication steps
  - Actionable, specific recommendations
  - Collapse probability estimate from theory
"""

import torch
from typing import Dict, List, Optional
from symmetry_trap.metrics import collapse_probability, d_over_K2_ratio


def generate_report(diagnostic_result: Dict) -> str:
    """Generate a human-readable diagnostic report.

    Args:
        diagnostic_result: Output of DiagnosticProbe.run()

    Returns:
        Multi-line string report suitable for printing or saving.
    """
    vuln = diagnostic_result['vulnerability_score']
    level = diagnostic_result['vulnerability_level']
    regime = diagnostic_result['regime']
    K = diagnostic_result['K']
    d = diagnostic_result['d_model']
    recs = diagnostic_result['recommendations']
    baseline = diagnostic_result.get('baseline', {})
    shared = diagnostic_result.get('shared_noise', {})
    control = diagnostic_result.get('control_noise', {})

    # Theoretical collapse probability
    p_collapse = collapse_probability(d, K)
    dk2_label = d_over_K2_ratio(d, K)

    lines = []
    lines.append("=" * 70)
    lines.append("  SYMMETRY TRAP — DIAGNOSTIC REPORT")
    lines.append("=" * 70)
    lines.append("")

    # Summary
    lines.append("┌─ SUMMARY")
    lines.append(f"├─ Vulnerability Score:  {vuln:.3f} ± {diagnostic_result.get('vulnerability_std', 0):.3f}  [{level}]")
    lines.append(f"├─ Regime:               {regime}")
    lines.append(f"├─ Components (K):       {K}")
    lines.append(f"├─ Dimension (d):        {d}")
    lines.append(f"├─ Theoretical P(collapse): {p_collapse:.1%}")
    lines.append(f"└─ d/K² regime:          {dk2_label}  (d={d}, K²={K*K}, K²logK={K*K*__import__('math').log(K):.0f})")
    lines.append("")

    # Regime interpretation
    lines.append("┌─ REGIME INTERPRETATION")
    if regime == 'Collapse':
        lines.append("├─ System is IN or NEAR collapse.")
        lines.append("├─ Representations have converged to near-identical values.")
        lines.append("├─ Shared updater drift dominates per-particle differences.")
        lines.append("└─ ACTION REQUIRED: Break symmetry or reduce communication.")
    elif regime == 'Concentrated':
        lines.append("├─ System is in CONCENTRATED regime.")
        lines.append("├─ Strong interaction prevents full collapse but reduces diversity.")
        lines.append("├─ Particles are distinct but highly correlated.")
        lines.append("└─ ACTION: Increase noise, reduce β via LayerNorm, or add dropout.")
    else:
        lines.append("├─ System is INACTIVE (healthy).")
        lines.append("├─ Particle representations maintain meaningful diversity.")
        lines.append("├─ No immediate collapse risk detected.")
        lines.append("└─ MONITOR: Check da periodically during training.")
    lines.append("")

    # Metric comparison table
    lines.append("┌─ METRICS")
    lines.append(f"├─ {'Metric':30s} {'Baseline':>12s} {'SharedNoise':>12s} "
                 f"{'ControlNoise':>12s}")
    lines.append(f"├─ {'─'*30} {'─'*12} {'─'*12} {'─'*12}")
    for metric_key, display in [
        ('dissim_mean', 'Dissimilarity ↑'),
        ('da_mean', 'Drift Alignment ↓'),
        ('entropy_mean', 'Attention Entropy ↑'),
        ('gram_kappa_mean', 'Gram Cond. Num. ↓'),
    ]:
        b = baseline.get(metric_key, baseline.get('dissim', float('nan')))
        s = shared.get(metric_key, shared.get('dissim', float('nan')))
        c = control.get(metric_key, control.get('dissim', float('nan')))
        lines.append(f"├─ {display:30s} {b:12.4f} {s:12.4f} {c:12.4f}")
    lines.append("└─ (↑ = higher is better, ↓ = lower is better)")
    lines.append("")

    # Collapse vulnerability analysis
    lines.append("┌─ COLLAPSE VULNERABILITY ANALYSIS")
    shared_dissim = shared.get('dissim_mean', shared.get('dissim', 1.0))
    control_dissim = control.get('dissim_mean', control.get('dissim', 1.0))
    baseline_dissim = baseline.get('dissim_mean', baseline.get('dissim', 1.0))

    lines.append(f"├─ Baseline dissim:      {baseline_dissim:.4f}")
    lines.append(f"├─ SharedNoise dissim:   {shared_dissim:.4f}")
    lines.append(f"├─ ControlNoise dissim:  {control_dissim:.4f}")
    lines.append(f"├─ Shared/Control ratio: "
                 f"{shared_dissim/max(control_dissim,0.001):.2f}")

    if shared_dissim < 0.05:
        lines.append("├─ ⚠  SharedNoise causes COMPLETE COLLAPSE.")
        lines.append("├─    Forward-pass symmetry alone is sufficient.")
        lines.append("└─    The system CANNOT maintain diversity under shared updates.")
    elif shared_dissim < baseline_dissim * 0.5:
        lines.append("├─ ⚠  SharedNoise REDUCES diversity by >50%.")
        lines.append("└─    System is MODERATELY vulnerable.")
    else:
        lines.append("├─ ✓  SharedNoise has limited impact.")
        lines.append("└─    System appears resilient to symmetry-induced collapse.")
    lines.append("")

    # Recommendations
    # Warnings
    warnings_list = diagnostic_result.get('warnings', [])
    if warnings_list:
        lines.append("┌─ WARNINGS")
        for i, w in enumerate(warnings_list):
            prefix = "└─" if i == len(warnings_list) - 1 else "├─"
            lines.append(f"{prefix} ⚠  {w}")
        lines.append("")

    lines.append("┌─ RECOMMENDATIONS")
    for i, rec in enumerate(recs):
        prefix = "└─" if i == len(recs) - 1 else "├─"
        lines.append(f"{prefix} [{i+1}] {rec}")
    lines.append("")

    # Design principles
    lines.append("┌─ DESIGN PRINCIPLES (from Symmetry Trap theory)")
    lines.append("├─ 1. S_K-symmetric tasks    → mean-pooling, no communication")
    lines.append("├─ 2. Transitive comparison  → asymmetric communication (ring)")
    lines.append("├─ 3. Monitor da             → >0.9 predicts collapse within 10 steps")
    lines.append("├─ 4. σ_a > σ/√K            → per-particle noise threshold")
    lines.append("└─ 5. d > K                 → avoid rank-deficient Gram matrix")
    lines.append("")

    lines.append("=" * 70)
    lines.append("  Report generated by symmetry-trap v0.1.0")
    lines.append("  Cite: [authors] (2026). The Symmetry Trap. NeurIPS.")
    lines.append("=" * 70)

    return "\n".join(lines)


def generate_summary(diagnostic_result: Dict) -> Dict:
    """Generate a machine-readable summary dict.

    Suitable for logging, dashboards, or programmatic use.
    """
    return {
        'vulnerability_score': diagnostic_result['vulnerability_score'],
        'vulnerability_level': diagnostic_result['vulnerability_level'],
        'regime': diagnostic_result['regime'],
        'K': diagnostic_result['K'],
        'd_model': diagnostic_result['d_model'],
        'p_collapse_theoretical': collapse_probability(
            diagnostic_result['d_model'], diagnostic_result['K']
        ),
        'metrics': {
            'baseline': {k: v for k, v in diagnostic_result.get('baseline', {}).items()
                        if not k.endswith('_trajectory')},
            'shared_noise': {k: v for k, v in diagnostic_result.get('shared_noise', {}).items()
                           if not k.endswith('_trajectory')},
            'control_noise': {k: v for k, v in diagnostic_result.get('control_noise', {}).items()
                            if not k.endswith('_trajectory')},
        },
        'vulnerability_std': diagnostic_result.get('vulnerability_std', 0),
        'warnings': diagnostic_result.get('warnings', []),
        'n_recommendations': len(diagnostic_result.get('recommendations', [])),
    }


def compare_reports(reports: Dict[str, Dict]) -> str:
    """Compare diagnostic reports across multiple systems.

    Args:
        reports: Dict mapping system_name → diagnostic_result

    Returns:
        Comparison table string.
    """
    lines = []
    lines.append("=" * 80)
    lines.append("  CROSS-SYSTEM COMPARISON")
    lines.append("=" * 80)
    lines.append("")
    lines.append(f"  {'System':30s} {'Vuln':>6s} {'Level':>10s} "
                 f"{'Regime':>15s} {'dissim':>8s} {'da':>8s}")
    lines.append(f"  {'─'*30} {'─'*6} {'─'*10} {'─'*15} {'─'*8} {'─'*8}")

    for name, result in reports.items():
        vuln = result['vulnerability_score']
        level = result['vulnerability_level']
        regime = result['regime']
        dissim = result.get('shared_noise', {}).get('dissim', float('nan'))
        da = result.get('shared_noise', {}).get('da', float('nan'))
        lines.append(f"  {name:30s} {vuln:6.3f} {level:>10s} "
                     f"{regime:>15s} {dissim:8.4f} {da:8.4f}")

    lines.append("")
    lines.append("=" * 80)
    return "\n".join(lines)


__all__ = [
    'generate_report',
    'generate_summary',
    'compare_reports',
]
