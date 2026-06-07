"""
symmetry-trap: A diagnostic toolkit for representational collapse
in multi-component neural systems.

Usage:
    from symmetry_trap import DiagnosticProbe

    probe = DiagnosticProbe(model, K=8)
    report = probe.run(dataloader, target_module=model.attention)
    print(report)  # human-readable text report

Or programmatic:
    from symmetry_trap.report import generate_summary
    summary = generate_summary(report)
"""

from symmetry_trap.probe import (
    DiagnosticProbe,
    SharedNoiseProbe,
    ControlNoiseProbe,
)

from symmetry_trap.metrics import (
    dissimilarity,
    drift_alignment,
    attention_entropy,
    gram_condition_number,
    effective_rank,
    classify_regime,
    collapse_probability,
)

from symmetry_trap.report import (
    generate_report,
    generate_summary,
    compare_reports,
)

from symmetry_trap.adapters import (
    create_adapter,
    MultiHeadAttentionAdapter,
    MixtureOfExpertsAdapter,
    GenericAdapter,
)

__version__ = "0.1.0"
__all__ = [
    # Probe
    'DiagnosticProbe', 'SharedNoiseProbe', 'ControlNoiseProbe',
    # Metrics
    'dissimilarity', 'drift_alignment', 'attention_entropy',
    'gram_condition_number', 'effective_rank', 'classify_regime',
    'collapse_probability',
    # Report
    'generate_report', 'generate_summary', 'compare_reports',
    # Adapters
    'create_adapter', 'MultiHeadAttentionAdapter',
    'MixtureOfExpertsAdapter', 'GenericAdapter',
]
