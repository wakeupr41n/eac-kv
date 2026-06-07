"""SharedNoise: Zero-Parameter Causal Diagnosis of Weight-Sharing-Induced Representational Coupling.

SharedNoise is a causal (Pearl L2) diagnostic tool that detects and quantifies
representational coupling caused by weight sharing in neural architectures.
It injects identical vs independent noise into shared-weight components and
measures the differential effect on representational geometry.

Quick start:
    import sharednoise as sn
    from transformers import AutoModel

    model = AutoModel.from_pretrained("Qwen/Qwen2.5-0.5B")
    results = sn.diagnose(model)  # Auto-detect weight sharing patterns
    print(f"GQA coupling: {results['head_d_diff']:.4f}")

Installation:
    pip install sharednoise

Requirements:
    - torch >= 2.0
    - transformers >= 4.30
    - numpy, scipy
"""

__version__ = "0.1.0"
__author__ = "SharedNoise Team"

from .core.diagnose import diagnose, quick_diagnose
from .core.metrics import d_diff, cka_linear, cka_rbf, pwcca, cosine_dissimilarity
from .core.noise import SharedNoiseProbe, ControlNoiseProbe
from .core.repair import expand_gqa_kv_heads, unshare_layers
from .utils.model_utils import detect_sharing_patterns, get_weight_sharing_summary
