"""SharedNoise: Causal (Pearl L2) diagnostic for weight-sharing structure.

Usage:
    from sharednoise.diagnose import sn_layer_sharing, sn_gqa_heads

    # Detect layer sharing structure
    adj_sn, adj_cka = sn_layer_sharing(model, dataloader)

    # Detect GQA coupling on any HuggingFace model
    result = sn_gqa_heads(model, tokenizer, texts)
    print(f"AUC: {result['auc']:.3f}")
    print(f"Guidance: {result['guidance']}")
"""

from .diagnose import sn_layer_sharing, sn_gqa_heads

__version__ = "0.1.0"
__all__ = ["sn_layer_sharing", "sn_gqa_heads"]
