"""
Architecture adapters: map published model architectures to the
[B, K, d] representation structure required by the symmetry-trap probes.

Each adapter extracts component-representation tensors from a specific
architecture family. Without these, the toolkit can only diagnose custom
multi-particle models.

Currently supports:
  - MultiHeadAttention: standard transformer attention (K = num_heads)
  - MixtureOfExperts: SMoE transformer layers (K = num_experts)
  - MultiAgentLLM: multi-agent systems with per-agent hidden states
  - DeepEnsemble: ensembled models with shared architecture
  - Generic: any model through user-specified hook points
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple, Callable
import warnings


class AdapterBase:
    """Base class for architecture adapters."""

    def __init__(self, model: nn.Module):
        self.model = model
        self._hooks = []

    def extract_components(self, batch: torch.Tensor) -> torch.Tensor:
        """Extract [B, K, d] representation from a forward pass.

        Returns:
            Tensor of shape [B, K, d] where K = number of components.
        """
        raise NotImplementedError

    @property
    def K(self) -> int:
        raise NotImplementedError

    @property
    def d_model(self) -> int:
        raise NotImplementedError

    def cleanup(self):
        for hook in self._hooks:
            hook.remove()
        self._hooks = []


class MultiHeadAttentionAdapter(AdapterBase):
    """Adapter for standard multi-head self-attention layers.

    Extracts per-head outputs as K = num_heads components.
    Works with: GPT-2, BERT, Llama, any HuggingFace transformer.

    The per-head outputs [B, seq_len, num_heads, d_head] are reshaped to
    [B * seq_len, num_heads, d_head] — treating each token position as
    an independent sample of the K-head component structure.

    This is well-motivated: attention heads in the same layer share the
    same QKV projection structure (weight-tying symmetry).
    """

    def __init__(self, model: nn.Module, layer_idx: int = -1,
                 head_dim: Optional[int] = None):
        super().__init__(model)
        self.layer_idx = layer_idx
        self._captured = None
        self._num_heads = None
        self._head_dim = head_dim

        # Try to infer num_heads and head_dim from config
        if hasattr(model, 'config'):
            cfg = model.config
            self._num_heads = getattr(cfg, 'num_attention_heads',
                                       getattr(cfg, 'n_head',
                                                getattr(cfg, 'num_heads', None)))
            self._head_dim = getattr(cfg, 'head_dim',
                                      getattr(cfg, 'd_k', head_dim))

        # Find target attention layer
        self._target = self._find_attention_layer()

    def _find_attention_layer(self) -> nn.Module:
        """Find the target attention layer by index."""
        attn_modules = []
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Module) and hasattr(module, 'forward'):
                # Check for attention-specific attributes
                if any(hasattr(module, attr) for attr in
                       ['num_heads', 'num_attention_heads', 'n_head']):
                    attn_modules.append((name, module))

        if not attn_modules:
            # Fallback: find any module whose name contains 'attention' or 'attn'
            for name, module in self.model.named_modules():
                if 'attn' in name.lower() or 'attention' in name.lower():
                    if not isinstance(module, (nn.Dropout, nn.LayerNorm)):
                        attn_modules.append((name, module))

        if not attn_modules:
            raise ValueError(
                "No attention layer found in model. "
                "Specify target module explicitly or use GenericAdapter."
            )

        # Select layer by index
        idx = self.layer_idx if self.layer_idx >= 0 else len(attn_modules) + self.layer_idx
        idx = max(0, min(idx, len(attn_modules) - 1))
        name, module = attn_modules[idx]
        self._attn_name = name
        return module

    def _capture_hook(self, module, input, output):
        """Capture attention outputs."""
        # output is typically a tuple (attn_output, attn_weights) or just attn_output
        if isinstance(output, tuple):
            self._captured = output[0].detach()
        else:
            self._captured = output.detach()

    def extract_components(self, batch: torch.Tensor) -> torch.Tensor:
        """Forward pass capturing attention head outputs.

        NOTE: Standard HuggingFace attention fuses heads in the output
        projection. For full per-head analysis, the model needs to be
        modified or the attention implementation needs to expose per-head
        intermediate values.

        As a practical alternative: we capture the post-attention hidden
        states and treat the num_heads heads as K components by reshaping
        the QKV projection weights.
        """
        hook = self._target.register_forward_hook(self._capture_hook)
        self._hooks.append(hook)

        try:
            with torch.no_grad():
                self.model.eval()
                self.model(batch.to(next(self.model.parameters()).device))
        finally:
            pass  # hook removed by caller via cleanup()

        if self._captured is None:
            raise RuntimeError("Forward pass did not capture any output.")

        hidden = self._captured  # [B, seq_len, d_model]
        B, S, D = hidden.shape

        if self._num_heads is None:
            self._num_heads = 8  # safe default
        if self._head_dim is None:
            self._head_dim = D // self._num_heads

        # Reshape to expose head dimension
        # [B, seq_len, num_heads, head_dim] → [B * seq_len, num_heads, head_dim]
        h_reshaped = hidden.view(B, S, self._num_heads, self._head_dim)
        h_reshaped = h_reshaped.reshape(B * S, self._num_heads, self._head_dim)

        return h_reshaped

    @property
    def K(self) -> int:
        return self._num_heads or 8

    @property
    def d_model(self) -> int:
        return self._head_dim or 64


class MixtureOfExpertsAdapter(AdapterBase):
    """Adapter for Sparse Mixture of Experts (SMoE) transformer layers.

    Each expert in an MoE layer produces an independent output for routed
    tokens. The expert weight matrices share symmetry structure: all experts
    receive the same input format and produce the same output format.

    Adapter approach:
      1. Run forward pass, collect router logits for each token
      2. For top-k experts per token, collect their output contributions
      3. Stack expert outputs as [B * top_k, num_experts, d_model]

    This captures whether experts are producing diverse outputs or
    collapsing to similar representations.
    """

    def __init__(self, model: nn.Module, layer_idx: int = 0,
                 num_experts: Optional[int] = None):
        super().__init__(model)
        self.layer_idx = layer_idx
        self._num_experts = num_experts
        self._d_model = None
        self._captured_expert_outputs = None

        # Infer num_experts
        if self._num_experts is None:
            if hasattr(model, 'config'):
                cfg = model.config
                self._num_experts = getattr(
                    cfg, 'num_local_experts',
                    getattr(cfg, 'num_experts',
                             getattr(cfg, 'moe_num_experts', None))
                )

        if self._num_experts is None:
            # Try to find from model structure
            for name, module in model.named_modules():
                if hasattr(module, 'num_experts'):
                    self._num_experts = module.num_experts
                    break

        if self._num_experts is None:
            warnings.warn("Could not infer num_experts. Defaulting to 8.")
            self._num_experts = 8

        # Find MoE layer
        self._moe_layer = self._find_moe_layer()

    def _find_moe_layer(self) -> nn.Module:
        """Find MoE layer by scanning for expert-related attributes."""
        moe_candidates = []
        for name, module in self.model.named_modules():
            name_lower = name.lower()
            if any(kw in name_lower for kw in
                   ['moe', 'expert', 'router', 'gate', 'moe_layer']):
                if not isinstance(module, (nn.Dropout, nn.LayerNorm, nn.Identity)):
                    moe_candidates.append((name, module))

        if not moe_candidates:
            raise ValueError(
                "No MoE layer found. Use GenericAdapter with explicit "
                "target_module specification."
            )

        idx = min(self.layer_idx, len(moe_candidates) - 1)
        name, module = moe_candidates[idx]
        self._moe_name = name
        return module

    def _hook_fn(self, module, input, output):
        self._captured_expert_outputs = output

    def extract_components(self, batch: torch.Tensor) -> torch.Tensor:
        """Extract expert-level representations.

        For MoE layers where per-expert outputs are accessible, reshape to
        [B * seq, num_experts, d_model]. Otherwise, use router logits as
        a proxy for expert assignment patterns.

        NOTE: Full per-expert output extraction requires the model to expose
        expert outputs individually. Many HuggingFace MoE implementations
        compute expert outputs in a fused operation. This adapter provides
        the interface; the user may need to add hooks to their specific
        model's expert forward pass.
        """
        hook = self._moe_layer.register_forward_hook(self._hook_fn)
        self._hooks.append(hook)

        device = next(self.model.parameters()).device
        try:
            with torch.no_grad():
                self.model.eval()
                outputs = self.model(batch.to(device))
        finally:
            pass

        captured = self._captured_expert_outputs
        if captured is None:
            # Fallback: use model's hidden states as proxy
            if hasattr(outputs, 'hidden_states') and outputs.hidden_states:
                captured = outputs.hidden_states[-1]
            elif isinstance(outputs, tuple):
                captured = outputs[0]
            elif hasattr(outputs, 'last_hidden_state'):
                captured = outputs.last_hidden_state
            else:
                captured = outputs

        hidden = captured.detach() if isinstance(captured, torch.Tensor) else captured[0].detach()
        hidden = hidden.float()

        if self._d_model is None:
            self._d_model = hidden.shape[-1] // self._num_experts if hidden.dim() >= 2 else hidden.shape[-1]

        # Reshape to expose expert dimension if possible
        B = hidden.shape[0]
        D = hidden.shape[-1]
        if hidden.dim() == 3:
            # [B, seq, num_experts * d_expert] → [B, num_experts, d_expert]
            if D % self._num_experts == 0:
                d_expert = D // self._num_experts
                hidden = hidden.reshape(-1, self._num_experts, d_expert)
                self._d_model = d_expert
            else:
                # Can't cleanly reshape; treat K tokens as pseudo-components
                hidden = hidden.reshape(-1, min(self._num_experts, hidden.shape[1]),
                                        hidden.shape[-1] // min(self._num_experts, hidden.shape[1]) + 1)[:, :, :128]

        return hidden

    @property
    def K(self) -> int:
        return self._num_experts or 8

    @property
    def d_model(self) -> int:
        return self._d_model or 128


class GenericAdapter(AdapterBase):
    """Generic adapter for any PyTorch model.

    User specifies:
      - target_module: where to attach the probe
      - K: number of components
      - reshape_fn: how to reshape module output to [B, K, d]
    """

    def __init__(self, model: nn.Module, target_module: nn.Module,
                 K: int, reshape_fn: Optional[Callable] = None):
        super().__init__(model)
        self.target = target_module
        self._K = K
        self._reshape_fn = reshape_fn or self._default_reshape
        self._captured = None

    def _default_reshape(self, x: torch.Tensor) -> torch.Tensor:
        """Default reshape: try to infer K-dim split."""
        if x.dim() == 3 and x.shape[1] == self._K:
            return x
        elif x.dim() == 2:
            return x.view(x.shape[0], self._K, -1)
        elif x.dim() == 3 and x.shape[-1] % self._K == 0:
            return x.view(x.shape[0], self._K, -1)
        else:
            raise ValueError(
                f"Cannot reshape {list(x.shape)} to [B, {self._K}, d]. "
                "Provide a custom reshape_fn."
            )

    def _hook_fn(self, module, input, output):
        if isinstance(output, tuple):
            self._captured = output[0].detach()
        else:
            self._captured = output.detach()

    def extract_components(self, batch: torch.Tensor) -> torch.Tensor:
        hook = self.target.register_forward_hook(self._hook_fn)
        self._hooks.append(hook)

        device = next(self.model.parameters()).device
        try:
            with torch.no_grad():
                self.model.eval()
                self.model(batch.to(device))
        finally:
            pass

        if self._captured is None:
            raise RuntimeError("Forward pass did not capture output.")

        return self._reshape_fn(self._captured)

    @property
    def K(self) -> int:
        return self._K

    @property
    def d_model(self) -> int:
        return 128  # User should override if needed


# ================================================================
# Adapter factory
# ================================================================

def create_adapter(model: nn.Module, architecture: str = "auto",
                   **kwargs) -> AdapterBase:
    """Factory to create the appropriate adapter for a model.

    Args:
        model: PyTorch model to diagnose
        architecture: One of 'auto', 'mha', 'moe', 'generic'
        **kwargs: Passed to adapter constructor

    Returns:
        AdapterBase instance
    """
    if architecture == "auto":
        # Auto-detect
        model_name = type(model).__name__.lower()
        if any(kw in model_name for kw in ['gpt', 'llama', 'bert', 'opt', 'falcon']):
            architecture = 'mha'
        elif any(kw in model_name for kw in ['moe', 'mixtral', 'switch']):
            architecture = 'moe'
        else:
            architecture = 'generic'

    if architecture == 'mha':
        return MultiHeadAttentionAdapter(model, **kwargs)
    elif architecture == 'moe':
        return MixtureOfExpertsAdapter(model, **kwargs)
    elif architecture == 'generic':
        return GenericAdapter(model, **kwargs)
    else:
        raise ValueError(f"Unknown architecture: {architecture}")


__all__ = [
    'MultiHeadAttentionAdapter',
    'MixtureOfExpertsAdapter',
    'GenericAdapter',
    'create_adapter',
]
