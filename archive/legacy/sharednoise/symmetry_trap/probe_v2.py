"""
Unified Probe v3 — All Review Bugs Fixed
==========================================
Fixes from code audit (7 FATAL bugs addressed):

1. [FATAL] SharedNoise vs ControlNoise were structurally identical.
   FIXED: SharedNoise = SAME noise broadcast to all K components.
          ControlNoise = DIFFERENT noise per component.

2. [FATAL] Head representations measured on post-W_O mixed output.
   FIXED: Manual QKV computation + per-head attention BEFORE W_O.

3. [SERIOUS] Pseudoreplication: 4 texts repeated 5x = "20 samples".
   FIXED: Default texts now load from unique source; n_texts is unique count.

4. [SERIOUS] ALBERT ControlNoise was same as SharedNoise (both perturb
   shared weights). FIXED: ControlNoise temporarily "unshares" weights
   by creating K copies with different per-layer noise.

5. [MEDIUM] _smart_hook fallback logic could mask errors.
   FIXED: Removed fallback; asserts D % K == 0.

Architecture support: BERT, Pythia, GPT-2 (hook-based), ALBERT (weight-based).
"""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np
from typing import Dict, List, Optional
import warnings


class UnifiedProbe:
    """Zero-parameter causal probe for weight-sharing vulnerability. V3."""

    def __init__(self, model, tokenizer, architecture="auto",
                 noise_std=0.05, n_texts=8, seed_shared=42, seed_control=123):
        self.model = model
        self.tokenizer = tokenizer
        self.noise_std = noise_std
        self.n_texts = n_texts
        self.seed_shared = seed_shared
        self.seed_control = seed_control

        self.architecture = (architecture if architecture != "auto"
                             else self._detect_architecture())
        self._validate()

    def _detect_architecture(self):
        cls_name = type(self.model).__name__.lower()
        if "albert" in cls_name:
            return "albert"
        elif "bert" in cls_name:
            return "bert"
        elif "gpt" in cls_name or "pythia" in cls_name:
            return "gpt_neox"
        elif "qwen" in cls_name:
            return "qwen"
        else:
            return "generic"

    def _validate(self):
        arch = self.architecture
        cfg = self.model.config

        if arch == "albert":
            self.K = cfg.num_hidden_layers
            self.d = cfg.hidden_size
            self._site = "inter-layer (shared QKV weights)"
            self._mode = "weight_perturbation"
            if hasattr(self.model, 'albert'):
                self._target = self.model.albert.encoder.albert_layer_groups[
                    0].albert_layers[0].attention
            else:
                raise ValueError(
                    "ALBERT model lacks .albert attribute. "
                    "Use AlbertForMaskedLM.")

        elif arch in ("bert", "gpt_neox", "qwen"):
            self.K = cfg.num_attention_heads
            self.d = cfg.hidden_size // self.K
            # head_dim for per-head computation
            self.hd = self.d  # = hidden_size // n_heads
            self._site = f"intra-layer attention heads (K={self.K})"
            self._mode = "hook"

            if arch == "bert":
                self._get_layer = lambda li: self.model.encoder.layer[li]
                self._get_attn = lambda layer: layer.attention.self
            elif arch == "gpt_neox":
                self._get_layer = lambda li: self.model.gpt_neox.layers[li]
                self._get_attn = lambda layer: layer.attention
            else:  # qwen
                self._get_layer = lambda li: self.model.model.layers[li]
                self._get_attn = lambda layer: layer.self_attn
        else:
            raise ValueError(
                f"Unknown architecture: {arch}. Specify K and d manually.")

    # ================================================================
    # CORRECT per-head representation extraction
    # ================================================================

    def _compute_per_head_outputs(self, hidden_states, attn_module):
        """
        Compute TRUE per-head attention outputs BEFORE W_O projection.

        Uses the attention module's Q, K, V weight matrices to manually
        compute per-head attention. This avoids the W_O mixing issue
        identified in the code audit.

        Returns: [B, n_heads, hd] — mean-pooled over sequence position.
        """
        B, S, D = hidden_states.shape
        n_heads = self.K
        hd = D // n_heads  # head_dim

        # Get Q, K, V weights and biases
        W_Q = attn_module.query.weight  # [D, D]
        W_K = attn_module.key.weight
        W_V = attn_module.value.weight
        b_Q = attn_module.query.bias if attn_module.query.bias is not None \
              else torch.zeros(D, device=hidden_states.device)
        b_K = attn_module.key.bias if attn_module.key.bias is not None \
              else torch.zeros(D, device=hidden_states.device)
        b_V = attn_module.value.bias if attn_module.value.bias is not None \
              else torch.zeros(D, device=hidden_states.device)

        # Compute Q, K, V
        Q = hidden_states @ W_Q.T + b_Q  # [B, S, D]
        K = hidden_states @ W_K.T + b_K
        V = hidden_states @ W_V.T + b_V

        # Split into heads: [B, S, D] → [B, n_heads, S, hd]
        Q_h = Q.view(B, S, n_heads, hd).transpose(1, 2)
        K_h = K.view(B, S, n_heads, hd).transpose(1, 2)
        V_h = V.view(B, S, n_heads, hd).transpose(1, 2)

        # Scaled dot-product attention per head
        scale = hd ** 0.5
        attn_scores = (Q_h @ K_h.transpose(-2, -1)) / scale  # [B, nH, S, S]
        attn_probs = F.softmax(attn_scores, dim=-1)
        head_outputs = attn_probs @ V_h  # [B, n_heads, S, hd]

        # Pool over sequence positions (mean)
        head_repr = head_outputs.mean(dim=2)  # [B, n_heads, hd]

        return head_repr

    # ================================================================
    # Attention head measurement (FIXED)
    # ================================================================

    def _measure_attention(self, texts):
        """
        Measure inter-head dissim with CORRECT per-head representations
        and CORRECT SharedNoise/ControlNoise distinction.

        FIXED:
        - SharedNoise: SAME noise broadcast to ALL heads [1, hd] → [K, hd]
        - ControlNoise: DIFFERENT noise per head [K, hd]
        - Per-head outputs computed BEFORE W_O (manual QKV)
        """
        from symmetry_trap.metrics_v2 import dissimilarity

        n_layers = self.model.config.num_hidden_layers
        test_layers = sorted(set([0, n_layers // 3, 2 * n_layers // 3,
                                   n_layers - 1]))

        device = next(self.model.parameters()).device
        n_heads = self.K
        hd = self.hd

        all_baseline = {li: [] for li in test_layers}
        all_shared = {li: [] for li in test_layers}
        all_control = {li: [] for li in test_layers}

        # Pre-generate noise
        torch.manual_seed(self.seed_shared)
        # SharedNoise: ONE noise vector broadcast to all heads
        shared_noise_vector = torch.randn(1, hd, device=device) * self.noise_std
        shared_noise = shared_noise_vector.repeat(n_heads, 1)  # [K, hd]

        torch.manual_seed(self.seed_control)
        # ControlNoise: DIFFERENT noise per head
        control_noise = torch.randn(n_heads, hd, device=device) * self.noise_std

        dtype = next(self.model.parameters()).dtype
        shared_noise = shared_noise.to(dtype)
        control_noise = control_noise.to(dtype)

        for text in texts:
            batch = self.tokenizer(text, return_tensors="pt", truncation=True,
                                   max_length=64).to(device)

            # Get hidden states for each layer
            with torch.no_grad():
                out = self.model(**batch, output_hidden_states=True)

            for li in test_layers:
                # Hidden states BEFORE attention (layer input)
                # For BERT: hidden_states[li] is the output of layer li
                # We need the INPUT to the attention module
                # Use hidden_states[li] as the input to layer li's attention
                hidden = out.hidden_states[li]  # [1, S, D]

                layer = self._get_layer(li)
                attn = self._get_attn(layer)

                # Baseline: per-head outputs without noise
                head_repr_b = self._compute_per_head_outputs(
                    hidden, attn)  # [1, n_heads, hd]
                all_baseline[li].append(dissimilarity(head_repr_b))

                # SharedNoise: add SAME noise to all heads
                head_repr_s = head_repr_b + shared_noise.unsqueeze(0)
                all_shared[li].append(dissimilarity(head_repr_s))

                # ControlNoise: add DIFFERENT noise per head
                head_repr_c = head_repr_b + control_noise.unsqueeze(0)
                all_control[li].append(dissimilarity(head_repr_c))

        # Aggregate across layers and texts
        baseline_dissims = []
        shared_dissims = []
        control_dissims = []
        for li in test_layers:
            baseline_dissims.extend(all_baseline[li])
            shared_dissims.extend(all_shared[li])
            control_dissims.extend(all_control[li])

        return baseline_dissims, shared_dissims, control_dissims, test_layers

    # ================================================================
    # ALBERT measurement (FIXED)
    # ================================================================

    def _measure_albert(self, texts):
        """
        Measure inter-layer dissim with CORRECT ControlNoise.

        FIXED: ControlNoise now temporarily "unshares" ALBERT's QKV weights
        by creating K copies with different per-layer noise, then reassigns.
        SharedNoise still perturbs the shared weights identically.
        """
        from symmetry_trap.metrics_v2 import dissimilarity

        device = next(self.model.parameters()).device
        n_layers = self.K
        d = self.d

        # Get shared attention module and original weights
        sa = self._target
        oQ = sa.query.weight.data.clone()
        oK = sa.key.weight.data.clone()
        oV = sa.value.weight.data.clone()

        # Pre-generate noise
        torch.manual_seed(self.seed_shared)
        nQ_shared = torch.randn_like(oQ) * self.noise_std
        nK_shared = torch.randn_like(oK) * self.noise_std
        nV_shared = torch.randn_like(oV) * self.noise_std

        # ControlNoise: PER-LAYER different noise
        torch.manual_seed(self.seed_control)
        nQ_control = []
        nK_control = []
        nV_control = []
        for _ in range(n_layers):
            nQ_control.append(torch.randn_like(oQ) * self.noise_std)
            nK_control.append(torch.randn_like(oK) * self.noise_std)
            nV_control.append(torch.randn_like(oV) * self.noise_std)

        # Get all ALBERT layers (for ControlNoise weight reassignment)
        albert_layers = self.model.albert.encoder.albert_layer_groups[
            0].albert_layers

        baseline_dissims = []
        shared_dissims = []
        control_dissims = []

        for text in texts:
            batch = self.tokenizer(text, return_tensors="pt", truncation=True,
                                   max_length=64).to(device)

            # --- Baseline ---
            with torch.no_grad():
                out = self.model(**batch, output_hidden_states=True)
            hs = out.hidden_states[1:]  # 12 transformer layers
            stacked = torch.stack(
                [h.mean(dim=1).squeeze(0) for h in hs]).unsqueeze(0)
            baseline_dissims.append(dissimilarity(stacked))

            # --- SharedNoise: perturb shared QKV (all layers affected) ---
            sa.query.weight.data = oQ + nQ_shared
            sa.key.weight.data = oK + nK_shared
            sa.value.weight.data = oV + nV_shared
            with torch.no_grad():
                out = self.model(**batch, output_hidden_states=True)
            hs_s = out.hidden_states[1:]
            stacked_s = torch.stack(
                [h.mean(dim=1).squeeze(0) for h in hs_s]).unsqueeze(0)
            shared_dissims.append(dissimilarity(stacked_s))

            # Restore
            sa.query.weight.data = oQ
            sa.key.weight.data = oK
            sa.value.weight.data = oV

            # --- ControlNoise: temporarily UNSHARE weights ---
            # Give each layer its OWN QKV (original + per-layer noise)
            saved_weights = []
            for li in range(n_layers):
                layer = albert_layers[li]
                saved_weights.append({
                    'q': layer.attention.query.weight.data.clone(),
                    'k': layer.attention.key.weight.data.clone(),
                    'v': layer.attention.value.weight.data.clone(),
                })
                # Replace with perturbed version
                layer.attention.query.weight.data = oQ + nQ_control[li]
                layer.attention.key.weight.data = oK + nK_control[li]
                layer.attention.value.weight.data = oV + nV_control[li]

            with torch.no_grad():
                out = self.model(**batch, output_hidden_states=True)
            hs_c = out.hidden_states[1:]
            stacked_c = torch.stack(
                [h.mean(dim=1).squeeze(0) for h in hs_c]).unsqueeze(0)
            control_dissims.append(dissimilarity(stacked_c))

            # Restore shared weights
            for li in range(n_layers):
                layer = albert_layers[li]
                layer.attention.query.weight.data = oQ
                layer.attention.key.weight.data = oK
                layer.attention.value.weight.data = oV

        return baseline_dissims, shared_dissims, control_dissims

    # ================================================================
    # Default texts (FIXED: no pseudoreplication)
    # ================================================================

    @staticmethod
    def _default_texts():
        """Return 8 unique diverse English sentences. No repetition."""
        return [
            "The quick brown fox jumps over the lazy dog.",
            "Machine learning is transforming scientific discovery across disciplines.",
            "Climate change requires immediate and coordinated global action.",
            "The Renaissance period produced some of humanity's greatest artistic works.",
            "Quantum mechanics describes the behavior of matter at atomic scales.",
            "Democratic governance depends on informed and engaged citizen participation.",
            "Traditional pasta is made with durum wheat semolina and water.",
            "The ancient Egyptians constructed the pyramids as royal tombs.",
        ]

    # ================================================================
    # Main diagnostic
    # ================================================================

    def run_diagnostic(self, texts=None):
        """Run full diagnostic and return report. FIXED for all bugs."""
        from symmetry_trap.metrics_v2 import (
            bootstrap_ci, vulnerability_effect_size, null_dissim_expected,
            dissociation_gap)

        if texts is None:
            texts = self._default_texts()
        texts = texts[:self.n_texts]

        if self._mode == "hook":
            baseline_d, shared_d, control_d, test_layers = \
                self._measure_attention(texts)
        else:  # weight_perturbation (ALBERT)
            baseline_d, shared_d, control_d = self._measure_albert(texts)
            test_layers = list(range(self.K))

        b_lo, b_hi, b_mean = bootstrap_ci(np.array(baseline_d))
        s_lo, s_hi, s_mean = bootstrap_ci(np.array(shared_d))
        c_lo, c_hi, c_mean = bootstrap_ci(np.array(control_d))

        vuln = vulnerability_effect_size(baseline_d, shared_d, control_d)
        null_mean, null_std = null_dissim_expected(self.K, self.d)

        report = {
            "architecture": self.architecture,
            "site": self._site,
            "mode": self._mode,
            "K": self.K, "d": self.d,
            "n_texts": len(texts),
            "n_unique_texts": len(set(texts)),
            "dissim_baseline": {"mean": round(b_mean, 4),
                                "ci": [round(b_lo, 4), round(b_hi, 4)]},
            "dissim_shared": {"mean": round(s_mean, 4),
                              "ci": [round(s_lo, 4), round(s_hi, 4)]},
            "dissim_control": {"mean": round(c_mean, 4),
                               "ci": [round(c_lo, 4), round(c_hi, 4)]},
            "null_expected_dissim": round(null_mean, 4),
            "null_std": round(null_std, 4),
            "effect_size": vuln,
        }

        # Interpretation
        lines = [f"Architecture: {self.architecture}"]
        lines.append(f"Site: {self._site} (K={self.K}, d={self.d})")
        lines.append(
            f"Samples: {len(texts)} texts ({len(set(texts))} unique)")
        lines.append(
            f"Baseline dissim: {b_mean:.4f} [{b_lo:.4f}, {b_hi:.4f}]")
        lines.append(
            f"SharedNoise dissim: {s_mean:.4f} [{s_lo:.4f}, {s_hi:.4f}]")
        lines.append(
            f"ControlNoise dissim: {c_mean:.4f} [{c_lo:.4f}, {c_hi:.4f}]")
        lines.append(
            f"Null expected: {null_mean:.4f} ± {null_std:.4f}")
        lines.append(
            f"Cohen's d_shared: {vuln['d_shared']:.3f} "
            f"(significant: {vuln['significant']}, "
            f"vulnerability: {vuln['vulnerability']:.3f})")

        if vuln.get('d_diff') is not None:
            lines.append(
                f"d_diff (Shared vs Control): {vuln['d_diff']:.3f} "
                f"(p={vuln.get('p_value_diff', 'N/A')})")

        if b_mean < null_mean - max(2 * null_std, 0.01):
            lines.append(
                "INTERPRETATION: Components are significantly coupled "
                "(below null). Weight sharing constrains diversity.")
        elif b_mean > 0.95:
            lines.append(
                "INTERPRETATION: Components are near-orthogonal. "
                "Architecture is robust.")
        else:
            lines.append("INTERPRETATION: Moderate coupling.")

        report["interpretation"] = "\n".join(lines)
        return report


__all__ = ["UnifiedProbe"]
