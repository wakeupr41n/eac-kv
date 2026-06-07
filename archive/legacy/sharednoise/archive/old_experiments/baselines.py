"""Baseline models for MPLR experiments.

Baselines:
    - Huginn: Single-state recurrent transformer (replicates Huginn-3.5B at smaller scale)
    - Huginn-Ensemble: K independent Huginn models, output averaged
    - Standard CoT: Explicit chain-of-thought with few-shot prompting
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from .model import TransformerBlock, RMSNorm


class HuginnBaseline(nn.Module):
    """Single-state recurrent transformer (Huginn architecture).

    Matches MPLR's encoder and decoder but uses a SINGLE recurrent state
    instead of K particles. No CrossTalk. No QualityNet.

    This is the primary baseline for RQ1.
    """

    def __init__(self, config):
        super().__init__()
        self.config = config
        d = config.n_embd

        # Token embedding (same as MPLR)
        self.wte = nn.Embedding(config.vocab_size, d)

        # Encoder (Prelude) — identical to MPLR
        self.prelude = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.n_layer_prelude)
        ])

        # Core recurrent block — same architecture as MPLR's ParticleUpdate
        # but applied to a SINGLE state instead of K particles
        self.core_block = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.n_layer_core)
        ])

        # Decoder (Coda) — identical to MPLR
        self.coda = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.n_layer_coda)
        ])

        self.ln_f = RMSNorm(d)
        self.lm_head = nn.Linear(d, config.vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight

        self.step = 0

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        num_steps: Optional[int] = None,
    ) -> dict:
        B, S = input_ids.shape
        d = self.config.n_embd
        T = num_steps if num_steps is not None else self.config.mean_recurrence

        causal_mask = torch.triu(
            torch.full((S, S), float('-inf'), device=input_ids.device), diagonal=1
        )

        # Encode
        e = self.wte(input_ids)
        for block in self.prelude:
            e = block(e, causal_mask)

        # Initialize SINGLE hidden state with noise (Huginn-style)
        x = e + torch.randn_like(e) * self.config.init_noise_std

        # Recurrent iteration (single state, no cross-talk)
        for t in range(T):
            for block in self.core_block:
                x = block(x, causal_mask)

        # Decode
        for block in self.coda:
            x = block(x, causal_mask)
        x = self.ln_f(x)

        if labels is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(
                logits.view(-1, logits.shape[-1]),
                labels.view(-1),
                ignore_index=-100,
            )
            return {'loss': loss, 'logits': logits, 'metrics': {}}
        else:
            return {'loss': None, 'logits': self.lm_head(x), 'metrics': {}}

    def count_parameters(self) -> dict:
        def count(module):
            return sum(p.numel() for p in module.parameters() if p.requires_grad)
        return {
            'total': count(self),
            'encoder': sum(count(b) for b in self.prelude) + count(self.wte),
            'core_block': sum(count(b) for b in self.core_block),
            'decoder': sum(count(b) for b in self.coda) + count(self.ln_f),
            'lm_head': count(self.lm_head),
        }

    def configure_optimizers(self):
        decay_params, no_decay_params = [], []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if 'norm' in name or 'bias' in name or 'ln_f' in name:
                no_decay_params.append(param)
            else:
                decay_params.append(param)
        return torch.optim.AdamW([
            {'params': decay_params, 'weight_decay': self.config.weight_decay},
            {'params': no_decay_params, 'weight_decay': 0.0},
        ], lr=self.config.learning_rate, betas=(self.config.beta1, self.config.beta2))


class HuginnEnsemble(nn.Module):
    """K independent Huginn models, outputs averaged.

    This tests: does simply running K independent models and averaging
    their outputs match MPLR's cross-particle interaction?

    If MPLR > Ensemble, CrossTalk provides value beyond mere ensembling.
    If MPLR ≈ Ensemble, CrossTalk adds nothing (particles are just an ensemble).
    """

    def __init__(self, config):
        super().__init__()
        self.K = config.num_particles
        self.models = nn.ModuleList([
            HuginnBaseline(config) for _ in range(self.K)
        ])

    def forward(self, input_ids, labels=None, num_steps=None):
        outputs = []
        for model in self.models:
            out = model(input_ids, labels=None, num_steps=num_steps)
            outputs.append(out['logits'])

        # Average logits
        avg_logits = torch.stack(outputs).mean(dim=0)

        if labels is not None:
            loss = F.cross_entropy(
                avg_logits.view(-1, avg_logits.shape[-1]),
                labels.view(-1),
                ignore_index=-100,
            )
            return {'loss': loss, 'logits': avg_logits, 'metrics': {}}
        return {'loss': None, 'logits': avg_logits, 'metrics': {}}

    def count_parameters(self) -> dict:
        total = sum(sum(p.numel() for p in m.parameters() if p.requires_grad)
                     for m in self.models)
        return {'total': total, 'per_model': total / self.K}

    def configure_optimizers(self):
        all_params = []
        for model in self.models:
            all_params.extend(model.configure_optimizers().param_groups)
        return torch.optim.AdamW(all_params,
            lr=self.models[0].config.learning_rate,
            betas=(self.models[0].config.beta1, self.models[0].config.beta2))
