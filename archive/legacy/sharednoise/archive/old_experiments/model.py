"""Multi-Particle Latent Reasoning (MPLR) model.

Core architecture:
1. Encoder (Prelude): processes input tokens -> shared context e
2. K parallel particles initialized with noise
3. For each iteration:
   a. ParticleUpdate: each particle independently evolves via shared-weight block
   b. CrossTalk: particles exchange information via cross-particle attention
4. QualityNet scores each particle's final state
5. Weighted aggregation -> Decoder (Coda) -> output logits
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from .cross_talk import CrossTalk
from .quality_net import QualityNet, aggregate_particles
from .diversity import log_det_diversity, pairwise_cosine_similarity
from .config import MPLRConfig


# ---------------------------------------------------------------------------
# Transformer building blocks (adapted from Huginn, simplified for 150M scale)
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class CausalSelfAttention(nn.Module):
    def __init__(self, config: MPLRConfig):
        super().__init__()
        self.n_head = config.num_attention_heads
        self.n_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.n_rep = self.n_head // self.n_kv_heads

        total_qkv_dim = (self.n_head + 2 * self.n_kv_heads) * self.head_dim
        self.Wqkv = nn.Linear(config.n_embd, total_qkv_dim, bias=config.bias)
        self.proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)

    def forward(
        self, x: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        B, S, E = x.shape

        qkv = self.Wqkv(x)
        q_chunk = self.n_head * self.head_dim
        kv_chunk = self.n_kv_heads * self.head_dim
        q, k, v = qkv.split([q_chunk, kv_chunk, kv_chunk], dim=-1)

        q = q.view(B, S, self.n_head, self.head_dim)
        k = k.view(B, S, self.n_kv_heads, self.head_dim)
        v = v.view(B, S, self.n_kv_heads, self.head_dim)

        # Repeat KV heads for GQA
        if self.n_rep > 1:
            k = k.unsqueeze(3).expand(B, S, self.n_kv_heads, self.n_rep, self.head_dim)
            k = k.reshape(B, S, self.n_head, self.head_dim)
            v = v.unsqueeze(3).expand(B, S, self.n_kv_heads, self.n_rep, self.head_dim)
            v = v.reshape(B, S, self.n_head, self.head_dim)

        # SDPA attention
        q = q.transpose(1, 2)  # [B, H, S, hd]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0)
        y = y.transpose(1, 2).reshape(B, S, E)
        return self.proj(y)


class TransformerBlock(nn.Module):
    """Standard Pre-Norm Transformer block (Huginn-compatible)."""
    def __init__(self, config: MPLRConfig):
        super().__init__()
        self.norm_1 = RMSNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.norm_2 = RMSNorm(config.n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(config.n_embd, config.intermediate_size, bias=config.bias),
            nn.GELU(),
            nn.Linear(config.intermediate_size, config.n_embd, bias=config.bias),
        )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + self.attn(self.norm_1(x), mask)
        x = x + self.mlp(self.norm_2(x))
        return x


# ---------------------------------------------------------------------------
# MPLR Model
# ---------------------------------------------------------------------------

class MPLR(nn.Module):
    """Multi-Particle Latent Reasoning model.

    Args:
        config: MPLR configuration
    """

    def __init__(self, config: MPLRConfig):
        super().__init__()
        self.config = config
        K = config.num_particles
        d = config.n_embd

        # Token embedding
        self.wte = nn.Embedding(config.vocab_size, d)

        # Encoder (Prelude): process input -> context
        self.prelude = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.n_layer_prelude)
        ])

        # ParticleUpdate: shared-weight block applied to each particle
        self.particle_update = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.n_layer_core)
        ])

        # CrossTalk: cross-particle attention
        self.cross_talk = CrossTalk(
            dim=d,
            num_heads=config.cross_talk_heads,
            bias=config.bias,
        )

        # Decoder (Coda): transforms aggregated state -> output
        self.coda = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.n_layer_coda)
        ])

        # Final norm
        self.ln_f = RMSNorm(d)

        # Quality network
        self.quality_net = QualityNet(dim=d, hidden_dim=config.quality_net_hidden)

        # LM head
        self.lm_head = nn.Linear(d, config.vocab_size, bias=False)

        # tie embeddings
        self.lm_head.weight = self.wte.weight

        # Step counter
        self.step = 0

    def forward(
        self,
        input_ids: torch.Tensor,  # [B, S]
        labels: Optional[torch.Tensor] = None,  # [B, S]
        num_steps: Optional[int] = None,
    ) -> dict:
        """Forward pass.

        Args:
            input_ids: [batch, seq_len] token ids
            labels: [batch, seq_len] target token ids (shifted)
            num_steps: number of recurrent iterations (None = config default)

        Returns:
            dict with 'loss', 'logits', 'metrics'
        """
        B, S = input_ids.shape
        K = self.config.num_particles
        d = self.config.n_embd
        T = num_steps if num_steps is not None else self.config.mean_recurrence

        # Create causal mask for sequence dimension
        causal_mask = torch.triu(
            torch.full((S, S), float('-inf'), device=input_ids.device),
            diagonal=1,
        )

        # 1. Encode: token embeddings -> encoder context
        e = self.wte(input_ids)  # [B, S, d]
        for block in self.prelude:
            e = block(e, causal_mask)

        # 2. Initialize K particles with noise
        # Each particle = context + per-particle noise
        noise = torch.randn(B, K, S, d, device=e.device, dtype=e.dtype)
        noise = noise * self.config.init_noise_std
        particles = e.unsqueeze(1) + noise  # [B, K, S, d]

        # 3. Recurrent iteration
        particle_history = []  # track for diversity analysis
        for t in range(T):
            # (a) ParticleUpdate: each particle independently
            # Reshape: [B, K, S, d] -> [B*K, S, d] for batch parallelism
            h_flat = particles.reshape(B * K, S, d)
            for block in self.particle_update:
                h_flat = block(h_flat, causal_mask)
            particles = h_flat.reshape(B, K, S, d)

            # (b) CrossTalk: particles exchange information
            particles = self.cross_talk(particles)

            # Track final states for diversity metric
            if t == T - 1:
                particle_history.append(particles.detach())

        # 4. Quality scoring + aggregation
        quality_scores = self.quality_net(particles)  # [B, K]
        h_aggregated = aggregate_particles(particles, quality_scores)  # [B, S, d]

        # 5. Decoder (Coda)
        for block in self.coda:
            h_aggregated = block(h_aggregated, causal_mask)
        h_aggregated = self.ln_f(h_aggregated)

        # 6. Compute loss
        if labels is not None:
            logits = self.lm_head(h_aggregated)  # [B, S, V]
            loss = F.cross_entropy(
                logits.view(-1, logits.shape[-1]),
                labels.view(-1),
                ignore_index=-100,
            )

            # Diversity regularization
            # Pool particles over sequence for diversity computation
            h_pooled = particles.mean(dim=2)  # [B, K, d]
            div_loss = log_det_diversity(h_pooled)
            total_loss = loss + self.config.lambda_div * div_loss

            # Diagnostic metrics
            with torch.no_grad():
                cos_sim = pairwise_cosine_similarity(h_pooled)
                quality_entropy = -(
                    F.softmax(quality_scores, dim=-1) *
                    F.log_softmax(quality_scores, dim=-1)
                ).sum(dim=-1).mean()

            return {
                'loss': total_loss,
                'logits': logits,
                'metrics': {
                    'loss_ntp': loss.item(),
                    'loss_div': div_loss.item(),
                    'particle_cos_sim': cos_sim.item(),
                    'quality_entropy': quality_entropy.item(),
                }
            }
        else:
            logits = self.lm_head(h_aggregated)
            return {'loss': None, 'logits': logits, 'metrics': {}}

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 256,
        num_steps: int = 16,
        temperature: float = 0.8,
    ) -> torch.Tensor:
        """Autoregressive generation with MPLR reasoning before each token."""
        self.eval()
        B = input_ids.shape[0]

        for _ in range(max_new_tokens):
            # Run MPLR on current context
            out = self.forward(input_ids[:, -self.config.block_size:], num_steps=num_steps)
            logits = out['logits'][:, -1, :] / temperature

            # Sample next token
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)  # [B, 1]
            input_ids = torch.cat([input_ids, next_token], dim=1)

            # Stop if all sequences generated EOS
            if (next_token == 0).all():  # assuming 0 is EOS
                break

        return input_ids

    def reset_parameters(self):
        nn.init.normal_(self.wte.weight, mean=0.0, std=0.02)
        for block in self.prelude:
            self._init_block(block)
        for block in self.particle_update:
            self._init_block(block)
        for block in self.coda:
            self._init_block(block)
        self.cross_talk.reset_parameters()
        self.quality_net.reset_parameters()

    def _init_block(self, block: TransformerBlock):
        for module in block.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def configure_optimizers(self):
        """Return optimizer. Learning rate is in config."""
        # Separate param groups: no weight decay for norms and biases
        decay_params = []
        no_decay_params = []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if 'norm' in name or 'bias' in name or 'ln_f' in name:
                no_decay_params.append(param)
            else:
                decay_params.append(param)

        optimizer = torch.optim.AdamW([
            {'params': decay_params, 'weight_decay': self.config.weight_decay},
            {'params': no_decay_params, 'weight_decay': 0.0},
        ], lr=self.config.learning_rate, betas=(self.config.beta1, self.config.beta2))

        return optimizer

    def count_parameters(self) -> dict:
        """Count parameters by component."""
        def count(module):
            return sum(p.numel() for p in module.parameters() if p.requires_grad)

        return {
            'total': count(self),
            'encoder': sum(count(b) for b in self.prelude) + count(self.wte),
            'particle_update': sum(count(b) for b in self.particle_update),
            'cross_talk': count(self.cross_talk),
            'quality_net': count(self.quality_net),
            'decoder': sum(count(b) for b in self.coda) + count(self.ln_f),
            'lm_head': count(self.lm_head),
        }
