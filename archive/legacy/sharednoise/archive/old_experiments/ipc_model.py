"""IPC: Interdependent Particle Communication model.
v9 — sequential bottleneck communication between latent reasoning particles.
"""
import torch, torch.nn as nn, torch.nn.functional as F, math
from typing import Optional


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.w = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w


class Attention(nn.Module):
    """Multi-head attention with GQA support (via repeat_interleave)."""

    def __init__(self, d, n_head, n_kv_head):
        super().__init__()
        self.nh, self.nk, self.hd = n_head, n_kv_head, d // n_head
        self.nrep = n_head // n_kv_head
        total = (n_head + 2 * n_kv_head) * self.hd
        self.Wqkv = nn.Linear(d, total, bias=False)
        self.proj = nn.Linear(d, d, bias=False)

    def forward(self, x, mask=None):
        B, S, E = x.shape
        qkv = self.Wqkv(x)
        q_chunk = self.nh * self.hd
        k_chunk = self.nk * self.hd
        q = qkv[:, :, :q_chunk]
        k = qkv[:, :, q_chunk:q_chunk + k_chunk]
        v = qkv[:, :, q_chunk + k_chunk:]

        q = q.view(B, S, self.nh, self.hd)
        k = k.view(B, S, self.nk, self.hd)
        v = v.view(B, S, self.nk, self.hd)

        # GQA: repeat KV heads
        if self.nrep > 1:
            k = k.repeat_interleave(self.nrep, dim=2)
            v = v.repeat_interleave(self.nrep, dim=2)

        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        y = y.transpose(1, 2).reshape(B, S, E)
        return self.proj(y)


class Block(nn.Module):
    """Pre-norm Transformer block."""

    def __init__(self, d, n_head, n_kv, inter):
        super().__init__()
        self.n1 = RMSNorm(d)
        self.attn = Attention(d, n_head, n_kv)
        self.n2 = RMSNorm(d)
        self.mlp = nn.Sequential(
            nn.Linear(d, inter, bias=False),
            nn.GELU(),
            nn.Linear(inter, d, bias=False),
        )

    def forward(self, x, mask=None):
        x = x + self.attn(self.n1(x), mask)
        x = x + self.mlp(self.n2(x))
        return x


class IPC(nn.Module):
    """Interdependent Particle Communication model.

    K particles, each receives a compressed bottleneck vector from the
    previous particle. The bottleneck forces emergent functional
    specialization — each particle must extract what the next needs.

    Args:
        d: hidden dimension
        n_head, n_kv: attention heads
        inter: FFN intermediate size
        n_pre, n_core, n_coda: number of layers in each section
        K: number of particles
        bottleneck_dim: compressed communication dimension (m)
        vocab: vocabulary size
        max_steps: total recurrent steps (divided across K particles)
    """

    def __init__(
        self,
        d=768,
        n_head=12,
        n_kv=4,
        inter=2048,
        n_pre=2,
        n_core=4,
        n_coda=2,
        K=3,
        bottleneck_dim=64,
        vocab=1000,
        block_size=256,
        max_steps=12,
    ):
        super().__init__()
        self.d, self.K, self.bn_dim, self.max_steps = d, K, bottleneck_dim, max_steps

        self.wte = nn.Embedding(vocab, d)
        self.prelude = nn.ModuleList([Block(d, n_head, n_kv, inter) for _ in range(n_pre)])
        self.particle_update = nn.ModuleList([Block(d, n_head, n_kv, inter) for _ in range(n_core)])
        self.coda = nn.ModuleList([Block(d, n_head, n_kv, inter) for _ in range(n_coda)])
        self.ln_f = RMSNorm(d)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        self.lm_head.weight = self.wte.weight

        # Bottleneck: Compress d → bn_dim, Expand bn_dim → d
        self.compress = nn.Sequential(
            nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, bottleneck_dim)
        )
        self.expand = nn.Sequential(
            nn.Linear(bottleneck_dim, d // 2), nn.GELU(), nn.Linear(d // 2, d)
        )

        self.noise_std = 0.02

    def forward(self, input_ids, labels=None, num_steps=None):
        B, S = input_ids.shape
        K, d, T = self.K, self.d, (num_steps or self.max_steps)

        # Encode
        e = self.wte(input_ids)
        mask = torch.triu(
            torch.full((S, S), float('-inf'), device=input_ids.device, dtype=e.dtype), diagonal=1
        )
        for blk in self.prelude:
            e = blk(e, mask)

        # K particles with bottleneck communication
        h = e + torch.randn_like(e) * self.noise_std
        for k in range(K):
            # Iterate
            for t in range(T // K):
                for blk in self.particle_update:
                    h = blk(h, mask)

            # Bottleneck: compress current state and pass to next particle
            if k < K - 1:
                h_pooled = h.mean(dim=1)  # [B, d]
                c = self.compress(h_pooled)  # [B, bn_dim]
                h = e + self.expand(c).unsqueeze(1).expand(-1, S, -1)
                h = h + torch.randn_like(h) * self.noise_std

        # Decode
        for blk in self.coda:
            h = blk(h, mask)
        h = self.ln_f(h)

        if labels is not None:
            logits = self.lm_head(h)
            loss = F.cross_entropy(
                logits.view(-1, logits.shape[-1]), labels.view(-1), ignore_index=-100
            )
            return {'loss': loss, 'logits': logits, 'metrics': {}}
        return {'loss': None, 'logits': self.lm_head(h), 'metrics': {}}

    def configure_optimizers(self):
        decay, no_decay = [], []
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            (no_decay if ('norm' in n or 'bias' in n or 'ln_f' in n) else decay).append(p)
        return torch.optim.AdamW(
            [{'params': decay, 'weight_decay': 0.1}, {'params': no_decay, 'weight_decay': 0.0}],
            lr=3e-4, betas=(0.9, 0.95),
        )

    def count_params(self):
        return sum(p.numel() for p in self.parameters())

    def count_params_detail(self):
        def c(m):
            return sum(p.numel() for p in m.parameters())
        return {
            'encoder': c(self.wte) + sum(c(b) for b in self.prelude),
            'particle_update': sum(c(b) for b in self.particle_update),
            'compress': c(self.compress),
            'expand': c(self.expand),
            'decoder': sum(c(b) for b in self.coda) + c(self.ln_f) + c(self.lm_head),
            'total': c(self),
        }
