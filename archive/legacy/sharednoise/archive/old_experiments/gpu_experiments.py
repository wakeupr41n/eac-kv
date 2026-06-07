"""
GPU Experiments: Multi-Particle Collapse in Real Transformers.

Requires: torch, transformers, datasets
Usage: python gpu_experiments.py --exp {b1,b2,b3} --k 4 --mode {ct,noct,bn}

B1: GPT-2-small + K-particle CrossTalk → measure collapse
B2: MoE expert utilization → predict collapse from our theory
B3: GSM8K downstream comparison: CT vs NoCT vs BN
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import math
import argparse

# ================================================================
# B1: GPT-2-small with Multi-Particle Residual Stream
# ================================================================

class ParticleCrossTalk(nn.Module):
    """Cross-particle attention: each particle attends to all K particles."""
    def __init__(self, d, num_heads=4, asymmetric=False, mask_type=None):
        super().__init__()
        self.d = d
        self.num_heads = num_heads
        self.head_dim = d // num_heads
        self.asymmetric = asymmetric
        self.mask_type = mask_type

        self.ln = nn.LayerNorm(d)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

    def _get_mask(self, K, device):
        """Build attention mask [K, K]."""
        if self.mask_type == "ring":
            mask = torch.zeros(K, K, device=device)
            for i in range(K):
                mask[i, i] = 1.0
                mask[i, (i+1) % K] = 1.0
        elif self.mask_type == "dag":
            mask = torch.tril(torch.ones(K, K, device=device))
        elif self.mask_type == "star":
            mask = torch.zeros(K, K, device=device)
            mask[:, 0] = 1.0
            mask[0, :] = 1.0
        elif self.mask_type == "none" or not self.asymmetric:
            mask = torch.ones(K, K, device=device)
        else:
            mask = torch.ones(K, K, device=device)
        return mask

    def forward(self, particles):
        """
        particles: [B, K, S, d]  (batch, n_particles, seq_len, dim)
        returns: [B, K, S, d]
        """
        B, K, S, d = particles.shape
        x = particles.reshape(B * K, S, d)  # [B*K, S, d]

        # LayerNorm
        x_norm = self.ln(x)

        # QKV projections
        q = self.q_proj(x_norm).view(B*K, S, self.num_heads, self.head_dim).transpose(0, 1)
        k = self.k_proj(x_norm).view(B*K, S, self.num_heads, self.head_dim).transpose(0, 1)
        v = self.v_proj(x_norm).view(B*K, S, self.num_heads, self.head_dim).transpose(0, 1)
        # q/k/v: [B*K, num_heads, S, head_dim] (after transpose: [num_heads, B*K, S, head_dim])

        # Cross-particle attention: treat K particles as part of the sequence
        # q/k/v: [num_heads, B*K, S, head_dim] → [num_heads, B, K*S, head_dim]
        nh = self.num_heads
        q = q.reshape(nh, B, K * S, self.head_dim)
        k = k.reshape(nh, B, K * S, self.head_dim)
        v = v.reshape(nh, B, K * S, self.head_dim)

        # Build cross-particle mask
        # For each token position s, particle i should attend to particle j at the same position
        # This means the mask is [K*S, K*S] with block structure
        base_mask = self._get_mask(K, particles.device)  # [K, K]
        # Expand to [K*S, K*S]
        full_mask = torch.zeros(K*S, K*S, device=particles.device)
        for s in range(S):
            full_mask[s*K:(s+1)*K, s*K:(s+1)*K] = base_mask
        # Set -inf for masked positions
        attn_mask = (1.0 - full_mask) * -1e9
        attn_mask = attn_mask.unsqueeze(0).unsqueeze(0)  # [1, 1, K*S, K*S]

        # Scaled dot-product attention
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask
        )  # [num_heads, B, K*S, head_dim]

        y = y.reshape(nh, B, K, S, self.head_dim)
        y = y.permute(1, 3, 2, 0, 4).reshape(B, S, K, d)  # [B, S, K, d]
        y = y.permute(0, 2, 1, 3)  # [B, K, S, d]

        # Output projection
        y = self.o_proj(y.reshape(B*K*S, d)).reshape(B, K, S, d)

        # Residual
        return particles + y


class MultiHeadSelfAttention(nn.Module):
    """Standard multi-head self-attention (causal)."""
    def __init__(self, d, num_heads=4):
        super().__init__()
        self.d = d
        self.num_heads = num_heads
        self.head_dim = d // num_heads
        self.qkv = nn.Linear(d, 3*d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, x):
        """
        x: [B, S, d]
        returns: [B, S, d]
        """
        B, S, d = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)

        causal_mask = torch.triu(
            torch.full((S, S), float('-inf'), device=x.device), diagonal=1
        )

        y = F.scaled_dot_product_attention(q, k, v, attn_mask=causal_mask)
        y = y.transpose(1, 2).reshape(B, S, d)
        return self.o_proj(y)


class GPT2Block(nn.Module):
    """GPT-2 transformer block."""
    def __init__(self, d=768, num_heads=12, ff_dim=3072):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = MultiHeadSelfAttention(d, num_heads)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(
            nn.Linear(d, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, d),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class MultiParticleGPT2(nn.Module):
    """
    GPT-2-small with K parallel particles.

    Each transformer block processes K particles independently,
    then CrossTalk (optional) enables cross-particle communication.
    """
    def __init__(self, K=4, n_layers=12, d=768, num_heads=12, vocab_size=50257,
                 ct_mode="full", ct_freq=1, bn_dim=0):
        super().__init__()
        self.K = K
        self.d = d
        self.ct_freq = ct_freq
        self.bn_dim = bn_dim

        # Embedding (shared)
        self.tok_emb = nn.Embedding(vocab_size, d)
        self.pos_emb = nn.Embedding(1024, d)

        # Transformer blocks (process each particle independently)
        self.blocks = nn.ModuleList([
            GPT2Block(d, num_heads) for _ in range(n_layers)
        ])

        # CrossTalk layers (after each block or at specified frequency)
        self.ct_layers = nn.ModuleList()
        for i in range(n_layers):
            if ct_mode in ("full", "ring", "dag", "star"):
                self.ct_layers.append(
                    ParticleCrossTalk(d, num_heads=4,
                                     asymmetric=(ct_mode != "full"),
                                     mask_type=ct_mode)
                )
            else:
                self.ct_layers.append(None)

        # Bottleneck compress/expand
        if bn_dim > 0 and bn_dim < d:
            self.bn_compress = nn.Sequential(
                nn.Linear(d, d//4, bias=False),
                nn.GELU(),
                nn.Linear(d//4, bn_dim, bias=False),
            )
            self.bn_expand = nn.Sequential(
                nn.Linear(bn_dim, d//4, bias=False),
                nn.GELU(),
                nn.Linear(d//4, d, bias=False),
            )
            self.has_bottleneck = True
        else:
            self.has_bottleneck = False

        # Final layer norm + LM head
        self.ln_f = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, vocab_size, bias=False)

        # Weight tying
        self.lm_head.weight = self.tok_emb.weight

    def forward(self, input_ids, return_particles=False):
        """
        input_ids: [B, S]
        returns: logits [B, S, V], optionally particles [B, K, S, d]
        """
        B, S = input_ids.shape
        K, d = self.K, self.d

        # Token + position embeddings
        pos = torch.arange(S, device=input_ids.device).unsqueeze(0)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)  # [B, S, d]

        # Initialize K particles from the same embedding
        particles = x.unsqueeze(1).expand(-1, K, -1, -1)  # [B, K, S, d]
        particles = particles + torch.randn_like(particles) * 0.02

        # Process through transformer blocks
        for layer_idx, block in enumerate(self.blocks):
            # Process each particle independently through the block
            p_flat = particles.reshape(B * K, S, d)  # [B*K, S, d]
            p_flat = block(p_flat)
            particles = p_flat.reshape(B, K, S, d)

            # CrossTalk at specified frequency
            if self.ct_layers[layer_idx] is not None:
                if layer_idx % max(1, len(self.blocks) // max(self.ct_freq, 1)) == 0:
                    particles = self.ct_layers[layer_idx](particles)

            # Bottleneck between particles (every few layers)
            if self.has_bottleneck and layer_idx > 0 and layer_idx % 4 == 0:
                # Compress mean particle, expand to seed all particles
                mean_p = particles.mean(dim=1)  # [B, S, d]
                bn_info = self.bn_expand(self.bn_compress(mean_p))  # [B, S, d]
                # Mix with current particles
                for k in range(K):
                    particles[:, k, :, :] = particles[:, k, :, :] + 0.1 * bn_info

        # Decode: mean particle → logits
        final = particles.mean(dim=1)  # [B, S, d]
        final = self.ln_f(final)
        logits = self.lm_head(final)  # [B, S, V]

        if return_particles:
            return logits, particles
        return logits

    def get_particle_dissimilarity(self, particles):
        """Compute average pairwise cosine dissimilarity."""
        B, K, S, d = particles.shape
        # Average over sequence positions
        p = particles.mean(dim=2)  # [B, K, d]
        p_norm = F.normalize(p, dim=-1)
        sim_matrix = torch.bmm(p_norm, p_norm.transpose(1, 2))  # [B, K, K]
        # Average pairwise similarity (off-diagonal)
        mask = 1 - torch.eye(K, device=p.device).unsqueeze(0)
        avg_sim = (sim_matrix * mask).sum(dim=(1, 2)) / (K * (K-1))
        return (1 - avg_sim).mean().item()


# ================================================================
# B2: MoE Expert Collapse Prediction
# ================================================================

class MoEBlock(nn.Module):
    """Mixture of Experts transformer block."""
    def __init__(self, d=768, num_experts=8, top_k=2, num_heads=12, ff_dim=3072):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k

        self.ln1 = nn.LayerNorm(d)
        self.attn = MultiHeadSelfAttention(d, num_heads)
        self.ln2 = nn.LayerNorm(d)

        # Router
        self.router = nn.Linear(d, num_experts, bias=False)

        # Experts (FFNs)
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d, ff_dim),
                nn.GELU(),
                nn.Linear(ff_dim, d),
            ) for _ in range(num_experts)
        ])

        # Cross-expert communication (CrossTalk analogy)
        self.expert_ct = ParticleCrossTalk(d, num_heads=4, asymmetric=False)

    def forward(self, x, use_expert_ct=False):
        """
        x: [B, S, d]
        returns: [B, S, d], expert_weights [B, S, num_experts]
        """
        B, S, d = x.shape

        # Self-attention
        x = x + self.attn(self.ln1(x))

        # MoE routing
        residual = x
        x_norm = self.ln2(x)
        router_logits = self.router(x_norm)  # [B, S, num_experts]

        # Top-k routing
        top_k_weights, top_k_indices = torch.topk(router_logits, self.top_k, dim=-1)
        top_k_weights = F.softmax(top_k_weights, dim=-1)

        # Compute expert outputs
        expert_outputs = torch.zeros(B, S, d, device=x.device)
        for e_idx, expert in enumerate(self.experts):
            # Find tokens routed to this expert
            mask = (top_k_indices == e_idx).any(dim=-1)  # [B, S]
            if mask.any():
                expert_input = x_norm[mask]
                expert_out = expert(expert_input)
                # Weight by router weight
                weights = top_k_weights[top_k_indices == e_idx].unsqueeze(-1)
                expert_outputs[mask] += (expert_out * weights)

        x = residual + expert_outputs

        # Optional: Cross-expert communication
        if use_expert_ct:
            # Treat each expert's output as a "particle"
            # For each token, experts operate as particles
            # This is a simplified version
            pass

        # Compute expert utilization
        expert_counts = torch.zeros(self.num_experts, device=x.device)
        for e_idx in range(self.num_experts):
            expert_counts[e_idx] = (top_k_indices == e_idx).sum().float()

        expert_probs = expert_counts / expert_counts.sum()
        return x, expert_probs


def compute_expert_entropy(expert_probs):
    """Entropy of expert utilization distribution. Low entropy = collapse."""
    eps = 1e-8
    return -(expert_probs * torch.log(expert_probs + eps)).sum().item()


# ================================================================
# B3: Downstream Task Evaluation
# ================================================================

def evaluate_gsm8k(model, tokenizer, dataset, max_samples=100, device='cuda'):
    """Evaluate on GSM8K math reasoning."""
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for i, example in enumerate(dataset):
            if i >= max_samples:
                break

            question = example['question']
            answer = example['answer']

            # Extract numeric answer
            try:
                numeric_answer = float(answer.split('####')[-1].strip().replace(',', ''))
            except:
                continue

            # Generate
            prompt = f"Question: {question}\nAnswer:"
            inputs = tokenizer(prompt, return_tensors='pt', truncation=True, max_length=512)
            inputs = {k: v.to(device) for k, v in inputs.items()}

            outputs = model.generate(
                inputs['input_ids'],
                max_new_tokens=256,
                temperature=0.7,
                do_sample=True,
            )

            response = tokenizer.decode(outputs[0], skip_special_tokens=True)

            # Extract answer from response
            try:
                # Simple extraction: find the last number
                import re
                numbers = re.findall(r'-?\d+\.?\d*', response.split('Answer:')[-1])
                if numbers:
                    pred = float(numbers[-1])
                    if abs(pred - numeric_answer) < 1e-6:
                        correct += 1
            except:
                pass

            total += 1

    return correct / max(total, 1)


# ================================================================
# Training
# ================================================================

def train_step(model, batch, optimizer, device='cuda'):
    """Single training step."""
    model.train()
    input_ids = batch['input_ids'].to(device)
    labels = batch['labels'].to(device)

    logits, particles = model(input_ids, return_particles=True)

    # Cross-entropy loss
    loss = F.cross_entropy(
        logits.view(-1, logits.size(-1)),
        labels.view(-1),
        ignore_index=-100,
    )

    # Backward
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    # Metrics
    dissim = model.get_particle_dissimilarity(particles)

    return loss.item(), dissim


# ================================================================
# Main
# ================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp', type=str, default='b1',
                       choices=['b1', 'b2', 'b3'],
                       help='Experiment to run')
    parser.add_argument('--k', type=int, default=4,
                       help='Number of particles/experts')
    parser.add_argument('--mode', type=str, default='ct',
                       choices=['ct', 'noct', 'bn', 'ring', 'dag', 'star'],
                       help='Communication mode')
    parser.add_argument('--steps', type=int, default=1000,
                       help='Training steps')
    parser.add_argument('--batch_size', type=int, default=8,
                       help='Batch size')
    parser.add_argument('--lr', type=float, default=3e-4,
                       help='Learning rate')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device')
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Running {args.exp} on {device}")
    print(f"  K={args.k}, mode={args.mode}, steps={args.steps}")

    if args.exp == 'b1':
        # Load GPT-2-small
        from transformers import GPT2Config
        config = GPT2Config(
            vocab_size=50257,
            n_positions=1024,
            n_embd=768,
            n_layer=6,  # smaller for faster experiments
            n_head=12,
        )

        ct_mode = args.mode if args.mode in ('ring', 'dag', 'star') else (
            'full' if args.mode == 'ct' else 'none'
        )
        bn_dim = 64 if args.mode == 'bn' else 0

        model = MultiParticleGPT2(
            K=args.k,
            n_layers=config.n_layer,
            d=config.n_embd,
            num_heads=config.n_head,
            vocab_size=config.vocab_size,
            ct_mode=ct_mode,
            ct_freq=1,
            bn_dim=bn_dim,
        ).to(device)

        total_params = sum(p.numel() for p in model.parameters())
        print(f"  Model: {total_params/1e6:.1f}M params")

        # Dummy training loop (replace with real data)
        print("  Starting training...")
        for step in range(args.steps):
            # Dummy batch
            input_ids = torch.randint(0, config.vocab_size, (args.batch_size, 128), device=device)
            labels = input_ids.clone()

            logits, particles = model(input_ids, return_particles=True)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                labels.view(-1),
            )

            if step == 0:
                opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

            opt.zero_grad()
            loss.backward()
            opt.step()

            if step % 100 == 0:
                dissim = model.get_particle_dissimilarity(particles)
                print(f"    step {step:5d}: loss={loss.item():.4f} dissim={dissim:.4f}")

        print("  Done!")

    elif args.exp == 'b2':
        print("  MoE experiment not yet implemented (requires Switch Transformer)")
        print("  Key prediction: expert entropy decreases over training")
        print("  Our theory predicts this is caused by symmetric routing")

    elif args.exp == 'b3':
        print("  GSM8K evaluation requires dataset (gsm8k from datasets library)")
        print("  Run on GPU machine with internet access")
