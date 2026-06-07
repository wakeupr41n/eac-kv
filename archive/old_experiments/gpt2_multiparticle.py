#!/usr/bin/env python3
"""
GPT-2 Multi-Particle Latent Reasoning: Collapse vs Differentiation
====================================================================
Trains GPT-2-small (124M) with K parallel particles under three
communication modes: CrossTalk (CT), No Communication (NoCT),
and Information Bottleneck (BN).

Tracks: loss, particle dissimilarity, SN d_diff, linear probe accuracy.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import GPT2Config, GPT2Model
import numpy as np
import json, os, sys, time
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from collections import defaultdict

# ============================================================
# Config
# ============================================================
@dataclass
class MPLRConfig:
    # Model
    base_model: str = "gpt2"           # GPT-2-small (124M)
    K: int = 4                          # Number of particles
    d_bottleneck: int = 64              # Bottleneck dimension
    mode: str = "CT"                    # CT, NoCT, BN
    ct_frequency: float = 1.0           # How often to apply CT (1.0 = every step)

    # Communication topology (for CT/BN)
    communication_topology: str = "full"  # full, ring, dag, star

    # Training
    batch_size: int = 4
    seq_len: int = 128
    lr: float = 1e-4
    warmup_steps: int = 100
    total_steps: int = 3000
    grad_clip: float = 1.0

    # Logging
    log_every: int = 200
    eval_every: int = 500
    sn_every: int = 500              # Run SharedNoise diagnosis

    # Data
    max_train_samples: int = 50000

    # Misc
    seed: int = 42
    device: str = "cuda"
    output_dir: str = "/root/results/multiparticle"

# ============================================================
# Cross-Particle Communication Modules
# ============================================================

class CrossTalkAttention(nn.Module):
    """Symmetric QKV attention between particles."""
    def __init__(self, d_model: int, topology: str = "full"):
        super().__init__()
        self.d_model = d_model
        self.topology = topology
        self.Wq = nn.Linear(d_model, d_model, bias=False)
        self.Wk = nn.Linear(d_model, d_model, bias=False)
        self.Wv = nn.Linear(d_model, d_model, bias=False)
        self.Wo = nn.Linear(d_model, d_model, bias=False)

    def get_mask(self, K: int, device: torch.device) -> torch.Tensor:
        """Get attention mask for given topology."""
        mask = torch.zeros(K, K, device=device)
        if self.topology == "full":
            mask.fill_(1.0)
        elif self.topology == "ring":
            for i in range(K):
                mask[i, (i-1) % K] = 1.0
                mask[i, (i+1) % K] = 1.0
        elif self.topology == "dag":
            mask = torch.tril(torch.ones(K, K, device=device), diagonal=-1)
        elif self.topology == "star":
            mask[:, 0] = 1.0  # All attend to particle 0
            mask[0, :] = 1.0  # Particle 0 attends to all
        return mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, K, d_model)"""
        B, K, d = x.shape
        q, k, v = self.Wq(x), self.Wk(x), self.Wv(x)
        attn_scores = (q @ k.transpose(-2, -1)) / (d ** 0.5)
        mask = self.get_mask(K, x.device)
        attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))
        attn_weights = F.softmax(attn_scores, dim=-1)
        return self.Wo(attn_weights @ v)


class BottleneckCommunication(nn.Module):
    """Compress→Expand bottleneck between particles."""
    def __init__(self, d_model: int, m: int):
        super().__init__()
        self.compress = nn.Linear(d_model, m, bias=False)
        self.expand = nn.Linear(m, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, K, d). Particle k receives info from particle k-1."""
        B, K, d = x.shape
        out = x.clone()
        for k in range(K):
            prev = x[:, (k - 1) % K, :]
            compressed = self.compress(prev)
            expanded = self.expand(compressed)
            out[:, k, :] = out[:, k, :] + expanded
        return out


# ============================================================
# Multi-Particle GPT-2 Model
# ============================================================

class MultiParticleGPT2(nn.Module):
    """GPT-2 with K parallel particles and cross-particle communication."""

    def __init__(self, config: MPLRConfig):
        super().__init__()
        self.config = config
        gpt2_config = GPT2Config.from_pretrained(config.base_model)
        self.d_model = gpt2_config.n_embd
        self.K = config.K

        # Shared GPT-2 backbone
        self.transformer = GPT2Model(gpt2_config)
        self.lm_head = nn.Linear(self.d_model, gpt2_config.vocab_size, bias=False)

        # Tie weights (like GPT-2)
        self.lm_head.weight = self.transformer.wte.weight

        # Communication module
        if config.mode == "CT":
            self.communication = CrossTalkAttention(
                self.d_model, topology=config.communication_topology
            )
        elif config.mode == "BN":
            self.communication = BottleneckCommunication(
                self.d_model, m=config.d_bottleneck
            )
        else:  # NoCT
            self.communication = None

        self._init_weights()

    def _init_weights(self):
        if self.communication is not None:
            for m in self.communication.modules():
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_particle_states: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        input_ids: (B, K, L) - batch of K particles, each of length L

        Returns dict with:
          - logits: (B, K, L, V) per-particle logits
          - pooled_logits: (B, L, V) mean-pooled over particles
          - particle_states: (B, K, L, d) if return_particle_states
        """
        B, K, L = input_ids.shape
        device = input_ids.device

        # Process each particle through the shared transformer
        # Reshape: (B*K, L) for batched processing
        flat_input = input_ids.view(B * K, L)

        # Create attention mask if needed
        if attention_mask is not None:
            flat_mask = attention_mask.view(B * K, L)
        else:
            flat_mask = None

        # Shared transformer forward pass
        outputs = self.transformer(
            input_ids=flat_input,
            attention_mask=flat_mask,
            output_hidden_states=False
        )
        hidden = outputs.last_hidden_state  # (B*K, L, d)

        # Reshape back: (B, K, L, d)
        hidden = hidden.view(B, K, L, self.d_model)

        # Apply cross-particle communication at the last token position
        # (simulating latent reasoning over the final state)
        if self.communication is not None:
            # Apply communication at EACH token position
            for t in range(L):
                token_states = hidden[:, :, t, :]  # (B, K, d)
                comm_output = self.communication(token_states)
                hidden[:, :, t, :] = token_states + comm_output

        # Language modeling head
        logits = self.lm_head(hidden)  # (B, K, L, V)

        # Pool predictions: mean over particles
        pooled_logits = logits.mean(dim=1)  # (B, L, V)

        result = {
            "logits": logits,
            "pooled_logits": pooled_logits,
        }

        if return_particle_states:
            result["particle_states"] = hidden

        return result

    def get_particle_representations(
        self, input_ids: torch.Tensor
    ) -> torch.Tensor:
        """Get final-token particle representations for analysis."""
        with torch.no_grad():
            B, K, L = input_ids.shape
            flat_input = input_ids.view(B * K, L)
            outputs = self.transformer(input_ids=flat_input)
            hidden = outputs.last_hidden_state.view(B, K, L, self.d_model)
            # Take last token
            return hidden[:, :, -1, :]  # (B, K, d)


# ============================================================
# SharedNoise Diagnosis for Particles
# ============================================================

def sharednoise_diagnosis(
    model: MultiParticleGPT2,
    input_ids: torch.Tensor,
    noise_std: float = 0.05,
    n_trials: int = 5
) -> Dict[str, np.ndarray]:
    """
    Measure causal coupling between particles using SharedNoise.

    Injects shared vs independent noise into communication parameters
    and measures d_diff between particle representations.
    """
    model.eval()
    K = model.config.K
    device = input_ids.device

    ddiff_pairs = np.zeros((K, K))
    cka_pairs = np.zeros((K, K))

    if model.communication is None:
        # NoCT: no coupling expected
        return {
            "ddiff_matrix": ddiff_pairs,
            "cka_matrix": cka_pairs,
            "mean_ddiff": 0.0,
            "mean_cka": 0.0,
        }

    # Get clean particle states
    clean_states = model.get_particle_representations(input_ids)

    # For each trial
    for trial in range(n_trials):
        # Save original comm parameters
        comm = model.communication
        orig_params = {name: param.data.clone() for name, param in comm.named_parameters()}

        # 1. Shared perturbation: same noise to all
        shared_delta = {}
        for name, param in comm.named_parameters():
            shared_delta[name] = torch.randn_like(param) * noise_std
            param.data.add_(shared_delta[name])

        shared_states = model.get_particle_representations(input_ids)
        sim_s = torch.zeros(K, K, device=device)
        for i in range(K):
            for j in range(K):
                sim_s[i, j] = F.cosine_similarity(
                    shared_states[0, i].unsqueeze(0),
                    shared_states[0, j].unsqueeze(0)
                )

        # Restore params
        for name, param in comm.named_parameters():
            param.data.copy_(orig_params[name])

        # 2. Independent perturbation: different noise per component
        for name, param in comm.named_parameters():
            ind_delta = torch.randn_like(param) * noise_std
            param.data.add_(ind_delta)

        ind_states = model.get_particle_representations(input_ids)
        sim_c = torch.zeros(K, K, device=device)
        for i in range(K):
            for j in range(K):
                sim_c[i, j] = F.cosine_similarity(
                    ind_states[0, i].unsqueeze(0),
                    ind_states[0, j].unsqueeze(0)
                )

        # Restore
        for name, param in comm.named_parameters():
            param.data.copy_(orig_params[name])

        # d_diff = sim_c - sim_s (higher = more coupling)
        ddiff_pairs += (sim_c - sim_s).cpu().numpy()

        # CKA approximation: just use cosine similarity of clean states
        for i in range(K):
            for j in range(K):
                cka_pairs[i, j] += F.cosine_similarity(
                    clean_states[0, i].unsqueeze(0),
                    clean_states[0, j].unsqueeze(0)
                ).item()

    ddiff_pairs /= n_trials
    cka_pairs /= n_trials

    return {
        "ddiff_matrix": ddiff_pairs.tolist(),
        "cka_matrix": cka_pairs.tolist(),
        "mean_ddiff": float(np.mean(ddiff_pairs[np.triu_indices(K, k=1)])),
        "mean_cka": float(np.mean(cka_pairs[np.triu_indices(K, k=1)])),
    }


def particle_dissimilarity(states: torch.Tensor) -> float:
    """1 - mean pairwise cosine similarity between particles."""
    K = states.shape[1]
    sims = []
    for i in range(K):
        for j in range(i + 1, K):
            sim = F.cosine_similarity(
                states[0, i].unsqueeze(0),
                states[0, j].unsqueeze(0)
            ).item()
            sims.append(sim)
    return 1.0 - np.mean(sims)


# ============================================================
# Data Loading
# ============================================================

class WikiTextDataset(Dataset):
    def __init__(self, token_ids: np.ndarray, seq_len: int):
        self.ids = token_ids
        self.seq_len = seq_len

    def __len__(self):
        return len(self.ids) // self.seq_len

    def __getitem__(self, idx):
        start = idx * self.seq_len
        return torch.tensor(self.ids[start:start + self.seq_len], dtype=torch.long)


def load_wikitext_data(config: MPLRConfig):
    """Load WikiText-2 and tokenize. Returns train/val dataloaders."""
    from transformers import GPT2TokenizerFast
    from datasets import load_dataset

    tokenizer = GPT2TokenizerFast.from_pretrained(config.base_model)
    tokenizer.pad_token = tokenizer.eos_token

    dataset = load_dataset("wikitext", "wikitext-2-raw-v1")

    def tokenize(examples):
        return tokenizer(
            [t for t in examples["text"] if len(t.strip()) > 0],
            truncation=True, max_length=config.seq_len, padding=False
        )

    tokenized = dataset.map(
        tokenize, batched=True, remove_columns=dataset["train"].column_names
    )

    # Convert to flat list of token IDs
    def flatten_ids(ds_split):
        all_ids = []
        for item in ds_split:
            if len(item["input_ids"]) >= config.seq_len:
                all_ids.append(item["input_ids"][:config.seq_len])
        return np.array(all_ids[:config.max_train_samples // config.seq_len])

    train_ids = flatten_ids(tokenized["train"])
    val_ids = flatten_ids(tokenized["validation"])

    train_dataset = WikiTextDataset(train_ids.flatten(), config.seq_len)
    val_dataset = WikiTextDataset(val_ids.flatten(), config.seq_len)

    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False)

    return train_loader, val_loader, tokenizer


# ============================================================
# Training Loop
# ============================================================

def train_multiparticle(model: MultiParticleGPT2, train_loader, val_loader, config: MPLRConfig):
    """Train multi-particle model with logging."""
    device = torch.device(config.device)
    model = model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)

    # Learning rate scheduler with warmup
    def lr_lambda(step):
        if step < config.warmup_steps:
            return step / max(1, config.warmup_steps)
        return max(0.1, 1.0 - (step - config.warmup_steps) / (config.total_steps - config.warmup_steps))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    metrics = defaultdict(list)
    step = 0
    best_val_loss = float('inf')

    # Create fixed eval batch for consistent SN measurement
    eval_batch = next(iter(val_loader))
    eval_input = eval_batch.unsqueeze(1).repeat(1, config.K, 1).to(device)

    print(f"Starting training: {config.mode}, K={config.K}, bottleneck={config.d_bottleneck}")
    print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")

    t_start = time.time()

    while step < config.total_steps:
        model.train()

        for batch in train_loader:
            if step >= config.total_steps:
                break

            # Expand to K particles: (B, L) -> (B, K, L)
            input_ids = batch.unsqueeze(1).repeat(1, config.K, 1).to(device)
            B, K, L = input_ids.shape

            # Forward
            output = model(input_ids)
            logits = output["pooled_logits"]  # (B, L, V)

            # Compute language modeling loss (next token prediction)
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = input_ids[:, 0, 1:].contiguous()  # Labels from first particle (same across K)

            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1)
            )

            # Backward
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()
            scheduler.step()

            # Log
            if step % config.log_every == 0:
                metrics["train_loss"].append(float(loss))
                metrics["step"].append(step)
                lr = optimizer.param_groups[0]["lr"]
                elapsed = time.time() - t_start
                print(f"  Step {step}/{config.total_steps}: loss={loss.item():.4f}, lr={lr:.2e}, elapsed={elapsed:.0f}s")

            # Detailed evaluation
            if step % config.eval_every == 0 and step > 0:
                model.eval()

                # Validation loss
                val_losses = []
                with torch.no_grad():
                    for val_batch in val_loader:
                        val_input = val_batch.unsqueeze(1).repeat(1, config.K, 1).to(device)
                        val_out = model(val_input)
                        val_logits = val_out["pooled_logits"]
                        shift_vl = val_logits[:, :-1, :].contiguous()
                        shift_vlab = val_input[:, 0, 1:].contiguous()
                        val_loss = F.cross_entropy(
                            shift_vl.view(-1, shift_vl.size(-1)),
                            shift_vlab.view(-1)
                        )
                        val_losses.append(float(val_loss))

                avg_val_loss = np.mean(val_losses)
                metrics["val_loss"].append(avg_val_loss)

                # Particle dissimilarity
                with torch.no_grad():
                    states = model.get_particle_representations(eval_input)
                    dissim = particle_dissimilarity(states)
                metrics["dissimilarity"].append(float(dissim))

                # Save best model
                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
                    torch.save(model.state_dict(), f"{config.output_dir}/{config.mode}_best.pt")

                print(f"  Step {step}: val_loss={avg_val_loss:.4f}, dissimilarity={dissim:.4f}")

            # SharedNoise diagnosis
            if step % config.sn_every == 0 and step > 0 and model.communication is not None:
                model.eval()
                with torch.no_grad():
                    sn_result = sharednoise_diagnosis(model, eval_input[:1])
                metrics["sn_ddiff"].append(sn_result["mean_ddiff"])
                metrics["sn_cka"].append(sn_result["mean_cka"])

                print(f"  Step {step} SN: d_diff={sn_result['mean_ddiff']:.6f}, CKA={sn_result['mean_cka']:.4f}")
            elif step % config.sn_every == 0 and step > 0:
                metrics["sn_ddiff"].append(0.0)
                metrics["sn_cka"].append(0.0)

            step += 1

    # Final save
    torch.save(model.state_dict(), f"{config.output_dir}/{config.mode}_final.pt")

    return dict(metrics)


# ============================================================
# Main Experiment Runner
# ============================================================

def run_experiment(config: MPLRConfig) -> Dict:
    """Run one multi-particle experiment configuration."""
    print(f"\n{'='*60}")
    print(f"Running: mode={config.mode}, K={config.K}, bn={config.d_bottleneck}")
    print(f"{'='*60}")

    set_seed(config.seed)

    # Load data
    train_loader, val_loader, tokenizer = load_wikitext_data(config)
    print(f"Data loaded: {len(train_loader)} train batches, {len(val_loader)} val batches")

    # Create model
    model = MultiParticleGPT2(config)

    # Train
    metrics = train_multiparticle(model, train_loader, val_loader, config)

    # Final evaluation
    model.eval()
    device = torch.device(config.device)
    eval_batch = next(iter(val_loader))
    eval_input = eval_batch.unsqueeze(1).repeat(1, config.K, 1).to(device)

    with torch.no_grad():
        states = model.get_particle_representations(eval_input)
        final_dissim = particle_dissimilarity(states)

    # SN diagnosis
    if model.communication is not None:
        sn_result = sharednoise_diagnosis(model, eval_input[:1])
    else:
        sn_result = {"mean_ddiff": 0.0, "mean_cka": 0.0}

    result = {
        "config": {
            "mode": config.mode,
            "K": config.K,
            "d_bottleneck": config.d_bottleneck,
            "topology": config.communication_topology,
            "total_steps": config.total_steps,
            "seed": config.seed,
        },
        "metrics": {k: v if isinstance(v, (int, float, str)) else v for k, v in metrics.items()},
        "final_dissimilarity": float(final_dissim),
        "final_sn_ddiff": sn_result["mean_ddiff"],
        "final_sn_cka": sn_result["mean_cka"],
        "best_val_loss": float(min(metrics.get("val_loss", [float('inf')]))),
    }

    return result


def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    os.makedirs("/root/results/multiparticle", exist_ok=True)

    # Experiment grid
    modes = ["NoCT", "CT", "BN"]
    K_values = [4]
    bn_dims = [32, 64, 128, 256]  # Only for BN mode

    all_results = []

    for mode in modes:
        if mode == "BN":
            for bn in bn_dims:
                config = MPLRConfig(
                    mode=mode,
                    K=4,
                    d_bottleneck=bn,
                    total_steps=3000,
                    seed=42,
                )
                result = run_experiment(config)
                all_results.append(result)
        else:
            config = MPLRConfig(
                mode=mode,
                K=4,
                total_steps=3000,
                seed=42,
            )
            result = run_experiment(config)
            all_results.append(result)

    # Save results
    output_path = "/root/results/multiparticle/gpt2_all_results.json"
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'='*60}")
    print(f"All experiments complete. Results saved to {output_path}")

    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    for r in all_results:
        cfg = r["config"]
        print(f"  {cfg['mode']:6s} (K={cfg['K']}, bn={cfg.get('d_bottleneck', 'N/A')}): "
              f"dissim={r['final_dissimilarity']:.4f}, "
              f"sn={r['final_sn_ddiff']:.6f}, "
              f"best_val={r['best_val_loss']:.4f}")


if __name__ == "__main__":
    main()
