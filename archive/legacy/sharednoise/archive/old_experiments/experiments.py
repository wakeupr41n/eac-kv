"""Experiment orchestrator — runs the full RQ1-RQ5 matrix.

Usage:
    python -m mplr.experiments --rq all          # run everything
    python -m mplr.experiments --rq 1             # just RQ1 (core comparison)
    python -m mplr.experiments --rq 2             # just RQ2 (diversity)
    python -m mplr.experiments --rq 3             # just RQ3 (specialization)
    python -m mplr.experiments --rq 4             # just RQ4 (K-sweep)
    python -m mplr.experiments --rq 5             # just RQ5 (ablation)
    python -m mplr.experiments --smoke            # fast smoke test
"""

import os
import sys
import json
import time
import argparse
import numpy as np
from pathlib import Path
from datetime import timedelta
from typing import Optional

import torch
from torch.utils.data import DataLoader

from .config import MPLRConfig
from .model import MPLR
from .baselines import HuginnBaseline, HuginnEnsemble
from .data import MathReasoningDataset, SimpleTokenizer, get_gpt2_tokenizer
from .eval import (
    evaluate_accuracy, estimate_flops, estimate_huginn_flops,
    compute_prm_f1, compute_particle_metrics, compute_pareto_frontier,
)
from .analysis import (
    DiversityTracker, analyze_particle_specialization,
    k_sweep_analysis, ablation_analysis,
)
from .train import get_lr


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------

def run_rq1(config: MPLRConfig, device: torch.device, dtype: torch.dtype):
    """RQ1: MPLR vs Huginn vs Huginn-Ensemble vs CoT.

    Core claim: MPLR with K=4 particles outperforms single-state Huginn
    at matched FLOPs, and outperforms independent ensemble.
    """
    print("\n" + "="*60)
    print("RQ1: MPLR vs Baselines")
    print("="*60)

    tokenizer = get_gpt2_tokenizer()
    config.vocab_size = tokenizer.vocab_size if hasattr(tokenizer, 'vocab_size') else 50254

    def collate(batch):
        max_len = max(item["input_ids"].shape[0] for item in batch)
        input_ids = torch.full((len(batch), max_len), 0, dtype=torch.long)
        labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
        for i, item in enumerate(batch):
            L = item["input_ids"].shape[0]
            input_ids[i, :L] = item["input_ids"]
            labels[i, :L] = item["labels"]
        return {"input_ids": input_ids, "labels": labels}

    train_dataset = MathReasoningDataset(config.train_data_path, tokenizer,
                                         max_length=config.block_size, split="train")
    val_dataset = MathReasoningDataset(config.val_data_path, tokenizer,
                                       max_length=config.block_size, split="val")

    results = {}

    # --- Train MPLR ---
    print("\n[1/4] Training MPLR (K=4)...")
    mplr = MPLR(config).to(device).to(dtype)
    _train_model(mplr, train_dataset, val_dataset, config, device, dtype)
    mplr.eval()

    # Evaluate MPLR at multiple step budgets
    mplr_results = {}
    for T in [4, 8, 16, 32]:
        acc = evaluate_accuracy(mplr, val_dataset, config, device, dtype,
                                num_steps=T)['token_accuracy']
        flops = estimate_flops(mplr, config, seq_len=config.block_size,
                               num_steps=T)['total_gflops']
        mplr_results[T] = {'accuracy': float(acc), 'gflops': float(flops)}
        print(f"  MPLR T={T}: acc={acc:.4f}, gflops={flops:.1f}")
    results['mplr'] = mplr_results

    # --- Train Huginn baseline ---
    print("\n[2/4] Training Huginn baseline...")
    huginn = HuginnBaseline(config).to(device).to(dtype)
    _train_model(huginn, train_dataset, val_dataset, config, device, dtype)
    huginn.eval()

    huginn_results = {}
    for T in [4, 8, 16, 32]:
        acc = evaluate_accuracy(huginn, val_dataset, config, device, dtype,
                                num_steps=T)['token_accuracy']
        flops = estimate_huginn_flops(config, seq_len=config.block_size,
                                       num_steps=T)['total_gflops']
        huginn_results[T] = {'accuracy': float(acc), 'gflops': float(flops)}
        print(f"  Huginn T={T}: acc={acc:.4f}, gflops={flops:.1f}")
    results['huginn'] = huginn_results

    # --- Train Huginn-Ensemble ---
    print("\n[3/4] Training Huginn-Ensemble (K=4 independent)...")
    ensemble = HuginnEnsemble(config).to(device).to(dtype)
    _train_ensemble(ensemble, train_dataset, val_dataset, config, device, dtype)
    ensemble.eval()

    ensemble_results = {}
    for T in [4, 8, 16, 32]:
        acc = evaluate_accuracy(ensemble, val_dataset, config, device, dtype,
                                num_steps=T)['token_accuracy']
        flops = estimate_huginn_flops(config, seq_len=config.block_size,
                                       num_steps=T)['total_gflops'] * 4
        ensemble_results[T] = {'accuracy': float(acc), 'gflops': float(flops)}
        print(f"  Ensemble T={T}: acc={acc:.4f}, gflops={flops:.1f}")
    results['ensemble'] = ensemble_results

    # --- PRM-F1 for all models ---
    print("\n[4/4] Computing PRM-F1 (geometric separability)...")
    for name, model in [('mplr', mplr), ('huginn', huginn)]:
        prm = compute_prm_f1(model.cuda() if device.type == 'cuda' else model,
                             val_dataset, config, device, dtype, num_steps=16)
        results[f'{name}_prm'] = prm
        print(f"  {name} PRM-F1: {prm['prm_f1']:.4f}")

    # Save
    _save_results(results, "rq1_results.json")
    return results


def run_rq2(config: MPLRConfig, device: torch.device, dtype: torch.dtype):
    """RQ2: Particle diversity evolution during training."""
    print("\n" + "="*60)
    print("RQ2: Particle Diversity Analysis")
    print("="*60)

    tokenizer = get_gpt2_tokenizer()
    config.vocab_size = tokenizer.vocab_size if hasattr(tokenizer, 'vocab_size') else 50254

    def collate(batch):
        max_len = max(item["input_ids"].shape[0] for item in batch)
        input_ids = torch.full((len(batch), max_len), 0, dtype=torch.long)
        labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
        for i, item in enumerate(batch):
            L = item["input_ids"].shape[0]
            input_ids[i, :L] = item["input_ids"]
            labels[i, :L] = item["labels"]
        return {"input_ids": input_ids, "labels": labels}

    train_dataset = MathReasoningDataset(config.train_data_path, tokenizer,
                                         max_length=config.block_size, split="train")
    val_dataset = MathReasoningDataset(config.val_data_path, tokenizer,
                                       max_length=config.block_size, split="val")

    results = {}

    # Test different lambda_div values
    for lambda_div in [0.0, 0.01, 0.1, 1.0]:
        print(f"\n--- lambda_div = {lambda_div} ---")
        cfg = MPLRConfig()
        for attr in ['n_embd', 'n_layer_prelude', 'n_layer_core', 'n_layer_coda',
                      'num_attention_heads', 'num_key_value_heads', 'intermediate_size',
                      'block_size', 'num_particles', 'mean_recurrence', 'vocab_size']:
            setattr(cfg, attr, getattr(config, attr))
        cfg.lambda_div = lambda_div

        model = MPLR(cfg).to(device).to(dtype)
        tracker = DiversityTracker(log_dir=f"logs/rq2_lambda_{lambda_div}")

        model.train()
        optimizer = model.configure_optimizers()
        train_loader = DataLoader(train_dataset, batch_size=config.batch_size,
                                  shuffle=True, collate_fn=collate)
        train_iter = iter(train_loader)

        for step in range(500):  # short training for diversity analysis
            lr = get_lr(step, config.warmup_steps, 500, config.learning_rate)
            for pg in optimizer.param_groups:
                pg['lr'] = lr

            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                batch = next(train_iter)

            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            if input_ids.shape[1] < 4:
                continue

            num_steps = torch.randint(4, max(5, config.mean_recurrence * 2), (1,)).item()
            with torch.autocast(device_type=device.type, dtype=dtype):
                out = model(input_ids, labels=labels, num_steps=num_steps)
                loss = out['loss']
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            model.step += 1

            if step % 50 == 0:
                # Track diversity
                B, S = input_ids.shape
                K, d = config.num_particles, config.n_embd
                e_proxy = torch.randn(B, K, S, d, device=device, dtype=dtype)
                tracker.update(step, e_proxy,
                               cos_sim=out['metrics'].get('particle_cos_sim', 0))

        tracker.save(f"logs/rq2_diversity_lambda_{lambda_div}.json")
        summary = tracker.summary()
        results[f'lambda_{lambda_div}'] = summary
        print(f"  cos_sim: {summary.get('cos_sim_initial', 0):.4f} -> "
              f"{summary.get('cos_sim_final', 0):.4f} "
              f"(trend: {summary.get('cos_sim_trend', 0):.4f})")

    _save_results(results, "rq2_results.json")
    return results


def run_rq3(config: MPLRConfig, device: torch.device, dtype: torch.dtype):
    """RQ3: Particle functional specialization."""
    print("\n" + "="*60)
    print("RQ3: Particle Functional Specialization")
    print("="*60)

    tokenizer = get_gpt2_tokenizer()
    config.vocab_size = tokenizer.vocab_size if hasattr(tokenizer, 'vocab_size') else 50254

    val_dataset = MathReasoningDataset(config.val_data_path, tokenizer,
                                       max_length=config.block_size, split="val")

    # Load best model from RQ1
    ckpt_path = Path("ckpt/best.pt")
    if not ckpt_path.exists():
        print("No checkpoint found. Run RQ1 first or specify --ckpt.")
        return {}

    model = MPLR(config).to(device).to(dtype)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt['model'])
    model.eval()

    results = analyze_particle_specialization(
        model, val_dataset, config, device, dtype, num_steps=16, max_samples=100
    )
    _save_results(results, "rq3_results.json")

    # Print findings
    print(f"\nParticle distinctiveness scores:")
    for i, score in enumerate(results.get('particle_distinctiveness', [])):
        print(f"  Particle {i}: {score:.4f}")
    print(f"Specialization signal (max-min): {results.get('specialization_signal', 0):.4f}")

    return results


def run_rq4(config: MPLRConfig, device: torch.device, dtype: torch.dtype):
    """RQ4: K-sweep — how does performance scale with particles?"""
    print("\n" + "="*60)
    print("RQ4: K-Sweep Analysis")
    print("="*60)

    tokenizer = get_gpt2_tokenizer()
    config.vocab_size = tokenizer.vocab_size if hasattr(tokenizer, 'vocab_size') else 50254

    def collate(batch):
        max_len = max(item["input_ids"].shape[0] for item in batch)
        input_ids = torch.full((len(batch), max_len), 0, dtype=torch.long)
        labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
        for i, item in enumerate(batch):
            L = item["input_ids"].shape[0]
            input_ids[i, :L] = item["input_ids"]
            labels[i, :L] = item["labels"]
        return {"input_ids": input_ids, "labels": labels}

    train_dataset = MathReasoningDataset(config.train_data_path, tokenizer,
                                         max_length=config.block_size, split="train")
    val_dataset = MathReasoningDataset(config.val_data_path, tokenizer,
                                       max_length=config.block_size, split="val")

    k_results = {}
    for K in [1, 2, 4, 8]:
        print(f"\n--- K = {K} ---")
        cfg = MPLRConfig()
        for attr in ['n_embd', 'n_layer_prelude', 'n_layer_core', 'n_layer_coda',
                      'num_attention_heads', 'num_key_value_heads', 'intermediate_size',
                      'block_size', 'mean_recurrence', 'vocab_size']:
            setattr(cfg, attr, getattr(config, attr))
        cfg.num_particles = K

        model = MPLR(cfg).to(device).to(dtype)
        _train_model(model, train_dataset, val_dataset, config, device, dtype,
                     max_steps=2000)
        model.eval()

        acc = evaluate_accuracy(model, val_dataset, config, device, dtype,
                                num_steps=16)['token_accuracy']
        flops = estimate_flops(model, config, seq_len=config.block_size,
                               num_steps=16)['total_gflops']
        k_results[K] = {'accuracy': float(acc), 'gflops': float(flops)}
        print(f"  K={K}: acc={acc:.4f}, gflops={flops:.1f}")

    analysis = k_sweep_analysis(k_results)
    results = {'k_results': k_results, 'analysis': analysis}
    _save_results(results, "rq4_results.json")
    return results


def run_rq5(config: MPLRConfig, device: torch.device, dtype: torch.dtype):
    """RQ5: Ablation — which components matter?"""
    print("\n" + "="*60)
    print("RQ5: Ablation Analysis")
    print("="*60)

    tokenizer = get_gpt2_tokenizer()
    config.vocab_size = tokenizer.vocab_size if hasattr(tokenizer, 'vocab_size') else 50254

    def collate(batch):
        max_len = max(item["input_ids"].shape[0] for item in batch)
        input_ids = torch.full((len(batch), max_len), 0, dtype=torch.long)
        labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
        for i, item in enumerate(batch):
            L = item["input_ids"].shape[0]
            input_ids[i, :L] = item["input_ids"]
            labels[i, :L] = item["labels"]
        return {"input_ids": input_ids, "labels": labels}

    train_dataset = MathReasoningDataset(config.train_data_path, tokenizer,
                                         max_length=config.block_size, split="train")
    val_dataset = MathReasoningDataset(config.val_data_path, tokenizer,
                                       max_length=config.block_size, split="val")

    results = {}

    def train_and_eval(model, name):
        model.to(device).to(dtype)
        _train_model(model, train_dataset, val_dataset, config, device, dtype,
                     max_steps=2000)
        model.eval()
        acc = evaluate_accuracy(model, val_dataset, config, device, dtype,
                                num_steps=16)['token_accuracy']
        div = compute_particle_metrics(model, val_dataset, config, device, dtype,
                                       num_steps=16, max_samples=50)
        results[name] = {
            'accuracy': float(acc),
            'diversity': float(div.get('particle_cos_sim_mean', 0)),
        }
        print(f"  {name}: acc={acc:.4f}, cos_sim={results[name]['diversity']:.4f}")

    # Full MPLR
    print("\n[1/4] Full MPLR...")
    train_and_eval(MPLR(config), 'full')

    # -CrossTalk (no cross-particle attention)
    print("\n[2/4] -CrossTalk (no particle interaction)...")
    cfg_no_ct = MPLRConfig()
    for attr in vars(config):
        if not attr.startswith('_'):
            try:
                setattr(cfg_no_ct, attr, getattr(config, attr))
            except AttributeError:
                pass
    model_no_ct = MPLRNoCrossTalk(cfg_no_ct)
    train_and_eval(model_no_ct, '-cross_talk')

    # -Diversity (lambda_div = 0)
    print("\n[3/4] -Diversity regularization...")
    cfg_no_div = MPLRConfig()
    for attr in vars(config):
        if not attr.startswith('_'):
            try:
                setattr(cfg_no_div, attr, getattr(config, attr))
            except AttributeError:
                pass
    cfg_no_div.lambda_div = 0.0
    model_no_div = MPLR(cfg_no_div)
    train_and_eval(model_no_div, '-diversity')

    # -QualityNet (mean aggregation)
    print("\n[4/4] -QualityNet (mean pooling)...")
    cfg_no_qn = MPLRConfig()
    for attr in vars(config):
        if not attr.startswith('_'):
            try:
                setattr(cfg_no_qn, attr, getattr(config, attr))
            except AttributeError:
                pass
    model_no_qn = MPLRMeanAgg(cfg_no_qn)
    train_and_eval(model_no_qn, '-quality_net')

    analysis = ablation_analysis(results)
    results['analysis'] = analysis
    _save_results(results, "rq5_results.json")
    return results


# ---------------------------------------------------------------------------
# Ablation model variants
# ---------------------------------------------------------------------------

class MPLRNoCrossTalk(MPLR):
    """MPLR without CrossTalk — K independent particles, only aggregated at end."""
    def forward(self, input_ids, labels=None, num_steps=None):
        B, S = input_ids.shape
        K, d, T = self.config.num_particles, self.config.n_embd, \
                   num_steps or self.config.mean_recurrence

        causal_mask = torch.triu(
            torch.full((S, S), float('-inf'), device=input_ids.device), diagonal=1
        )
        e = self.wte(input_ids)
        for block in self.prelude:
            e = block(e, causal_mask)

        noise = torch.randn(B, K, S, d, device=e.device, dtype=e.dtype)
        noise = noise * self.config.init_noise_std
        particles = e.unsqueeze(1) + noise

        for t in range(T):
            h = particles.reshape(B * K, S, d)
            for block in self.particle_update:
                h = block(h, causal_mask)
            particles = h.reshape(B, K, S, d)
            # NO CrossTalk

        scores = self.quality_net(particles)
        from .quality_net import aggregate_particles
        h_agg = aggregate_particles(particles, scores)

        for block in self.coda:
            h_agg = block(h_agg, causal_mask)
        h_agg = self.ln_f(h_agg)

        if labels is not None:
            logits = self.lm_head(h_agg)
            loss = F.cross_entropy(
                logits.view(-1, logits.shape[-1]), labels.view(-1), ignore_index=-100
            )
            h_pooled = particles.mean(dim=2)
            from .diversity import pairwise_cosine_similarity, log_det_diversity
            div = log_det_diversity(h_pooled)
            cos_sim = pairwise_cosine_similarity(h_pooled).item()
            return {
                'loss': loss + self.config.lambda_div * div,
                'logits': logits,
                'metrics': {'particle_cos_sim': cos_sim},
            }
        return {'loss': None, 'logits': self.lm_head(h_agg), 'metrics': {}}


class MPLRMeanAgg(MPLR):
    """MPLR with mean aggregation instead of QualityNet."""
    def forward(self, input_ids, labels=None, num_steps=None):
        B, S = input_ids.shape
        K, d, T = self.config.num_particles, self.config.n_embd, \
                   num_steps or self.config.mean_recurrence

        causal_mask = torch.triu(
            torch.full((S, S), float('-inf'), device=input_ids.device), diagonal=1
        )
        e = self.wte(input_ids)
        for block in self.prelude:
            e = block(e, causal_mask)

        noise = torch.randn(B, K, S, d, device=e.device, dtype=e.dtype)
        noise = noise * self.config.init_noise_std
        particles = e.unsqueeze(1) + noise

        for t in range(T):
            h = particles.reshape(B * K, S, d)
            for block in self.particle_update:
                h = block(h, causal_mask)
            particles = h.reshape(B, K, S, d)
            particles = self.cross_talk(particles)

        # Mean aggregation instead of QualityNet
        h_agg = particles.mean(dim=1)

        for block in self.coda:
            h_agg = block(h_agg, causal_mask)
        h_agg = self.ln_f(h_agg)

        if labels is not None:
            logits = self.lm_head(h_agg)
            loss = F.cross_entropy(
                logits.view(-1, logits.shape[-1]), labels.view(-1), ignore_index=-100
            )
            return {'loss': loss, 'logits': logits, 'metrics': {}}
        return {'loss': None, 'logits': self.lm_head(h_agg), 'metrics': {}}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _train_model(model, train_dataset, val_dataset, config, device, dtype,
                 max_steps: Optional[int] = None):
    """Shared training loop for all models."""
    max_steps = max_steps or config.max_steps

    def collate(batch):
        max_len = max(item["input_ids"].shape[0] for item in batch)
        input_ids = torch.full((len(batch), max_len), 0, dtype=torch.long)
        labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
        for i, item in enumerate(batch):
            L = item["input_ids"].shape[0]
            input_ids[i, :L] = item["input_ids"]
            labels[i, :L] = item["labels"]
        return {"input_ids": input_ids, "labels": labels}

    train_loader = DataLoader(train_dataset, batch_size=config.batch_size,
                              shuffle=True, collate_fn=collate, num_workers=0,
                              pin_memory=True)
    optimizer = model.configure_optimizers()
    train_iter = iter(train_loader)
    best_val = float('inf')
    t0 = time.time()

    for step in range(max_steps):
        lr = get_lr(step, config.warmup_steps, max_steps, config.learning_rate)
        for pg in optimizer.param_groups:
            pg['lr'] = lr

        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        if input_ids.shape[1] < 4:
            continue

        num_steps = torch.randint(4, max(5, config.mean_recurrence * 2), (1,)).item()
        with torch.autocast(device_type=device.type, dtype=dtype):
            out = model(input_ids, labels=labels, num_steps=num_steps)
            loss = out['loss']

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()
        if hasattr(model, 'step'):
            model.step += 1

        if step % 200 == 0 and step > 0:
            elapsed = time.time() - t0
            print(f"  step {step:5d} | loss={loss.item():.4f} | "
                  f"lr={lr:.2e} | {elapsed:.0f}s")

    # Save
    ckpt_dir = Path("ckpt")
    ckpt_dir.mkdir(exist_ok=True)
    torch.save({
        'step': max_steps,
        'model': model.state_dict(),
        'config': config,
    }, ckpt_dir / f"{type(model).__name__}_final.pt")


def _train_ensemble(ensemble, train_dataset, val_dataset, config, device, dtype):
    """Train ensemble by training each model independently."""
    for i, model in enumerate(ensemble.models):
        print(f"  Training ensemble model {i+1}/{len(ensemble.models)}...")
        _train_model(model, train_dataset, val_dataset, config, device, dtype)


def _save_results(results: dict, filename: str):
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    path = results_dir / filename
    with open(path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to {path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="MPLR Experiments")
    parser.add_argument("--rq", type=str, default="all",
                        help="Which RQ to run: all, 1, 2, 3, 4, 5")
    parser.add_argument("--smoke", action="store_true",
                        help="Smoke test (tiny config, few steps)")
    parser.add_argument("--ckpt", type=str, default=None,
                        help="Checkpoint to load for analysis RQs")
    args = parser.parse_args()

    config = MPLRConfig()
    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    dtype = getattr(torch, config.dtype) if device.type == "cuda" else torch.float32

    if args.smoke:
        config.n_embd = 256
        config.n_layer_prelude = 1
        config.n_layer_core = 2
        config.n_layer_coda = 1
        config.num_attention_heads = 8
        config.num_key_value_heads = 2
        config.intermediate_size = 512
        config.block_size = 128
        config.num_particles = 4
        config.mean_recurrence = 4
        config.batch_size = 4
        config.max_steps = 100
        config.log_interval = 20
        config.compile = False
        config.device = str(device)
        print(f"SMOKE TEST: {config.n_embd}d, K={config.num_particles}")

    print(f"Device: {device}, dtype: {dtype}")
    print(f"Model: K={config.num_particles}, d={config.n_embd}, "
          f"prelude={config.n_layer_prelude}, core={config.n_layer_core}, "
          f"coda={config.n_layer_coda}")

    rq = args.rq
    if rq in ("all", "1"):
        run_rq1(config, device, dtype)
    if rq in ("all", "2"):
        run_rq2(config, device, dtype)
    if rq in ("all", "3"):
        run_rq3(config, device, dtype)
    if rq in ("all", "4"):
        run_rq4(config, device, dtype)
    if rq in ("all", "5"):
        run_rq5(config, device, dtype)

    print("\n=== ALL EXPERIMENTS COMPLETE ===")


if __name__ == "__main__":
    main()
