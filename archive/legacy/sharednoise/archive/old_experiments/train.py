"""MPLR training script.

Usage:
    # Train 150M model from scratch
    python -m mplr.train --config configs/150m.yaml

    # Resume from checkpoint
    python -m mplr.train --config configs/150m.yaml --resume ckpt/step_5000.pt

    # Quick smoke test (CPU, tiny model)
    python -m mplr.train --smoke
"""

import os
import sys
import json
import time
import math
import argparse
from pathlib import Path
from datetime import timedelta

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.nn.utils import clip_grad_norm_

from .config import MPLRConfig
from .model import MPLR
from .data import (
    MathReasoningDataset,
    SimpleTokenizer,
    get_gpt2_tokenizer,
    download_gsm8k,
    _create_dummy_data,
)
from .diversity import pairwise_cosine_similarity


# ---------------------------------------------------------------------------
# Learning rate schedule
# ---------------------------------------------------------------------------

def get_lr(step: int, warmup_steps: int, max_steps: int, max_lr: float) -> float:
    """Cosine learning rate schedule with linear warmup."""
    if step < warmup_steps:
        return max_lr * step / warmup_steps
    if step > max_steps:
        return 0.0
    decay_ratio = (step - warmup_steps) / (max_steps - warmup_steps)
    return max_lr * 0.5 * (1.0 + math.cos(math.pi * decay_ratio))


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(config: MPLRConfig, smoke: bool = False, resume: str = None):
    """Main training loop."""

    # --- Setup ---
    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    dtype = getattr(torch, config.dtype) if config.device == "cuda" else torch.float32
    print(f"Device: {device}, dtype: {dtype}")

    # Create output directories
    ckpt_dir = Path("ckpt")
    ckpt_dir.mkdir(exist_ok=True)
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)

    # --- Data ---
    if smoke:
        data_dir = Path("data")
        data_dir.mkdir(exist_ok=True)
        _create_dummy_data(data_dir)

    try:
        tokenizer = get_gpt2_tokenizer()
        print("Using GPT-2 tokenizer")
    except Exception:
        tokenizer = SimpleTokenizer()
        print("Using simple char-level tokenizer")

    config.vocab_size = tokenizer.vocab_size if hasattr(tokenizer, 'vocab_size') else 50254

    train_dataset = MathReasoningDataset(
        config.train_data_path, tokenizer, max_length=config.block_size, split="train"
    )
    val_dataset = MathReasoningDataset(
        config.val_data_path, tokenizer, max_length=config.block_size, split="val"
    )

    # Pad collate for variable-length sequences
    def collate_fn(batch):
        max_len = max(item["input_ids"].shape[0] for item in batch)
        input_ids = torch.full((len(batch), max_len), 0, dtype=torch.long)
        labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
        for i, item in enumerate(batch):
            L = item["input_ids"].shape[0]
            input_ids[i, :L] = item["input_ids"]
            labels[i, :L] = item["labels"]
        return {"input_ids": input_ids, "labels": labels}

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0 if smoke else 4,
        pin_memory=True,
    )

    # --- Model ---
    print(f"Building MPLR model (K={config.num_particles}, d={config.n_embd})...")
    model = MPLR(config)
    model = model.to(device).to(dtype)

    # Count parameters
    param_counts = model.count_parameters()
    print(f"Parameter counts:")
    for name, count in param_counts.items():
        print(f"  {name}: {count:,} ({count / 1e6:.1f}M)")

    if smoke:
        # Tiny model for smoke test
        print("SMOKE TEST MODE: using tiny configuration")

    # --- Optimizer ---
    optimizer = model.configure_optimizers()
    start_step = 0

    # Resume from checkpoint
    if resume:
        print(f"Resuming from {resume}")
        ckpt = torch.load(resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = ckpt["step"]
        print(f"Resumed at step {start_step}")

    # Compile (PyTorch 2.0+)
    if config.compile and hasattr(torch, 'compile') and not smoke:
        print("Compiling model...")
        model = torch.compile(model, mode="reduce-overhead")

    # --- Logging ---
    metrics_history = []
    best_val_loss = float("inf")

    # --- Training loop ---
    print(f"\nStarting training ({config.max_steps} steps)...")
    model.train()
    train_iter = iter(train_loader)
    t0 = time.time()

    for step in range(start_step, config.max_steps):
        # Learning rate
        lr = get_lr(step, config.warmup_steps, config.max_steps, config.learning_rate)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        # Get batch
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)

        # Skip tiny batches
        if input_ids.shape[1] < 4:
            continue

        # Random number of steps (Huginn-style training)
        # Vary between 4 and config.mean_recurrence*2
        num_steps = torch.randint(4, max(5, config.mean_recurrence * 2), (1,)).item()

        # Forward pass
        with torch.autocast(device_type=device.type, dtype=dtype):
            out = model(input_ids, labels=labels, num_steps=num_steps)
            loss = out["loss"]

        # Backward pass
        optimizer.zero_grad()
        loss.backward()

        # Gradient clipping
        clip_grad_norm_(model.parameters(), config.grad_clip)

        optimizer.step()
        model.step += 1

        # --- Logging ---
        if step % config.log_interval == 0:
            elapsed = time.time() - t0
            tokens_per_sec = (input_ids.numel() * (step - start_step + 1)) / elapsed if elapsed > 0 else 0
            metrics = out.get("metrics", {})
            metrics.update({
                "step": step,
                "lr": lr,
                "loss": loss.item(),
                "tokens_per_sec": tokens_per_sec,
                "elapsed": str(timedelta(seconds=int(elapsed))),
            })
            metrics_history.append(metrics)

            print(
                f"Step {step:5d} | loss: {loss.item():.4f} | "
                f"div: {metrics.get('loss_div', 0):.4f} | "
                f"cos_sim: {metrics.get('particle_cos_sim', 0):.4f} | "
                f"q_ent: {metrics.get('quality_entropy', 0):.4f} | "
                f"lr: {lr:.2e} | {tokens_per_sec:.0f} tok/s"
            )
            t0 = time.time()

        # --- Evaluation ---
        if step % config.eval_interval == 0 and step > 0:
            val_loss = evaluate(model, val_dataset, config, device, dtype)
            print(f"--- Eval @ step {step}: val_loss={val_loss:.4f} ---")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save({
                    "step": step,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "config": config,
                }, ckpt_dir / "best.pt")
                print(f"--- Saved best model (val_loss={val_loss:.4f}) ---")

        # --- Checkpoint ---
        if step % config.save_interval == 0 and step > 0:
            torch.save({
                "step": step,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "config": config,
            }, ckpt_dir / f"step_{step}.pt")

    # --- Final save ---
    torch.save({
        "step": config.max_steps,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config": config,
        "metrics_history": metrics_history,
    }, ckpt_dir / "final.pt")

    print(f"\nTraining complete. Best val_loss: {best_val_loss:.4f}")
    return model, metrics_history


@torch.no_grad()
def evaluate(model: MPLR, dataset, config: MPLRConfig, device, dtype) -> float:
    """Evaluate model on validation set."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    loader = DataLoader(dataset, batch_size=config.batch_size // 2, shuffle=False)

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)

        if input_ids.shape[1] < 4:
            continue

        with torch.autocast(device_type=device.type, dtype=dtype):
            out = model(input_ids, labels=labels, num_steps=config.mean_recurrence)
            loss = out["loss"]

        total_loss += loss.item() * input_ids.shape[1]
        total_tokens += input_ids.shape[1]

    model.train()
    return total_loss / max(total_tokens, 1)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="MPLR Training")
    parser.add_argument("--smoke", action="store_true", help="Quick smoke test (CPU, tiny)")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")
    parser.add_argument("--download", action="store_true", help="Download datasets")
    args = parser.parse_args()

    if args.download:
        download_gsm8k()
        print("Data download complete.")
        return

    config = MPLRConfig()

    if args.smoke:
        # Tiny config for quick testing
        config.num_particles = 4
        config.n_embd = 256
        config.n_layer_prelude = 1
        config.n_layer_core = 2
        config.n_layer_coda = 1
        config.num_attention_heads = 8
        config.num_key_value_heads = 2
        config.intermediate_size = 512
        config.block_size = 256
        config.mean_recurrence = 4
        config.mean_backprop_depth = 2
        config.batch_size = 4
        config.max_steps = 100
        config.log_interval = 10
        config.eval_interval = 50
        config.save_interval = 50
        config.compile = False
        config.device = "cpu"
        config.train_data_path = "data/gsm8k_train.jsonl"
        config.val_data_path = "data/gsm8k_val.jsonl"

    train(config, smoke=args.smoke, resume=args.resume)


if __name__ == "__main__":
    main()
