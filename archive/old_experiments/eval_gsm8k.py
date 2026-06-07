#!/usr/bin/env python3
"""
GSM8K Reasoning Evaluation for Multi-Particle GPT-2
=====================================================
Evaluates trained multi-particle models on GSM8K math reasoning.
Compares: CT, NoCT, BN(m=64), BN(m=128)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2TokenizerFast, GPT2Config, GPT2Model
from datasets import load_dataset
import numpy as np
import json, os, re, sys
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from gpt2_multiparticle import (
    MultiParticleGPT2, MPLRConfig, set_seed, CrossTalkAttention, BottleneckCommunication
)


# ============================================================
# GSM8K Data Preparation
# ============================================================

def load_gsm8k(split: str = "test", max_samples: int = 200) -> List[Dict]:
    """Load GSM8K dataset."""
    dataset = load_dataset("gsm8k", "main", split=split)
    samples = []
    for item in dataset:
        if len(samples) >= max_samples:
            break
        samples.append({
            "question": item["question"],
            "answer": item["answer"],
        })
    return samples


def format_prompt(question: str) -> str:
    """Format a GSM8K question as a prompt."""
    return f"Question: {question}\nLet's solve this step by step.\nAnswer:"


def extract_answer(text: str) -> Optional[int]:
    """Extract final numeric answer from generated text."""
    # Look for patterns like "#### 42" or "answer is 42" or final number
    patterns = [
        r"####\s*(-?\d+)",
        r"[Aa]nswer\s*(?:is|:)?\s*(-?\d+)",
        r"(?:=|equals?)\s*(-?\d+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return int(match.group(1))

    # Fallback: find last number in text
    numbers = re.findall(r"-?\d+", text)
    if numbers:
        return int(numbers[-1])
    return None


def evaluate_answer(prediction: Optional[int], ground_truth: str) -> bool:
    """Check if predicted answer matches ground truth."""
    if prediction is None:
        return False
    # Extract ground truth number
    gt_numbers = re.findall(r"-?\d+", ground_truth)
    if not gt_numbers:
        return False
    gt_answer = int(gt_numbers[-1])
    return prediction == gt_answer


# ============================================================
# Evaluation
# ============================================================

@torch.no_grad()
def evaluate_gsm8k(
    model: MultiParticleGPT2,
    tokenizer: GPT2TokenizerFast,
    samples: List[Dict],
    config: MPLRConfig,
    max_new_tokens: int = 128,
) -> Dict:
    """Evaluate multi-particle model on GSM8K."""
    model.eval()
    device = torch.device(config.device)
    model = model.to(device)

    correct = 0
    total = 0
    results = []

    for idx, sample in enumerate(samples):
        prompt = format_prompt(sample["question"])
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256)
        input_ids = inputs["input_ids"].to(device)

        # Expand to K particles
        B, L = input_ids.shape
        input_k = input_ids.unsqueeze(1).repeat(1, config.K, 1)  # (1, K, L)

        # Generate: autoregressive with multi-particle
        generated = input_ids.clone()
        for _ in range(max_new_tokens):
            # Forward through model
            output = model(input_k)
            next_logits = output["pooled_logits"][:, -1, :]  # (1, V)
            next_token = next_logits.argmax(dim=-1).unsqueeze(1)  # (1, 1)
            generated = torch.cat([generated, next_token], dim=1)

            # Update input for next step
            input_k = generated.unsqueeze(1).repeat(1, config.K, 1)

            if next_token.item() == tokenizer.eos_token_id:
                break

        generated_text = tokenizer.decode(generated[0], skip_special_tokens=True)
        pred_answer = extract_answer(generated_text)
        is_correct = evaluate_answer(pred_answer, sample["answer"])
        total += 1
        if is_correct:
            correct += 1

        results.append({
            "idx": idx,
            "question": sample["question"],
            "ground_truth": sample["answer"],
            "generated": generated_text,
            "predicted_answer": pred_answer,
            "correct": is_correct,
        })

        if (idx + 1) % 20 == 0:
            print(f"  Progress: {idx+1}/{len(samples)}, acc={correct/total:.3f}")

    accuracy = correct / total
    print(f"\n  GSM8K Accuracy: {accuracy:.4f} ({correct}/{total})")

    return {
        "accuracy": accuracy,
        "correct": correct,
        "total": total,
        "results": results,
    }


# ============================================================
# Main
# ============================================================

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Load GSM8K
    print("Loading GSM8K...")
    samples = load_gsm8k("test", max_samples=100)

    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    # Evaluate each model configuration
    configs = [
        ("NoCT", 4, None),
        ("CT", 4, None),
        ("BN", 4, 64),
        ("BN", 4, 128),
    ]

    all_results = {}

    for mode, K, bn in configs:
        print(f"\n{'='*50}")
        print(f"Evaluating: {mode} (K={K}, bn={bn})")
        print(f"{'='*50}")

        config = MPLRConfig(
            mode=mode, K=K, d_bottleneck=bn or 64, device=device
        )

        try:
            model = MultiParticleGPT2(config)
            # Load trained weights
            model_path = f"/root/results/multiparticle/{mode}_best.pt"
            if not os.path.exists(model_path):
                print(f"  WARNING: No checkpoint at {model_path}, skipping")
                continue

            state_dict = torch.load(model_path, map_location=device)
            # Filter out unexpected keys
            model_dict = model.state_dict()
            state_dict = {k: v for k, v in state_dict.items() if k in model_dict}
            model.load_state_dict(state_dict, strict=False)
            model = model.to(device).half()  # Use FP16 for generation speed

            result = evaluate_gsm8k(model, tokenizer, samples, config)
            result["mode"] = mode
            result["K"] = K
            result["d_bottleneck"] = bn
            all_results[f"{mode}_K{K}_bn{bn}"] = result

        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()

    # Save results
    output_path = "/root/results/multiparticle/gsm8k_results.json"
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2)

    # Summary
    print(f"\n{'='*50}")
    print("GSM8K Evaluation Summary")
    print(f"{'='*50}")
    for key, result in sorted(all_results.items()):
        print(f"  {key}: accuracy={result['accuracy']:.4f}")

    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
