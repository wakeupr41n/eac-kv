#!/usr/bin/env python3
"""
MINIMAL VALIDATION EXPERIMENT: Latent Optimization for Reasoning
===============================================================
Tests the core claim: Can gradient descent on the final hidden state,
minimizing output entropy, recover CoT-level reasoning?

Design (single RTX 4090 equivalent, runs on MPS):
- Model: SmolLM2-360M-Instruct (small, instruction-tuned, fits MPS)
- Tasks: 20 GSM8K test problems
- Baselines: Direct answer, CoT greedy, CoT @3 self-consistency
- Method: Entropy-minimizing gradient descent in final hidden state
- Sweep: {0, 5, 10, 20, 50} gradient steps.

Key metric: Exact match accuracy.
"""

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
import re
import time
from dataclasses import dataclass
from typing import Optional

torch.manual_seed(42)
device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Using device: {device}")


# ---------------------------------------------------------------------------
# 1. Load model and data
# ---------------------------------------------------------------------------

def load_model(model_name: str = "HuggingFaceTB/SmolLM2-360M-Instruct"):
    """Load a small instruction-tuned model."""
    print(f"Loading {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float32,
        device_map=None,
        trust_remote_code=True,
    ).to(device)
    model.eval()
    print(f"  Model params: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")
    return model, tokenizer


def load_gsm8k_subset(n: int = 20):
    """Load n problems from GSM8K test set."""
    ds = load_dataset("gsm8k", "main", split="test")
    ds = ds.select(range(min(n, len(ds))))
    return ds


# ---------------------------------------------------------------------------
# 2. Answer extraction
# ---------------------------------------------------------------------------

def extract_answer(text: str) -> Optional[float]:
    """Extract the final numeric answer from GSM8K-style text."""
    patterns = [
        r"The answer is (\d+[\.,]?\d*)",
        r"answer is (\d+[\.,]?\d*)",
        r"=\s*(\d+[\.,]?\d*)",
        r"(\d+[\.,]?\d*)$",
        r"#### (\d+[\.,]?\d*)",
    ]
    for pat in patterns:
        matches = re.findall(pat, text, re.IGNORECASE)
        if matches:
            val = matches[-1].replace(",", "").replace(" ", "")
            try:
                return float(val)
            except ValueError:
                continue
    numbers = re.findall(r"(\d+[\.,]?\d*)", text)
    if numbers:
        try:
            return float(numbers[-1].replace(",", "").replace(" ", ""))
        except ValueError:
            pass
    return None


def extract_gsm8k_ground_truth(answer_text: str) -> Optional[float]:
    """GSM8K answers are in the format '#### 123'."""
    match = re.search(r"####\s*(\d+[\.,]?\d*)", answer_text)
    if match:
        return float(match.group(1).replace(",", ""))
    try:
        return float(answer_text.strip().replace(",", ""))
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# 3. Core algorithm: Entropy-minimizing latent optimization
# ---------------------------------------------------------------------------

def latent_optimize(
    model,
    tokenizer,
    prompt: str,
    num_steps: int = 20,
    lr: float = 0.01,
    noise_scale: float = 0.0,
    verbose: bool = False,
):
    """
    THE CORE METHOD:
    1. Forward pass through the full model with the prompt (no CoT tokens generated).
    2. Extract the final hidden state at the LAST token position.
    3. Run gradient descent on that hidden state to MINIMIZE output entropy.
    4. Decode the optimized hidden state to get the answer.

    Args:
        model: HuggingFace causal LM
        tokenizer: tokenizer
        prompt: input text (question)
        num_steps: number of gradient steps
        lr: learning rate for hidden state optimization
        noise_scale: optional Gaussian noise std to add per step (for exploration)
        verbose: print progress

    Returns:
        dict with: optimized_text, initial_text, entropy_history, cosine_dist_history
    """
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    seq_len = inputs["input_ids"].shape[1]

    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)
        # Get the final hidden state at the LAST token
        # model.base_model.layers[-1] output OR model.lm_head input
        # For most HF models, outputs.hidden_states[-1] is the last layer output
        h_final = outputs.hidden_states[-1][:, -1, :]  # [1, d_model]
        logits_initial = outputs.logits[:, -1, :]  # [1, vocab_size]
        probs_initial = F.softmax(logits_initial, dim=-1)
        entropy_initial = -(probs_initial * torch.log(probs_initial + 1e-12)).sum(dim=-1).item()

    h_initial = h_final.clone()

    # The hidden state we optimize: a detached copy
    h = h_final.clone().detach().requires_grad_(True)

    entropy_history = [entropy_initial]
    cosine_dist_history = [0.0]
    pred_history = []

    for step in range(num_steps):
        # Forward pass through LM head only
        # logits = h @ W_head^T + b_head
        # We use the model's lm_head directly
        logits = model.lm_head(h)  # [1, vocab_size]

        # Compute entropy H = -sum p(y) log p(y)
        probs = F.softmax(logits, dim=-1)
        log_probs = F.log_softmax(logits, dim=-1)
        entropy = -(probs * log_probs).sum(dim=-1)

        # Gradient step: minimize entropy
        grad = torch.autograd.grad(entropy.sum(), h, retain_graph=False)[0]

        with torch.no_grad():
            h = h - lr * grad / (grad.norm() + 1e-8)

        h = h.detach().requires_grad_(True)

        # Track
        with torch.no_grad():
            new_probs = F.softmax(model.lm_head(h), dim=-1)
            new_entropy = -(new_probs * torch.log(new_probs + 1e-12)).sum(dim=-1).item()
            cos_dist = 1.0 - F.cosine_similarity(h, h_initial, dim=-1).item()
            top1_id = new_probs.argmax(dim=-1).item()
            top1_token = tokenizer.decode([top1_id])
            entropy_history.append(new_entropy)
            cosine_dist_history.append(cos_dist)
            pred_history.append(top1_token)

    # Decode the optimized hidden state
    with torch.no_grad():
        final_logits = model.lm_head(h)
        final_token_id = final_logits.argmax(dim=-1).item()

    # Generate a full answer by appending the optimized token and decoding
    # Actually, let's generate a few tokens from the optimized state for a complete answer
    with torch.no_grad():
        # Create a new input_ids ending with the optimized token
        optimized_text = tokenizer.decode([final_token_id])

    return {
        "initial_entropy": entropy_initial,
        "final_entropy": entropy_history[-1],
        "entropy_history": entropy_history,
        "cosine_dist_history": cosine_dist_history,
        "pred_history": pred_history,
        "optimized_token": optimized_text,
        "final_logits": final_logits,
    }


# ---------------------------------------------------------------------------
# 4. CoT baselines
# ---------------------------------------------------------------------------

def run_cot(model, tokenizer, question: str, num_beams: int = 1):
    """Standard Chain-of-Thought: generate reasoning + answer."""
    cot_prompt = f"Question: {question}\n\nLet's think step by step.\n"
    inputs = tokenizer(cot_prompt, return_tensors="pt", truncation=True, max_length=1024)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=(num_beams == 1),
            temperature=0.0 if num_beams == 1 else 0.7,
            num_beams=num_beams,
            num_return_sequences=1,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    # Remove the prompt
    if text.startswith(cot_prompt):
        text = text[len(cot_prompt):]
    return text


def run_cot_sc(model, tokenizer, question: str, n_samples: int = 8):
    """CoT with self-consistency: generate n chains, majority vote."""
    cot_prompt = f"Question: {question}\n\nLet's think step by step.\n"
    inputs = tokenizer(cot_prompt, return_tensors="pt", truncation=True, max_length=1024)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    answers = []
    for _ in range(n_samples):
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=True,
                temperature=0.7,
                top_p=0.95,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        ans = extract_answer(text)
        if ans is not None:
            answers.append(ans)

    if not answers:
        return None
    # Majority vote (for numeric answers, we use the most common)
    from collections import Counter
    counter = Counter(answers)
    return counter.most_common(1)[0][0]


def run_direct(model, tokenizer, question: str):
    """Direct answer (no CoT)."""
    direct_prompt = f"Question: {question}\n\nAnswer:"
    inputs = tokenizer(direct_prompt, return_tensors="pt", truncation=True, max_length=1024)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=64,
            do_sample=False,
            temperature=0.0,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    if text.startswith(direct_prompt):
        text = text[len(direct_prompt):]
    return text


# ---------------------------------------------------------------------------
# 5. Latent Optimization: Full generation variant
# ---------------------------------------------------------------------------

def latent_optimize_with_generation(
    model,
    tokenizer,
    prompt: str,
    num_steps: int = 20,
    lr: float = 0.01,
    gen_tokens: int = 64,
):
    """
    Variant: Optimize hidden state, then generate a full answer from it.
    This is fairer than just decoding one token.
    """
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)
        h_initial = outputs.hidden_states[-1][:, -1, :].clone()

    h = h_initial.clone().detach().requires_grad_(True)

    for step in range(num_steps):
        logits = model.lm_head(h)
        probs = F.softmax(logits, dim=-1)
        log_probs = F.log_softmax(logits, dim=-1)
        entropy = -(probs * log_probs).sum(dim=-1)
        grad = torch.autograd.grad(entropy.sum(), h, retain_graph=False)[0]
        with torch.no_grad():
            h = h - lr * grad / (grad.norm() + 1e-8)
        h = h.detach().requires_grad_(True)

    # Now we need to "inject" this optimized hidden state back into the model
    # to continue generation. This requires a forward hook or past_key_values.
    #
    # SIMPLER APPROACH: Use the optimized hidden state directly as the
    # first token's hidden state, then let the model generate normally.
    # We do this by computing the logits from the optimized state and
    # feeding the argmax token as input to standard generation.

    with torch.no_grad():
        final_logits = model.lm_head(h)
        first_token_id = final_logits.argmax(dim=-1)

    # Append the optimized token to the prompt and generate normally
    new_input_ids = torch.cat([inputs["input_ids"], first_token_id.unsqueeze(0)], dim=1)
    new_attention_mask = torch.cat([inputs["attention_mask"], torch.ones(1, 1, device=device)], dim=1)

    with torch.no_grad():
        gen_outputs = model.generate(
            input_ids=new_input_ids,
            attention_mask=new_attention_mask,
            max_new_tokens=gen_tokens,
            do_sample=False,
            temperature=0.0,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    full_text = tokenizer.decode(gen_outputs[0], skip_special_tokens=True)
    # Return only the generated part (after the prompt)
    prompt_len = len(tokenizer.decode(inputs["input_ids"][0], skip_special_tokens=True))
    generated = full_text[prompt_len:]
    return generated


# ---------------------------------------------------------------------------
# 6. Main experiment
# ---------------------------------------------------------------------------

def run_experiment(
    model,
    tokenizer,
    dataset,
    latent_steps_list=[0, 5, 10, 20, 50],
    n_problems: int = 20,
):
    """Run the full experiment."""
    results = {
        "direct": {"correct": 0, "total": 0, "answers": []},
        "cot_greedy": {"correct": 0, "total": 0, "answers": []},
        "cot_sc3": {"correct": 0, "total": 0, "answers": []},
    }
    for steps in latent_steps_list:
        results[f"latent_{steps}"] = {"correct": 0, "total": 0, "answers": [], "entropy_drops": []}

    for i, item in enumerate(dataset):
        if i >= n_problems:
            break

        question = item["question"]
        gt_answer = extract_gsm8k_ground_truth(item["answer"])
        if gt_answer is None:
            continue

        print(f"\n--- Problem {i+1} ---")
        print(f"Q: {question[:100]}...")
        print(f"GT: {gt_answer}")

        # Direct baseline
        direct_text = run_direct(model, tokenizer, question)
        direct_ans = extract_answer(direct_text)
        direct_correct = (direct_ans is not None and abs(direct_ans - gt_answer) < 1e-6)
        results["direct"]["total"] += 1
        results["direct"]["correct"] += int(direct_correct)
        results["direct"]["answers"].append((direct_ans, direct_correct))
        print(f"  Direct: ans={direct_ans}, correct={direct_correct}")

        # CoT greedy baseline
        cot_text = run_cot(model, tokenizer, question)
        cot_ans = extract_answer(cot_text)
        cot_correct = (cot_ans is not None and abs(cot_ans - gt_answer) < 1e-6)
        results["cot_greedy"]["total"] += 1
        results["cot_greedy"]["correct"] += int(cot_correct)
        results["cot_greedy"]["answers"].append((cot_ans, cot_correct))
        print(f"  CoT greedy: ans={cot_ans}, correct={cot_correct}")

        # CoT self-consistency @3
        cot_sc_ans = run_cot_sc(model, tokenizer, question, n_samples=3)
        cot_sc_correct = (cot_sc_ans is not None and abs(cot_sc_ans - gt_answer) < 1e-6)
        results["cot_sc3"]["total"] += 1
        results["cot_sc3"]["correct"] += int(cot_sc_correct)
        results["cot_sc3"]["answers"].append((cot_sc_ans, cot_sc_correct))
        print(f"  CoT SC@3: ans={cot_sc_ans}, correct={cot_sc_correct}")

        # Latent optimization for each step count
        direct_prompt = f"Question: {question}\n\nLet's think step by step.\n"
        for steps in latent_steps_list:
            if steps == 0:
                # Just use the hidden state as-is + generation
                gen_text = latent_optimize_with_generation(
                    model, tokenizer, direct_prompt, num_steps=0, gen_tokens=128
                )
            else:
                gen_text = latent_optimize_with_generation(
                    model, tokenizer, direct_prompt, num_steps=steps, lr=0.02, gen_tokens=128
                )
            ans = extract_answer(gen_text)
            correct = (ans is not None and abs(ans - gt_answer) < 1e-6)
            results[f"latent_{steps}"]["total"] += 1
            results[f"latent_{steps}"]["correct"] += int(correct)
            results[f"latent_{steps}"]["answers"].append((ans, correct))
            status = "CORRECT" if correct else "WRONG"
            print(f"  LatentOpt({steps} steps): ans={ans}, {status}")

    # Print summary
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    for method, data in results.items():
        if data["total"] > 0:
            acc = data["correct"] / data["total"] * 100
            print(f"  {method:20s}: {acc:5.1f}% ({data['correct']}/{data['total']})")

    return results


# ---------------------------------------------------------------------------
# 7. Detailed entropy trajectory analysis
# ---------------------------------------------------------------------------

def analyze_entropy_trajectories(model, tokenizer, dataset, n_problems: int = 5):
    """Deep dive: measure entropy reduction during latent optimization."""
    print("\n" + "=" * 60)
    print("ENTROPY TRAJECTORY ANALYSIS")
    print("=" * 60)

    for i, item in enumerate(dataset):
        if i >= n_problems:
            break
        question = item["question"]
        prompt = f"Question: {question}\n\nLet's think step by step.\n"

        result = latent_optimize(
            model, tokenizer, prompt, num_steps=50, lr=0.02, verbose=False
        )
        print(f"\nProblem {i+1}: Entropy {result['initial_entropy']:.3f} -> {result['final_entropy']:.3f} "
              f"(drop: {result['initial_entropy'] - result['final_entropy']:.3f})")
        print(f"  Cos dist from init: {result['cosine_dist_history'][-1]:.4f}")
        print(f"  Top preds (start): {result['pred_history'][:3]}")
        print(f"  Top preds (end): {result['pred_history'][-3:]}")


if __name__ == "__main__":
    start = time.time()

    # Load model
    model, tokenizer = load_model("HuggingFaceTB/SmolLM2-360M-Instruct")

    # Load data
    dataset = load_gsm8k_subset(n=30)

    # Run experiment
    results = run_experiment(
        model, tokenizer, dataset,
        latent_steps_list=[0, 5, 10, 20, 50],
        n_problems=20,
    )

    # Entropy analysis
    analyze_entropy_trajectories(model, tokenizer, dataset, n_problems=5)

    elapsed = time.time() - start
    print(f"\nTotal time: {elapsed:.1f}s")
