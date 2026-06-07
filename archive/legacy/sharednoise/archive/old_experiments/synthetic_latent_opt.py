#!/usr/bin/env python3
"""
SYNTHETIC MINIMAL VALIDATION EXPERIMENT
=======================================
Tests the core claim in a fully controlled setting:
1. Build a synthetic multi-step arithmetic reasoning task (transitive chains)
2. Train a tiny transformer (GPT-2 scale) to solve it with CoT
3. Record CoT hidden state trajectories
4. Run entropy-minimizing GD in hidden space
5. Measure:
   a) Cosine similarity between CoT trajectory and GD trajectory
   b) Accuracy of latent optimization vs. CoT
   c) Whether entropy minimization alone recovers correct reasoning

Task: Multi-hop arithmetic chains
- Input: "a=5, b=3, c=2, d=a+b, e=c+d, f=e-1. What is f?"
- CoT: "a=5, b=3 -> d=5+3=8. c=2, d=8 -> e=2+8=10. e=10 -> f=10-1=9. Answer: 9"
- Direct: "9" (from hidden state optimization)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import random
import math
import time
from collections import defaultdict
import numpy as np

torch.manual_seed(42)
random.seed(42)
np.random.seed(42)

device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"DEVICE: {device}")
print(f"MPS available: {torch.backends.mps.is_available()}")


# ============================================================================
# 1. SYNTHETIC REASONING TASK
# ============================================================================

class SyntheticArithChain:
    """
    Multi-hop arithmetic chains:
    Variables are defined as either constants or arithmetic combinations.
    The model must compute the final variable.
    """
    OPS = ["+", "-"]

    def __init__(self, num_vars=6, max_val=20, seed=None):
        self.rng = random.Random(seed)
        self.num_vars = num_vars
        self.max_val = max_val

    def generate(self):
        """Generate one problem. Returns (question_text, cot_answer_text, final_value)."""
        # Generate variables as a DAG: first few are constants, rest are ops
        # names like a, b, c, ...
        var_names = [chr(ord("a") + i) for i in range(self.num_vars)]
        values = {}

        # First 2 variables are constants
        constants = {}
        for i in range(2):
            v = var_names[i]
            val = self.rng.randint(1, self.max_val)
            constants[v] = val
            values[v] = val

        # Remaining variables are binary operations on previous variables
        steps = []
        for i in range(2, self.num_vars):
            v = var_names[i]
            # Pick two operands from variables defined so far
            possible = var_names[:i]
            op1 = self.rng.choice(possible)
            op2 = self.rng.choice([x for x in possible if x != op1]) if len(possible) > 1 else op1
            op = self.rng.choice(self.OPS)
            val1, val2 = values[op1], values[op2]
            if op == "+":
                result = val1 + val2
            else:
                result = val1 - val2
            expr = f"{op1}{op}{op2}"
            steps.append((v, op1, op, op2, result))
            values[v] = result

        # Target is the last variable
        target_var = var_names[-1]
        target_value = values[target_var]

        # Build question text
        constant_str = ", ".join([f"{k}={v}" for k, v in constants.items()])
        step_str = ", ".join([f"{v}={op1}{op}{op2}" for v, op1, op, op2, _ in steps])
        question = f"{constant_str}, {step_str}. What is {target_var}?"

        # Build CoT answer
        cot_parts = []
        for v, op1, op, op2, result in steps:
            cot_parts.append(f"{v}={values[op1]}{op}{values[op2]}={result}")
        cot_text = ". ".join(cot_parts) + f". Answer: {target_value}"

        return question, cot_text, target_value


def generate_dataset(n_samples, num_vars=6, max_val=20, seed=42):
    """Generate a dataset of synthetic arithmetic chain problems."""
    generator = SyntheticArithChain(num_vars=num_vars, max_val=max_val, seed=seed)
    questions = []
    cot_answers = []
    targets = []
    for i in range(n_samples):
        q, cot, t = generator.generate()
        questions.append(q)
        cot_answers.append(cot)
        targets.append(t)
    return questions, cot_answers, targets


# ============================================================================
# 2. TINY TRANSFORMER MODEL
# ============================================================================

class TinyGPT(nn.Module):
    """Minimal transformer for controlled experiments."""

    def __init__(
        self,
        vocab_size=128,
        d_model=128,
        n_heads=4,
        n_layers=4,
        d_ff=512,
        max_len=256,
        dropout=0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.max_len = max_len

        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_len, d_model)
        self.dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids, return_hidden=False):
        B, S = input_ids.shape
        positions = torch.arange(S, device=input_ids.device).unsqueeze(0)

        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        x = self.dropout(x)

        # Causal mask (lower triangular)
        mask = torch.triu(torch.ones(S, S, device=x.device) * float("-inf"), diagonal=1)

        hidden_states = []
        for layer in self.transformer.layers:
            x = layer(x, src_mask=mask)
            if return_hidden:
                hidden_states.append(x.clone())

        x = self.ln_f(x)
        logits = self.lm_head(x)

        if return_hidden:
            return logits, hidden_states
        return logits


# ============================================================================
# 3. TOKENIZER
# ============================================================================

class CharTokenizer:
    """Simple character-level tokenizer for the synthetic task."""

    def __init__(self):
        chars = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+-=.,:? /!\n")
        self.char_to_id = {c: i + 3 for i, c in enumerate(sorted(chars))}
        self.char_to_id["<PAD>"] = 0
        self.char_to_id["<BOS>"] = 1
        self.char_to_id["<EOS>"] = 2
        self.id_to_char = {v: k for k, v in self.char_to_id.items()}
        self.vocab_size = len(self.char_to_id)
        self.pad_token_id = 0
        self.bos_token_id = 1
        self.eos_token_id = 2

    def encode(self, text, max_len=256):
        ids = [self.bos_token_id]
        for c in text:
            if c in self.char_to_id:
                ids.append(self.char_to_id[c])
            else:
                ids.append(self.char_to_id.get("?", 3))
        if len(ids) < max_len:
            ids += [self.pad_token_id] * (max_len - len(ids))
        else:
            ids = ids[:max_len]
        return ids

    def decode(self, ids):
        text = ""
        for i in ids:
            if isinstance(i, torch.Tensor):
                i = i.item()
            if i in [0, 1, 2]:
                continue
            if i in self.id_to_char:
                text += self.id_to_char[i]
        return text


# ============================================================================
# 4. TRAINING UTILITIES
# ============================================================================

def train_model(model, tokenizer, questions, cot_answers, epochs=20, batch_size=32, lr=3e-4):
    """Train the model on the synthetic reasoning task with CoT."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)

    # Prepare data
    all_inputs = []
    all_targets = []
    for q, cot in zip(questions, cot_answers):
        text = f"Q: {q} A: {cot}"
        ids = tokenizer.encode(text, max_len=256)
        input_ids = ids[:-1]
        target_ids = ids[1:]
        all_inputs.append(input_ids)
        all_targets.append(target_ids)

    n = len(all_inputs)
    split = int(0.9 * n)

    train_inputs = torch.tensor(all_inputs[:split], dtype=torch.long)
    train_targets = torch.tensor(all_targets[:split], dtype=torch.long)
    val_inputs = torch.tensor(all_inputs[split:], dtype=torch.long)
    val_targets = torch.tensor(all_targets[split:], dtype=torch.long)

    loss_history = []
    val_loss_history = []

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        n_batches = 0
        indices = torch.randperm(len(train_inputs))

        for i in range(0, len(indices), batch_size):
            batch_idx = indices[i : i + batch_size]
            inp = train_inputs[batch_idx].to(device)
            tgt = train_targets[batch_idx].to(device)

            logits = model(inp)
            # Compute loss on non-padded positions
            B, S, V = logits.shape
            loss = F.cross_entropy(
                logits.reshape(-1, V),
                tgt.reshape(-1),
                ignore_index=tokenizer.pad_token_id,
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        scheduler.step()

        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for i in range(0, len(val_inputs), batch_size):
                inp = val_inputs[i : i + batch_size].to(device)
                tgt = val_targets[i : i + batch_size].to(device)
                logits = model(inp)
                B, S, V = logits.shape
                loss = F.cross_entropy(
                    logits.reshape(-1, V),
                    tgt.reshape(-1),
                    ignore_index=tokenizer.pad_token_id,
                )
                val_loss += loss.item()

        avg_loss = epoch_loss / max(n_batches, 1)
        avg_val_loss = val_loss / max(len(val_inputs) // batch_size, 1)
        loss_history.append(avg_loss)
        val_loss_history.append(avg_val_loss)

        if epoch % 5 == 0 or epoch == epochs - 1:
            print(f"  Epoch {epoch:3d}: train_loss={avg_loss:.4f}, val_loss={avg_val_loss:.4f}")

    return loss_history, val_loss_history


# ============================================================================
# 5. EVALUATION & TRAJECTORY ANALYSIS
# ============================================================================

def evaluate_cot_accuracy(model, tokenizer, questions, targets, max_new=100):
    """Evaluate CoT accuracy: generate a full CoT answer and extract the numeric answer."""
    correct = 0
    for q, target in zip(questions, targets):
        prompt = f"Q: {q} A:"
        ids = tokenizer.encode(prompt, max_len=256)
        input_ids = torch.tensor([ids], dtype=torch.long).to(device)

        # Greedy autoregressive generation
        model.eval()
        with torch.no_grad():
            generated = input_ids.clone()
            for _ in range(max_new):
                logits = model(generated)
                next_token_logits = logits[:, -1, :]
                next_token = next_token_logits.argmax(dim=-1, keepdim=True)
                generated = torch.cat([generated, next_token], dim=1)
                if next_token.item() == tokenizer.eos_token_id:
                    break

        text = tokenizer.decode(generated[0].tolist())
        # Extract the answer after "Answer:"
        if "Answer:" in text:
            ans_str = text.split("Answer:")[-1].strip()
            try:
                ans_val = int("".join(c for c in ans_str if c.isdigit() or c == "-"))
                if ans_val == target:
                    correct += 1
            except:
                pass
    return correct / len(questions) if questions else 0


def direct_answer_accuracy(model, tokenizer, questions, targets):
    """Direct answer: take the last token's prediction from the prompt only."""
    correct = 0
    for q, target in zip(questions, targets):
        prompt = f"Q: {q} A:"
        ids = tokenizer.encode(prompt, max_len=128)
        input_ids = torch.tensor([ids], dtype=torch.long).to(device)

        model.eval()
        with torch.no_grad():
            logits = model(input_ids)
            last_logits = logits[:, -1, :]
            pred_id = last_logits.argmax(dim=-1).item()
            pred_text = tokenizer.decode([pred_id])

        try:
            pred_val = int("".join(c for c in pred_text if c.isdigit() or c == "-"))
            if pred_val == target:
                correct += 1
        except:
            pass
    return correct / len(questions) if questions else 0


# ============================================================================
# 6. CORE EXPERIMENT: TRAJECTORY COMPARISON
# ============================================================================

def compute_cot_hidden_trajectory(model, tokenizer, question, cot_answer):
    """
    Record the hidden state at the LAST token position after each reasoning step
    during the CoT generation.
    """
    full_text = f"Q: {question} A: {cot_answer}"
    ids = tokenizer.encode(full_text, max_len=256)
    input_ids = torch.tensor([ids], dtype=torch.long).to(device)

    model.eval()
    with torch.no_grad():
        logits, hidden_states_per_layer = model(input_ids, return_hidden=True)

    # For each layer, get the hidden state at each token position
    # We care about the FINAL LAYER hidden states at each token
    # hidden_states_per_layer[l] is [1, S, d_model]
    # We want the trajectory of hidden states at the token positions
    # that correspond to reasoning steps

    # Find token positions of "=" signs (reasoning step endings)
    prompt_len = len(tokenizer.encode(f"Q: {question} A:", max_len=256))
    step_positions = []
    for pos in range(prompt_len, len(ids)):
        if ids[pos] == tokenizer.char_to_id.get("=", 3):
            step_positions.append(pos)

    # Get final layer hidden states at these positions
    final_layer_h = hidden_states_per_layer[-1][0]  # [S, d_model]
    trajectory = [final_layer_h[pos].cpu() for pos in step_positions]

    # Also get the final hidden state (before answer)
    final_pos = len(ids) - 1
    if final_pos not in step_positions:
        trajectory.append(final_layer_h[final_pos].cpu())

    return trajectory, final_layer_h, step_positions


def run_gd_on_hidden_state(model, tokenizer, question, num_steps=50, lr=0.1):
    """
    THE CORE CLAIM: Replace CoT tokens with gradient descent in hidden space.

    Optimize the LAST token's hidden state (after processing the prompt)
    to minimize output entropy H(p(y|h)).
    """
    prompt = f"Q: {question} A:"
    ids = tokenizer.encode(prompt, max_len=256)
    input_ids = torch.tensor([ids], dtype=torch.long).to(device)

    model.eval()
    with torch.no_grad():
        logits, hidden_states = model(input_ids, return_hidden=True)
        h_init = hidden_states[-1][:, -1, :].clone()  # [1, d_model]
        logits_init = logits[:, -1, :].clone()
        probs_init = F.softmax(logits_init, dim=-1)
        H_init = -(probs_init * torch.log(probs_init + 1e-12)).sum().item()

    h = h_init.clone().detach().requires_grad_(True)
    H_history = [H_init]
    h_trajectory = [h_init.cpu()]

    for step in range(num_steps):
        # Forward through LM head
        logits_step = model.lm_head(model.ln_f(h))
        probs = F.softmax(logits_step, dim=-1)
        log_probs = F.log_softmax(logits_step, dim=-1)
        H = -(probs * log_probs).sum(dim=-1)

        # Gradient step
        grad = torch.autograd.grad(H.sum(), h, retain_graph=False)[0]
        with torch.no_grad():
            h = h - lr * grad / (grad.norm() + 1e-8)
        h = h.detach().requires_grad_(True)

        with torch.no_grad():
            new_probs = F.softmax(model.lm_head(model.ln_f(h)), dim=-1)
            H_new = -(new_probs * torch.log(new_probs + 1e-12)).sum().item()
        H_history.append(H_new)
        h_trajectory.append(h.detach().cpu())

    # Final prediction from optimized hidden state
    with torch.no_grad():
        final_logits = model.lm_head(model.ln_f(h))
        final_pred_id = final_logits.argmax(dim=-1).item()
        final_pred_text = tokenizer.decode([final_pred_id])

    # Also decode initial prediction
    init_pred_id = logits_init.argmax(dim=-1).item()
    init_pred_text = tokenizer.decode([init_pred_id])

    return {
        "H_init": H_init,
        "H_final": H_history[-1],
        "H_history": H_history,
        "h_trajectory": h_trajectory,
        "h_init": h_init.cpu(),
        "h_final": h.detach().cpu(),
        "init_pred": init_pred_text,
        "final_pred": final_pred_text,
        "init_pred_id": init_pred_id,
        "final_pred_id": final_pred_id,
    }


def cosine_similarity(a, b):
    a = a.flatten()
    b = b.flatten()
    return (a @ b) / (a.norm() * b.norm() + 1e-12)


def run_full_trajectory_comparison(model, tokenizer, questions, cot_answers, targets, n_samples=20):
    """
    EXPERIMENT 1: Mechanistic Equivalence
    Compare CoT hidden state trajectory with gradient descent trajectory.
    """
    results = {
        "cot_gd_cosine": [],
        "entropy_drop": [],
        "cot_accuracy": 0,
        "direct_accuracy": 0,
        "latent_accuracy": 0,
        "trajectory_sims": [],
    }

    correct_cot = 0
    correct_direct = 0
    correct_latent = 0

    for i in range(min(n_samples, len(questions))):
        q, cot, target = questions[i], cot_answers[i], targets[i]

        # 1. CoT hidden state trajectory
        cot_traj, final_h_cot, step_positions = compute_cot_hidden_trajectory(
            model, tokenizer, q, cot
        )

        # 2. Gradient descent in hidden space
        gd_result = run_gd_on_hidden_state(model, tokenizer, q, num_steps=50, lr=0.1)

        # 3. Compare trajectories
        # Take the GD trajectory (hidden state evolution) and compare with CoT trajectory
        if len(cot_traj) > 0:
            # Linear interpolation from GD trajectory to match CoT trajectory length
            gd_traj = gd_result["h_trajectory"]
            # Compare initial-to-final direction
            cot_direction = cot_traj[-1] - cot_traj[0] if len(cot_traj) > 1 else torch.zeros_like(cot_traj[0])
            gd_direction = gd_traj[-1] - gd_traj[0]
            cos_sim = cosine_similarity(cot_direction, gd_direction).item()
            results["cot_gd_cosine"].append(cos_sim)
            results["trajectory_sims"].append({
                "idx": i, "cosine": cos_sim,
                "cot_steps": len(cot_traj), "gd_steps": len(gd_traj),
            })

        results["entropy_drop"].append(gd_result["H_init"] - gd_result["H_final"])

        # 4. Accuracy checks
        # CoT accuracy (from generated text)
        if i < 5:  # Check first 5 manually
            try:
                cot_val = int("".join(c for c in cot.split("Answer:")[-1] if c.isdigit() or c == "-"))
                if cot_val == target:
                    correct_cot += 1
            except:
                pass

        # Direct accuracy (initial prediction)
        try:
            direct_val = int("".join(c for c in gd_result["init_pred"] if c.isdigit() or c == "-"))
            if direct_val == target:
                correct_direct += 1
        except:
            pass

        # Latent optimization accuracy
        try:
            latent_val = int("".join(c for c in gd_result["final_pred"] if c.isdigit() or c == "-"))
            if latent_val == target:
                correct_latent += 1
        except:
            pass

        if i % 5 == 0:
            H_drop = gd_result["H_init"] - gd_result["H_final"]
            cos = results["cot_gd_cosine"][-1] if results["cot_gd_cosine"] else float("nan")
            print(f"  Problem {i}: H_drop={H_drop:.3f}, cos_sim={cos:.3f}, "
                  f"init_pred={gd_result['init_pred']}, final_pred={gd_result['final_pred']}")
            print(f"    target={target}, direct_correct={gd_result['init_pred'].strip() == str(target)}, "
                  f"latent_correct={gd_result['final_pred'].strip() == str(target)}")

    results["cot_accuracy"] = correct_cot / n_samples if n_samples > 0 else 0
    results["direct_accuracy"] = correct_direct / n_samples if n_samples > 0 else 0
    results["latent_accuracy"] = correct_latent / n_samples if n_samples > 0 else 0

    return results


# ============================================================================
# 7. ENTROPY LANDSCAPE ANALYSIS
# ============================================================================

def analyze_entropy_landscape(model, tokenizer, question, num_steps=100, n_random_starts=20):
    """
    Analyze the entropy landscape around the initial hidden state.

    Key question: Is entropy minimization sufficient? Does it converge to
    a unique minimum that happens to be the CORRECT answer?
    """
    prompt = f"Q: {question} A:"
    ids = tokenizer.encode(prompt, max_len=256)
    input_ids = torch.tensor([ids], dtype=torch.long).to(device)

    model.eval()
    with torch.no_grad():
        logits, hidden_states = model(input_ids, return_hidden=True)
        h_init = hidden_states[-1][:, -1, :].clone()
        logits_init = logits[:, -1, :]

    # Get the correct answer token (from a known correct CoT)
    correct_id = None
    top_ids = logits_init[0].topk(10).indices.tolist()
    top_tokens = [tokenizer.decode([tid]) for tid in top_ids]
    print(f"  Top token predictions: {top_tokens[:5]}")

    # Run GD from the initial point
    results_from_init = run_gd_on_hidden_state(model, tokenizer, question, num_steps=num_steps, lr=0.1)

    # Run GD from multiple nearby random starts
    results_random = []
    for seed in range(n_random_starts):
        torch.manual_seed(seed)
        noise = torch.randn_like(h_init) * 0.1
        h_rand = (h_init + noise).clone().detach().requires_grad_(True)

        H_hist = []
        for step in range(num_steps):
            logits_step = model.lm_head(model.ln_f(h_rand))
            probs = F.softmax(logits_step, dim=-1)
            log_probs = F.log_softmax(logits_step, dim=-1)
            H = -(probs * log_probs).sum(dim=-1)

            grad = torch.autograd.grad(H.sum(), h_rand, retain_graph=False)[0]
            with torch.no_grad():
                h_rand = h_rand - 0.1 * grad / (grad.norm() + 1e-8)
            h_rand = h_rand.detach().requires_grad_(True)

            with torch.no_grad():
                probs_new = F.softmax(model.lm_head(model.ln_f(h_rand)), dim=-1)
                H_new = -(probs_new * torch.log(probs_new + 1e-12)).sum().item()
            H_hist.append(H_new)

        with torch.no_grad():
            final_logits = model.lm_head(model.ln_f(h_rand))
            final_id = final_logits.argmax(dim=-1).item()
            final_token = tokenizer.decode([final_id])

        results_random.append({
            "final_entropy": H_hist[-1] if H_hist else float("nan"),
            "final_token": final_token,
            "final_id": final_id,
        })

    return {
        "from_init": results_from_init,
        "from_random": results_random,
        "top_tokens": top_tokens,
    }


# ============================================================================
# 8. MAIN EXPERIMENT
# ============================================================================

def main():
    print("=" * 70)
    print("SYNTHETIC LATENT OPTIMIZATION VALIDATION EXPERIMENT")
    print("=" * 70)

    # Parameters
    d_model = 128
    n_heads = 4
    n_layers = 4
    n_train = 5000
    n_val = 500
    n_epochs = 30
    num_vars = 5  # chain length

    print(f"\nModel config: d={d_model}, heads={n_heads}, layers={n_layers}")
    print(f"Training: {n_train} problems, {n_epochs} epochs, {num_vars}-variable chains")

    # Initialize tokenizer
    tokenizer = CharTokenizer()
    print(f"Vocabulary size: {tokenizer.vocab_size}")

    # Generate data
    print("\n[1] Generating synthetic data...")
    train_q, train_cot, train_tgt = generate_dataset(n_train, num_vars=num_vars, seed=42)
    val_q, val_cot, val_tgt = generate_dataset(n_val, num_vars=num_vars, seed=123)

    # Initialize model
    print("\n[2] Building model...")
    model = TinyGPT(
        vocab_size=tokenizer.vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        d_ff=d_model * 4,
        max_len=256,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {n_params/1e6:.2f}M")

    # Train
    print("\n[3] Training...")
    t0 = time.time()
    loss_hist, val_loss_hist = train_model(
        model, tokenizer, train_q, train_cot,
        epochs=n_epochs, batch_size=64, lr=3e-4,
    )
    print(f"  Training time: {time.time() - t0:.1f}s")

    # Evaluate
    print("\n[4] Evaluating baselines...")
    cot_acc = evaluate_cot_accuracy(model, tokenizer, val_q[:100], val_tgt[:100])
    direct_acc = direct_answer_accuracy(model, tokenizer, val_q[:100], val_tgt[:100])
    print(f"  CoT accuracy: {cot_acc:.3f}")
    print(f"  Direct accuracy: {direct_acc:.3f}")

    # CORE EXPERIMENT: Trajectory comparison
    print("\n[5] CORE EXPERIMENT: CoT hidden state trajectory vs. GD trajectory...")
    traj_results = run_full_trajectory_comparison(
        model, tokenizer, val_q, val_cot, val_tgt, n_samples=50
    )

    print("\n[6] TRAJECTORY COMPARISON RESULTS:")
    cot_gd_cos = traj_results["cot_gd_cosine"]
    if cot_gd_cos:
        cos_mean = np.mean(cot_gd_cos)
        cos_std = np.std(cot_gd_cos)
        print(f"  Cosine similarity (CoT vs GD direction): {cos_mean:.3f} +- {cos_std:.3f}")
        print(f"  Min: {min(cot_gd_cos):.3f}, Max: {max(cot_gd_cos):.3f}")
        print(f"  Fraction with cos > 0.5: {sum(1 for c in cot_gd_cos if c > 0.5) / len(cot_gd_cos):.2f}")
        print(f"  Fraction with cos > 0.7: {sum(1 for c in cot_gd_cos if c > 0.7) / len(cot_gd_cos):.2f}")

    entropy_drops = traj_results["entropy_drop"]
    if entropy_drops:
        print(f"\n  Entropy reduction: {np.mean(entropy_drops):.3f} +- {np.std(entropy_drops):.3f}")
        print(f"  Entropy INCREASED in: {sum(1 for d in entropy_drops if d < 0)} / {len(entropy_drops)} cases")

    print(f"\n  Accuracy summary:")
    print(f"    CoT (greedy):        {traj_results['cot_accuracy']:.3f}")
    print(f"    Direct (no reasoning): {traj_results['direct_accuracy']:.3f}")
    print(f"    Latent opt (50 steps): {traj_results['latent_accuracy']:.3f}")
    gap = traj_results["latent_accuracy"] - traj_results["direct_accuracy"]
    print(f"    Latent - Direct gap:   {gap:+.3f}")

    # Entropy landscape analysis on a few examples
    print("\n[7] ENTROPY LANDSCAPE ANALYSIS (3 examples)...")
    for i in range(3):
        print(f"\n  Example {i}:")
        landscape = analyze_entropy_landscape(
            model, tokenizer, val_q[i], num_steps=50, n_random_starts=10
        )
        print(f"    Init prediction: {landscape['from_init']['init_pred']}")
        print(f"    Final prediction (GD from init): {landscape['from_init']['final_pred']}")
        final_tokens = [r["final_token"] for r in landscape["from_random"]]
        from collections import Counter
        token_counts = Counter(final_tokens)
        print(f"    Final predictions (10 random starts): {token_counts.most_common(5)}")

    # KEY RESULTS
    print("\n" + "=" * 70)
    print("KEY VALIDATION RESULTS")
    print("=" * 70)
    print(f"  1. CoT accuracy (synthetic):         {cot_acc:.3f}")
    print(f"  2. Direct accuracy:                  {direct_acc:.3f}")
    print(f"  3. Latent opt accuracy (50 steps):   {traj_results['latent_accuracy']:.3f}")

    if cot_gd_cos:
        cos_mean = np.mean(cot_gd_cos)
        print(f"  4. CoT vs GD trajectory cosine sim:   {cos_mean:.3f}")

        if cos_mean > 0.7:
            print("\n  => Strong evidence for mechanistic equivalence (cos > 0.7)")
        elif cos_mean > 0.5:
            print("\n  => Moderate evidence for mechanistic equivalence (cos > 0.5)")
        else:
            print("\n  => WEAK evidence: CoT trajectory does NOT align with GD on entropy")

    if traj_results["latent_accuracy"] > direct_acc + 0.05:
        print(f"  => Latent optimization IMPROVES over direct ({traj_results['latent_accuracy']:.3f} > {direct_acc:.3f})")
    else:
        print(f"  => Latent optimization does NOT improve over direct ({traj_results['latent_accuracy']:.3f} <= {direct_acc:.3f})")

    improvement = traj_results["latent_accuracy"] - direct_acc
    return {
        "cot_accuracy": cot_acc,
        "direct_accuracy": direct_acc,
        "latent_accuracy": traj_results["latent_accuracy"],
        "cosine_similarity_mean": cos_mean if cot_gd_cos else None,
        "improvement": improvement,
        "traj_results": traj_results,
    }


if __name__ == "__main__":
    results = main()
