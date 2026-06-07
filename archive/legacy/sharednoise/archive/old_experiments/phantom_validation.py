"""
MINIMAL VALIDATION EXPERIMENT v2: Phantom Reasoning
Runs on Apple M5 MPS. Uses open-access models only.

Tests the core claim: Pretrained LMs encode reasoning-relevant information in
late-layer hidden states during zero-shot (no CoT) forward passes on GSM8K.

Method: Logit Lens — project intermediate hidden states into vocabulary space
via the unembedding matrix. If late-layer representations better encode the
correct answer than early layers, this is evidence of latent reasoning.

This is the fastest test — no patching, just forward passes and projection.
"""

import torch
import torch.nn.functional as F
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from collections import defaultdict
import json
import os
import sys

# === CONFIG ===
# Use open-access model (no HF auth needed)
MODEL_NAME = "Qwen/Qwen2.5-1.5B"  # Open access, 1.5B params
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Device: {DEVICE}")

N_EXAMPLES = 40  # Small batch for validation speed
MAX_NEW_TOKENS = 8

# === PROMPT ===
ZERO_SHOT_PROMPT = """Answer with ONLY the final number. Do NOT show work.

Q: {question}
A:"""


def load_model():
    print(f"Loading {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        trust_remote_code=True,
        output_hidden_states=True,
    )
    model = model.to(DEVICE)
    model.eval()

    n_layers = model.config.num_hidden_layers
    d_model = model.config.hidden_size
    print(f"  {n_layers} layers, d_model={d_model}")
    return model, tokenizer, n_layers


def extract_number(text):
    import re
    numbers = re.findall(r'-?\d+\.?\d*', text)
    return numbers[-1] if numbers else None


def run_logit_lens_experiment():
    """Logit Lens: project hidden states at each layer to vocabulary."""
    model, tokenizer, n_layers = load_model_and_tokenizer()

    print(f"Loading GSM8K ({N_EXAMPLES} examples)...")
    dataset = load_dataset("gsm8k", "main", split="test", trust_remote_code=True)
    examples = dataset.select(range(N_EXAMPLES))

    lm_head = model.lm_head.weight  # [vocab, d_model]
    final_norm = model.model.norm

    # For each example, collect logit lens projections
    all_layer_ranks = defaultdict(list)  # layer -> [rank of correct answer]
    all_layer_probs = defaultdict(list)  # layer -> [prob of correct answer]
    all_layer_top1_match = defaultdict(list)  # layer -> [does top1 match answer?]

    correct_count = 0

    for ex_idx, ex in enumerate(examples):
        question = ex["question"]
        true_answer = ex["answer"].split("####")[-1].strip()

        prompt = ZERO_SHOT_PROMPT.format(question=question)
        full_text = prompt + " " + true_answer

        inputs = tokenizer(full_text, return_tensors="pt").to(DEVICE)
        input_ids = inputs["input_ids"][0]

        # Tokenize the answer to know where to look
        answer_tokens = tokenizer(" " + true_answer, add_special_tokens=False)
        answer_ids = answer_tokens["input_ids"]
        answer_len = len(answer_ids)

        if answer_len == 0:
            continue

        # Positions that predict the answer tokens
        answer_start = len(input_ids) - answer_len
        answer_positions = list(range(answer_start - 1, len(input_ids) - 1))

        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)
            hidden_states = outputs.hidden_states  # (n_layers+1,) each [1, seq, d]

            for layer_idx, hs in enumerate(hidden_states):
                if layer_idx == n_layers:  # Skip final post-norm output
                    continue

                # Apply final layer norm
                hs_normed = final_norm(hs[0])  # [seq, d]

                # Project to vocabulary
                logits = hs_normed @ lm_head.T  # [seq, vocab]

                # For each answer position, check rank of correct token
                for pos_idx, seq_pos in enumerate(answer_positions):
                    if seq_pos >= logits.shape[0]:
                        continue
                    target_id = answer_ids[min(pos_idx, len(answer_ids) - 1)]

                    token_logits = logits[seq_pos]
                    probs = F.softmax(token_logits, dim=-1)

                    # Rank of correct answer
                    sorted_probs, sorted_indices = torch.sort(probs, descending=True)
                    rank = (sorted_indices == target_id).nonzero(as_tuple=True)[0]
                    if len(rank) > 0:
                        rank_val = rank[0].item() + 1
                    else:
                        rank_val = len(sorted_indices)

                    all_layer_ranks[layer_idx].append(rank_val)
                    all_layer_probs[layer_idx].append(probs[target_id].item())

                    # Top-1 match?
                    top1 = sorted_indices[0].item() == target_id.item()
                    all_layer_top1_match[layer_idx].append(top1)

    # Check direct answer accuracy
    for ex_idx, ex in enumerate(examples):
        question = ex["question"]
        true_answer = ex["answer"].split("####")[-1].strip()
        prompt = ZERO_SHOT_PROMPT.format(question=question)

        inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            outputs = model.generate(
                **inputs, max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False, pad_token_id=tokenizer.pad_token_id,
            )
        pred = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        pred_num = extract_number(pred)
        true_num = extract_number(true_answer)
        if pred_num and true_num and abs(float(pred_num) - float(true_num)) < 1e-6:
            correct_count += 1

    zero_shot_acc = correct_count / N_EXAMPLES * 100
    print(f"\nZero-shot accuracy: {zero_shot_acc:.1f}% ({correct_count}/{N_EXAMPLES})")

    # === ANALYSIS ===
    print("\n" + "="*70)
    print("LOGIT LENS RESULTS")
    print("="*70)

    print(f"\n{'Layer':<8s} {'Frac':<8s} {'Mean Rank':>10s} {'Mean Prob':>10s} {'Top1%':>10s}")
    print("-" * 52)

    early_ranks, late_ranks, mid_ranks = [], [], []
    early_probs, late_probs, mid_probs = [], [], []

    for layer_idx in sorted(all_layer_ranks.keys()):
        ranks = all_layer_ranks[layer_idx]
        probs = all_layer_probs[layer_idx]
        top1s = all_layer_top1_match[layer_idx]

        frac = layer_idx / n_layers
        mean_rank = np.mean(ranks)
        mean_prob = np.mean(probs)
        top1_pct = np.mean(top1s) * 100

        print(f"  L{layer_idx:<7d} {frac:<8.2f} {mean_rank:10.1f} {mean_prob:10.6f} {top1_pct:9.1f}%")

        if frac < 0.33:
            early_ranks.extend(ranks)
            early_probs.extend(probs)
        elif frac < 0.60:
            mid_ranks.extend(ranks)
            mid_probs.extend(probs)
        elif frac < 0.85:
            late_ranks.extend(ranks)
            late_probs.extend(probs)

    print(f"\n--- Summary by region ---")
    print(f"  Early  (0-33%):  mean_rank={np.mean(early_ranks):.1f}, mean_prob={np.mean(early_probs):.6f}")
    print(f"  Mid    (33-60%): mean_rank={np.mean(mid_ranks):.1f}, mean_prob={np.mean(mid_probs):.6f}")
    print(f"  Late   (60-85%): mean_rank={np.mean(late_ranks):.1f}, mean_prob={np.mean(late_probs):.6f}")

    if late_ranks and early_ranks:
        rank_improvement = np.mean(early_ranks) - np.mean(late_ranks)
        prob_improvement = np.mean(late_probs) - np.mean(early_probs)
        print(f"\n  Early->Late rank improvement: {rank_improvement:.1f} positions")
        print(f"  Early->Late prob improvement: {prob_improvement:.6f}")

        if rank_improvement > 100 or prob_improvement > 0.05:
            print(f"  => STRONG EVIDENCE: Late layers encode correct answer better than early layers")
        elif rank_improvement > 10 or prob_improvement > 0.01:
            print(f"  => MODERATE EVIDENCE: Small but consistent late-layer advantage")
        else:
            print(f"  => WEAK/NO EVIDENCE: Late layers don't show clear advantage")

    # === Additional: Check if ANY layer encodes the answer strongly ===
    best_layer = max(all_layer_ranks.keys(), key=lambda l: np.mean(all_layer_probs[l]))
    best_layer_frac = best_layer / n_layers
    best_layer_prob = np.mean(all_layer_probs[best_layer])
    print(f"\n  Best encoding layer: L{best_layer} ({best_layer_frac:.0%}) with p={best_layer_prob:.6f}")
    if best_layer_frac > 0.4:
        print(f"  => Late-ish layer best encodes answer. Consistent with latent reasoning hypothesis.")
    else:
        print(f"  => Best layer is early/mid. Not consistent with late-layer reasoning hypothesis.")

    # Save results
    results = {
        "model": MODEL_NAME,
        "n_examples": N_EXAMPLES,
        "zero_shot_accuracy": zero_shot_acc,
        "best_layer": best_layer,
        "best_layer_frac": best_layer_frac,
        "best_layer_prob": float(best_layer_prob),
        "region_summary": {
            "early": {"mean_rank": float(np.mean(early_ranks)) if early_ranks else None,
                      "mean_prob": float(np.mean(early_probs)) if early_probs else None},
            "mid": {"mean_rank": float(np.mean(mid_ranks)) if mid_ranks else None,
                    "mean_prob": float(np.mean(mid_probs)) if mid_probs else None},
            "late": {"mean_rank": float(np.mean(late_ranks)) if late_ranks else None,
                     "mean_prob": float(np.mean(late_probs)) if late_probs else None},
        },
        "layer_data": {int(k): {"mean_rank": float(np.mean(v)), "mean_prob": float(np.mean(all_layer_probs[k])),
                                "top1_pct": float(np.mean(all_layer_top1_match[k]) * 100)}
                       for k, v in all_layer_ranks.items()},
    }

    out_path = os.path.join(os.path.dirname(__file__), "phantom_validation_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out_path}")

    return results


def load_model_and_tokenizer():
    return load_model()


if __name__ == "__main__":
    print("="*70)
    print("  PHANTOM REASONING: Minimal Validation (Logit Lens)")
    print("="*70)
    run_logit_lens_experiment()
