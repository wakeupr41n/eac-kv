#!/usr/bin/env python3
"""Needle-in-a-haystack endpoints for KV token-budget policies.

The default endpoint scores the conditional log-likelihood of a hidden passkey
answer. Margin endpoints additionally compare the correct passkey or option
letter against decoys, which makes retrieval failures less likely to be hidden
by an already-saturated answer likelihood.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

try:
    from eac.edits import patched_layerwise_kv_edits
    from eac.measure import MODEL_REGISTRY, infer_model_info, load_hf_model
    from experiments.capacity.token_policy import TOKEN_POLICIES, allocate_token_budget_policy, load_scan_payloads, rows_from_payloads
except ImportError:  # pragma: no cover
    from e4_hf_architecture_decision import patched_layerwise_kv_edits
    from hf_sn_measure import MODEL_REGISTRY, infer_model_info, load_hf_model
    from kv_token_budget_policy import TOKEN_POLICIES, allocate_token_budget_policy, load_scan_payloads, rows_from_payloads


RESULT_DIR = os.environ.get("RESULT_DIR", "./results")
CHOICE_LABELS = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


def _emit_progress(enabled: bool, event: str, **payload) -> None:
    if not enabled:
        return
    record = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "event": event, **payload}
    print(json.dumps(record, ensure_ascii=False), file=sys.stderr, flush=True)


def make_niah_examples(
    *,
    n_examples: int,
    context_tokens: int,
    seed: int = 13,
    n_distractors: int = 6,
    needle_position: float = 0.35,
    key_digits: int = 6,
) -> list[dict]:
    """Create deterministic passkey-retrieval prompts."""

    rng = np.random.default_rng(seed)
    filler = (
        "The archive contains routine notes about schedules, weather, budgets, "
        "meeting rooms, software versions, and unrelated project updates. "
    )
    examples = []
    key_digits = max(2, int(key_digits))
    low = 10 ** (key_digits - 1)
    high = 10 ** key_digits
    for idx in range(n_examples):
        key = f"{int(rng.integers(low, high))}"
        blocks = [filler for _ in range(max(8, context_tokens // 24))]
        insert = int(round(np.clip(needle_position, 0.05, 0.95) * (len(blocks) - 1)))
        used_keys = {key}
        decoy_keys = []
        for _ in range(max(0, int(n_distractors))):
            decoy = f"{int(rng.integers(low, high))}"
            while decoy in used_keys:
                decoy = f"{int(rng.integers(low, high))}"
            used_keys.add(decoy)
            decoy_keys.append(decoy)
        needle = (
            f"TARGET NEEDLE: The only valid pass key for the final question is {key}. "
            "Ignore every DECOY RECORD pass key. "
        )
        blocks.insert(insert, needle)
        available = [i for i in range(len(blocks)) if abs(i - insert) > 1]
        for decoy_idx, decoy in enumerate(decoy_keys):
            if decoy_idx == len(decoy_keys) - 1:
                position = len(blocks) - 1
            else:
                position = int(available[int(rng.integers(0, len(available)))]) if available else len(blocks) - 1
            blocks.insert(position, f"DECOY RECORD: A wrong pass key is {decoy}; do not use this decoy. ")
        context = "".join(blocks)
        prompt = (
            f"{context}\nQuestion: What is the only valid pass key from the TARGET NEEDLE?\n"
            "Answer with only the pass key.\nThe pass key is"
        )
        choices, correct_label = _make_choice_options(key, decoy_keys, rng=rng)
        choice_lines = "\n".join(f"{choice['label']}) {choice['key']}" for choice in choices)
        choice_prompt = (
            f"{context}\nQuestion: Which option contains the only valid pass key from the TARGET NEEDLE?\n"
            f"Options:\n{choice_lines}\nAnswer with only the option letter.\nAnswer:"
        )
        examples.append({
            "prompt": prompt,
            "choice_prompt": choice_prompt,
            "answer": f" {key}",
            "key": key,
            "decoy_keys": decoy_keys,
            "choices": choices,
            "correct_label": correct_label,
            "needle_block": insert,
            "needle_position": float(needle_position),
            "key_digits": int(key_digits),
        })
    return examples


def _make_choice_options(key: str, decoy_keys: list[str], *, rng: np.random.Generator) -> tuple[list[dict], str]:
    keys = [str(key)] + [str(decoy) for decoy in decoy_keys]
    if len(keys) > len(CHOICE_LABELS):
        raise ValueError(f"at most {len(CHOICE_LABELS) - 1} distractors are supported")
    order = list(range(len(keys)))
    rng.shuffle(order)
    choices = []
    correct_label = None
    for label, key_index in zip(CHOICE_LABELS, order):
        is_correct = key_index == 0
        if is_correct:
            correct_label = label
        choices.append({"label": label, "key": keys[key_index], "is_correct": bool(is_correct)})
    if correct_label is None:
        raise RuntimeError("missing correct option label")
    return choices, str(correct_label)


def _choice_prompt_from_example(example: dict) -> str:
    if example.get("choice_prompt"):
        return str(example["choice_prompt"])
    choices = example.get("choices") or []
    if not choices:
        choices = [{"label": CHOICE_LABELS[0], "key": example["key"], "is_correct": True}]
        for idx, decoy in enumerate(example.get("decoy_keys", []), start=1):
            choices.append({"label": CHOICE_LABELS[idx], "key": decoy, "is_correct": False})
    choice_lines = "\n".join(f"{choice['label']}) {choice['key']}" for choice in choices)
    return (
        f"{example['prompt']}\nOptions:\n{choice_lines}\n"
        "Answer with only the option letter.\nAnswer:"
    )


def _candidate_specs(example: dict, *, endpoint_mode: str) -> tuple[str, list[str], int, list[dict]]:
    if endpoint_mode == "key_margin":
        candidate_keys = [str(example["key"])] + [str(key) for key in example.get("decoy_keys", [])]
        metadata = [{"label": str(idx), "key": key, "is_correct": idx == 0} for idx, key in enumerate(candidate_keys)]
        return str(example["prompt"]), [f" {key}" for key in candidate_keys], 0, metadata
    if endpoint_mode == "letter_margin":
        choices = list(example.get("choices") or [])
        if not choices:
            choices, correct_label = _make_choice_options(str(example["key"]), [str(key) for key in example.get("decoy_keys", [])], rng=np.random.default_rng(0))
        else:
            correct = [choice for choice in choices if choice.get("is_correct")]
            correct_label = str(correct[0]["label"]) if correct else str(example.get("correct_label", "A"))
        correct_index = next((idx for idx, choice in enumerate(choices) if str(choice.get("label")) == correct_label), 0)
        return _choice_prompt_from_example(example), [f" {choice['label']}" for choice in choices], correct_index, choices
    raise ValueError(f"unknown NIAH endpoint mode: {endpoint_mode}")


def _truncate_prompt_to_fit(tokenizer, prompt: str, answer: str, *, max_length: int) -> tuple[list[int], list[int]]:
    prompt_ids = tokenizer(prompt, add_special_tokens=True).input_ids
    answer_ids = tokenizer(answer, add_special_tokens=False).input_ids
    max_prompt = max(1, max_length - len(answer_ids))
    if len(prompt_ids) > max_prompt:
        prompt_ids = prompt_ids[-max_prompt:]
    return prompt_ids, answer_ids


def _causal_position_ids(attention_mask: torch.Tensor) -> torch.Tensor:
    return attention_mask.long().cumsum(dim=-1) - 1


class _NullContext:
    def __enter__(self):
        return None

    def __exit__(self, exc_type, exc, tb):
        return False


def _repeat_past_for_candidates(past_key_values, repeats: int):
    if repeats <= 1 or past_key_values is None:
        return past_key_values
    if hasattr(past_key_values, "to_legacy_cache"):
        try:
            past_key_values = past_key_values.to_legacy_cache()
        except Exception:  # noqa: BLE001
            pass
    if isinstance(past_key_values, torch.Tensor):
        if past_key_values.shape[:1] == (1,):
            return past_key_values.repeat_interleave(repeats, dim=0)
        return past_key_values
    if isinstance(past_key_values, tuple):
        return tuple(_repeat_past_for_candidates(item, repeats) for item in past_key_values)
    if isinstance(past_key_values, list):
        return [_repeat_past_for_candidates(item, repeats) for item in past_key_values]
    if isinstance(past_key_values, dict):
        return {key: _repeat_past_for_candidates(value, repeats) for key, value in past_key_values.items()}
    return past_key_values


@torch.no_grad()
def _score_candidate_group_decode(
    model,
    prompt_ids: list[int],
    candidate_ids_list: list[list[int]],
) -> list[tuple[float, int]]:
    if not candidate_ids_list:
        return []
    n_candidates = len(candidate_ids_list)
    prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=model.device)
    prompt_mask = torch.ones_like(prompt_tensor, dtype=torch.long, device=model.device)
    prompt_position_ids = _causal_position_ids(prompt_mask)
    outputs = model(
        input_ids=prompt_tensor,
        attention_mask=prompt_mask,
        position_ids=prompt_position_ids,
        use_cache=True,
    )
    past_key_values = _repeat_past_for_candidates(outputs.past_key_values, n_candidates)
    logits = outputs.logits[:, -1].float().repeat(n_candidates, 1)
    context_len = int(prompt_tensor.shape[1])
    del outputs, prompt_tensor, prompt_mask, prompt_position_ids

    pad_token_id = 0
    scores = torch.zeros(n_candidates, dtype=torch.float32, device=model.device)
    token_counts = torch.tensor([len(ids) for ids in candidate_ids_list], dtype=torch.long, device=model.device)
    max_steps = int(token_counts.max().item()) if n_candidates else 0
    for offset in range(max_steps):
        active = token_counts > offset
        step_ids = [ids[offset] if offset < len(ids) else pad_token_id for ids in candidate_ids_list]
        target = torch.tensor(step_ids, dtype=torch.long, device=model.device).unsqueeze(1)
        log_probs = F.log_softmax(logits, dim=-1)
        scores = scores + log_probs.gather(dim=-1, index=target).squeeze(1) * active.float()
        if offset + 1 >= max_steps:
            del target, log_probs
            break
        attention_mask = torch.ones((n_candidates, context_len + offset + 1), dtype=torch.long, device=model.device)
        position_ids = torch.full((n_candidates, 1), context_len + offset, dtype=torch.long, device=model.device)
        outputs = model(
            input_ids=target,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=True,
        )
        past_key_values = outputs.past_key_values
        logits = outputs.logits[:, -1].float()
        del outputs, target, attention_mask, position_ids, log_probs
    return [(float(scores[idx].detach().cpu()), int(token_counts[idx].detach().cpu())) for idx in range(n_candidates)]


@torch.no_grad()
def _score_candidates_decode(
    model,
    tokenizer,
    prompt: str,
    candidates: list[str],
    *,
    max_length: int,
    allocation_rows: list[dict] | None = None,
    info=None,
    edit_target: str = "kv",
) -> list[tuple[float, int]]:
    results: list[tuple[float, int] | None] = [None] * len(candidates)
    grouped: dict[tuple[int, ...], list[tuple[int, list[int]]]] = {}
    for idx, candidate in enumerate(candidates):
        prompt_ids, candidate_ids = _truncate_prompt_to_fit(tokenizer, prompt, candidate, max_length=max_length)
        if not candidate_ids:
            results[idx] = (float("-inf"), 0)
            continue
        grouped.setdefault(tuple(prompt_ids), []).append((idx, candidate_ids))

    patch_context = patched_layerwise_kv_edits(model, info, allocation_rows or [], edit_target=edit_target) if allocation_rows else _NullContext()
    with patch_context:
        for prompt_key, group in grouped.items():
            group_scores = _score_candidate_group_decode(model, list(prompt_key), [candidate_ids for _, candidate_ids in group])
            for (original_idx, _), score in zip(group, group_scores, strict=True):
                results[original_idx] = score
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    decoded: list[tuple[float, int]] = []
    for item in results:
        if item is None:
            raise RuntimeError("candidate decode group did not produce a score")
        score, n_tokens = item
        decoded.append((float(score), int(n_tokens)))
    return decoded


@torch.no_grad()
def _score_candidate_decode(
    model,
    tokenizer,
    prompt: str,
    candidate: str,
    *,
    max_length: int,
    allocation_rows: list[dict] | None = None,
    info=None,
    edit_target: str = "kv",
) -> tuple[float, int]:
    return _score_candidates_decode(
        model,
        tokenizer,
        prompt,
        [candidate],
        max_length=max_length,
        allocation_rows=allocation_rows,
        info=info,
        edit_target=edit_target,
    )[0]


@torch.no_grad()
def candidate_margin_decode(
    model,
    tokenizer,
    examples: list[dict],
    *,
    max_length: int,
    endpoint_mode: str,
    candidate_normalization: str = "sum",
    allocation_rows: list[dict] | None = None,
    info=None,
    edit_target: str = "kv",
    progress: bool = False,
    progress_label: str = "candidate_margin_decode",
) -> dict:
    """Score candidates by clean prefill plus patched autoregressive decode."""

    if endpoint_mode not in {"key_margin_decode", "letter_margin_decode"}:
        raise ValueError("decode margin endpoint requires key_margin_decode or letter_margin_decode")
    if candidate_normalization not in {"sum", "mean"}:
        raise ValueError("candidate_normalization must be sum or mean")
    base_mode = endpoint_mode.replace("_decode", "")
    model.eval()
    margins = []
    per_example = []
    correct_predictions = 0
    _emit_progress(
        progress,
        f"{progress_label}_start",
        n_examples=len(examples),
        endpoint_mode=endpoint_mode,
        allocation_rows=len(allocation_rows or []),
    )
    for example_idx, example in enumerate(examples):
        prompt, candidates, correct_index, metadata = _candidate_specs(example, endpoint_mode=base_mode)
        _emit_progress(
            progress,
            f"{progress_label}_example_start",
            example_index=example_idx,
            n_examples=len(examples),
            n_candidates=len(candidates),
        )
        candidate_scores = []
        token_counts = []
        decoded_scores = _score_candidates_decode(
            model,
            tokenizer,
            prompt,
            candidates,
            max_length=max_length,
            allocation_rows=allocation_rows,
            info=info,
            edit_target=edit_target,
        )
        for score, n_tokens in decoded_scores:
            if candidate_normalization == "mean" and n_tokens:
                score /= max(n_tokens, 1)
            candidate_scores.append(float(score))
            token_counts.append(int(n_tokens))
        decoy_indices = [idx for idx in range(len(candidate_scores)) if idx != int(correct_index)]
        best_decoy_index = max(decoy_indices, key=lambda idx: candidate_scores[idx]) if decoy_indices else int(correct_index)
        predicted_index = max(range(len(candidate_scores)), key=lambda idx: candidate_scores[idx])
        correct_score = float(candidate_scores[int(correct_index)])
        best_decoy_score = float(candidate_scores[best_decoy_index]) if decoy_indices else float("-inf")
        margin = correct_score - best_decoy_score
        margins.append(margin)
        correct_predictions += int(predicted_index == int(correct_index))
        per_example.append({
            "key": example["key"],
            "correct_index": int(correct_index),
            "predicted_index": int(predicted_index),
            "best_decoy_index": int(best_decoy_index),
            "correct_score": correct_score,
            "best_decoy_score": best_decoy_score,
            "margin": float(margin),
            "candidate_scores": candidate_scores,
            "candidate_token_counts": token_counts,
            "candidate_metadata": metadata,
        })
        _emit_progress(
            progress,
            f"{progress_label}_example_done",
            example_index=example_idx,
            margin=float(margin),
            correct=bool(predicted_index == int(correct_index)),
            accuracy_so_far=float(correct_predictions / max(example_idx + 1, 1)),
        )
    _emit_progress(
        progress,
        f"{progress_label}_done",
        n_examples=len(examples),
        accuracy=float(correct_predictions / max(len(examples), 1)),
        margin=float(np.mean(margins)) if margins else float("nan"),
    )
    return {
        "margin": float(np.mean(margins)) if margins else float("nan"),
        "accuracy": float(correct_predictions / max(len(examples), 1)),
        "n_examples": int(len(examples)),
        "endpoint_mode": endpoint_mode,
        "candidate_normalization": candidate_normalization,
        "per_example": per_example,
    }


@torch.no_grad()
def answer_nll(
    model,
    tokenizer,
    examples: list[dict],
    *,
    max_length: int,
    eval_batch_size: int | None,
) -> dict:
    """Return mean conditional NLL for answer tokens."""

    model.eval()
    batch_size = len(examples) if not eval_batch_size or eval_batch_size <= 0 else max(1, int(eval_batch_size))
    total_nll = 0.0
    total_tokens = 0
    per_example = []
    for start in range(0, len(examples), batch_size):
        batch_examples = examples[start:start + batch_size]
        input_ids = []
        answer_masks = []
        for example in batch_examples:
            prompt_ids, answer_ids = _truncate_prompt_to_fit(tokenizer, example["prompt"], example["answer"], max_length=max_length)
            ids = prompt_ids + answer_ids
            mask = [0] * len(prompt_ids) + [1] * len(answer_ids)
            input_ids.append(ids)
            answer_masks.append(mask)
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        max_len = max(len(ids) for ids in input_ids)
        padded = []
        attn = []
        masks = []
        for ids, mask in zip(input_ids, answer_masks):
            pad = max_len - len(ids)
            padded.append(ids + [pad_id] * pad)
            attn.append([1] * len(ids) + [0] * pad)
            masks.append(mask + [0] * pad)
        inputs = {
            "input_ids": torch.tensor(padded, dtype=torch.long, device=model.device),
            "attention_mask": torch.tensor(attn, dtype=torch.long, device=model.device),
        }
        answer_mask = torch.tensor(masks, dtype=torch.bool, device=model.device)
        outputs = model(**inputs, use_cache=False)
        logits = outputs.logits[:, :-1].float()
        labels = inputs["input_ids"][:, 1:]
        shifted_mask = answer_mask[:, 1:]
        log_probs = F.log_softmax(logits, dim=-1)
        token_nll = -log_probs.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
        for offset, example in enumerate(batch_examples):
            mask = shifted_mask[offset]
            n_tokens = int(mask.sum().detach().cpu())
            nll = float(token_nll[offset][mask].sum().detach().cpu()) if n_tokens else 0.0
            per_example.append({
                "key": example["key"],
                "answer_tokens": n_tokens,
                "answer_nll": nll / max(n_tokens, 1),
                "answer_nll_sum": nll,
            })
            total_nll += nll
            total_tokens += n_tokens
        del outputs, inputs, answer_mask, logits, labels, shifted_mask, log_probs, token_nll
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return {
        "answer_nll": float(total_nll / max(total_tokens, 1)),
        "answer_tokens": int(total_tokens),
        "per_example": per_example,
    }


@torch.no_grad()
def candidate_margin(
    model,
    tokenizer,
    examples: list[dict],
    *,
    max_length: int,
    eval_batch_size: int | None,
    endpoint_mode: str,
    candidate_normalization: str = "sum",
) -> dict:
    """Return correct-vs-decoy log-likelihood margins for NIAH examples."""

    if endpoint_mode not in {"key_margin", "letter_margin"}:
        raise ValueError("candidate_margin requires endpoint_mode key_margin or letter_margin")
    if candidate_normalization not in {"sum", "mean"}:
        raise ValueError("candidate_normalization must be sum or mean")
    model.eval()
    flat = []
    specs = []
    for example_idx, example in enumerate(examples):
        prompt, candidates, correct_index, metadata = _candidate_specs(example, endpoint_mode=endpoint_mode)
        specs.append({
            "correct_index": int(correct_index),
            "candidate_metadata": metadata,
            "n_candidates": int(len(candidates)),
        })
        for candidate_idx, candidate in enumerate(candidates):
            prompt_ids, candidate_ids = _truncate_prompt_to_fit(tokenizer, prompt, candidate, max_length=max_length)
            flat.append({
                "example_idx": int(example_idx),
                "candidate_idx": int(candidate_idx),
                "prompt_ids": prompt_ids,
                "candidate_ids": candidate_ids,
            })
    batch_size = len(flat) if not eval_batch_size or eval_batch_size <= 0 else max(1, int(eval_batch_size))
    scores = [[float("-inf")] * spec["n_candidates"] for spec in specs]
    token_counts = [[0] * spec["n_candidates"] for spec in specs]
    for start in range(0, len(flat), batch_size):
        batch_items = flat[start:start + batch_size]
        input_ids = []
        candidate_masks = []
        for item in batch_items:
            ids = item["prompt_ids"] + item["candidate_ids"]
            mask = [0] * len(item["prompt_ids"]) + [1] * len(item["candidate_ids"])
            input_ids.append(ids)
            candidate_masks.append(mask)
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        max_len = max(len(ids) for ids in input_ids)
        padded = []
        attn = []
        masks = []
        for ids, mask in zip(input_ids, candidate_masks):
            pad = max_len - len(ids)
            padded.append(ids + [pad_id] * pad)
            attn.append([1] * len(ids) + [0] * pad)
            masks.append(mask + [0] * pad)
        inputs = {
            "input_ids": torch.tensor(padded, dtype=torch.long, device=model.device),
            "attention_mask": torch.tensor(attn, dtype=torch.long, device=model.device),
        }
        candidate_mask = torch.tensor(masks, dtype=torch.bool, device=model.device)
        outputs = model(**inputs, use_cache=False)
        logits = outputs.logits[:, :-1].float()
        labels = inputs["input_ids"][:, 1:]
        shifted_mask = candidate_mask[:, 1:]
        log_probs = F.log_softmax(logits, dim=-1)
        token_logp = log_probs.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
        for offset, item in enumerate(batch_items):
            mask = shifted_mask[offset]
            n_tokens = int(mask.sum().detach().cpu())
            score = float(token_logp[offset][mask].sum().detach().cpu()) if n_tokens else float("-inf")
            if candidate_normalization == "mean" and n_tokens:
                score /= max(n_tokens, 1)
            ex_idx = int(item["example_idx"])
            cand_idx = int(item["candidate_idx"])
            scores[ex_idx][cand_idx] = score
            token_counts[ex_idx][cand_idx] = n_tokens
        del outputs, inputs, candidate_mask, logits, labels, shifted_mask, log_probs, token_logp
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    margins = []
    per_example = []
    correct_predictions = 0
    for example_idx, (example, spec, example_scores) in enumerate(zip(examples, specs, scores)):
        correct_index = int(spec["correct_index"])
        decoy_indices = [idx for idx in range(len(example_scores)) if idx != correct_index]
        best_decoy_index = max(decoy_indices, key=lambda idx: example_scores[idx]) if decoy_indices else correct_index
        predicted_index = max(range(len(example_scores)), key=lambda idx: example_scores[idx])
        correct_score = float(example_scores[correct_index])
        best_decoy_score = float(example_scores[best_decoy_index]) if decoy_indices else float("-inf")
        margin = correct_score - best_decoy_score
        margins.append(margin)
        correct_predictions += int(predicted_index == correct_index)
        per_example.append({
            "key": example["key"],
            "correct_index": int(correct_index),
            "predicted_index": int(predicted_index),
            "best_decoy_index": int(best_decoy_index),
            "correct_score": correct_score,
            "best_decoy_score": best_decoy_score,
            "margin": float(margin),
            "candidate_scores": [float(score) for score in example_scores],
            "candidate_token_counts": [int(count) for count in token_counts[example_idx]],
            "candidate_metadata": spec["candidate_metadata"],
        })
    return {
        "margin": float(np.mean(margins)) if margins else float("nan"),
        "accuracy": float(correct_predictions / max(len(examples), 1)),
        "n_examples": int(len(examples)),
        "endpoint_mode": endpoint_mode,
        "candidate_normalization": candidate_normalization,
        "per_example": per_example,
    }


def run_kv_niah_policy_eval(
    *,
    scan_jsons: list[str],
    model_key: str | None = None,
    target_savings: str = "0.25,0.4,0.6",
    policies: str = "eac,uniform,random,entropy,attention_mass,head_norm,pyramid,tangram_static",
    endpoint: str = "local_kl",
    seed: int = 42,
    random_seeds: str | None = "1,2,3",
    n_examples: int = 16,
    context_tokens: int = 1024,
    n_distractors: int = 6,
    needle_position: float = 0.35,
    key_digits: int = 6,
    max_length: int = 1536,
    endpoint_mode: str = "answer_nll",
    candidate_normalization: str = "sum",
    dtype: str = "auto",
    eval_batch_size: int | None = None,
    progress: bool = False,
) -> dict:
    payloads = load_scan_payloads(scan_jsons)
    rows = rows_from_payloads(payloads)
    if not rows:
        raise ValueError("scan rows are required")
    model_key = model_key or rows[0].get("model_key")
    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"known model_key is required, got {model_key!r}")
    scan_model_keys = {str(row.get("model_key")) for row in rows if row.get("model_key") is not None}
    if scan_model_keys and scan_model_keys != {str(model_key)}:
        raise ValueError(f"scan rows are for model_key(s) {sorted(scan_model_keys)}, but --model is {model_key!r}")
    policy_names = [part.strip() for part in policies.split(",") if part.strip()]
    unknown = [policy for policy in policy_names if policy not in TOKEN_POLICIES]
    if unknown:
        raise ValueError(f"unknown policies: {unknown}")
    targets = [float(part.strip()) for part in target_savings.split(",") if part.strip()]
    random_seed_values = [int(part.strip()) for part in random_seeds.split(",") if part.strip()] if random_seeds else [int(seed)]
    examples = make_niah_examples(
        n_examples=n_examples,
        context_tokens=context_tokens,
        seed=seed,
        n_distractors=n_distractors,
        needle_position=needle_position,
        key_digits=key_digits,
    )
    _emit_progress(progress, "niah_examples_ready", n_examples=len(examples), context_tokens=context_tokens)
    model, tokenizer, registry = load_hf_model(model_key, dtype=dtype)
    info = infer_model_info(model)
    _emit_progress(progress, "niah_model_loaded", model_key=model_key, n_layers=getattr(info, "n_layers", None))
    if endpoint_mode == "answer_nll":
        _emit_progress(progress, "niah_clean_start", endpoint_mode=endpoint_mode)
        clean = answer_nll(model, tokenizer, examples, max_length=max_length, eval_batch_size=eval_batch_size)
    elif endpoint_mode in {"key_margin_decode", "letter_margin_decode"}:
        _emit_progress(progress, "niah_clean_start", endpoint_mode=endpoint_mode)
        clean = candidate_margin_decode(
            model,
            tokenizer,
            examples,
            max_length=max_length,
            endpoint_mode=endpoint_mode,
            candidate_normalization=candidate_normalization,
            allocation_rows=None,
            info=info,
            edit_target=str(rows[0].get("edit_target", "kv")),
            progress=progress,
            progress_label="niah_clean_decode",
        )
    else:
        _emit_progress(progress, "niah_clean_start", endpoint_mode=endpoint_mode)
        clean = candidate_margin(
            model,
            tokenizer,
            examples,
            max_length=max_length,
            eval_batch_size=eval_batch_size,
            endpoint_mode=endpoint_mode,
            candidate_normalization=candidate_normalization,
        )
    _emit_progress(progress, "niah_clean_done", endpoint_mode=endpoint_mode)
    policy_rows = []
    for target in targets:
        for policy in policy_names:
            seeds = random_seed_values if policy == "random" else [int(seed)]
            for policy_seed in seeds:
                _emit_progress(progress, "niah_policy_start", target=target, policy=policy, policy_seed=policy_seed)
                allocation = allocate_token_budget_policy(rows, target_saving=target, policy=policy, endpoint=endpoint, seed=policy_seed)
                if endpoint_mode in {"key_margin_decode", "letter_margin_decode"}:
                    measured = candidate_margin_decode(
                        model,
                        tokenizer,
                        examples,
                        max_length=max_length,
                        endpoint_mode=endpoint_mode,
                        candidate_normalization=candidate_normalization,
                        allocation_rows=allocation["allocation_rows"],
                        info=info,
                        edit_target=str(rows[0].get("edit_target", "kv")),
                        progress=progress,
                        progress_label=f"niah_policy_{policy}_{policy_seed}_{target}",
                    )
                else:
                    with patched_layerwise_kv_edits(model, info, allocation["allocation_rows"], edit_target=str(rows[0].get("edit_target", "kv"))):
                        if endpoint_mode == "answer_nll":
                            measured = answer_nll(model, tokenizer, examples, max_length=max_length, eval_batch_size=eval_batch_size)
                        else:
                            measured = candidate_margin(
                                model,
                                tokenizer,
                                examples,
                                max_length=max_length,
                                eval_batch_size=eval_batch_size,
                                endpoint_mode=endpoint_mode,
                                candidate_normalization=candidate_normalization,
                            )
                if endpoint_mode == "answer_nll":
                    endpoint_value = measured["answer_nll"]
                    clean_endpoint_value = clean["answer_nll"]
                    endpoint_delta = float(endpoint_value - clean_endpoint_value)
                    row_extra = {
                        "answer_nll": endpoint_value,
                        "clean_answer_nll": clean_endpoint_value,
                        "answer_nll_delta": endpoint_delta,
                        "answer_tokens": measured["answer_tokens"],
                    }
                else:
                    endpoint_value = measured["margin"]
                    clean_endpoint_value = clean["margin"]
                    endpoint_delta = float(clean_endpoint_value - endpoint_value)
                    row_extra = {
                        "margin": endpoint_value,
                        "clean_margin": clean_endpoint_value,
                        "margin_delta": endpoint_delta,
                        "accuracy": measured["accuracy"],
                        "clean_accuracy": clean["accuracy"],
                    }
                policy_rows.append({
                    "model_key": model_key,
                    "model_id": registry["id"],
                    "dataset": "niah_synthetic",
                    "edit_family": rows[0].get("edit_family", "token-budget"),
                    "allocation_policy": policy,
                    "allocation_endpoint": endpoint,
                    "evaluation_endpoint": endpoint_mode,
                    "policy_seed": int(policy_seed),
                    "target_saving_fraction": allocation["target_saving_fraction"],
                    "achieved_saving_fraction": allocation["achieved_saving_fraction"],
                    "endpoint_value": float(endpoint_value),
                    "clean_endpoint_value": float(clean_endpoint_value),
                    "endpoint_delta": endpoint_delta,
                    "full_edit_nll_delta": endpoint_delta,
                    "allocation_rows": allocation["allocation_rows"],
                    "edited_heads": [(int(item["layer"]), int(item["kv_head"]), float(item["retained_fraction"])) for item in allocation["allocation_rows"]],
                    **row_extra,
                })
                _emit_progress(
                    progress,
                    "niah_policy_done",
                    target=target,
                    policy=policy,
                    policy_seed=policy_seed,
                    achieved_saving=float(allocation["achieved_saving_fraction"]),
                    endpoint_delta=float(endpoint_delta),
                )
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    return {
        "experiment": "KV_niah_policy_eval",
        "mode": f"synthetic_passkey_{endpoint_mode}",
        "note": "Synthetic needle retrieval endpoint for token-budget policies; lower endpoint_delta is better.",
        "source_scan_jsons": scan_jsons,
        "model_registry_entry": registry,
        "model_info": info.__dict__,
        "measurement_config": {
            "target_savings": target_savings,
            "policies": policies,
            "endpoint": endpoint,
            "seed": int(seed),
            "random_seeds": random_seed_values,
            "n_examples": int(n_examples),
            "context_tokens": int(context_tokens),
            "n_distractors": int(n_distractors),
            "needle_position": float(needle_position),
            "key_digits": int(key_digits),
            "max_length": int(max_length),
            "endpoint_mode": endpoint_mode,
            "candidate_normalization": candidate_normalization,
            "dtype": dtype,
            "eval_batch_size": None if eval_batch_size is None else int(eval_batch_size),
        },
        "examples": examples,
        "clean": clean,
        "policy_rows": policy_rows,
        "summary": summarize(policy_rows),
    }


def summarize(policy_rows: list[dict]) -> dict:
    groups: dict[float, list[dict]] = {}
    for row in policy_rows:
        groups.setdefault(float(row["target_saving_fraction"]), []).append(row)
    wins = 0
    for rows in groups.values():
        eac = [_endpoint_delta(row) for row in rows if row["allocation_policy"] == "eac"]
        if not eac:
            continue
        best_baseline = min((_endpoint_delta(row) for row in rows if row["allocation_policy"] != "eac"), default=float("inf"))
        wins += int(float(np.mean(eac)) <= best_baseline + 1e-12)
    deltas = [_endpoint_delta(row) for row in policy_rows]
    answer_deltas = [float(row["answer_nll_delta"]) for row in policy_rows if row.get("answer_nll_delta") is not None]
    margin_deltas = [float(row["margin_delta"]) for row in policy_rows if row.get("margin_delta") is not None]
    return {
        "n_policy_rows": int(len(policy_rows)),
        "n_comparison_groups": int(len(groups)),
        "eac_group_wins": int(wins),
        "mean_endpoint_delta": float(np.mean(deltas)) if deltas else float("nan"),
        "mean_answer_nll_delta": float(np.mean(answer_deltas)) if answer_deltas else float("nan"),
        "mean_margin_delta": float(np.mean(margin_deltas)) if margin_deltas else float("nan"),
    }


def _endpoint_delta(row: dict) -> float:
    if row.get("endpoint_delta") is not None:
        return float(row["endpoint_delta"])
    return float(row.get("answer_nll_delta", row.get("full_edit_nll_delta", 0.0)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scan-json", action="append", required=True)
    parser.add_argument("--model", default=None, choices=sorted(MODEL_REGISTRY))
    parser.add_argument("--target-savings", default="0.25,0.4,0.6")
    parser.add_argument("--policies", default="eac,uniform,random,entropy,attention_mass,head_norm,pyramid,tangram_static")
    parser.add_argument("--endpoint", choices=["local_nll_delta", "local_kl"], default="local_kl")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--random-seeds", default="1,2,3")
    parser.add_argument("--n-examples", type=int, default=16)
    parser.add_argument("--context-tokens", type=int, default=1024)
    parser.add_argument("--n-distractors", type=int, default=6)
    parser.add_argument("--needle-position", type=float, default=0.35)
    parser.add_argument("--key-digits", type=int, default=6)
    parser.add_argument("--max-length", type=int, default=1536)
    parser.add_argument("--endpoint-mode", choices=["answer_nll", "key_margin", "letter_margin", "key_margin_decode", "letter_margin_decode"], default="answer_nll")
    parser.add_argument("--candidate-normalization", choices=["sum", "mean"], default="sum")
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--progress", action="store_true")
    parser.add_argument("--output", default=os.path.join(RESULT_DIR, "kv_niah_policy_eval.json"))
    args = parser.parse_args()
    result = run_kv_niah_policy_eval(
        scan_jsons=args.scan_json,
        model_key=args.model,
        target_savings=args.target_savings,
        policies=args.policies,
        endpoint=args.endpoint,
        seed=args.seed,
        random_seeds=args.random_seeds,
        n_examples=args.n_examples,
        context_tokens=args.context_tokens,
        n_distractors=args.n_distractors,
        needle_position=args.needle_position,
        key_digits=args.key_digits,
        max_length=args.max_length,
        endpoint_mode=args.endpoint_mode,
        candidate_normalization=args.candidate_normalization,
        dtype=args.dtype,
        eval_batch_size=args.eval_batch_size,
        progress=args.progress,
    )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({"output": args.output, **result["summary"]}, indent=2))


if __name__ == "__main__":
    main()
