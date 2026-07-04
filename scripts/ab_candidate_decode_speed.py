#!/usr/bin/env python3
"""Compare single-candidate and grouped candidate-margin decoding.

This is a small runtime guard for hard-endpoint experiments: grouped decoding
should preserve scores while avoiding repeated long prompt prefill.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eac.measure import infer_model_info, load_hf_model
from experiments.capacity.eval_niah_hf import (
    _candidate_specs,
    _score_candidate_decode,
    _score_candidates_decode,
    make_niah_examples,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="qwen05")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--context-tokens", type=int, default=1024)
    parser.add_argument("--max-length", type=int, default=1536)
    parser.add_argument("--n-distractors", type=int, default=6)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    model, tokenizer, registry = load_hf_model(args.model, dtype=args.dtype)
    info = infer_model_info(model)
    examples = make_niah_examples(
        n_examples=1,
        context_tokens=args.context_tokens,
        seed=args.seed,
        n_distractors=args.n_distractors,
    )
    prompt, candidates, correct_index, _ = _candidate_specs(examples[0], endpoint_mode="letter_margin")

    # Warm up kernels and caches before timing.
    _score_candidates_decode(model, tokenizer, prompt, candidates, max_length=args.max_length, info=info)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    single_scores = None
    single_time = 0.0
    for _ in range(max(1, args.repeats)):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        single_scores = [
            _score_candidate_decode(model, tokenizer, prompt, candidate, max_length=args.max_length, info=info)
            for candidate in candidates
        ]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        single_time += time.perf_counter() - start

    grouped_scores = None
    grouped_time = 0.0
    for _ in range(max(1, args.repeats)):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        grouped_scores = _score_candidates_decode(model, tokenizer, prompt, candidates, max_length=args.max_length, info=info)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        grouped_time += time.perf_counter() - start

    assert single_scores is not None
    assert grouped_scores is not None
    score_diffs = [abs(float(a[0]) - float(b[0])) for a, b in zip(single_scores, grouped_scores, strict=True)]
    token_match = [int(a[1]) == int(b[1]) for a, b in zip(single_scores, grouped_scores, strict=True)]
    result = {
        "model_key": args.model,
        "model_id": registry["id"],
        "n_layers": getattr(info, "n_layers", None),
        "context_tokens": args.context_tokens,
        "max_length": args.max_length,
        "n_candidates": len(candidates),
        "correct_index": int(correct_index),
        "repeats": int(max(1, args.repeats)),
        "single_time_s": single_time / max(1, args.repeats),
        "grouped_time_s": grouped_time / max(1, args.repeats),
        "speedup": (single_time / max(grouped_time, 1e-12)) if grouped_time else None,
        "max_abs_score_diff": max(score_diffs) if score_diffs else 0.0,
        "token_counts_match": all(token_match),
        "single_scores": [[float(score), int(count)] for score, count in single_scores],
        "grouped_scores": [[float(score), int(count)] for score, count in grouped_scores],
    }
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
