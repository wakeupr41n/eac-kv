#!/usr/bin/env python3
"""
Prepare WikiText-2 data for SharedNoise experiments.

Downloads WikiText-2 from HuggingFace and tokenizes with GPT-2 tokenizer.
Output: wikitext_tokens_gpt2.npy (int64 array of token IDs).
"""
from __future__ import annotations

import os, sys
import numpy as np
from transformers import AutoTokenizer
from datasets import load_dataset

OUTPUT_PATH = os.environ.get("DATA_DIR", os.path.dirname(__file__)) + "/wikitext_tokens_gpt2.npy"


def main():
    print("Downloading WikiText-2...")
    dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")

    print("Loading GPT-2 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")

    print("Tokenizing...")
    tokens = []
    for item in dataset:
        text = item["text"]
        if text.strip():
            t = tokenizer.encode(text)
            tokens.extend(t)

    tokens = np.array(tokens, dtype=np.int64)
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    np.save(OUTPUT_PATH, tokens)

    print(f"Saved {len(tokens):,} tokens to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
