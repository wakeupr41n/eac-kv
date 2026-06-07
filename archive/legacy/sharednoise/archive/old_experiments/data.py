"""Data loading for MPLR training.

Supports GSM8K and MATH datasets. Downloads from HuggingFace on first use.
"""

import json
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import Optional


class MathReasoningDataset(Dataset):
    """Dataset for math reasoning tasks.

    Each sample is a (question, answer) pair formatted as:
        "Q: {question}\nA: {answer}<|endoftext|>"

    Labels are shifted: we predict the answer tokens given the question tokens.
    """

    def __init__(
        self,
        data_path: str,
        tokenizer,
        max_length: int = 1024,
        split: str = "train",
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length

        # Load data
        data_path = Path(data_path)
        if not data_path.exists():
            raise FileNotFoundError(
                f"Data file {data_path} not found. "
                f"Run 'python -m mplr.data --download' first."
            )

        with open(data_path) as f:
            samples = []
            for line in f:
                if line.strip():
                    samples.append(json.loads(line))

        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        question = sample.get("question", sample.get("input", ""))
        answer = sample.get("answer", sample.get("output", ""))

        # Format: question + answer
        text = f"Q: {question}\nA: {answer}"
        # For training, the model predicts the full sequence
        # Labels: -100 for question part, answer tokens for answer part
        tokens = self.tokenizer.encode(text)
        if len(tokens) > self.max_length:
            tokens = tokens[:self.max_length]

        # For simplicity, treat everything as labels
        # (Huginn-style: predict all tokens)
        input_ids = torch.tensor(tokens, dtype=torch.long)
        labels = input_ids.clone()

        return {"input_ids": input_ids, "labels": labels}


class SimpleTokenizer:
    """Simple word-level tokenizer for prototyping.

    For production, replace with a proper BPE tokenizer (e.g., GPT-2 tokenizer).
    """

    def __init__(self, vocab_size: int = 50254):
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.unk_token_id = 2

        # Simple character-level vocabulary
        self.char_to_id = {}
        self.id_to_char = {}

        # Reserve special tokens
        self.char_to_id["<pad>"] = 0
        self.char_to_id["<eos>"] = 1
        self.char_to_id["<unk>"] = 2
        next_id = 3

        # Add common characters
        for c in " abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?;:'\"()-+=*/<>[]{}@#$%^&_|\\~`\n":
            if c not in self.char_to_id:
                self.char_to_id[c] = next_id
                self.id_to_char[next_id] = c
                next_id += 1

    def encode(self, text: str) -> list[int]:
        """Encode text to token ids."""
        ids = []
        for c in text:
            if c in self.char_to_id:
                ids.append(self.char_to_id[c])
            else:
                ids.append(self.unk_token_id)
        return ids

    def decode(self, ids: list[int]) -> str:
        """Decode token ids to text."""
        return "".join(
            self.id_to_char.get(i, "<unk>") for i in ids
        )


def get_gpt2_tokenizer():
    """Get GPT-2 tokenizer (preferred for production use)."""
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained("gpt2")
        tokenizer.pad_token = tokenizer.eos_token
        return tokenizer
    except ImportError:
        print("Warning: transformers not installed, using simple tokenizer")
        return SimpleTokenizer()


def download_gsm8k(data_dir: str = "data"):
    """Download GSM8K dataset from HuggingFace."""
    data_dir = Path(data_dir)
    data_dir.mkdir(exist_ok=True)

    try:
        from datasets import load_dataset
        ds = load_dataset("gsm8k", "main")

        for split in ["train", "test"]:
            out_path = data_dir / f"gsm8k_{split}.jsonl"
            with open(out_path, "w") as f:
                for item in ds[split]:
                    f.write(json.dumps({
                        "question": item["question"],
                        "answer": item["answer"],
                    }) + "\n")
            print(f"Downloaded GSM8K {split}: {out_path} ({len(ds[split])} samples)")

    except ImportError:
        print("Error: 'datasets' library not installed. Install with: pip install datasets")
        raise
    except Exception as e:
        print(f"Error downloading GSM8K: {e}")
        print("Creating dummy data for testing...")
        _create_dummy_data(data_dir)


def download_math(data_dir: str = "data"):
    """Download MATH dataset from HuggingFace."""
    data_dir = Path(data_dir)
    data_dir.mkdir(exist_ok=True)

    try:
        from datasets import load_dataset
        ds = load_dataset("hendrycks/competition_math")

        for split in ["train", "test"]:
            out_path = data_dir / f"math_{split}.jsonl"
            with open(out_path, "w") as f:
                for item in ds[split]:
                    f.write(json.dumps({
                        "question": item["problem"],
                        "answer": item["solution"],
                    }) + "\n")
            print(f"Downloaded MATH {split}: {out_path} ({len(ds[split])} samples)")

    except ImportError:
        print("Error: 'datasets' library not installed.")
        raise
    except Exception as e:
        print(f"Error downloading MATH: {e}")


def _create_dummy_data(data_dir: Path):
    """Create small dummy dataset for testing."""
    dummy = [
        {"question": "What is 2 + 2?", "answer": "4"},
        {"question": "What is 3 * 5?", "answer": "15"},
        {"question": "If x + 3 = 7, what is x?", "answer": "x = 4 because 7 - 3 = 4"},
        {"question": "A train travels 120 miles in 2 hours. What is its speed?", "answer": "60 miles per hour because 120 / 2 = 60"},
        {"question": "What is the square root of 144?", "answer": "12 because 12 * 12 = 144"},
        {"question": "If a rectangle has length 8 and width 5, what is its area?", "answer": "40 because 8 * 5 = 40"},
        {"question": "What is 15% of 200?", "answer": "30 because 0.15 * 200 = 30"},
        {"question": "Solve: 2x - 4 = 10", "answer": "x = 7 because 2x = 14, x = 7"},
    ]
    for split in ["train", "val"]:
        path = data_dir / f"gsm8k_{split}.jsonl"
        with open(path, "w") as f:
            for item in dummy:
                f.write(json.dumps(item) + "\n")
    print(f"Created dummy data: {data_dir}/gsm8k_*.jsonl ({len(dummy)} samples)")


if __name__ == "__main__":
    import sys
    if "--download" in sys.argv:
        download_gsm8k()
        download_math()
