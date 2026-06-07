"""Create synthetic math reasoning training data.

Generates diverse math word problems with step-by-step solutions.
Used when HuggingFace datasets are not accessible (e.g., cloud servers
without internet access to huggingface.co).
"""
import json
import random
from pathlib import Path

random.seed(42)

def generate_dataset(num_samples=8000):
    samples = []
    for _ in range(num_samples):
        kind = random.randint(0, 9)
        if kind == 0:
            a, b = random.randint(1, 100), random.randint(1, 100)
            q = f"What is {a} + {b}?"
            s = f"{a} + {b} = {a + b}"
            ans = str(a + b)
        elif kind == 1:
            a, b = random.randint(1, 100), random.randint(1, 100)
            q = f"What is {a} - {b}?"
            s = f"{a} - {b} = {a - b}"
            ans = str(a - b)
        elif kind == 2:
            a, b = random.randint(1, 20), random.randint(1, 20)
            q = f"What is {a} * {b}?"
            s = f"{a} * {b} = {a * b}"
            ans = str(a * b)
        elif kind == 3:
            b = random.randint(1, 20)
            a = b * random.randint(1, 20)
            q = f"What is {a} / {b}?"
            s = f"{a} / {b} = {a // b}"
            ans = str(a // b)
        elif kind == 4:
            a, b, c = random.randint(1, 50), random.randint(1, 50), random.randint(1, 50)
            q = f"If x = {a} and y = {b}, what is x + y + {c}?"
            s = f"x + y + {c} = {a} + {b} + {c} = {a + b + c}"
            ans = str(a + b + c)
        elif kind == 5:
            a, b, c = random.randint(1, 30), random.randint(1, 30), random.randint(1, 30)
            q = f"({a} + {b}) * {c} = ?"
            s = f"({a} + {b}) * {c} = {a + b} * {c} = {(a + b) * c}"
            ans = str((a + b) * c)
        elif kind == 6:
            p, n = random.randint(5, 95), random.randint(100, 1000)
            q = f"What is {p}% of {n}?"
            result = int(p * n / 100)
            s = f"{p}% of {n} = {p/100} * {n} = {result}"
            ans = str(result)
        elif kind == 7:
            a, b = random.randint(1, 30), random.randint(a + 1, a + 100)
            q = f"Solve: x + {a} = {b}"
            s = f"x = {b} - {a} = {b - a}"
            ans = str(b - a)
        elif kind == 8:
            l, w = random.randint(2, 30), random.randint(2, 30)
            q = f"A rectangle has length {l} and width {w}. What is its area?"
            s = f"Area = {l} * {w} = {l * w}"
            ans = str(l * w)
        else:
            a, b, c, d = random.randint(1, 30), random.randint(1, 30), random.randint(1, 30), random.randint(1, 30)
            q = f"({a} + {b}) * ({c} - {d}) = ?"
            s = f"({a} + {b}) * ({c} - {d}) = {a + b} * {c - d} = {(a + b) * (c - d)}"
            ans = str((a + b) * (c - d))

        samples.append({
            "question": q,
            "answer": f"{s}. The answer is {ans}.",
        })

    return samples


if __name__ == "__main__":
    data_dir = Path("/root/late_reasoning/data")
    if not data_dir.exists():
        # Running locally
        data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)

    random.seed(42)
    train = generate_dataset(8000)
    with open(data_dir / "gsm8k_train.jsonl", "w") as f:
        for s in train:
            f.write(json.dumps(s) + "\n")
    print(f"Train: {len(train)} samples")

    random.seed(123)
    val = generate_dataset(1000)
    with open(data_dir / "gsm8k_val.jsonl", "w") as f:
        for s in val:
            f.write(json.dumps(s) + "\n")
    print(f"Val: {len(val)} samples")

    print(f"Sample: {train[0]['question']}")
    print(f"Answer: {train[0]['answer'][:80]}...")
    print(f"Data saved to {data_dir}/")
