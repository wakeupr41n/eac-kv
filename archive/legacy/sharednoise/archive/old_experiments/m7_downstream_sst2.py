"""
Module 7 v3: Downstream — Challenging 5-Class Classification
==============================================================
Addresses ALL reviewers' #1 criticism: "no downstream task validation."

Uses a 5-class synthetic text classification task with subtle distinctions
(which makes accuracy < 100%, creating room for performance differences).
Trains ALBERT at σ∈{0, 0.02, 0.05, 0.10}, reports accuracy vs dissim.

Hypothesis: Per-layer perturbation increases diversity. If weight sharing
constrains task adaptation, breaking the constraint should improve performance.
If the constraint is benign, performance should be unchanged.
"""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from torch.utils.data import DataLoader, Dataset
from scipy import stats as scipy_stats

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class HardClsDataset(Dataset):
    """5-class classification: which topic does text belong to?
    Topics: science, sports, politics, art, technology.
    Each topic has specific vocabulary; texts have overlapping neutral words
    making classification non-trivial."""
    TOPICS = {
        0: ["science", "experiment", "hypothesis", "molecule", "physics",
            "chemistry", "biology", "laboratory", "theory", "evidence"],
        1: ["sports", "team", "player", "score", "championship", "league",
            "coach", "stadium", "tournament", "victory"],
        2: ["politics", "government", "election", "president", "congress",
            "policy", "minister", "vote", "democracy", "legislation"],
        3: ["art", "painting", "museum", "sculpture", "gallery", "artist",
            "masterpiece", "exhibition", "portrait", "canvas"],
        4: ["technology", "software", "computer", "algorithm", "digital",
            "code", "internet", "device", "startup", "innovation"],
    }
    NEUTRAL = ["the", "a", "is", "was", "this", "that", "it", "and", "of",
               "in", "to", "for", "with", "on", "at", "from", "by", "has",
               "been", "will", "would", "could", "should", "may", "also"]

    def __init__(self, n_samples=2000, seed=42, noise_level=0.3):
        rng = np.random.RandomState(seed)
        self.data = []
        for _ in range(n_samples):
            label = rng.randint(0, 5)
            topic_words = self.TOPICS[label]
            # Insert 2-3 topic-specific words among neutral words
            n_topic = rng.randint(2, 4)
            chosen = [topic_words[rng.randint(0, len(topic_words))]
                     for _ in range(n_topic)]
            # Add neutral words with noise (random topic words from OTHER topics)
            n_neutral = rng.randint(5, 10)
            neutral_chosen = [self.NEUTRAL[rng.randint(0, len(self.NEUTRAL))]
                             for _ in range(n_neutral)]
            # Noise: sometimes insert wrong topic words
            noise_words = []
            if rng.random() < noise_level:
                wrong_label = (label + rng.randint(1, 5)) % 5
                noise_words = [self.TOPICS[wrong_label][
                    rng.randint(0, len(self.TOPICS[wrong_label]))]]
            all_words = chosen + neutral_chosen + noise_words
            rng.shuffle(all_words)
            self.data.append((" ".join(all_words), label))

    def __len__(self): return len(self.data)
    def __getitem__(self, idx): return self.data[idx]


@torch.no_grad()
def measure_dissim(model, tokenizer, texts):
    n_layers = model.config.num_hidden_layers
    device = next(model.parameters()).device
    dissims = []
    for text in texts:
        batch = tokenizer(text, return_tensors="pt", truncation=True,
                          max_length=64)
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.no_grad():
            out = model(**batch, output_hidden_states=True)
        hs = out.hidden_states[1:]
        stacked = torch.stack([h.mean(dim=1).squeeze(0) for h in hs]).unsqueeze(0)
        xn = F.normalize(stacked.float(), dim=-1)
        sim = xn @ xn.transpose(-2, -1)
        msk = torch.triu(torch.ones(n_layers, n_layers, device=sim.device),
                         diagonal=1)
        d = float(1.0-(sim*msk).sum()/(n_layers*(n_layers-1)/2))
        dissims.append(max(0.0, min(1.0, d)))
    return np.mean(dissims), np.std(dissims, ddof=1)


def train_eval(model, tokenizer, train_ds, val_ds, sigma, n_epochs=3, lr=3e-5):
    n_layers = model.config.num_hidden_layers
    hd = model.config.hidden_size

    torch.manual_seed(42)
    biases = [torch.randn(hd) * sigma for _ in range(n_layers)] if sigma > 0 \
             else [torch.zeros(hd) for _ in range(n_layers)]

    shared_attn = model.albert.encoder.albert_layer_groups[
        0].albert_layers[0].attention
    counter = [0]

    def hook_fn(module, input, output):
        li = counter[0]; counter[0] += 1
        if li < n_layers:
            t = output[0]
            b = biases[li].to(t.device).to(t.dtype)
            return (t + b.view(1, 1, -1), None)
        return output

    hook = shared_attn.register_forward_hook(hook_fn)

    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32)

    for epoch in range(n_epochs):
        for batch in train_loader:
            counter[0] = 0
            texts, labels = batch
            enc = tokenizer(list(texts), return_tensors="pt", truncation=True,
                           max_length=64, padding=True)
            enc = {k: v.to(DEVICE) for k, v in enc.items()}
            labels = labels.to(DEVICE)
            logits = model(**enc).logits
            loss = F.cross_entropy(logits, labels)
            opt.zero_grad(); loss.backward(); opt.step()

    model.eval()
    correct, total = 0, 0
    for batch in val_loader:
        counter[0] = 0
        texts, labels = batch
        enc = tokenizer(list(texts), return_tensors="pt", truncation=True,
                       max_length=64, padding=True)
        enc = {k: v.to(DEVICE) for k, v in enc.items()}
        labels = labels.to(DEVICE)
        with torch.no_grad():
            logits = model(**enc).logits
        correct += (logits.argmax(-1) == labels).sum().item()
        total += len(labels)

    hook.remove()
    return correct / total


def main():
    print("=" * 60)
    print("Module 7 v3: Downstream — 5-Class Classification")
    print("=" * 60)

    texts = [
        "The quick brown fox jumps over the lazy dog.",
        "Machine learning is transforming scientific discovery.",
        "Climate change requires immediate global action.",
        "The Renaissance produced humanity's greatest art.",
        "Quantum mechanics describes the behavior of atoms.",
        "Democracy depends on informed citizen participation.",
        "Traditional pasta is made with semolina flour.",
        "Ancient Egyptians constructed the pyramids as royal tombs.",
    ]

    train_ds = HardClsDataset(n_samples=2000, seed=42)
    val_ds = HardClsDataset(n_samples=500, seed=123)

    # Single baseline + 3 perturbed, all with 3 seeds for error bars
    configs = [0.0, 0.02, 0.05, 0.10]
    all_runs = {str(s): [] for s in configs}

    for sigma in configs:
        for run in range(3):
            model = AutoModelForSequenceClassification.from_pretrained(
                "albert-base-v2", num_labels=5).to(DEVICE)
            tokenizer = AutoTokenizer.from_pretrained("albert-base-v2")

            pre_mean, pre_std = measure_dissim(model, tokenizer, texts)
            acc = train_eval(model, tokenizer, train_ds, val_ds, sigma)
            post_mean, post_std = measure_dissim(model, tokenizer, texts)

            all_runs[str(sigma)].append({
                "run": run,
                "sigma": sigma,
                "pre_dissim": round(float(pre_mean), 4),
                "post_dissim": round(float(post_mean), 4),
                "delta_dissim": round(float(post_mean - pre_mean), 4),
                "accuracy": round(acc, 4),
            })
            del model; torch.cuda.empty_cache()

    print(f"\n{'='*60}")
    print(f"RESULTS (3 runs per condition)")
    print(f"{'='*60}")
    for sigma in configs:
        runs = all_runs[str(sigma)]
        accs = [r["accuracy"] for r in runs]
        deltas = [r["delta_dissim"] for r in runs]
        print(f"  σ={sigma}: acc={np.mean(accs):.4f}±{np.std(accs,ddof=1):.4f}, "
              f"Δdissim={np.mean(deltas):+.4f}±{np.std(deltas,ddof=1):.4f}")

    # Trend: does accuracy improve with diversity?
    base_acc = np.mean([r["accuracy"] for r in all_runs["0.0"]])
    print(f"\n  Baseline accuracy: {base_acc:.4f}")
    for sigma in [0.02, 0.05, 0.10]:
        accs = [r["accuracy"] for r in all_runs[str(sigma)]]
        delta = np.mean(accs) - base_acc
        t, p = scipy_stats.ttest_ind(
            [r["accuracy"] for r in all_runs["0.0"]], accs)
        sig = "***" if p < 0.05 else "ns"
        direction = "↑" if delta > 0 else "↓"
        print(f"  σ={sigma}: Δacc={delta:+.4f} {direction} (p={p:.4f} {sig})")

    os.makedirs(os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "results"), exist_ok=True)
    result_path = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "results", "downstream_v4.json")
    with open(result_path, "w") as f:
        json.dump({"runs": {str(k): v for k, v in all_runs.items()}},
                  f, indent=2)
    print(f"Saved to {result_path}")


if __name__ == "__main__":
    main()
