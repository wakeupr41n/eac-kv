"""
Module 7 v4: MRPC — Manual Training Loop (avoids HF API issues)
=================================================================
Fine-tune ALBERT on MRPC at σ∈{0, 0.02, 0.05}.
3 runs/condition. Manual training loop — no HF Trainer dependency.
"""
import torch, torch.nn.functional as F, numpy as np, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from datasets import load_dataset
from torch.utils.data import DataLoader
from scipy import stats as scipy_stats

DEVICE = "cuda"


@torch.no_grad()
def measure_dissim(model, texts, tokenizer):
    n_layers = model.config.num_hidden_layers
    dissims = []
    for text in texts:
        batch = tokenizer(text, return_tensors="pt", truncation=True, max_length=64)
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        with torch.no_grad():
            out = model(**batch, output_hidden_states=True)
        hs = out.hidden_states[1:]
        stacked = torch.stack([h.mean(dim=1).squeeze(0) for h in hs]).unsqueeze(0)
        xn = F.normalize(stacked.float(), dim=-1)
        sim = xn @ xn.transpose(-2, -1)
        msk = torch.triu(torch.ones(n_layers, n_layers, device=sim.device), diagonal=1)
        d = float(1.0-(sim*msk).sum()/(n_layers*(n_layers-1)/2))
        dissims.append(max(0.0, min(1.0, d)))
    return float(np.mean(dissims))


def train_eval(model, tokenizer, train_ds, val_ds, sigma, n_epochs=3, lr=2e-5):
    n_layers = model.config.num_hidden_layers
    hd = model.config.hidden_size
    torch.manual_seed(42)
    biases = [torch.randn(hd)*sigma for _ in range(n_layers)] if sigma>0 else [torch.zeros(hd) for _ in range(n_layers)]
    shared_attn = model.albert.encoder.albert_layer_groups[0].albert_layers[0].attention
    counter = [0]
    def hook_fn(m, i, o):
        li = counter[0]; counter[0] += 1
        if li < n_layers:
            t = o[0]; b = biases[li].to(t.device).to(t.dtype)
            return (t + b.view(1,1,-1), None)
        return o
    hook = shared_attn.register_forward_hook(hook_fn)

    def collate(batch):
        s1 = [x["sentence1"] for x in batch]; s2 = [x["sentence2"] for x in batch]
        enc = tokenizer(s1, s2, truncation=True, max_length=128, padding=True, return_tensors="pt")
        return {k: v.to(DEVICE) for k, v in enc.items()}, torch.tensor([x["label"] for x in batch]).to(DEVICE)

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=32, collate_fn=collate)

    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    for epoch in range(n_epochs):
        model.train()
        for batch, labels in train_loader:
            counter[0] = 0
            logits = model(**batch).logits
            loss = F.cross_entropy(logits, labels)
            opt.zero_grad(); loss.backward(); opt.step()

    model.eval()
    correct, total = 0, 0
    all_preds, all_labels = [], []
    for batch, labels in val_loader:
        counter[0] = 0
        with torch.no_grad():
            logits = model(**batch).logits
        preds = logits.argmax(-1)
        correct += (preds == labels).sum().item()
        total += len(labels)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    acc = correct / total
    # F1 for paraphrase (label 1)
    tp = sum(1 for p, l in zip(all_preds, all_labels) if p == 1 and l == 1)
    fp = sum(1 for p, l in zip(all_preds, all_labels) if p == 1 and l == 0)
    fn = sum(1 for p, l in zip(all_preds, all_labels) if p == 0 and l == 1)
    f1 = 2*tp/(2*tp+fp+fn+1e-10)

    hook.remove()
    return acc, f1


def main():
    print("=" * 60)
    print("Module 7 v4: MRPC (manual training)")
    print("=" * 60)

    print("Loading MRPC...")
    dataset = load_dataset("glue", "mrpc")
    tokenizer = AutoTokenizer.from_pretrained("albert-base-v2")
    train_ds = list(dataset["train"])
    val_ds = list(dataset["validation"])
    print(f"  Train: {len(train_ds)}, Val: {len(val_ds)}")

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

    results = {}
    for sigma in [0.0, 0.02, 0.05]:
        label = f"σ={sigma}"
        accs, f1s, pre_ds, post_ds = [], [], [], []
        for run in range(3):
            print(f"  {label} run {run+1}/3...")
            model = AutoModelForSequenceClassification.from_pretrained(
                "albert-base-v2", num_labels=2).to(DEVICE)
            pre_d = measure_dissim(model, texts, tokenizer)
            acc, f1 = train_eval(model, tokenizer, train_ds, val_ds, sigma)
            post_d = measure_dissim(model, texts, tokenizer)
            accs.append(acc); f1s.append(f1)
            pre_ds.append(pre_d); post_ds.append(post_d)
            del model; torch.cuda.empty_cache()

        results[label] = {
            "sigma": sigma,
            "acc_mean": round(np.mean(accs), 4), "acc_std": round(np.std(accs, ddof=1), 4),
            "f1_mean": round(np.mean(f1s), 4), "f1_std": round(np.std(f1s, ddof=1), 4),
            "pre_dissim": round(np.mean(pre_ds), 4),
            "post_dissim": round(np.mean(post_ds), 4),
            "delta_dissim": round(np.mean(post_ds)-np.mean(pre_ds), 4),
        }
        print(f"    F1={np.mean(f1s):.4f}±{np.std(f1s,ddof=1):.4f}, acc={np.mean(accs):.4f}, Δdissim={results[label]['delta_dissim']:+.4f}")

    print(f"\n{'='*60}")
    print(f"MRPC RESULTS")
    print(f"{'='*60}")
    base_f1 = results["σ=0.0"]["f1_mean"]
    for label in ["σ=0.0", "σ=0.02", "σ=0.05"]:
        r = results[label]
        delta = r["f1_mean"] - base_f1
        print(f"  {label}: F1={r['f1_mean']:.4f}±{r['f1_std']:.4f}, ΔF1={delta:+.4f}, Δdissim={r['delta_dissim']:+.4f}")

    os.makedirs("/root/results", exist_ok=True)
    with open("/root/results/mrpc_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Saved.")


if __name__ == "__main__":
    main()
