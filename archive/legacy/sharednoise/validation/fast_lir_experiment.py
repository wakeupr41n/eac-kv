#!/usr/bin/env python3
"""
FAST LIR VALIDATION EXPERIMENT
==============================
Same logic as lir_validation_experiment.py but optimized for speed:
- Smaller dimension (d=256)
- Fewer trials
- Faster solver settings
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from scipy.stats import mode
import time

np.random.seed(42)

def generate_synthetic_embeddings(n_samples=1000, d_model=256, n_steps=5,
                                   signal_strength=0.3, tokenization_loss=0.18,
                                   n_classes=10, noise_std=0.1):
    """Generate synthetic CoT hidden states."""
    # Create orthogonal signal directions
    signal_directions = np.random.randn(n_classes, d_model)
    for i in range(n_classes):
        for j in range(i):
            signal_directions[i] -= np.dot(signal_directions[i], signal_directions[j]) * signal_directions[j]
        signal_directions[i] /= np.linalg.norm(signal_directions[i])

    labels = np.random.randint(0, n_classes, size=n_samples)
    embeddings = np.zeros((n_samples, n_steps + 1, d_model), dtype=np.float32)

    for i in range(n_samples):
        y = labels[i]
        h = signal_strength * signal_directions[y] + noise_std * np.random.randn(d_model)
        embeddings[i, 0] = h
        for t in range(1, n_steps + 1):
            quantization_noise = tokenization_loss * np.random.randn(d_model)
            stabilization = 0.1 * signal_strength * signal_directions[y]
            h = h + stabilization - quantization_noise + 0.05 * np.random.randn(d_model)
            h = h / (np.linalg.norm(h) / np.sqrt(d_model)) * np.sqrt(d_model) * 0.1
            embeddings[i, t] = h

    return embeddings, labels, signal_directions

def generate_lir_embeddings(n_samples=1000, d_model=256, n_iterations=5,
                             signal_strength=0.3, n_classes=10):
    """Generate LIR hidden states (no tokenization degradation)."""
    signal_directions = np.random.randn(n_classes, d_model)
    for i in range(n_classes):
        for j in range(i):
            signal_directions[i] -= np.dot(signal_directions[i], signal_directions[j]) * signal_directions[j]
        signal_directions[i] /= np.linalg.norm(signal_directions[i])

    labels = np.random.randint(0, n_classes, size=n_samples)
    embeddings = np.zeros((n_samples, n_iterations + 1, d_model), dtype=np.float32)

    for i in range(n_samples):
        y = labels[i]
        h = signal_strength * signal_directions[y] + 0.1 * np.random.randn(d_model)
        embeddings[i, 0] = h
        for t in range(1, n_iterations + 1):
            refinement = 0.05 * signal_directions[y] + 0.02 * np.random.randn(d_model)
            h = h + refinement
            embeddings[i, t] = h

    return embeddings, labels

def train_probe(X_tr, y_tr, X_te, y_te):
    """Fast linear probe training."""
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)
    clf = LogisticRegression(max_iter=500, C=1.0, random_state=42)
    clf.fit(X_tr_s, y_tr)
    return accuracy_score(y_te, clf.predict(X_te_s)), accuracy_score(y_tr, clf.predict(X_tr_s))

def shuffled_baseline(X_tr, y_tr, X_te, y_te, n_trials=10):
    """Mean accuracy with shuffled labels."""
    accs = []
    for s in range(n_trials):
        y_shuf = np.random.permutation(y_tr)
        scaler = StandardScaler()
        X_s = scaler.fit_transform(X_tr)
        X_ts = scaler.transform(X_te)
        clf = LogisticRegression(max_iter=500, C=1.0, random_state=s)
        clf.fit(X_s, y_shuf)
        accs.append(accuracy_score(y_te, clf.predict(X_ts)))
    return np.mean(accs), np.std(accs)

def mi_lower_bound(acc, n_classes):
    """Fano inequality lower bound on normalized MI."""
    Pe = max(1e-6, min(1.0 - 1e-6, 1.0 - acc))
    H2 = -Pe * np.log2(Pe) - (1 - Pe) * np.log2(1 - Pe)
    H_Y_given_Xhat = H2 + Pe * np.log2(max(n_classes - 1, 1))
    H_Y = np.log2(n_classes)
    return max(0, (H_Y - H_Y_given_Xhat) / H_Y)

def main():
    start = time.time()
    n_samples = 1000
    d_model = 256
    n_steps = 5
    n_classes = 10

    print("=" * 68)
    print("  LIR VALIDATION: Probing Information Loss Experiment")
    print(f"  (n={n_samples}, d={d_model}, steps={n_steps}, classes={n_classes})")
    print("=" * 68)

    # --- 1. CALIBRATION CHECK ---
    print("\n--- 1. Probe Calibration ---")
    print(f"  {'Signal':<10s} {'Test Acc':<12s} {'Shuffled':<12s} {'Above Chance':<14s}")
    print("  " + "-" * 50)
    for s in [0.0, 0.1, 0.2, 0.3, 0.5, 0.7]:
        emb, lab, _ = generate_synthetic_embeddings(
            n_samples=500, d_model=d_model, n_steps=0,
            signal_strength=s, n_classes=n_classes
        )
        n_tr = int(0.7 * 500)
        idx = np.random.permutation(500)
        test_acc, _ = train_probe(emb[idx[:n_tr], 0], lab[idx[:n_tr]],
                                   emb[idx[n_tr:], 0], lab[idx[n_tr:]])
        shuf_m, _ = shuffled_baseline(emb[idx[:n_tr], 0], lab[idx[:n_tr]],
                                        emb[idx[n_tr:], 0], lab[idx[n_tr:]])
        print(f"  {s:<10.1f} {test_acc:<12.4f} {shuf_m:<12.4f} {test_acc - shuf_m:+.4f}")

    # --- 2. CoT vs LIR COMPARISON ---
    print("\n--- 2. CoT vs LIR Probe Accuracy Trajectory ---")
    cot_emb, cot_lab, _ = generate_synthetic_embeddings(
        n_samples=n_samples, d_model=d_model, n_steps=n_steps,
        tokenization_loss=0.18, n_classes=n_classes
    )
    lir_emb, lir_lab = generate_lir_embeddings(
        n_samples=n_samples, d_model=d_model, n_iterations=n_steps,
        n_classes=n_classes
    )

    n_tr = int(0.7 * n_samples)
    idx = np.random.permutation(n_samples)
    tr_i, te_i = idx[:n_tr], idx[n_tr:]

    maj_base = accuracy_score(lir_lab[te_i],
                               np.full_like(lir_lab[te_i], mode(lir_lab[tr_i], keepdims=False).mode))
    shuf_m, shuf_s = shuffled_baseline(cot_emb[tr_i, 0], cot_lab[tr_i],
                                         cot_emb[te_i, 0], cot_lab[te_i])
    print(f"  Majority baseline: {maj_base:.3f}  Shuffled baseline: {shuf_m:.3f}+/-{shuf_s:.3f}")

    print(f"\n  {'Step':<8s} {'CoT Acc':<12s} {'CoT MI':<10s} {'LIR Acc':<12s} {'LIR MI':<10s} {'Delta':<10s}")
    print("  " + "-" * 62)

    cot_results = []
    lir_results = []
    for step in range(n_steps + 1):
        cot_acc, _ = train_probe(cot_emb[tr_i, step], cot_lab[tr_i],
                                  cot_emb[te_i, step], cot_lab[te_i])
        cot_mi = mi_lower_bound(cot_acc, n_classes)

        lir_acc, _ = train_probe(lir_emb[tr_i, step], lir_lab[tr_i],
                                  lir_emb[te_i, step], lir_lab[te_i])
        lir_mi = mi_lower_bound(lir_acc, n_classes)

        delta = lir_acc - cot_acc
        cot_results.append(cot_acc)
        lir_results.append(lir_acc)

        marker = " <-- pre-reasoning" if step == 0 else (" <-- final" if step == n_steps else "")
        print(f"  {step:<8d} {cot_acc:<12.4f} {cot_mi:<10.4f} {lir_acc:<12.4f} {lir_mi:<10.4f} {delta:+.4f}  {marker}")

    # --- 3. SUMMARY STATISTICS ---
    print(f"\n--- 3. Summary ---")
    cot_drop = cot_results[0] - cot_results[-1]
    lir_drop = lir_results[0] - lir_results[-1]
    print(f"  CoT: probe acc {cot_results[0]:.3f} -> {cot_results[-1]:.3f} (drop: {cot_drop:.3f}, {cot_drop/cot_results[0]*100:.1f}%)")
    print(f"  LIR: probe acc {lir_results[0]:.3f} -> {lir_results[-1]:.3f} (drop: {lir_drop:.3f}, {lir_drop/lir_results[0]*100:.1f}%)")
    print(f"  Per-step CoT degradation: {cot_drop/n_steps*100:.1f} percentage points")
    print(f"  LIR preserves: {lir_results[-1]/cot_results[-1]*100:.1f}% relative to CoT final accuracy")

    # --- 4. TOKENIZATION LOSS ABLATION ---
    print(f"\n--- 4. Tokenization Loss Ablation ---")
    print(f"  {'Loss':<10s} {'Step0 MI':<12s} {'Step5 MI':<12s} {'MI Drop':<12s} {'Detectable?':<14s}")
    print("  " + "-" * 60)
    for loss in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]:
        emb, lab, _ = generate_synthetic_embeddings(
            n_samples=500, d_model=d_model, n_steps=n_steps,
            tokenization_loss=loss, n_classes=n_classes
        )
        n_tr = int(0.7 * 500)
        idx = np.random.permutation(500)
        tr_i, te_i = idx[:n_tr], idx[n_tr:]
        acc0, _ = train_probe(emb[tr_i, 0], lab[tr_i], emb[te_i, 0], lab[te_i])
        acc5, _ = train_probe(emb[tr_i, -1], lab[tr_i], emb[te_i, -1], lab[te_i])
        mi0 = mi_lower_bound(acc0, n_classes)
        mi5 = mi_lower_bound(acc5, n_classes)
        drop = mi0 - mi5
        detectable = "YES" if drop > 0.02 else "NO"
        print(f"  {loss:<10.2f} {mi0:<12.4f} {mi5:<12.4f} {drop:<12.4f} {detectable:<14s}")

    elapsed = time.time() - start
    print(f"\n{'='*68}")
    print(f"  VALIDATION COMPLETE in {elapsed:.1f}s")
    print(f"{'='*68}")

    # Decision criteria
    print(f"\n  ORAL-WORTHINESS CHECKS:")
    above_chance = cot_results[0] - max(shuf_m, 1.0/n_classes)
    checks = {
        "Pre-CoT probe above chance (>0.10)": above_chance > 0.10,
        "Detectable CoT degradation (>2%/step)": cot_drop/n_steps > 0.02,
        "LIR outperforms CoT at final step": lir_results[-1] > cot_results[-1],
        "LIR preserves signal across iterations": lir_drop < cot_drop * 0.5,
    }
    for check, passed in checks.items():
        print(f"    [{('PASS' if passed else 'FAIL')}] {check}")

    n_pass = sum(checks.values())
    print(f"\n  VERDICT: {n_pass}/{len(checks)} checks passed")
    if n_pass >= 3:
        print("  RECOMMENDATION: Methodology is sound. Proceed to full LLM experiment.")
    else:
        print("  RECOMMENDATION: Methodology needs refinement. Do not proceed without fixes.")

if __name__ == "__main__":
    main()
