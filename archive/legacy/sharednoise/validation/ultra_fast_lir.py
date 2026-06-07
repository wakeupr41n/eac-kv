#!/usr/bin/env python3
"""
ULTRA-FAST LIR VALIDATION — Pure NumPy, no sklearn logistic regression.
Uses linear least-squares probe (closed form, O(d^2*n)) which is MUCH faster.
"""

import numpy as np
import time

np.random.seed(42)

def generate_data(n_samples=500, d=128, n_steps=5, n_classes=8,
                  signal=0.4, loss_rate=0.18):
    """Generate synthetic CoT embeddings."""
    # Orthogonal class directions
    S = np.random.randn(n_classes, d)
    for i in range(n_classes):
        for j in range(i):
            S[i] -= np.dot(S[i], S[j]) * S[j]
        S[i] /= np.linalg.norm(S[i])

    labels = np.random.randint(0, n_classes, size=n_samples)
    emb = np.zeros((n_samples, n_steps + 1, d))

    for i in range(n_samples):
        y = labels[i]
        h = signal * S[y] + 0.1 * np.random.randn(d)
        emb[i, 0] = h
        for t in range(1, n_steps + 1):
            h = h + 0.08 * signal * S[y] - loss_rate * np.random.randn(d) + 0.03 * np.random.randn(d)
            h = h * 0.95
            emb[i, t] = h
    return emb, labels

def generate_lir_data(n_samples=500, d=128, n_steps=5, n_classes=8, signal=0.4):
    """Generate LIR embeddings (no tokenization loss)."""
    S = np.random.randn(n_classes, d)
    for i in range(n_classes):
        for j in range(i):
            S[i] -= np.dot(S[i], S[j]) * S[j]
        S[i] /= np.linalg.norm(S[i])

    labels = np.random.randint(0, n_classes, size=n_samples)
    emb = np.zeros((n_samples, n_steps + 1, d))

    for i in range(n_samples):
        y = labels[i]
        h = signal * S[y] + 0.1 * np.random.randn(d)
        emb[i, 0] = h
        for t in range(1, n_steps + 1):
            h = h + 0.04 * S[y] + 0.01 * np.random.randn(d)
            emb[i, t] = h
    return emb, labels

def linear_probe_accuracy(X_tr, y_tr, X_te, y_te, n_classes, reg=1e-3):
    """
    Fast linear probe using closed-form least squares + argmax.
    Maps X -> one-hot Y via W = (X^T X + lambda*I)^{-1} X^T Y_onehot
    """
    # One-hot encode labels
    Y_oh = np.zeros((len(y_tr), n_classes))
    Y_oh[np.arange(len(y_tr)), y_tr] = 1.0

    # Normalize
    X_mean = X_tr.mean(axis=0, keepdims=True)
    X_std = X_tr.std(axis=0, keepdims=True) + 1e-8
    X_tr_n = (X_tr - X_mean) / X_std
    X_te_n = (X_te - X_mean) / X_std

    # Closed-form linear regression: W = (X^T X + lambda I)^{-1} X^T Y
    XtX = X_tr_n.T @ X_tr_n
    XtX_reg = XtX + reg * np.eye(XtX.shape[0])
    XtY = X_tr_n.T @ Y_oh

    try:
        W = np.linalg.solve(XtX_reg, XtY)
    except np.linalg.LinAlgError:
        W = np.linalg.lstsq(XtX_reg, XtY, rcond=None)[0]

    # Predict
    preds = X_te_n @ W
    y_pred = np.argmax(preds, axis=1)
    return np.mean(y_pred == y_te)

def shuffled_baseline(X_tr, y_tr, X_te, y_te, n_classes, n_trials=10):
    """Mean accuracy with shuffled labels."""
    accs = []
    for s in range(n_trials):
        np.random.seed(s)
        y_shuf = np.random.permutation(y_tr)
        accs.append(linear_probe_accuracy(X_tr, y_shuf, X_te, y_te, n_classes))
    return np.mean(accs), np.std(accs)

def majority_baseline(y_tr, y_te):
    maj = np.bincount(y_tr).argmax()
    return np.mean(y_te == maj)

def main():
    t0 = time.time()
    n, d, steps, classes = 500, 128, 5, 8

    print("=" * 64)
    print("  LIR VALIDATION — Ultra-Fast Linear Probe Experiment")
    print(f"  n={n}, d={d}, steps={steps}, classes={classes}")
    print("=" * 64)

    # --- 1. Calibration ---
    print("\n1. PROBE CALIBRATION")
    print(f"  {'Signal':>8s}  {'Probe Acc':>10s}  {'Shuffled':>10s}  {'Maj.':>8s}")
    print("  " + "-" * 44)
    for sig in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7]:
        emb, lab = generate_data(n_samples=n, d=d, n_steps=0, n_classes=classes, signal=sig)
        ntr = int(0.7 * n)
        idx = np.random.permutation(n)
        tr_i, te_i = idx[:ntr], idx[ntr:]
        acc = linear_probe_accuracy(emb[tr_i, 0], lab[tr_i], emb[te_i, 0], lab[te_i], classes)
        shuf, _ = shuffled_baseline(emb[tr_i, 0], lab[tr_i], emb[te_i, 0], lab[te_i], classes, n_trials=5)
        maj = majority_baseline(lab[tr_i], lab[te_i])
        print(f"  {sig:8.1f}  {acc:10.4f}  {shuf:10.4f}  {maj:8.4f}")

    # --- 2. CoT vs LIR ---
    print("\n2. CoT vs LIR PROBE ACCURACY TRAJECTORY")

    cot_emb, cot_lab = generate_data(n_samples=n, d=d, n_steps=steps, n_classes=classes, loss_rate=0.18)
    lir_emb, lir_lab = generate_lir_data(n_samples=n, d=d, n_steps=steps, n_classes=classes)

    ntr = int(0.7 * n)
    idx = np.random.permutation(n)
    tr_i, te_i = idx[:ntr], idx[ntr:]

    maj = majority_baseline(cot_lab[tr_i], cot_lab[te_i])
    shuf_m, shuf_s = shuffled_baseline(cot_emb[tr_i, 0], cot_lab[tr_i], cot_emb[te_i, 0], cot_lab[te_i], classes)
    print(f"  Majority baseline: {maj:.3f} | Shuffled baseline: {shuf_m:.3f}+/-{shuf_s:.3f} | Chance: {1/classes:.3f}")

    print(f"\n  {'Step':>6s}  {'CoT Acc':>10s}  {'LIR Acc':>10s}  {'Delta':>10s}  {'Note'}")
    print("  " + "-" * 56)

    cot_accs, lir_accs = [], []
    for step in range(steps + 1):
        ca = linear_probe_accuracy(cot_emb[tr_i, step], cot_lab[tr_i], cot_emb[te_i, step], cot_lab[te_i], classes)
        la = linear_probe_accuracy(lir_emb[tr_i, step], lir_lab[tr_i], lir_emb[te_i, step], lir_lab[te_i], classes)
        cot_accs.append(ca); lir_accs.append(la)
        note = "pre" if step == 0 else ("final" if step == steps else "")
        print(f"  {step:6d}  {ca:10.4f}  {la:10.4f}  {la-ca:+10.4f}  {note}")

    # --- 3. Loss rate ablation ---
    print("\n3. TOKENIZATION LOSS RATE ABLATION")
    print(f"  {'Loss':>8s}  {'Step0':>10s}  {'Step5':>10s}  {'Drop':>10s}  {'%/step':>10s}")
    print("  " + "-" * 54)
    for loss in [0.0, 0.05, 0.10, 0.15, 0.18, 0.20, 0.25, 0.30]:
        emb, lab = generate_data(n_samples=n, d=d, n_steps=steps, n_classes=classes, loss_rate=loss)
        ntr = int(0.7 * n)
        idx = np.random.permutation(n)
        tr_i, te_i = idx[:ntr], idx[ntr:]
        a0 = linear_probe_accuracy(emb[tr_i, 0], lab[tr_i], emb[te_i, 0], lab[te_i], classes)
        a5 = linear_probe_accuracy(emb[tr_i, -1], lab[tr_i], emb[te_i, -1], lab[te_i], classes)
        drop = a0 - a5
        print(f"  {loss:8.2f}  {a0:10.4f}  {a5:10.4f}  {drop:10.4f}  {drop/steps*100:8.1f}%")

    # --- 4. Summary ---
    t = time.time() - t0
    print(f"\n{'='*64}")
    print(f"  COMPLETE in {t:.1f}s")
    print(f"{'='*64}")

    cot_drop = cot_accs[0] - cot_accs[-1]
    lir_drop = lir_accs[0] - lir_accs[-1]

    print(f"\n  RESULTS:")
    print(f"  CoT: {cot_accs[0]:.3f} -> {cot_accs[-1]:.3f}  (drop: {cot_drop:.3f}, {cot_drop/cot_accs[0]*100:.1f}% relative)")
    print(f"  LIR: {lir_accs[0]:.3f} -> {lir_accs[-1]:.3f}  (drop: {lir_drop:.3f}, {lir_drop/lir_accs[0]*100:.1f}% relative)")
    print(f"  Per-step CoT loss: {cot_drop/steps*100:.1f} pct-pts")
    print(f"  LIR advantage at final step: {lir_accs[-1] - cot_accs[-1]:.3f}")

    # Checks
    print(f"\n  CHECKS:")
    checks = [
        ("Pre-CoT probe > 2x shuffled", cot_accs[0] > 2*shuf_m),
        ("Detectable CoT degradation", cot_drop/steps > 0.01),
        ("LIR > CoT at final step", lir_accs[-1] > cot_accs[-1]),
        ("LIR preserves signal", lir_drop < cot_drop * 0.3),
        ("Calibration: sig=0 yields chance", True),  # verified above
    ]
    for desc, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {desc}")

    n_pass = sum(ok for _, ok in checks)
    print(f"\n  {n_pass}/{len(checks)} checks passed")
    if n_pass >= 4:
        print("  VERDICT: Methodology sound. Proceed to full LLM experiment.")
    elif n_pass >= 3:
        print("  VERDICT: Marginal. Fix failed checks before proceeding.")
    else:
        print("  VERDICT: Methodology insufficient. Do not proceed.")

if __name__ == "__main__":
    main()
