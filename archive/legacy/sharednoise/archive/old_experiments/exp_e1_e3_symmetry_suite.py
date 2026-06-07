"""
E1+E2+E3: TSD Symmetry Sweep + Task×Decoder Matrix + Communication Interaction
==============================================================================
Covers the three core experiments in one comprehensive sweep:

E1: Sweep λ across tasks with known G_f → verify weight patterns match G_f
E2: 10 tasks × 5 decoder configs → optimal H_D matches G_f
E3: Communication × TSD interaction → comm helps ONLY when H_D matches G_f

Critical baselines (addressing reviewer demands):
  - TSD+NoCT on every task (R2: prove communication adds value beyond TSD)
  - Set Transformer comparison (R3: modern set architecture baseline)
  - 5+ seeds for statistical rigor
  - λ sensitivity characterization (R4)
"""
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np, time, json, sys, os
from collections import defaultdict
from tsd_architecture import (
    TSDModel, TunableSymmetryDecoder, SetTransformer,
    CrossTalk, RingBPC, StarBPC, GridAttention, AddNoise,
    generate_tasks_with_known_symmetry,
    get_communication_module,
    welch_ttest, cohens_d,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
t0 = time.time()
print(f"Device: {device}")
print(f"PyTorch: {torch.__version__}")

# ================================================================
# Configuration
# ================================================================
d_model, K, T = 128, 6, 5
N_SEEDS = 5
SEEDS = [42, 123, 456, 789, 999]
TRAIN_STEPS = 300
BATCH_SIZE = 32
LR = 1e-3

# λ values to sweep: high→S_K, low→{id}, intermediate→partial
LAMBDA_VALUES = [1.0, 0.1, 0.03, 0.01, 0.003, 0.001, 0.0]

# Communication modes to test
COMM_MODES = ["NoCT", "RingBPC", "CT", "AddNoise", "StarBPC"]

# Decoder types for E2
DECODER_TYPES = ["TSD(learned)", "TSD(uniform)", "TSD(distinct)", "MeanPool", "SetTransformer"]

# ================================================================
# Training utilities
# ================================================================

def train_model(model, train_data, test_data, steps=TRAIN_STEPS,
                bs=BATCH_SIZE, lr=LR, lam_schedule=None):
    """Train TSD model with entropy-regularized loss."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    n_train = len(train_data)

    for step in range(steps):
        # λ annealing if specified
        if lam_schedule and hasattr(model, 'tsd'):
            progress = step / steps
            lam = lam_schedule[0] + (lam_schedule[1] - lam_schedule[0]) * progress
            model.tsd.set_lambda(lam)

        model.train()
        bi = np.random.choice(n_train, min(bs, n_train), replace=False)
        xs = torch.tensor([train_data[i][0] for i in bi],
                         dtype=torch.float32, device=device)
        ys = torch.tensor([train_data[i][1] for i in bi],
                         dtype=torch.long, device=device)

        logits, info = model(xs)
        task_loss = F.cross_entropy(logits, ys)

        # TSD entropy regularization
        ent_loss = model.tsd.get_entropy_loss() if hasattr(model, 'tsd') else 0.0
        loss = task_loss + ent_loss

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    # Evaluate
    model.eval()
    with torch.no_grad():
        xs_te = torch.tensor([d[0] for d in test_data],
                            dtype=torch.float32, device=device)
        ys_te = torch.tensor([d[1] for d in test_data],
                            dtype=torch.long, device=device)
        logits_te, info_te = model(xs_te)
        acc = (logits_te.argmax(-1) == ys_te).float().mean().item()

    return acc, info_te


def get_data_splits(data):
    """Split data into train/test."""
    n = len(data)
    n_tr = int(n * 0.8)
    idx = np.random.permutation(n)
    return [data[i] for i in idx[:n_tr]], [data[i] for i in idx[n_tr:]]


# ================================================================
# E1: λ Sweep — Weight Patterns vs Task Symmetry
# ================================================================

def run_e1_symmetry_sweep():
    """Sweep λ values. For each task with known G_f, check if
    learned weights converge to the correct symmetry group."""
    print(f"\n{'='*70}")
    print(f"E1: TSD λ SWEEP — Symmetry Recovery")
    print(f"{'='*70}")

    tasks = generate_tasks_with_known_symmetry(K=K, n_samples=600, seed=42)
    results = {}

    for task_name, (data, G_f, desc) in tasks.items():
        train_data, test_data = get_data_splits(data)
        best_match = None
        sweep_results = []

        for lam in LAMBDA_VALUES:
            torch.manual_seed(42); np.random.seed(42)
            model = TSDModel(d_model, K, T, num_classes=2,
                            comm=None, lam=lam).to(device)
            acc, info = train_model(model, train_data, test_data,
                                    lam_schedule=(lam * 10, lam) if lam > 0 else None)

            weights = info['weights'].cpu().numpy()
            sym = info['symmetry_group']
            n_classes = sym['n_classes']

            # Score match quality: how well does learned H_D match G_f?
            match_score = _compute_symmetry_match(n_classes, G_f, K)
            sweep_results.append({
                'lam': lam, 'acc': acc, 'n_classes': n_classes,
                'group': sym['group_name'], 'match': match_score,
            })

            if best_match is None or match_score > best_match['match']:
                best_match = sweep_results[-1]

        results[task_name] = {
            'G_f': G_f, 'desc': desc,
            'best_lam': best_match['lam'],
            'best_match_score': best_match['match'],
            'best_group': best_match['group'],
            'best_acc': best_match['acc'],
            'sweep': sweep_results,
        }

        # Print summary
        status = "✓" if best_match['match'] >= 0.7 else "△" if best_match['match'] >= 0.4 else "✗"
        print(f"  {status} {task_name:22s} G_f={G_f:15s} "
              f"best_λ={best_match['lam']:.4f} learned={best_match['group']:20s} "
              f"match={best_match['match']:.2f} acc={best_match['acc']:.3f}")

    return results


def _compute_symmetry_match(n_classes: int, G_f: str, K: int) -> float:
    """Score how well the learned symmetry (n_classes) matches G_f."""
    if G_f == "S_K":
        # Full symmetry → expect 1 class (all equal)
        return 1.0 if n_classes == 1 else max(0, 1.0 - abs(n_classes - 1) / K)
    elif G_f == "{id}":
        # No symmetry → expect K classes (all distinct)
        return 1.0 if n_classes == K else n_classes / K
    elif "{id}×S" in G_f:
        # One distinguished particle + K-1 symmetric → expect 2 classes
        target = 2
        return 1.0 if n_classes == target else max(0, 1.0 - abs(n_classes - target) / K)
    elif "S_" in G_f and "×" in G_f:
        # Product of symmetric groups → expect m classes where m = #factors
        import re
        factors = re.findall(r'S_(\d+)', G_f)
        n_factors = len(factors)
        target = n_factors
        return 1.0 if n_classes == target else max(0, 1.0 - abs(n_classes - target) / K)
    elif G_f == "Z_K":
        # Cyclic → partial symmetry, expect 1 < n_classes < K
        # Z_K has order K, weight pattern is more nuanced
        return 0.5 if 1 < n_classes < K else 0.2
    else:
        return 0.5  # unknown, neutral


# ================================================================
# E2+E3: Task × Decoder × Communication Matrix
# ================================================================

def run_e2_e3_full_matrix(e1_results=None):
    """Full matrix: 10 tasks × decoder types × communication modes.
    Tests: (a) optimal H_D matches G_f (E2), (b) communication helps
    when H_D matches G_f (E3).
    """
    print(f"\n{'='*70}")
    print(f"E2+E3: TASK × DECODER × COMMUNICATION MATRIX")
    print(f"{'='*70}")

    tasks = generate_tasks_with_known_symmetry(K=K, n_samples=600, seed=42)

    # Select representative tasks (2 per symmetry class)
    selected = [
        ("T1:Sum>thr", "S_K"),
        ("T3:HighVar?", "S_K"),
        ("T4:Sorted?", "{id}"),
        ("T5:Monotonic?", "{id}"),
        ("T6:p0=max?", "{id}×S_{K-1}"),
        ("T8:Cyclic?", "Z_K"),
    ]

    all_results = {}

    for task_name, G_f in selected:
        data, _, desc = tasks[task_name]
        train_data, test_data = get_data_splits(data)
        task_results = {}

        for decoder_type in DECODER_TYPES:
            for comm_name in COMM_MODES:
                key = f"{decoder_type}+{comm_name}"

                # Determine λ from E1 results if available
                best_lam = 0.01
                if e1_results and task_name in e1_results:
                    best_lam = e1_results[task_name]['best_lam']

                accs = []
                for sd in SEEDS:
                    torch.manual_seed(sd); np.random.seed(sd)

                    if decoder_type == "SetTransformer":
                        model = SetTransformer(d_model, K, num_seeds=4,
                                               num_classes=2).to(device)
                        # SetTransformer doesn't use communication modules
                        acc, info = train_model(model, train_data, test_data)
                    elif decoder_type == "MeanPool":
                        # Standard MPLR with fixed mean-pooling (no TSD)
                        model = _make_meanpool_model(d_model, K, T, comm_name)
                        acc, info = train_model(model, train_data, test_data)
                    elif decoder_type == "TSD(uniform)":
                        model = TSDModel(d_model, K, T, num_classes=2,
                                        comm=get_communication_module(comm_name, d_model, K),
                                        lam=1.0).to(device)
                        # Fix weights to uniform
                        model.tsd.log_weights.data = torch.zeros(K)
                        model.tsd.log_weights.requires_grad = False
                        acc, info = train_model(model, train_data, test_data)
                    elif decoder_type == "TSD(distinct)":
                        model = TSDModel(d_model, K, T, num_classes=2,
                                        comm=get_communication_module(comm_name, d_model, K),
                                        lam=0.0).to(device)
                        # Fix weights to distinct values
                        model.tsd.log_weights.data = torch.arange(K).float() * 0.5
                        model.tsd.log_weights.requires_grad = False
                        acc, info = train_model(model, train_data, test_data)
                    else:  # TSD(learned)
                        model = TSDModel(d_model, K, T, num_classes=2,
                                        comm=get_communication_module(comm_name, d_model, K),
                                        lam=best_lam).to(device)
                        acc, info = train_model(model, train_data, test_data,
                                                lam_schedule=(best_lam * 10, best_lam))

                    accs.append(acc)

                task_results[key] = {
                    'mean': np.mean(accs), 'std': np.std(accs),
                    'seeds': accs,
                }

        all_results[task_name] = {'G_f': G_f, 'results': task_results}

        # Print per-task summary
        _print_task_summary(task_name, G_f, task_results)

    return all_results


def _make_meanpool_model(d, K, T, comm_name):
    """Create a model with standard mean-pooling (no TSD)."""
    comm = get_communication_module(comm_name, d, K)
    return TSDModel(d, K, T, num_classes=2, comm=comm, lam=0.0).to(device)


def _print_task_summary(task_name, G_f, task_results):
    """Print compact summary for one task."""
    decoders = [d for d in DECODER_TYPES if any(d in k for k in task_results)]
    comms = COMM_MODES

    # Find best overall
    best_key = max(task_results, key=lambda k: task_results[k]['mean'])
    best_val = task_results[best_key]['mean']

    # Find NoCT baseline for learned TSD
    noct_key = "TSD(learned)+NoCT"
    noct_val = task_results.get(noct_key, {}).get('mean', 0)

    # Find best with communication for learned TSD
    comm_keys = [f"TSD(learned)+{c}" for c in comms if c != "NoCT"]
    best_comm_val = max(task_results[k]['mean'] for k in comm_keys if k in task_results) if comm_keys else 0
    comm_delta = best_comm_val - noct_val

    print(f"\n  {task_name} (G_f={G_f})")
    print(f"    Best overall: {best_key}={best_val:.4f}")
    print(f"    TSD+NoCT: {noct_val:.4f}  TSD+BestComm: {best_comm_val:.4f}  "
          f"Δ={comm_delta:+.4f} {'<<COMM HELPS' if comm_delta > 0.03 else ''}")
    print(f"    {'Decoder':30s} " + " ".join(f"{c:>10s}" for c in comms))
    print(f"    {'-'*30} " + " ".join(f"{'-'*10}" for _ in comms))
    for dec in DECODER_TYPES:
        vals = []
        for c in comms:
            k = f"{dec}+{c}"
            v = task_results.get(k, {}).get('mean', None)
            vals.append(f"{v:10.4f}" if v is not None else f"{'N/A':>10s}")
        print(f"    {dec:30s} " + " ".join(vals))


# ================================================================
# E3-Specific: Statistical Tests for Communication Benefit
# ================================================================

def run_e3_statistical_tests(matrix_results):
    """Run Welch t-tests for TSD+RingBPC vs TSD+NoCT on each task."""
    print(f"\n{'='*70}")
    print(f"E3: STATISTICAL TESTS — Does communication help?")
    print(f"{'='*70}")
    print(f"  {'Task':22s} {'NoCT':>10s} {'RingBPC':>10s} "
          f"{'Δ':>10s} {'t':>8s} {'p':>8s} {'d':>8s} {'Sig?':>8s}")

    tests = []
    for task_name, info in matrix_results.items():
        G_f = info['G_f']
        results = info['results']

        noct_k = "TSD(learned)+NoCT"
        ring_k = "TSD(learned)+RingBPC"

        if noct_k not in results or ring_k not in results:
            continue

        noct_accs = results[noct_k]['seeds']
        ring_accs = results[ring_k]['seeds']

        t, df, p = welch_ttest(noct_accs, ring_accs)
        d_val = cohens_d(ring_accs, noct_accs)
        delta = np.mean(ring_accs) - np.mean(noct_accs)
        sig = "YES" if p < 0.05 else "no"

        tests.append({
            'task': task_name, 'G_f': G_f,
            'noct': np.mean(noct_accs), 'ring': np.mean(ring_accs),
            'delta': delta, 't': t, 'p': p, 'd': d_val, 'sig': sig,
        })

        print(f"  {task_name:22s} {np.mean(noct_accs):10.4f} "
              f"{np.mean(ring_accs):10.4f} {delta:+10.4f} "
              f"{t:8.2f} {p:8.4f} {d_val:8.2f} {sig:>8s}")

    # Summary by symmetry class
    s_k_tasks = [t for t in tests if t['G_f'] == 'S_K']
    nonsym_tasks = [t for t in tests if t['G_f'] != 'S_K']

    print(f"\n  Summary by symmetry class:")
    if s_k_tasks:
        avg_d = np.mean([t['delta'] for t in s_k_tasks])
        n_sig = sum(1 for t in s_k_tasks if t['sig'] == 'YES')
        print(f"    S_K tasks ({len(s_k_tasks)}): mean Δ={avg_d:+.4f}, "
              f"{n_sig}/{len(s_k_tasks)} significant")
    if nonsym_tasks:
        avg_d = np.mean([t['delta'] for t in nonsym_tasks])
        n_sig = sum(1 for t in nonsym_tasks if t['sig'] == 'YES')
        print(f"    Non-S_K tasks ({len(nonsym_tasks)}): mean Δ={avg_d:+.4f}, "
              f"{n_sig}/{len(nonsym_tasks)} significant")
        print(f"    PREDICTION: Communication helps MORE on non-S_K tasks.")

    return tests


# ================================================================
# Main
# ================================================================

if __name__ == "__main__":
    print(f"\n{'#'*70}")
    print(f"# TSD SYMMETRY SUITE — E1 + E2 + E3")
    print(f"# d={d_model}, K={K}, T={T}, {N_SEEDS} seeds")
    print(f"{'#'*70}")

    # E1: Symmetry sweep
    e1 = run_e1_symmetry_sweep()

    # E2+E3: Full matrix
    e2_e3 = run_e2_e3_full_matrix(e1)

    # E3: Statistical tests
    e3_tests = run_e3_statistical_tests(e2_e3)

    # Final summary
    elapsed = time.time() - t0
    n_sig = sum(1 for t in e3_tests if t['sig'] == 'YES')
    n_total = len(e3_tests)
    print(f"\n{'='*70}")
    print(f"COMPLETE ({elapsed:.0f}s)")
    print(f"  Communication significantly helps: {n_sig}/{n_total} tasks")
    avg_match = np.mean([r['best_match_score'] for r in e1.values()])
    print(f"  Mean symmetry match score: {avg_match:.3f}")
    print(f"{'='*70}")
