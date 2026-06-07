"""
TSD Complete Experiment Runner
===============================
Single script that runs E1-E5 on GPU server.
Saves all results to JSON for analysis.
"""
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np, time, json, os, sys
from collections import defaultdict
from datetime import datetime

sys.path.insert(0, os.path.dirname(__file__))
from tsd_architecture import (
    TSDModel, SetTransformer, TunableSymmetryDecoder,
    CrossTalk, RingBPC, StarBPC, AddNoise,
    generate_tasks_with_known_symmetry,
    get_communication_module,
    welch_ttest, cohens_d,
)

if torch.cuda.is_available():
    device = torch.device("cuda")
elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

print(f"=" * 70)
print(f"TSD COMPLETE EXPERIMENT RUNNER")
print(f"Device: {device} | PyTorch: {torch.__version__}")
print(f"Time: {datetime.now().isoformat()}")
print(f"=" * 70)

# ================================================================
# Config
# ================================================================
d_model, K, T = 128, 6, 5
N_SEEDS = 5
SEEDS = [42, 123, 456, 789, 999]
TRAIN_STEPS = 300
BATCH_SIZE = 32
LR = 1e-3
LAMBDA_VALUES = [1.0, 0.1, 0.03, 0.01, 0.003, 0.001, 0.0]
COMM_MODES = ["NoCT", "RingBPC", "CT", "AddNoise"]
DECODER_TYPES = ["TSD(learned)", "TSD(uniform,S_K)", "TSD(distinct,{id})", "MeanPool"]

all_results = {}


def save_results(data, name):
    path = os.path.join(RESULTS_DIR, f"{name}.json")
    with open(path, 'w') as f:
        json.dump(data, f, indent=2, default=str)
    print(f"  Saved: {path}")


def train_model(model, train_data, test_data, steps=TRAIN_STEPS,
                bs=BATCH_SIZE, lr=LR, lam_anneal=None):
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    n_train = len(train_data)
    total_steps = steps

    for step in range(total_steps):
        if lam_anneal:
            progress = step / total_steps
            lam = lam_anneal[0] + (lam_anneal[1] - lam_anneal[0]) * progress
            if hasattr(model, 'tsd'):
                model.tsd.set_lambda(lam)

        model.train()
        bi = np.random.choice(n_train, min(bs, n_train), replace=False)

        # Handle different data formats
        if isinstance(train_data[0][0], np.ndarray) and train_data[0][0].ndim == 2:
            xs = torch.tensor(np.stack([train_data[i][0] for i in bi]),
                            dtype=torch.float32, device=device)
        else:
            xs = torch.tensor([train_data[i][0] for i in bi],
                            dtype=torch.float32, device=device)
        ys = torch.tensor([train_data[i][1] for i in bi],
                         dtype=torch.long, device=device)

        logits, info = model(xs)
        task_loss = F.cross_entropy(logits, ys)
        ent_loss = model.tsd.get_entropy_loss() if hasattr(model, 'tsd') else 0.0
        loss = task_loss + ent_loss

        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    model.eval()
    with torch.no_grad():
        if isinstance(test_data[0][0], np.ndarray) and test_data[0][0].ndim == 2:
            xs_te = torch.tensor(np.stack([d[0] for d in test_data]),
                                dtype=torch.float32, device=device)
        else:
            xs_te = torch.tensor([d[0] for d in test_data],
                                dtype=torch.float32, device=device)
        ys_te = torch.tensor([d[1] for d in test_data],
                            dtype=torch.long, device=device)
        logits_te, info_te = model(xs_te)
        acc = (logits_te.argmax(-1) == ys_te).float().mean().item()

    return acc, info_te


def get_splits(data):
    n = len(data); n_tr = int(n * 0.8)
    idx = np.random.RandomState(42).permutation(n)
    return [data[i] for i in idx[:n_tr]], [data[i] for i in idx[n_tr:]]


# ================================================================
# EXP 1: Lambda Sweep — Symmetry Recovery
# ================================================================
print(f"\n{'#'*70}")
print(f"# EXP 1: Lambda Sweep — Symmetry Recovery")
print(f"{'#'*70}")

tasks = generate_tasks_with_known_symmetry(K=K, n_samples=600, seed=42)
exp1_results = {}

for task_name, (data, G_f, desc) in tasks.items():
    tr_data, te_data = get_splits(data)
    sweep = []

    for lam in LAMBDA_VALUES:
        torch.manual_seed(42); np.random.seed(42)
        model = TSDModel(d_model, K, T, num_classes=2, comm=None, lam=lam).to(device)
        anneal = (lam * 5, lam) if lam > 0 else None
        acc, info = train_model(model, tr_data, te_data, lam_anneal=anneal)
        sym = info['symmetry_group']
        sweep.append({'lam': lam, 'acc': acc, 'n_classes': sym['n_classes'],
                       'group': sym['group_name'], 'entropy': info['entropy']})

    # Find best λ
    best = max(sweep, key=lambda s: s['acc'])
    exp1_results[task_name] = {'G_f': G_f, 'desc': desc, 'best_lam': best['lam'],
                                'best_acc': best['acc'], 'best_group': best['group'],
                                'sweep': sweep}
    print(f"  {task_name:22s} G_f={G_f:15s} best_λ={best['lam']:.4f} "
          f"learned={best['group']:15s} acc={best['acc']:.3f}")

save_results(exp1_results, "exp1_lambda_sweep")
all_results['exp1'] = exp1_results

# ================================================================
# EXP 2+3: Full Task × Decoder × Communication Matrix
# ================================================================
print(f"\n{'#'*70}")
print(f"# EXP 2+3: Task × Decoder × Communication Matrix")
print(f"{'#'*70}")

selected_tasks = list(tasks.keys())
exp23_results = {}

for task_name in selected_tasks:
    data, G_f, desc = tasks[task_name]
    tr_data, te_data = get_splits(data)
    best_lam = exp1_results.get(task_name, {}).get('best_lam', 0.01)
    task_res = {}

    for decoder_type in DECODER_TYPES:
        for comm_name in COMM_MODES:
            accs = []
            for sd in SEEDS:
                torch.manual_seed(sd); np.random.seed(sd)
                comm = get_communication_module(comm_name, d_model, K)

                if decoder_type == "MeanPool":
                    model = TSDModel(d_model, K, T, num_classes=2, comm=comm, lam=0.0).to(device)
                    model.tsd.log_weights.data = torch.zeros(K)
                    model.tsd.log_weights.requires_grad = False
                elif decoder_type == "TSD(uniform,S_K)":
                    model = TSDModel(d_model, K, T, num_classes=2, comm=comm, lam=1.0).to(device)
                    model.tsd.log_weights.data = torch.zeros(K)
                    model.tsd.log_weights.requires_grad = False
                elif decoder_type == "TSD(distinct,{id})":
                    model = TSDModel(d_model, K, T, num_classes=2, comm=comm, lam=0.0).to(device)
                    model.tsd.log_weights.data = torch.arange(K).float() * 0.5
                    model.tsd.log_weights.requires_grad = False
                else:  # TSD(learned)
                    model = TSDModel(d_model, K, T, num_classes=2, comm=comm, lam=best_lam).to(device)
                    anneal = (best_lam * 5, best_lam) if best_lam > 0 else None
                    acc, info = train_model(model, tr_data, te_data, lam_anneal=anneal)
                    accs.append(acc)
                    continue

                acc, info = train_model(model, tr_data, te_data)
                accs.append(acc)

            task_res[f"{decoder_type}+{comm_name}"] = {
                'mean': float(np.mean(accs)), 'std': float(np.std(accs)), 'seeds': [float(a) for a in accs]
            }

    exp23_results[task_name] = {'G_f': G_f, 'results': task_res}

    # Print compact summary
    noct_learned = task_res.get("TSD(learned)+NoCT", {}).get('mean', 0)
    ring_learned = task_res.get("TSD(learned)+RingBPC", {}).get('mean', 0)
    delta = ring_learned - noct_learned
    marker = " <<COMM" if delta > 0.03 else ""
    print(f"  {task_name:22s} NoCT={noct_learned:.3f} RingBPC={ring_learned:.3f} "
          f"Δ={delta:+.3f}{marker}")

save_results(exp23_results, "exp23_task_matrix")
all_results['exp23'] = exp23_results

# ================================================================
# EXP 3 stats: Welch tests for communication benefit
# ================================================================
print(f"\n{'#'*70}")
print(f"# EXP 3 STATS: Communication Significance Tests")
print(f"{'#'*70}")

exp3_tests = []
for task_name, info in exp23_results.items():
    G_f = info['G_f']
    r = info['results']
    noct_k = "TSD(learned)+NoCT"
    ring_k = "TSD(learned)+RingBPC"
    if noct_k not in r or ring_k not in r:
        continue
    noct_a = r[noct_k]['seeds']
    ring_a = r[ring_k]['seeds']
    t, df, p = welch_ttest(noct_a, ring_a)
    d_val = cohens_d(ring_a, noct_a)
    delta = np.mean(ring_a) - np.mean(noct_a)
    sig = "YES" if p < 0.05 else "no"
    exp3_tests.append({'task': task_name, 'G_f': G_f, 'noct': float(np.mean(noct_a)),
                        'ring': float(np.mean(ring_a)), 'delta': float(delta),
                        't': float(t), 'p': float(p), 'd': float(d_val), 'sig': sig})
    print(f"  {task_name:22s} t={t:+.2f} p={p:.4f} d={d_val:.2f} {sig}")

save_results(exp3_tests, "exp3_statistical_tests")
all_results['exp3'] = exp3_tests

# ================================================================
# Summary
# ================================================================
print(f"\n{'='*70}")
print(f"SUMMARY")
print(f"{'='*70}")

s_k_tasks = [t for t in exp3_tests if t['G_f'] == 'S_K']
nonsym_tasks = [t for t in exp3_tests if t['G_f'] != 'S_K']

print(f"  S_K tasks:        mean Δ={np.mean([t['delta'] for t in s_k_tasks]):+.4f}, "
      f"{sum(1 for t in s_k_tasks if t['sig']=='YES')}/{len(s_k_tasks)} sig")
print(f"  Non-S_K tasks:    mean Δ={np.mean([t['delta'] for t in nonsym_tasks]):+.4f}, "
      f"{sum(1 for t in nonsym_tasks if t['sig']=='YES')}/{len(nonsym_tasks)} sig")

avg_match = np.mean([
    max(s['acc'] for s in sweep) for sweep in
    [v['sweep'] for v in exp1_results.values()]
])
print(f"  Best TSD accuracy across tasks: {avg_match:.3f}")

elapsed = time.time() - t0
print(f"\nTotal time: {elapsed:.0f}s ({elapsed/60:.1f}min)")
save_results(all_results, "all_results")
