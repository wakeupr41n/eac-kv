"""Debug TSD weight dynamics — why aren't weights differentiating?"""
import torch, numpy as np, time, sys
sys.path.insert(0, '.')
from tsd_architecture import TSDModel, RingBPC, generate_tasks_with_known_symmetry

device = torch.device('mps') if torch.backends.mps.is_available() else torch.device('cpu')

d, K = 128, 6
tasks = generate_tasks_with_known_symmetry(K=K, n_samples=400, seed=42)

for task_name in ['T1:Sum>thr', 'T4:Sorted?']:
    data, G_f, desc = tasks[task_name]
    n_tr = int(len(data) * 0.8)
    idx = np.random.RandomState(42).permutation(len(data))
    tr = [data[i] for i in idx[:n_tr]]
    te = [data[i] for i in idx[n_tr:]]

    print(f"\n{'='*50}")
    print(f"{task_name} (G_f={G_f})")
    print(f"{'='*50}")

    # Use RingBPC + TSD with SMALL lambda (should allow differentiation)
    torch.manual_seed(42); np.random.seed(42)
    model = TSDModel(d, K, 5, num_classes=2, comm=RingBPC(d, 4), lam=0.001).to(device)

    # Initialize with slight asymmetry to break deadlock
    with torch.no_grad():
        model.tsd.log_weights.data = torch.randn(K, device=device) * 0.01

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    weight_history = []

    for step in range(500):
        bi = np.random.choice(n_tr, 32, replace=True)
        xs = torch.tensor([tr[i][0] for i in bi], dtype=torch.float32, device=device)
        ys = torch.tensor([tr[i][1] for i in bi], dtype=torch.long, device=device)
        logits, info = model(xs)
        task_loss = torch.nn.functional.cross_entropy(logits, ys)
        ent_loss = model.tsd.get_entropy_loss()
        loss = task_loss + ent_loss
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()

        if step % 100 == 0:
            with torch.no_grad():
                w = torch.softmax(model.tsd.log_weights, dim=0).cpu().numpy()
                w_var = np.var(w)
                weight_history.append((step, w.copy(), w_var))
                xs_te = torch.tensor([d[0] for d in te], dtype=torch.float32, device=device)
                ys_te = torch.tensor([d[1] for d in te], dtype=torch.long, device=device)
                logits_te, info_te = model(xs_te)
                acc = (logits_te.argmax(-1) == ys_te).float().mean().item()
                print(f"  step={step:4d} acc={acc:.3f} w_var={w_var:.6f} "
                      f"w=[{', '.join(f'{x:.3f}' for x in w)}] "
                      f"sym={info_te['symmetry_group']['group_name']} "
                      f"dissim={info_te['dissim']:.3f}", flush=True)

    # Final eval
    model.eval()
    with torch.no_grad():
        xs_te = torch.tensor([d[0] for d in te], dtype=torch.float32, device=device)
        ys_te = torch.tensor([d[1] for d in te], dtype=torch.long, device=device)
        logits_te, info_te = model(xs_te)
        acc = (logits_te.argmax(-1) == ys_te).float().mean().item()
    w_final = info_te['weights'].cpu().numpy()
    w_var_final = np.var(w_final)
    print(f"  FINAL: acc={acc:.3f} w_var={w_var_final:.6f} "
          f"sym={info_te['symmetry_group']['group_name']}", flush=True)

    # Hypothesis check
    if G_f == 'S_K' and info_te['symmetry_group']['is_full_symmetric']:
        print(f"  ✓ S_K task → S_K symmetry (correct)")
    elif G_f == '{id}' and info_te['symmetry_group']['is_fully_broken']:
        print(f"  ✓ {{id}} task → {{id}} symmetry (correct)")
    elif G_f == 'S_K' and not info_te['symmetry_group']['is_full_symmetric']:
        print(f"  ✗ S_K task learned {info_te['symmetry_group']['group_name']} (wrong)")
    elif G_f == '{id}' and info_te['symmetry_group']['is_full_symmetric']:
        print(f"  ~ {{id}} task stayed S_K — weights not differentiating (needs investigation)")
    else:
        print(f"  ? Mixed result: G_f={G_f} → {info_te['symmetry_group']['group_name']}")
