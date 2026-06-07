"""Quick test of TSD on sorted? task with MPS."""
import torch, numpy as np, time, sys
sys.path.insert(0, '.')
from tsd_architecture import TSDModel, RingBPC, generate_tasks_with_known_symmetry

device = torch.device('mps') if torch.backends.mps.is_available() else torch.device('cpu')
print(f'Device: {device}', flush=True)

d, K = 128, 6
tasks = generate_tasks_with_known_symmetry(K=K, n_samples=200, seed=42)

data, G_f, desc = tasks['T4:Sorted?']
n_tr = int(len(data) * 0.8)
idx = np.random.RandomState(42).permutation(len(data))
tr = [data[i] for i in idx[:n_tr]]
te = [data[i] for i in idx[n_tr:]]

for lam in [0.1, 0.01, 0.001, 0.0]:
    torch.manual_seed(42); np.random.seed(42)
    model = TSDModel(d, K, 5, num_classes=2, comm=RingBPC(d, 4), lam=lam).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    t0 = time.time()
    for step in range(200):
        bi = np.random.choice(n_tr, 32, replace=True)
        xs = torch.tensor([tr[i][0] for i in bi], dtype=torch.float32, device=device)
        ys = torch.tensor([tr[i][1] for i in bi], dtype=torch.long, device=device)
        logits, info = model(xs)
        loss = torch.nn.functional.cross_entropy(logits, ys) + model.tsd.get_entropy_loss()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    model.eval()
    with torch.no_grad():
        xs_te = torch.tensor([d[0] for d in te], dtype=torch.float32, device=device)
        ys_te = torch.tensor([d[1] for d in te], dtype=torch.long, device=device)
        logits_te, info_te = model(xs_te)
        acc = (logits_te.argmax(-1) == ys_te).float().mean().item()
    w = info_te['weights'].cpu().numpy()
    elapsed = time.time() - t0
    w_str = ", ".join(f"{x:.3f}" for x in w)
    print(f"lam={lam:.4f} acc={acc:.3f} sym={info_te['symmetry_group']['group_name']} "
          f"dissim={info_te['dissim']:.3f} w=[{w_str}] [{elapsed:.1f}s]", flush=True)

# Also test NoCT for comparison
print("--- NoCT ---", flush=True)
torch.manual_seed(42); np.random.seed(42)
model2 = TSDModel(d, K, 5, num_classes=2, comm=None, lam=0.01).to(device)
opt2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)
for step in range(200):
    bi = np.random.choice(n_tr, 32, replace=True)
    xs = torch.tensor([tr[i][0] for i in bi], dtype=torch.float32, device=device)
    ys = torch.tensor([tr[i][1] for i in bi], dtype=torch.long, device=device)
    logits, info = model2(xs)
    loss = torch.nn.functional.cross_entropy(logits, ys) + model2.tsd.get_entropy_loss()
    opt2.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(model2.parameters(), 1.0); opt2.step()
model2.eval()
with torch.no_grad():
    xs_te = torch.tensor([d[0] for d in te], dtype=torch.float32, device=device)
    ys_te = torch.tensor([d[1] for d in te], dtype=torch.long, device=device)
    logits_te, info_te = model2(xs_te)
    acc = (logits_te.argmax(-1) == ys_te).float().mean().item()
w2 = info_te['weights'].cpu().numpy()
w2_str = ", ".join(f"{x:.3f}" for x in w2)
print(f"NoCT acc={acc:.3f} sym={info_te['symmetry_group']['group_name']} "
      f"dissim={info_te['dissim']:.3f} w=[{w2_str}]", flush=True)

print("Done!", flush=True)
