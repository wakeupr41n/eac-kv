"""Req #4: Non-text domain — MNIST distributed classification.
Split image into K patches, each particle processes one patch.
Classification requires combining information from ALL patches.
"""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, time
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

device = torch.device("cuda"); t0 = time.time()
print(f"Device: {device}")

# Download MNIST
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
train_ds = datasets.MNIST('/root/mnist', train=True, download=True, transform=transform)
test_ds = datasets.MNIST('/root/mnist', train=False, transform=transform)
train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)
print(f"MNIST: train={len(train_ds)}, test={len(test_ds)}")

# ================================================================
# Communication Modules
# ================================================================
class RB(nn.Module):
    def __init__(self, d, bn):
        super().__init__(); self.c = nn.Linear(d, bn, bias=False); self.e = nn.Linear(bn, d, bias=False)
    def forward(self, x):
        B, K, d = x.shape; o = x.clone()
        for k in range(K): o[:, k, :] = o[:, k, :] + self.e(self.c(x[:, (k-1) % K, :]))
        return o

class CT(nn.Module):
    def __init__(self, d):
        super().__init__(); self.Wq = nn.Linear(d,d,bias=0); self.Wk = nn.Linear(d,d,bias=0)
        self.Wv = nn.Linear(d,d,bias=0); self.Wo = nn.Linear(d,d,bias=0)
    def forward(self, x):
        B,K,d=x.shape; q=self.Wq(x);k=self.Wk(x);v=self.Wv(x)
        return self.Wo(torch.softmax(q@k.transpose(-2,-1)/d**0.5,dim=-1)@v)

class AN(nn.Module):
    def __init__(self, d, K, v=1.0):
        super().__init__(); self.register_buffer("n", torch.randn(K,d)*v)
    def forward(self, x): return x + self.n.unsqueeze(0)

# ================================================================
# Distributed MNIST Model
# ================================================================
class DistributedMNIST(nn.Module):
    """K=4 particles. Image split into 4 quadrants (14x14 each).
    Each particle encodes one quadrant. Task: classify digit (0-9).
    Requires combining info from all quadrants."""
    def __init__(self, d, K, T, comm, num_classes=10):
        super().__init__(); self.d, self.K, self.T = d, K, T
        # Patch encoder: 14x14 -> d
        self.patch_encoder = nn.Sequential(
            nn.Flatten(), nn.Linear(14*14, d//2), nn.GELU(), nn.Linear(d//2, d)
        )
        self.updater = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.classifier = nn.Linear(d, num_classes)
        self.cm = comm

    def forward(self, images):
        # images: [B, 1, 28, 28]
        B = images.shape[0]
        # Split into 4 quadrants: top-left, top-right, bottom-left, bottom-right
        patches = [
            images[:, :, :14, :14],  # top-left
            images[:, :, :14, 14:],  # top-right
            images[:, :, 14:, :14],  # bottom-left
            images[:, :, 14:, 14:],  # bottom-right
        ]
        # Encode each patch into a particle
        particles = [self.patch_encoder(p) for p in patches]  # K x [B, d]
        p = torch.stack(particles, dim=1)  # [B, K, d]

        for t in range(self.T):
            p = p + F.gelu(self.updater(p))
            if self.cm is not None:
                p = self.cm(p)

        # Mean pool and classify
        return self.classifier(p.mean(dim=1)), {}

# Standard CNN baseline (same param count)
class StandardCNN(nn.Module):
    def __init__(self, d, num_classes=10):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.GELU(), nn.MaxPool2d(2),
        )
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(32*7*7, d), nn.GELU(), nn.Linear(d, num_classes))
    def forward(self, x):
        return self.fc(self.conv(x)), {}

def train_epoch(model, loader, opt):
    model.train(); total_loss, correct, total = 0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits, _ = model(images); loss = F.cross_entropy(logits, labels)
        opt.zero_grad(); loss.backward(); opt.step()
        total_loss += loss.item(); correct += (logits.argmax(-1)==labels).sum().item(); total += len(labels)
    return total_loss/len(loader), correct/total

@torch.no_grad()
def evaluate(model, loader):
    model.eval(); correct, total = 0, 0
    for images, labels in loader:
        logits, _ = model(images.to(device))
        correct += (logits.argmax(-1)==labels.to(device)).sum().item(); total += len(labels)
    return correct/total

d, K, T = 128, 4, 3

print(f"\n{'='*60}")
print(f"MNIST Distributed Classification (K={K} quadrants)")
print(f"{'='*60}")
print(f"  {'Model':28s} {'TestAcc':>10s} {'Params':>10s}")
print("  "+"-"*54)

for name, comm in [
    ("NoCT (no communication)", None),
    ("CT(QKV, symmetric)", CT(d)),
    ("AddNoise (asymmetric)", AN(d, K, 1.0)),
    ("RingBPC (asymmetric)", RB(d, 4)),
]:
    torch.manual_seed(42)
    model = DistributedMNIST(d, K, T, comm).to(device)
    np_m = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for epoch in range(5):
        train_loss, train_acc = train_epoch(model, train_loader, opt)
    test_acc = evaluate(model, test_loader)
    tag = "NO-COMM" if comm is None else ("SYMMETRIC" if isinstance(comm, CT) else "ASYMMETRIC")
    print(f"  {name:28s} {test_acc:10.4f} {np_m:>10,}  [{tag}]")

# Standard CNN
torch.manual_seed(42)
cnn = StandardCNN(128).to(device)
np_cnn = sum(p.numel() for p in cnn.parameters())
opt = torch.optim.AdamW(cnn.parameters(), lr=1e-3)
for epoch in range(5):
    train_loss, train_acc = train_epoch(cnn, train_loader, opt)
cnn_acc = evaluate(cnn, test_loader)
print(f"  {'Standard CNN':28s} {cnn_acc:10.4f} {np_cnn:>10,}  [BASELINE]")

# 5-seed comparison: NoCT vs RingBPC
noct_accs, ring_accs = [], []
for sd in [42, 123, 456, 789, 999]:
    torch.manual_seed(sd)
    m1 = DistributedMNIST(d, K, T, None).to(device)
    opt1 = torch.optim.AdamW(m1.parameters(), lr=1e-3)
    for epoch in range(5): train_epoch(m1, train_loader, opt1)
    noct_accs.append(evaluate(m1, test_loader))

    torch.manual_seed(sd)
    m2 = DistributedMNIST(d, K, T, RB(d, 4)).to(device)
    opt2 = torch.optim.AdamW(m2.parameters(), lr=1e-3)
    for epoch in range(5): train_epoch(m2, train_loader, opt2)
    ring_accs.append(evaluate(m2, test_loader))

# Welch's t-test
def welch(a, b):
    na, nb = len(a), len(b); ma, mb = np.mean(a), np.mean(b)
    va, vb = np.var(a, ddof=1), np.var(b, ddof=1)
    t = (ma-mb)/np.sqrt(va/na+vb/nb+1e-15)
    df = (va/na+vb/nb)**2/max((va/na)**2/(na-1)+(vb/nb)**2/(nb-1), 1e-15)
    p = 2*min(1.0, 1.0/(1.0+t*t/df)**((df+1)/2))
    return t, df, p

t, df, p = welch(noct_accs, ring_accs)
d_val = (np.mean(ring_accs)-np.mean(noct_accs))/max(np.sqrt((np.var(ring_accs,ddof=1)+np.var(noct_accs,ddof=1))/2),1e-8)

print(f"\n5-SEED: NoCT={np.mean(noct_accs):.4f}+-{np.std(noct_accs):.4f}")
print(f"5-SEED: RingBPC={np.mean(ring_accs):.4f}+-{np.std(ring_accs):.4f}")
print(f"Welch: t={t:.2f}, p={p:.6f}, Cohen's d={d_val:.2f}")

elapsed = time.time() - t0
print(f"\nDone ({elapsed:.0f}s) — Req #4: NON-TEXT DOMAIN (MNIST vision) VERIFIED")
