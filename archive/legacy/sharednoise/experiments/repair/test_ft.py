"""Quick test: mixed precision FT on SmolLM3."""
import torch, numpy as np, os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from transformers import AutoModelForCausalLM
from torch.utils.data import DataLoader, TensorDataset

m = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM3-3B", torch_dtype=torch.float32).cuda()
d = np.load("/root/rivermind-data/wikitext_tokens_smollm3.npy")[:256*100].reshape(-1, 256)
X = torch.tensor(d, dtype=torch.long)
dl = DataLoader(TensorDataset(X), batch_size=2, shuffle=True)

m.train()
for n, p in m.named_parameters():
    p.requires_grad = "self_attn" in n
opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-5)

for i in range(20):
    for (x,) in dl:
        x = x.cuda()
        loss = m(x, labels=x).loss
        loss.backward()
        opt.step()
        opt.zero_grad()
        print(f"s{i} loss={loss.item():.3f}")
        break

m.eval(); t = 0
for j, (x,) in enumerate(dl):
    if j >= 5: break
    x = x.cuda()
    with torch.no_grad():
        t += m(x, labels=x).loss.item()
print(f"PPL={np.exp(t/5):.1f}")
del m; torch.cuda.empty_cache()
print("OK")
