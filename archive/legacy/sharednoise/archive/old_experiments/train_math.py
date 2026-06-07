"""IPC Bottleneck training on MATH dataset (7.5K train, 5K test).

MATH is significantly harder than GSM8K — competition math vs grade-school.
This should reveal the U-shaped accuracy curve in bottleneck dimension.
"""
import torch, torch.nn as nn, math, json, os, sys, time, argparse
from pathlib import Path
from torch.utils.data import DataLoader, Dataset
from torch.nn.utils import clip_grad_norm_
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, TaskType

class Cfg:
    model_dir = "/root/late_reasoning/huginn_model"
    data_dir = "/root/late_reasoning/data"
    out_dir = "/root/late_reasoning/results_math"
    ckpt_dir = "/root/late_reasoning/ckpt_math"
    tokenizer_dir = "/root/late_reasoning/tokenizer"
    K = 5; bn_dim = 64; T = 32
    lora_r = 64; lora_alpha = 128
    lr = 3e-4; batch_size = 2; grad_accum = 8
    max_steps = 5000; warmup_steps = 200; max_seq_len = 1024
cfg = Cfg()

# ============================================================
class IPCBottleneck(nn.Module):
    def __init__(self, d=5280, bn=64):
        super().__init__()
        self.active = (0 < bn < d)
        if self.active:
            mid = d // 4
            self.compress = nn.Sequential(nn.Linear(d, mid, bias=False), nn.GELU(), nn.Linear(mid, bn, bias=False))
            self.expand = nn.Sequential(nn.Linear(bn, mid, bias=False), nn.GELU(), nn.Linear(mid, d, bias=False))
    def forward(self, h):
        if not self.active: return None
        return self.expand(self.compress(h.mean(dim=1)))

class IPCHuginnWrapper(nn.Module):
    def __init__(self, base_model, bn_dim=64, K=5, T=32):
        super().__init__()
        self.base = base_model; self.K = K; self.T = T
        self.bottleneck = IPCBottleneck(base_model.config.n_embd, bn_dim)
        self._orig_iterate = base_model.iterate_forward
    def _ipc_iterate(self, input_embeds, input_states, freqs_cis, block_idx, mask, past_key_values, num_steps, init_scale):
        sp = max(self.T // self.K, 1); e = input_embeds; h_state = None
        for k in range(self.K):
            result = self._orig_iterate(self.base, e, h_state, freqs_cis, block_idx.clone(), mask, past_key_values,
                                        torch.tensor(sp, dtype=torch.long, device=e.device), init_scale)
            if k < self.K - 1:
                raw_h = result[3]
                bn_out = self.bottleneck(raw_h.unsqueeze(1) if raw_h.dim()==2 else raw_h)
                h_state = e + (bn_out.unsqueeze(1) if bn_out is not None else torch.randn_like(e)*0.02)
                if bn_out is None: h_state = e + torch.randn_like(e)*0.02
        return result
    def forward(self, input_ids, labels=None, **kwargs):
        self.base.iterate_forward = self._ipc_iterate.__get__(self.base)
        out = self.base(input_ids, labels=labels, **kwargs)
        self.base.iterate_forward = self._orig_iterate
        return out

# ============================================================
def load_math(tokenizer):
    class D(Dataset):
        def __init__(self, path):
            with open(path) as f: self.data = [json.loads(l) for l in f if l.strip()]
        def __len__(s): return len(s.data)
        def __getitem__(s, i):
            item = s.data[i]
            text = "Problem: " + item["problem"] + "\nSolution: " + item["solution"]
            ids = tokenizer.encode(text, truncation=True, max_length=cfg.max_seq_len)
            return {"input_ids": torch.tensor(ids, dtype=torch.long)}
    data_dir = Path(cfg.data_dir)
    return D(data_dir / "math_train.jsonl"), D(data_dir / "math_test.jsonl")

def coll(batch):
    ml = min(max(it["input_ids"].shape[0] for it in batch), cfg.max_seq_len)
    ids = torch.full((len(batch), ml), 0, dtype=torch.long)
    lbls = torch.full((len(batch), ml), -100, dtype=torch.long)
    for i, it in enumerate(batch):
        L = min(it["input_ids"].shape[0], ml); ids[i,:L] = it["input_ids"][:L]; lbls[i,:L] = ids[i,:L].clone()
    return {"input_ids": ids, "labels": lbls}

def get_lr(step, warmup, max_steps, base_lr):
    if step < warmup: return base_lr * step / warmup
    if step > max_steps: return 0.0
    r = (step - warmup) / (max_steps - warmup)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * r))

# ============================================================
def train_one(bn_dim, K, T, train_ds, val_ds, device):
    print(f"\n{'='*50}\nbn={bn_dim} K={K} T={T}\n{'='*50}")

    base_model = AutoModelForCausalLM.from_pretrained(
        cfg.model_dir, torch_dtype=torch.bfloat16,
        trust_remote_code=True, local_files_only=True)

    lora_config = LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha,
                             target_modules=["Wqkv", "proj", "fc"],
                             task_type=TaskType.CAUSAL_LM)
    base_model = get_peft_model(base_model, lora_config)

    model = IPCHuginnWrapper(base_model, bn_dim=bn_dim, K=K, T=T).to(device)

    for n, p in model.named_parameters():
        p.requires_grad = ("lora" in n or "bottleneck" in n)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable: {trainable/1e6:.1f}M params")

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=cfg.lr, betas=(0.9, 0.95), weight_decay=0.1)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, collate_fn=coll, pin_memory=True)

    model.train(); train_iter = iter(train_loader); total_loss = 0.0; t0 = time.time()

    for step in range(cfg.max_steps):
        lr = get_lr(step, cfg.warmup_steps, cfg.max_steps, cfg.lr)
        for pg in opt.param_groups: pg["lr"] = lr
        try: batch = next(train_iter)
        except StopIteration: train_iter = iter(train_loader); batch = next(train_iter)

        ids = batch["input_ids"].to(device); lbls = batch["labels"].to(device)
        out = model(ids, labels=lbls)
        (out.loss / cfg.grad_accum).backward()

        if (step + 1) % cfg.grad_accum == 0:
            clip_grad_norm_(model.parameters(), 1.0); opt.step(); opt.zero_grad()

        total_loss += out.loss.item()
        if step % 500 == 0:
            print(f"  step={step:4d} loss={out.loss.item():.4f} avg={total_loss/max(step+1,1):.4f} t={time.time()-t0:.0f}s")

    # Evaluate
    model.eval()
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, collate_fn=coll)
    val_loss, val_tok = 0.0, 0
    with torch.no_grad():
        for batch in val_loader:
            ids = batch["input_ids"].to(device); lbls = batch["labels"].to(device)
            out = model(ids, labels=lbls)
            val_loss += out.loss.item() * ids.shape[1]; val_tok += ids.shape[1]

    ppl = math.exp(val_loss / max(val_tok, 1))
    vl = val_loss / max(val_tok, 1)
    print(f"  bn={bn_dim} K={K}: val_ppl={ppl:.2f} val_loss={vl:.4f}")

    # Save checkpoint
    ckpt_path = Path(cfg.ckpt_dir) / f"model_bn{bn_dim}_K{K}.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "bn_dim": bn_dim, "K": K, "val_ppl": ppl}, ckpt_path)
    print(f"  Checkpoint saved: {ckpt_path}")

    return {"bn_dim": bn_dim, "K": K, "val_ppl": float(ppl), "val_loss": float(vl)}

# ============================================================
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bn", type=int, default=64); p.add_argument("--K", type=int, default=5)
    p.add_argument("--T", type=int, default=32); p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--sweep", action="store_true")
    args = p.parse_args()

    device = torch.device(f"cuda:{args.gpu}")

    tokenizer = AutoTokenizer.from_pretrained(cfg.tokenizer_dir, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    train_ds, val_ds = load_math(tokenizer)
    print(f"MATH data: {len(train_ds)} train, {len(val_ds)} test")

    if args.sweep:
        bn_list = [8, 16, 32, 64, 128, 256, 5280]
        results = []
        for bn in bn_list:
            r = train_one(bn, args.K, args.T, train_ds, val_ds, device)
            results.append(r)
            Path(cfg.out_dir).mkdir(parents=True, exist_ok=True)
            with open(f"{cfg.out_dir}/sweep_partial.json", "w") as f: json.dump(results, f, indent=2)

        best = min(results, key=lambda x: x["val_ppl"])["bn_dim"]
        print(f"\nBest bn={best}, K sweep...")
        for K in [1, 3, 5, 7]:
            r = train_one(best, K, args.T, train_ds, val_ds, device)
            results.append(r)
            with open(f"{cfg.out_dir}/sweep_partial.json", "w") as f: json.dump(results, f, indent=2)

        with open(f"{cfg.out_dir}/final.json", "w") as f: json.dump(results, f, indent=2)
        print("\n=== FINAL RESULTS ===")
        for r in sorted(results, key=lambda x: x["val_ppl"]):
            print(f"  bn={r['bn_dim']:4d} K={r['K']}: ppl={r['val_ppl']:.2f}")
    else:
        r = train_one(args.bn, args.K, args.T, train_ds, val_ds, device)
        Path(cfg.out_dir).mkdir(parents=True, exist_ok=True)
        with open(f"{cfg.out_dir}/result_bn{args.bn}_K{args.K}.json", "w") as f: json.dump(r, f, indent=2)

if __name__ == "__main__":
    main()
