"""H100-scale experiment: IPC bottleneck on Huginn-3.5B + LoRA finetuning.

RQ1: Bottleneck dimension U-curve (m ∈ {8,16,32,64,128,256, no_bn})
RQ2: Mutual information between particles (probe cosine similarity)
RQ3: K-sweep (K ∈ {1,3,5,7})
RQ4: Ablation (no bottleneck, random bottleneck, CrossTalk)

Usage: torchrun --nproc_per_node=4 run_h100.py
"""
import torch, torch.nn as nn, torch.nn.functional as F, math, json, os, sys, time
from pathlib import Path
from torch.utils.data import DataLoader, Dataset
from torch.nn.utils import clip_grad_norm_
from transformers import AutoTokenizer
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

# ---- Config ----
class Config:
    model_id = "tomg-group-umd/huginn-0125"
    tokenizer_id = "gpt2"
    data_dir = "/root/late_reasoning/data"
    ckpt_dir = "/root/late_reasoning/ckpt"
    results_dir = "/root/late_reasoning/results"
    logs_dir = "/root/late_reasoning/logs"

    # IPC settings
    K = 5  # number of particles
    bn_dims = [8, 16, 32, 64, 128, 256, 4096]  # 4096 = no bottleneck
    K_sweep = [1, 3, 5, 7]

    # Training
    lora_rank = 64
    lora_alpha = 128
    lr = 3e-4
    batch_size = 4  # per GPU
    grad_accum = 4  # effective batch = 4*4*4 = 64
    max_steps = 3000
    warmup_steps = 200
    max_seq_len = 1024
    num_recurrence = 16

    # System
    dtype = torch.bfloat16

cfg = Config()

# ---- Tokenizer & Data ----
def load_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(cfg.tokenizer_id)
    tokenizer.pad_token = tokenizer.eos_token
    return tokenizer

def load_gsm8k(tokenizer):
    """Load GSM8K from local jsonl files."""
    data_dir = Path(cfg.data_dir)
    for split in ["train", "val"]:
        path = data_dir / f"gsm8k_{split}.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run download_data.py first.")

    class GSM8KDataset(Dataset):
        def __init__(self, path):
            import json
            with open(path) as f:
                self.data = [json.loads(l) for l in f if l.strip()]
        def __len__(self): return len(self.data)
        def __getitem__(self, i):
            item = self.data[i]
            text = f"Q: {item['question']}\nA: {item['answer']}"
            ids = tokenizer.encode(text, truncation=True, max_length=cfg.max_seq_len)
            return {"input_ids": torch.tensor(ids, dtype=torch.long)}

    return GSM8KDataset(data_dir / "gsm8k_train.jsonl"), GSM8KDataset(data_dir / "gsm8k_val.jsonl")

def collate_fn(batch):
    max_len = min(max(item["input_ids"].shape[0] for item in batch), cfg.max_seq_len)
    ids = torch.full((len(batch), max_len), 0, dtype=torch.long)
    lbls = torch.full((len(batch), max_len), -100, dtype=torch.long)
    for i, item in enumerate(batch):
        L = min(item["input_ids"].shape[0], max_len)
        ids[i, :L] = item["input_ids"][:L]
        lbls[i, :L] = ids[i, :L].clone()
    return {"input_ids": ids, "labels": lbls}

# ---- Model ----
class IPCBottleneck(nn.Module):
    """Insert bottleneck between Huginn's recurrent iterations.

    The recurrent block is run K times. Between runs k and k+1,
    the hidden state is compressed to bn_dim and expanded back.
    """
    def __init__(self, hidden_dim=4096, bn_dim=64):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.bn_dim = bn_dim
        self.has_bottleneck = (bn_dim > 0 and bn_dim < hidden_dim)

        if self.has_bottleneck:
            mid = hidden_dim // 4
            self.compress = nn.Sequential(
                nn.Linear(hidden_dim, mid, bias=False),
                nn.GELU(),
                nn.Linear(mid, bn_dim, bias=False),
            )
            self.expand = nn.Sequential(
                nn.Linear(bn_dim, mid, bias=False),
                nn.GELU(),
                nn.Linear(mid, hidden_dim, bias=False),
            )

    def forward(self, h, e):
        """h: [B, S, d], e: [B, S, d]. Returns next particle's initial state."""
        if not self.has_bottleneck:
            return e + torch.randn_like(e) * 0.02

        # Pool over sequence, compress, expand
        h_pooled = h.mean(dim=1)  # [B, d]
        c = self.compress(h_pooled)  # [B, bn_dim]
        return e + self.expand(c).unsqueeze(1).expand(-1, h.shape[1], -1) + torch.randn_like(e) * 0.02

class WrappedHuginn(nn.Module):
    """Huginn-3.5B wrapped with IPC bottleneck between recurrent iterations.

    Architecture: Encoder(Prelude) → [ParticleUpdate × (T/K) + Bottleneck] × K → Decoder(Coda)
    """
    def __init__(self, base_model, K=5, bn_dim=64, T=16):
        super().__init__()
        self.base = base_model
        self.K = K
        self.T = T
        self.bn_dim = bn_dim

        hidden_dim = base_model.config.n_embd
        self.bottleneck = IPCBottleneck(hidden_dim, bn_dim)

        # Add LoRA to the core block
        from peft import LoraConfig, get_peft_model, TaskType
        lora_config = LoraConfig(
            r=cfg.lora_rank,
            lora_alpha=cfg.lora_alpha,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                          "gate_proj", "up_proj", "down_proj"],
            task_type=TaskType.CAUSAL_LM,
        )
        self.base = get_peft_model(base_model, lora_config)

    def forward(self, input_ids, labels=None):
        """Run Huginn with IPC bottleneck.

        For simplicity, we run the full forward pass K times,
        each with T/K recurrent steps, and inject the bottleneck
        between runs.
        """
        # Huginn forward with K-fold bottleneck
        # We use a custom loop instead of the model's built-in forward
        # because we need to insert bottleneck between iteration groups.

        # Phase 1: Encode
        inputs_embeds = self.base.model.embed_tokens(input_ids)

        # Run through Prelude layers
        hidden_states = inputs_embeds
        for layer in self.base.model.layers[:self.base.config.num_prelude_layers]:
            hidden_states = layer(hidden_states)[0]

        e = hidden_states  # saved context

        # Phase 2: K particles with bottleneck
        steps_per_particle = self.T // self.K
        h = e + torch.randn_like(e) * 0.02

        for k in range(self.K):
            # Run recurrent iterations (simplified: each iteration = one core block)
            for t in range(steps_per_particle):
                for layer in self.base.model.layers[
                    self.base.config.num_prelude_layers:
                    self.base.config.num_prelude_layers + self.base.config.num_core_layers
                ]:
                    h = layer(h)[0]

            # Bottleneck between particles
            if k < self.K - 1:
                h = self.bottleneck(h, e)

        # Phase 3: Decoder (Coda)
        for layer in self.base.model.layers[-self.base.config.num_coda_layers:]:
            h = layer(h)[0]

        h = self.base.model.norm(h)

        # LM head
        if labels is not None:
            logits = self.base.lm_head(h)
            loss = F.cross_entropy(
                logits.view(-1, logits.shape[-1]),
                labels.view(-1),
                ignore_index=-100,
            )
            return {"loss": loss, "logits": logits}
        return {"loss": None, "logits": self.base.lm_head(h)}

# ---- Training ----
def train_one_config(bn_dim, K, train_ds, val_ds, rank, world_size):
    """Train IPC with specific bottleneck dimension and evaluate."""
    from transformers import AutoModelForCausalLM

    print(f"\n[Rank {rank}] Training: bn={bn_dim}, K={K}")

    # Load base model
    base_model = AutoModelForCausalLM.from_pretrained(
        cfg.model_id,
        torch_dtype=cfg.dtype,
        device_map={"": rank},
        trust_remote_code=True,
    )

    model = WrappedHuginn(base_model, K=K, bn_dim=bn_dim, T=cfg.num_recurrence)
    model = model.to(rank)

    # Freeze base, train only LoRA + bottleneck
    for name, param in model.named_parameters():
        if "lora" in name or "bottleneck" in name:
            param.requires_grad = True
        else:
            param.requires_grad = False

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.lr,
        betas=(0.9, 0.95),
        weight_decay=0.1,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    def get_lr(step):
        if step < cfg.warmup_steps:
            return cfg.lr * step / cfg.warmup_steps
        if step > cfg.max_steps:
            return 0.0
        r = (step - cfg.warmup_steps) / (cfg.max_steps - cfg.warmup_steps)
        return cfg.lr * 0.5 * (1.0 + math.cos(math.pi * r))

    model.train()
    train_iter = iter(train_loader)
    best_val_loss = float("inf")
    total_loss = 0.0

    for step in range(cfg.max_steps):
        lr = get_lr(step)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        input_ids = batch["input_ids"].to(rank)
        labels = batch["labels"].to(rank)

        out = model(input_ids, labels=labels)
        loss = out["loss"] / cfg.grad_accum
        loss.backward()

        if (step + 1) % cfg.grad_accum == 0:
            clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()

        total_loss += loss.item()

        if step % 200 == 0 and rank == 0:
            avg_loss = total_loss / max(step + 1, 1)
            print(f"  [bn={bn_dim}] step={step} loss={out['loss'].item():.4f} avg={avg_loss:.4f}")

    # Evaluate
    model.eval()
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, collate_fn=collate_fn)
    val_loss = 0.0
    val_tokens = 0
    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(rank)
            labels = batch["labels"].to(rank)
            out = model(input_ids, labels=labels)
            val_loss += out["loss"].item() * input_ids.shape[1]
            val_tokens += input_ids.shape[1]

    val_ppl = math.exp(val_loss / max(val_tokens, 1))
    if rank == 0:
        print(f"  [bn={bn_dim}] val_ppl={val_ppl:.2f} val_loss={val_loss/max(val_tokens,1):.4f}")

    return {"bn_dim": bn_dim, "K": K, "val_ppl": float(val_ppl), "val_loss": float(val_loss/max(val_tokens, 1))}

# ---- Main ----
def main():
    rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device(f"cuda:{rank}")

    if rank == 0:
        print(f"IPC Bottleneck Experiment on {world_size} GPUs")
        print(f"Config: K={cfg.K}, T={cfg.num_recurrence}, bn_dims={cfg.bn_dims}")

    # Download data if needed
    tokenizer = load_tokenizer()
    if rank == 0:
        # Data should already exist from download step
        pass

    train_ds, val_ds = load_gsm8k(tokenizer)

    # Run bottleneck sweep
    all_results = []
    for bn_dim in cfg.bn_dims:
        result = train_one_config(bn_dim, cfg.K, train_ds, val_ds, rank, world_size)
        if rank == 0:
            all_results.append(result)
            # Save intermediate results
            Path(cfg.results_dir).mkdir(exist_ok=True)
            with open(f"{cfg.results_dir}/results_bn{bn_dim}.json", "w") as f:
                json.dump(result, f, indent=2)

    # Also test K sweep for best bn
    if rank == 0 and len(all_results) > 0:
        best_bn = min(all_results, key=lambda x: x["val_ppl"])["bn_dim"]
        print(f"\nBest bn={best_bn}, running K sweep...")
        for K in cfg.K_sweep:
            result = train_one_config(best_bn, K, train_ds, val_ds, rank, world_size)
            all_results.append(result)

    if rank == 0:
        with open(f"{cfg.results_dir}/final_results.json", "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"\n=== FINAL RESULTS ===")
        for r in sorted(all_results, key=lambda x: x.get("val_ppl", 999)):
            print(f"  bn={r.get('bn_dim','N/A')} K={r.get('K','N/A')}: ppl={r.get('val_ppl',0):.2f}")

if __name__ == "__main__":
    main()
