"""IPC experiment: bottleneck sweep + Huginn baseline. Self-contained."""
import torch, torch.nn as nn, torch.nn.functional as F, math, time, json, os, sys
from pathlib import Path
from torch.utils.data import DataLoader
from torch.nn.utils import clip_grad_norm_

sys.path.insert(0, '/root/late_reasoning')
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
torch.set_float32_matmul_precision('high')
torch.backends.cuda.matmul.allow_tf32 = True

from ipc_model import IPC, Block, RMSNorm
from mplr.data import MathReasoningDataset, SimpleTokenizer

tokenizer = SimpleTokenizer(vocab_size=1000)

def collate(batch, max_len=256):
    m = min(max(item['input_ids'].shape[0] for item in batch), max_len)
    ids = torch.full((len(batch), m), 0, dtype=torch.long)
    lbls = torch.full((len(batch), m), -100, dtype=torch.long)
    for i, item in enumerate(batch):
        L = min(item['input_ids'].shape[0], m)
        ids[i,:L]=item['input_ids'][:L]; lbls[i,:L]=item['labels'][:L]
    return {'input_ids':ids, 'labels':lbls}

def get_lr(s,w,S,L):
    if s<w: return L*s/w
    if s>S: return 0.0
    r=(s-w)/(S-w); return L*0.5*(1.0+math.cos(math.pi*r))

def train_model(model, train_loader, max_steps, name, lr=3e-4):
    opt = model.configure_optimizers()
    it = iter(train_loader)
    for step in range(max_steps):
        lr_cur = get_lr(step,250,max_steps,lr)
        for pg in opt.param_groups: pg['lr']=lr_cur
        try: batch=next(it)
        except StopIteration: it=iter(train_loader); batch=next(it)
        ids=batch['input_ids'].cuda(); lbls=batch['labels'].cuda()
        if ids.shape[1]<4: continue
        ns=torch.randint(4,20,(1,)).item()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            out=model(ids,labels=lbls,num_steps=ns)
        opt.zero_grad(); out['loss'].backward()
        clip_grad_norm_(model.parameters(),1.0); opt.step()
        if step%500==0: print(f'  [{name}] {step}/{max_steps} loss={out["loss"].item():.4f}')
    return model

@torch.no_grad()
def evaluate(model, val_ds, num_steps=12):
    model.eval()
    loader=DataLoader(val_ds,batch_size=4,shuffle=False,collate_fn=collate)
    total_loss,total_tok,total_correct=0.0,0,0
    for batch in loader:
        ids=batch['input_ids'].cuda(); lbls=batch['labels'].cuda()
        if ids.shape[1]<4: continue
        with torch.autocast('cuda',dtype=torch.bfloat16):
            out=model(ids,labels=lbls,num_steps=num_steps)
        total_loss+=out['loss'].item()*ids.shape[1]; total_tok+=ids.shape[1]
        preds=out['logits'].argmax(-1); mask=lbls!=-100
        total_correct+=(preds[mask]==lbls[mask]).sum().item()
    model.train()
    return {'loss':total_loss/max(total_tok,1),'accuracy':total_correct/max(total_tok,1)}

# Huginn-like baseline
class HuginnLike(nn.Module):
    def __init__(self):
        super().__init__()
        self.wte=nn.Embedding(1000,768)
        self.prelude=nn.ModuleList([Block(768,12,4,2048) for _ in range(2)])
        self.core=nn.ModuleList([Block(768,12,4,2048) for _ in range(4)])
        self.coda=nn.ModuleList([Block(768,12,4,2048) for _ in range(2)])
        self.ln_f=RMSNorm(768)
        self.lm_head=nn.Linear(768,1000,bias=False); self.lm_head.weight=self.wte.weight
    def forward(self, input_ids, labels=None, num_steps=12):
        B,S=input_ids.shape
        mask=torch.triu(torch.full((S,S),float('-inf'),device=input_ids.device,dtype=torch.float32),diagonal=1)
        h=self.wte(input_ids)
        for blk in self.prelude: h=blk(h,mask)
        h=h+torch.randn_like(h)*0.02
        for _ in range(num_steps):
            for blk in self.core: h=blk(h,mask)
        for blk in self.coda: h=blk(h,mask)
        h=self.ln_f(h)
        if labels is not None:
            logits=self.lm_head(h)
            loss=F.cross_entropy(logits.view(-1,1000),labels.view(-1),ignore_index=-100)
            return {'loss':loss,'logits':logits,'metrics':{}}
        return {'loss':None,'logits':self.lm_head(h),'metrics':{}}
    def configure_optimizers(self):
        d,nd=[],[]
        for n,p in self.named_parameters():
            if not p.requires_grad: continue
            (nd if ('norm' in n or 'bias' in n or 'ln_f' in n) else d).append(p)
        return torch.optim.AdamW([{'params':d,'weight_decay':0.1},{'params':nd,'weight_decay':0.0}],lr=3e-4,betas=(0.9,0.95))
    def count_params(self): return sum(p.numel() for p in self.parameters())

# Data
train_ds = MathReasoningDataset('/root/late_reasoning/data/gsm8k_train.jsonl', tokenizer, max_length=256, split='train')
val_ds = MathReasoningDataset('/root/late_reasoning/data/gsm8k_val.jsonl', tokenizer, max_length=256, split='val')
train_loader = DataLoader(train_ds, batch_size=4, shuffle=True, collate_fn=collate, pin_memory=True)
print(f'Real GSM8K: train={len(train_ds)}, val={len(val_ds)}')

results = {}
MAX_S = 4000

# 1. Huginn
print('\n=== Huginn ===')
m = HuginnLike().cuda().to(torch.bfloat16)
print(f'Params: {m.count_params()/1e6:.1f}M')
m = train_model(m, train_loader, MAX_S, 'huginn')
r = evaluate(m, val_ds)
results['huginn'] = {'accuracy':float(r['accuracy']), 'loss':float(r['loss'])}
print(f'Huginn: acc={r["accuracy"]:.4f}')

# 2. IPC bottleneck sweep
print('\n=== IPC Sweep ===')
for bn in [16, 32, 64, 128, 256, 768]:
    name = f'bn{bn}' if bn < 768 else 'no_bn'
    m = IPC(K=3, bottleneck_dim=bn).cuda().to(torch.bfloat16)
    print(f'IPC bn={bn}: {m.count_params()/1e6:.1f}M params')
    m = train_model(m, train_loader, MAX_S, name)
    r = evaluate(m, val_ds)
    results[name] = {'accuracy':float(r['accuracy']), 'loss':float(r['loss']), 'bn_dim':bn}
    print(f'IPC bn={bn}: acc={r["accuracy"]:.4f}')

# 3. K=1 control
print('\n=== IPC K=1 ===')
m = IPC(K=1, bottleneck_dim=64).cuda().to(torch.bfloat16)
m = train_model(m, train_loader, MAX_S, 'ipc_k1')
r = evaluate(m, val_ds)
results['ipc_k1'] = {'accuracy':float(r['accuracy']), 'loss':float(r['loss'])}
print(f'IPC K=1: acc={r["accuracy"]:.4f}')

Path('/root/late_reasoning/results').mkdir(exist_ok=True)
with open('/root/late_reasoning/results/ipc_results.json', 'w') as f:
    json.dump(results, f, indent=2)
print(f'\n=== FINAL ===')
print(json.dumps(results, indent=2))
