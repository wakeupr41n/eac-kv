"""Synthetic controlled experiment for IPC bottleneck hypothesis.

Task: Multi-step arithmetic with K distinct operation phases.
   Phase 0: Extract operands A, B from input
   Phase 1: Compute A op1 B = C
   Phase 2: Compute C op2 D = E (D is another operand)
   Phase K-1: Final output

Key: each phase requires DIFFERENT information. A single-state model
must track all phases in one vector. IPC with K particles naturally
aligns one particle per phase — IF the bottleneck induces specialization.

Hypothesis: IPC(K=3) with bn=64 outperforms IPC(K=1) and Huginn on
3-phase problems, but not on 1-phase problems.
"""
import torch, torch.nn as nn, torch.nn.functional as F, math, json, random, os, sys
from pathlib import Path
from torch.utils.data import DataLoader, Dataset
from torch.nn.utils import clip_grad_norm_

sys.path.insert(0, '/root/late_reasoning')
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
torch.set_float32_matmul_precision('high')

# ---------------------------------------------------------------------------
# Synthetic task generator
# ---------------------------------------------------------------------------
OPS = ['+', '-', '*']

def generate_3phase(num_samples=10000):
    """Generate 3-phase reasoning problems.

    Format: "a={A} b={B} c={C} | {op1} {op2}"
    Phase 0: read A, B
    Phase 1: compute A op1 B = intermediate
    Phase 2: compute intermediate op2 C = answer

    Output: intermediate,answer (space separated numbers)
    """
    samples = []
    for _ in range(num_samples):
        A, B, C = random.randint(1,50), random.randint(1,50), random.randint(1,50)
        op1, op2 = random.choice(OPS), random.choice(OPS)
        if op1 == '+': mid = A + B
        elif op1 == '-': mid = A - B
        else: mid = A * B
        if op2 == '+': ans = mid + C
        elif op2 == '-': ans = mid - C
        else: ans = mid * C
        inp = f"a={A} b={B} c={C} {op1} {op2}"
        out = f"{mid},{ans}"
        samples.append((inp, out))
    return samples

def generate_1phase(num_samples=10000):
    """Generate 1-phase problems (no intermediate reasoning needed).

    Format: "a={A} b={B} {op}"
    Output: answer
    """
    samples = []
    for _ in range(num_samples):
        A, B = random.randint(1,50), random.randint(1,50)
        op = random.choice(OPS)
        if op == '+': ans = A + B
        elif op == '-': ans = A - B
        else: ans = A * B
        inp = f"a={A} b={B} {op}"
        out = str(ans)
        samples.append((inp, out))
    return samples

# ---------------------------------------------------------------------------
# Model (same as run_final.py but compact)
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self,d): super().__init__(); self.w=nn.Parameter(torch.ones(d))
    def forward(self,x): return x*torch.rsqrt(x.pow(2).mean(-1,keepdim=True)+1e-5)*self.w

class Attention(nn.Module):
    def __init__(self,d,nh,nk,dropout=0.0):
        super().__init__(); self.nh,self.nk,self.hd=nh,nk,d//nh; self.nrep=nh//nk
        self.Wqkv=nn.Linear(d,(nh+2*nk)*self.hd,bias=False); self.proj=nn.Linear(d,d,bias=False)
        self.dropout=nn.Dropout(dropout)
    def forward(self,x,mask=None):
        B,S,E=x.shape; qkv=self.Wqkv(x)
        qc,kc=self.nh*self.hd,self.nk*self.hd
        q,k,v=qkv[:,:,:qc],qkv[:,:,qc:qc+kc],qkv[:,:,qc+kc:]
        q=q.view(B,S,self.nh,self.hd); k=k.view(B,S,self.nk,self.hd); v=v.view(B,S,self.nk,self.hd)
        if self.nrep>1: k=k.repeat_interleave(self.nrep,2); v=v.repeat_interleave(self.nrep,2)
        q,k,v=q.transpose(1,2),k.transpose(1,2),v.transpose(1,2)
        y=F.scaled_dot_product_attention(q,k,v,attn_mask=mask)
        y=y.transpose(1,2).reshape(B,S,E); return self.proj(self.dropout(y))

class Block(nn.Module):
    def __init__(self,d,nh,nk,inter):
        super().__init__(); self.n1=RMSNorm(d); self.attn=Attention(d,nh,nk)
        self.n2=RMSNorm(d); self.mlp=nn.Sequential(nn.Linear(d,inter,bias=False),nn.GELU(),nn.Linear(inter,d,bias=False))
    def forward(self,x,mask=None): x=x+self.attn(self.n1(x),mask); x=x+self.mlp(self.n2(x)); return x

class IPCSynth(nn.Module):
    def __init__(self, d=256, nh=4, nk=2, inter=768, n_pre=1, n_core=2, n_coda=1,
                 K=3, bn=64, max_steps=9, vocab=128):
        super().__init__()
        self.d,self.K,self.bn,self.max_steps=d,K,bn,max_steps
        self.wte=nn.Embedding(vocab,d); self.lm_head=nn.Linear(d,vocab,bias=False); self.lm_head.weight=self.wte.weight
        self.prelude=nn.ModuleList([Block(d,nh,nk,inter) for _ in range(n_pre)])
        self.update=nn.ModuleList([Block(d,nh,nk,inter) for _ in range(n_core)])
        self.coda=nn.ModuleList([Block(d,nh,nk,inter) for _ in range(n_coda)])
        self.ln_f=RMSNorm(d)
        self.noise=0.02
        self.compress=nn.Sequential(nn.Linear(d,d//2),nn.GELU(),nn.Linear(d//2,bn))
        self.expand=nn.Sequential(nn.Linear(bn,d//2),nn.GELU(),nn.Linear(d//2,d))

    def forward(self, input_ids, labels=None, num_steps=None):
        B,S=input_ids.shape; K,d,T=self.K,self.d,(num_steps or self.max_steps)
        mask=torch.triu(torch.full((S,S),float('-inf'),device=input_ids.device,dtype=torch.float32),diagonal=1)
        e=self.wte(input_ids); [blk(e,mask) for blk in self.prelude]
        h=e+torch.randn_like(e)*self.noise
        for k in range(K):
            for t in range(T//K):
                for blk in self.update: h=blk(h,mask)
            if k<K-1:
                c=self.compress(h.mean(dim=1)); h=e+self.expand(c).unsqueeze(1).expand(-1,S,-1)+torch.randn_like(e)*self.noise
        for blk in self.coda: h=blk(h,mask); h=self.ln_f(h)
        if labels is not None:
            logits=self.lm_head(h); loss=F.cross_entropy(logits.view(-1,128),labels.view(-1),ignore_index=-100)
            return {'loss':loss,'logits':logits}
        return {'loss':None,'logits':self.lm_head(h)}

    def configure_optimizers(self):
        d,nd=[],[]
        for n,p in self.named_parameters():
            if not p.requires_grad: continue
            (nd if 'norm' in n else d).append(p)
        return torch.optim.AdamW([{'params':d,'weight_decay':0.1},{'params':nd,'weight_decay':0.0}],lr=3e-4,betas=(0.9,0.95))
    def count(self): return sum(p.numel() for p in self.parameters())

class HuginnSynth(nn.Module):
    def __init__(self, d=256, nh=4, nk=2, inter=768, n_pre=1, n_core=2, n_coda=1, max_steps=9, vocab=128):
        super().__init__(); self.max_steps=max_steps
        self.wte=nn.Embedding(vocab,d); self.lm_head=nn.Linear(d,vocab,bias=False); self.lm_head.weight=self.wte.weight
        self.prelude=nn.ModuleList([Block(d,nh,nk,inter) for _ in range(n_pre)])
        self.core=nn.ModuleList([Block(d,nh,nk,inter) for _ in range(n_core)])
        self.coda=nn.ModuleList([Block(d,nh,nk,inter) for _ in range(n_coda)])
        self.ln_f=RMSNorm(d); self.noise=0.02
    def forward(self, input_ids, labels=None, num_steps=None):
        B,S=input_ids.shape; T=num_steps or self.max_steps
        mask=torch.triu(torch.full((S,S),float('-inf'),device=input_ids.device,dtype=torch.float32),diagonal=1)
        e=self.wte(input_ids); [blk(e,mask) for blk in self.prelude]
        h=e+torch.randn_like(e)*self.noise
        for _ in range(T):
            for blk in self.core: h=blk(h,mask)
        for blk in self.coda: h=blk(h,mask); h=self.ln_f(h)
        if labels is not None:
            logits=self.lm_head(h); loss=F.cross_entropy(logits.view(-1,128),labels.view(-1),ignore_index=-100)
            return {'loss':loss,'logits':logits}
        return {'loss':None,'logits':self.lm_head(h)}
    def configure_optimizers(self):
        d,nd=[],[]
        for n,p in self.named_parameters():
            if not p.requires_grad: continue
            (nd if 'norm' in n else d).append(p)
        return torch.optim.AdamW([{'params':d,'weight_decay':0.1},{'params':nd,'weight_decay':0.0}],lr=3e-4,betas=(0.9,0.95))
    def count(self): return sum(p.numel() for p in self.parameters())

# ---------------------------------------------------------------------------
# Char tokenizer for synthetic data
# ---------------------------------------------------------------------------
CHARS = " abcdefghijklmnopqrstuvwxyz0123456789=+-*,|"
C2I = {c:i for i,c in enumerate(CHARS)}
I2C = {i:c for c,i in C2I.items()}
VOCAB = len(CHARS)

def encode(s): return [C2I.get(c,0) for c in s]
def decode(ids): return ''.join(I2C.get(i,'?') for i in ids)

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def collate(batch, max_len=64):
    m=min(max(item['input_ids'].shape[0] for item in batch),max_len)
    ids=torch.full((len(batch),m),0,dtype=torch.long)
    lbls=torch.full((len(batch),m),-100,dtype=torch.long)
    for i,item in enumerate(batch):
        L=min(item['input_ids'].shape[0],m)
        ids[i,:L]=item['input_ids'][:L]; lbls[i,:L]=item['labels'][:L]
    return {'input_ids':ids,'labels':lbls}

def get_lr(s,w,S,L):
    if s<w: return L*s/w
    if s>S: return 0.0
    r=(s-w)/(S-w); return L*0.5*(1.0+math.cos(math.pi*r))

class SynthDS(Dataset):
    def __init__(self, samples):
        self.data=[]
        for inp,out in samples:
            text=inp+"|"+out+"|"
            ids=torch.tensor(encode(text),dtype=torch.long)
            self.data.append(ids)
    def __len__(self): return len(self.data)
    def __getitem__(self,i):
        ids=self.data[i]; return {'input_ids':ids,'labels':ids.clone()}

@torch.no_grad()
def syn_eval(model,ds,num_steps,device):
    model.eval(); loader=DataLoader(ds,batch_size=64,shuffle=False,collate_fn=collate)
    total,correct=0,0
    for batch in loader:
        ids=batch['input_ids'].to(device); lbls=batch['labels'].to(device)
        with torch.autocast(device.type,dtype=torch.bfloat16):
            out=model(ids,labels=lbls,num_steps=num_steps)
        preds=out['logits'].argmax(-1); mask=lbls!=-100
        total+=mask.sum().item(); correct+=(preds[mask]==lbls[mask]).sum().item()
    model.train(); return correct/max(total,1)

def run_comparison(task_name, train_samples, val_samples, K_list, bn_list, max_steps=9):
    """Compare IPC variants on a specific task."""
    sep = "=" * 60
    print(f'\n{sep}')
    print(f'Task: {task_name} ({len(train_samples)} train / {len(val_samples)} val)')
    print(sep)

    train_ds = SynthDS(train_samples); val_ds = SynthDS(val_samples)
    train_loader = DataLoader(train_ds,batch_size=64,shuffle=True,collate_fn=collate)
    device = torch.device('cuda')
    results = {}

    # Huginn baseline
    for T in [3,6,9,12]:
        name = f'huginn_T{T}'
        m = HuginnSynth(max_steps=T).to(device).to(torch.bfloat16)
        print(f'\n--- {name} ({m.count()/1e6:.1f}M) ---')
        opt=m.configure_optimizers(); it=iter(train_loader)
        for step in range(2000):
            lr=get_lr(step,100,2000,3e-4)
            for pg in opt.param_groups: pg['lr']=lr
            try: batch=next(it)
            except StopIteration: it=iter(train_loader); batch=next(it)
            ids=batch['input_ids'].to(device); lbls=batch['labels'].to(device)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                out=m(ids,labels=lbls,num_steps=T)
            opt.zero_grad(); out['loss'].backward(); clip_grad_norm_(m.parameters(),1.0); opt.step()
        acc=syn_eval(m,val_ds,T,device); results[name]=float(acc)
        print(f'  acc={acc:.4f}')

    # IPC with different K and bn
    for K in K_list:
        for bn in bn_list:
            name = f'ipc_K{K}_bn{bn}'
            T = max_steps  # total steps same for fair comparison
            m = IPCSynth(K=K,bn=bn,max_steps=T).to(device).to(torch.bfloat16)
            print(f'\n--- {name} ({m.count()/1e6:.1f}M) ---')
            opt=m.configure_optimizers(); it=iter(train_loader)
            for step in range(2000):
                lr=get_lr(step,100,2000,3e-4)
                for pg in opt.param_groups: pg['lr']=lr
                try: batch=next(it)
                except StopIteration: it=iter(train_loader); batch=next(it)
                ids=batch['input_ids'].to(device); lbls=batch['labels'].to(device)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    out=m(ids,labels=lbls,num_steps=T)
                opt.zero_grad(); out['loss'].backward(); clip_grad_norm_(m.parameters(),1.0); opt.step()
            acc=syn_eval(m,val_ds,T,device); results[name]=float(acc)
            print(f'  acc={acc:.4f}')

    return results

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    random.seed(42); torch.manual_seed(42)
    all_results = {}

    # Experiment 1: 3-phase problems (requires multi-step reasoning)
    train_3p = generate_3phase(5000)
    val_3p = generate_3phase(1000)
    r1 = run_comparison('3-phase (multistep)', train_3p, val_3p,
                        K_list=[1, 3], bn_list=[16, 64, 256], max_steps=9)
    all_results['3phase'] = r1

    # Experiment 2: 1-phase problems (no multi-step needed)
    train_1p = generate_1phase(5000)
    val_1p = generate_1phase(1000)
    r2 = run_comparison('1-phase (single-step)', train_1p, val_1p,
                        K_list=[1, 3], bn_list=[16, 64, 256], max_steps=6)
    all_results['1phase'] = r2

    Path('/root/late_reasoning/results').mkdir(exist_ok=True)
    with open('/root/late_reasoning/results/synth.json','w') as f:
        json.dump(all_results,f,indent=2)
    print(f'\n=== DONE ===')
    print(json.dumps(all_results,indent=2))
