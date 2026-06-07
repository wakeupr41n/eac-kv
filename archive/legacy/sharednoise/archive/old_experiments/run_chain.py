"""Chain computation: controlled multi-step reasoning benchmark.

Task: Given initial value x0 and N sequential operations,
compute the final result. Each operation depends on the previous.

  Example: "x0=5, +3, *2, -4, +7, *3" -> final answer
  Intermediate: "5+3=8, 8*2=16, 16-4=12, 12+7=19, 19*3=57"

Key: cannot compute answer without computing ALL intermediates.
Chain length N controls reasoning depth.
IPC with K=N particles naturally aligns one particle per operation.
"""
import torch, torch.nn as nn, torch.nn.functional as F, math, json, random, os, sys
from pathlib import Path
from torch.utils.data import DataLoader, Dataset
from torch.nn.utils import clip_grad_norm_

sys.path.insert(0, '/root/late_reasoning')
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
torch.set_float32_matmul_precision('high')

OPS = ['+', '-', '*']

def generate_chain(N=5, num_samples=5000, max_val=20):
    """Generate N-step chain computation problems."""
    samples = []
    for _ in range(num_samples):
        x0 = random.randint(1, max_val)
        ops = [(random.choice(OPS), random.randint(1, max_val)) for _ in range(N)]
        # Compute chain
        vals = [x0]
        for op, v in ops:
            if op == '+': vals.append(vals[-1] + v)
            elif op == '-': vals.append(vals[-1] - v)
            else: vals.append(vals[-1] * v)
        # Format input
        inp = f"x0={x0}"
        for op, v in ops:
            inp += f",{op}{v}"
        # Output: all intermediate results (for training signal)
        out = ",".join(str(v) for v in vals[1:])  # skip x0
        samples.append((inp, out))
    return samples

def generate_single(num_samples=5000, max_val=50):
    """Single operation problems (control)."""
    return generate_chain(N=1, num_samples=num_samples, max_val=max_val)

# ---------------------------------------------------------------------------
# Model components (compact for 2-3M params)
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self,d): super().__init__(); self.w=nn.Parameter(torch.ones(d))
    def forward(self,x): return x*torch.rsqrt(x.pow(2).mean(-1,keepdim=True)+1e-5)*self.w

class Attention(nn.Module):
    def __init__(self,d,nh,nk):
        super().__init__(); self.nh,self.nk,self.hd=nh,nk,d//nh; self.nrep=nh//nk
        self.Wqkv=nn.Linear(d,(nh+2*nk)*self.hd,bias=False); self.proj=nn.Linear(d,d,bias=False)
    def forward(self,x,mask=None):
        B,S,E=x.shape; qkv=self.Wqkv(x); qc,kc=self.nh*self.hd,self.nk*self.hd
        q,k,v=qkv[:,:,:qc],qkv[:,:,qc:qc+kc],qkv[:,:,qc+kc:]
        q=q.view(B,S,self.nh,self.hd); k=k.view(B,S,self.nk,self.hd); v=v.view(B,S,self.nk,self.hd)
        if self.nrep>1: k=k.repeat_interleave(self.nrep,2); v=v.repeat_interleave(self.nrep,2)
        q,k,v=q.transpose(1,2),k.transpose(1,2),v.transpose(1,2)
        y=F.scaled_dot_product_attention(q,k,v,attn_mask=mask)
        y=y.transpose(1,2).reshape(B,S,E); return self.proj(y)

class Block(nn.Module):
    def __init__(self,d,nh,nk,inter):
        super().__init__(); self.n1=RMSNorm(d); self.attn=Attention(d,nh,nk)
        self.n2=RMSNorm(d); self.mlp=nn.Sequential(nn.Linear(d,inter,bias=False),nn.GELU(),nn.Linear(inter,d,bias=False))
    def forward(self,x,mask=None): x=x+self.attn(self.n1(x),mask); x=x+self.mlp(self.n2(x)); return x

class IPC(nn.Module):
    def __init__(self, d=128, nh=4, nk=1, inter=384, n_pre=1, n_core=2, n_coda=1,
                 K=3, bn=32, max_steps=9, vocab=64):
        super().__init__()
        self.d,self.K,self.bn,self.max_steps=d,K,bn,max_steps
        self.wte=nn.Embedding(vocab,d); self.lm_head=nn.Linear(d,vocab,bias=False); self.lm_head.weight=self.wte.weight
        self.prelude=nn.ModuleList([Block(d,nh,nk,inter) for _ in range(n_pre)])
        self.update=nn.ModuleList([Block(d,nh,nk,inter) for _ in range(n_core)])
        self.coda=nn.ModuleList([Block(d,nh,nk,inter) for _ in range(n_coda)])
        self.ln_f=RMSNorm(d); self.noise=0.02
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
            logits=self.lm_head(h); loss=F.cross_entropy(logits.view(-1,64),labels.view(-1),ignore_index=-100)
            return {'loss':loss,'logits':logits}
        return {'loss':None,'logits':self.lm_head(h)}
    def configure_optimizers(self):
        d,nd=[],[]
        for n,p in self.named_parameters():
            if not p.requires_grad: continue
            (nd if 'norm' in n else d).append(p)
        return torch.optim.AdamW([{'params':d,'weight_decay':0.1},{'params':nd,'weight_decay':0.0}],lr=3e-4,betas=(0.9,0.95))
    def count(self): return sum(p.numel() for p in self.parameters())

class Huginn(nn.Module):
    def __init__(self, d=128, nh=4, nk=1, inter=384, n_pre=1, n_core=2, n_coda=1, max_steps=9, vocab=64):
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
            logits=self.lm_head(h); loss=F.cross_entropy(logits.view(-1,64),labels.view(-1),ignore_index=-100)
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
# Tokenizer & data
# ---------------------------------------------------------------------------
CHARS = " ,0123456789abcdefghijklmnopqrstuvwxyz=+-*"
C2I = {c:i for i,c in enumerate(CHARS)}
VOCAB = len(CHARS)
def encode(s): return [C2I.get(c,0) for c in s]
def decode(ids): return ''.join(CHARS[i] if i<len(CHARS) else '?' for i in ids)

class SynthDS(Dataset):
    def __init__(self, samples):
        self.data=[]
        for inp,out in samples:
            text=inp+"|"+out+"|"
            self.data.append(torch.tensor(encode(text),dtype=torch.long))
    def __len__(self): return len(self.data)
    def __getitem__(self,i):
        ids=self.data[i]; return {'input_ids':ids,'labels':ids.clone()}

def collate(batch, max_len=128):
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

@torch.no_grad()
def evaluate(model,ds,num_steps,device):
    model.eval(); loader=DataLoader(ds,batch_size=64,shuffle=False,collate_fn=collate)
    total,correct=0,0
    for batch in loader:
        ids=batch['input_ids'].to(device); lbls=batch['labels'].to(device)
        with torch.autocast(device.type,dtype=torch.bfloat16):
            out=model(ids,labels=lbls,num_steps=num_steps)
        preds=out['logits'].argmax(-1); mask=lbls!=-100
        total+=mask.sum().item(); correct+=(preds[mask]==lbls[mask]).sum().item()
    model.train(); return correct/max(total,1)

def run_test(task_name, train_samples, val_samples, K_list, bn_list, max_steps, device):
    print(f"\n{'='*60}")
    print(f"Task: {task_name} ({len(train_samples)} train)")
    print(f"{'='*60}")
    train_ds=SynthDS(train_samples); val_ds=SynthDS(val_samples)
    train_loader=DataLoader(train_ds,batch_size=64,shuffle=True,collate_fn=collate)
    results={}

    # Huginn baselines
    for T in [3,6,9,12,15]:
        m=Huginn(max_steps=T).to(device).to(torch.bfloat16)
        opt=m.configure_optimizers(); it=iter(train_loader)
        for step in range(1500):
            lr=get_lr(step,100,1500,3e-4)
            for pg in opt.param_groups: pg['lr']=lr
            try: batch=next(it)
            except StopIteration: it=iter(train_loader); batch=next(it)
            ids=batch['input_ids'].to(device); lbls=batch['labels'].to(device)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                out=m(ids,labels=lbls,num_steps=T)
            opt.zero_grad(); out['loss'].backward(); clip_grad_norm_(m.parameters(),1.0); opt.step()
        acc=evaluate(m,val_ds,T,device)
        results[f'huginn_T{T}']=float(acc)
        print(f'  Huginn T={T}: acc={acc:.4f} ({m.count()/1e6:.1f}M)')

    # IPC with different K and bn
    for K in K_list:
        for bn in bn_list:
            name=f'ipc_K{K}_bn{bn}'
            m=IPC(K=K,bn=bn,max_steps=max_steps).to(device).to(torch.bfloat16)
            opt=m.configure_optimizers(); it=iter(train_loader)
            for step in range(1500):
                lr=get_lr(step,100,1500,3e-4)
                for pg in opt.param_groups: pg['lr']=lr
                try: batch=next(it)
                except StopIteration: it=iter(train_loader); batch=next(it)
                ids=batch['input_ids'].to(device); lbls=batch['labels'].to(device)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    out=m(ids,labels=lbls,num_steps=max_steps)
                opt.zero_grad(); out['loss'].backward(); clip_grad_norm_(m.parameters(),1.0); opt.step()
            acc=evaluate(m,val_ds,max_steps,device)
            results[name]=float(acc)
            print(f'  {name}: acc={acc:.4f} ({m.count()/1e6:.1f}M)')
    return results

if __name__ == '__main__':
    random.seed(42); torch.manual_seed(42)
    device=torch.device('cuda')
    all_results={}

    # Experiment 1: N=5 chain (hard — requires 5 sequential ops)
    train5=generate_chain(N=5,num_samples=5000)
    val5=generate_chain(N=5,num_samples=1000)
    r1=run_test('Chain-N5',train5,val5,
                K_list=[1,3,5],bn_list=[16,64,256],max_steps=15,device=device)
    all_results['chain_N5']=r1

    # Experiment 2: N=3 chain (medium)
    train3=generate_chain(N=3,num_samples=5000)
    val3=generate_chain(N=3,num_samples=1000)
    r2=run_test('Chain-N3',train3,val3,
                K_list=[1,3],bn_list=[16,64,256],max_steps=9,device=device)
    all_results['chain_N3']=r2

    # Experiment 3: N=1 (control — no multi-step)
    train1=generate_single(num_samples=5000)
    val1=generate_single(num_samples=1000)
    r3=run_test('Chain-N1',train1,val1,
                K_list=[1,3],bn_list=[16,64,256],max_steps=3,device=device)
    all_results['chain_N1']=r3

    Path('/root/late_reasoning/results').mkdir(exist_ok=True)
    with open('/root/late_reasoning/results/chain.json','w') as f:
        json.dump(all_results,f,indent=2)
    print(f"\n{'='*60}")
    print("FINAL RESULTS")
    print(f"{'='*60}")
    print(json.dumps(all_results,indent=2))
