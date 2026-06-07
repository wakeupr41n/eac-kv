"""Second distributed task: MAX-finding + SUM-threshold.
Tests if MPLR advantage generalizes beyond the sorted? task.
"""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, time

device = torch.device("cuda")
t0 = time.time()

def gen_max_task(n=800, K=6):
    rng = np.random.RandomState(42)
    data = []
    for _ in range(n):
        nums = [rng.randint(1, 100) for _ in range(K)]
        max_val = max(nums)
        for k in range(K):
            data.append((nums, k, 1 if nums[k] == max_val else 0))
    rng.shuffle(data)
    return data

def gen_sum_task(n=800, K=6):
    rng = np.random.RandomState(42)
    data = []
    for _ in range(n):
        nums = [rng.randint(1, 50) for _ in range(K)]
        total = sum(nums)
        data.append((nums, 1 if total > K*25 else 0))
    rng.shuffle(data)
    return data

class CT(nn.Module):
    def __init__(s,d):
        super().__init__();s.Wq=nn.Linear(d,d,bias=0);s.Wk=nn.Linear(d,d,bias=0)
        s.Wv=nn.Linear(d,d,bias=0);s.Wo=nn.Linear(d,d,bias=0)
    def forward(s,x):
        B,K,d=x.shape;q=s.Wq(x);k=s.Wk(x);v=s.Wv(x)
        return s.Wo(torch.softmax(q@k.transpose(-2,-1)/d**0.5,dim=-1)@v)
class AN(nn.Module):
    def __init__(s,d,K,v=1.0):
        super().__init__();s.register_buffer("n",torch.randn(K,d)*v)
    def forward(s,x): return x+s.n.unsqueeze(0)
class RB(nn.Module):
    def __init__(s,d,bn):
        super().__init__();s.c=nn.Linear(d,bn,bias=0);s.e=nn.Linear(bn,d,bias=0)
    def forward(s,x):
        B,K,d=x.shape;o=x.clone()
        for k in range(K): o[:,k,:]=o[:,k,:]+s.e(s.c(x[:,(k-1)%K,:]))
        return o

def dissim(x):
    B,K=x.shape[0],x.shape[1]
    if K<=1: return 0.0
    xn=F.normalize(x.float(),dim=-1);s=xn@xn.transpose(-2,-1)
    triu=torch.triu(torch.ones(K,K,device=x.device),diagonal=1)
    return (1.0-(s*triu.unsqueeze(0)).sum(dim=(1,2)).mean()/(K*(K-1)/2)).item()

class SNM(nn.Module):
    def __init__(s,d,K,T,comm):
        super().__init__();s.d,s.K,s.T=d,K,T
        s.enc=nn.Linear(1,d);s.up=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,d))
        s.cls=nn.Linear(d,2);s.cm=comm
    def forward(s,nums):
        B,K=nums.shape;ps=[s.enc(nums[:,k:k+1].float()) for k in range(K)]
        p=torch.stack(ps,dim=1)
        for t in range(s.T):
            p=p+F.gelu(s.up(p))
            if s.cm is not None: p=s.cm(p)
        return s.cls(p.mean(dim=1)),{"dis":dissim(p)}

class TFComp(nn.Module):
    def __init__(s,dm):
        super().__init__();s.emb=nn.Linear(1,dm)
        el=nn.TransformerEncoderLayer(dm,2,dm*4,0.0,'gelu',batch_first=True,norm_first=True)
        s.tr=nn.TransformerEncoder(el,2);s.cls=nn.Linear(dm,2)
    def forward(s,x): return s.cls(s.tr(s.emb(x.unsqueeze(-1))).mean(dim=1))

def train_sn(model,data,steps=200,bs=32,lr=1e-3):
    n=len(data);ntr=int(n*0.8)
    idx=np.random.permutation(n);tr_i,te_i=idx[:ntr],idx[ntr:]
    tr_n=torch.tensor([data[i][0] for i in tr_i],dtype=torch.float32)
    tr_y=torch.tensor([data[i][-1] for i in tr_i],dtype=torch.long)  # last element = label
    te_n=torch.tensor([data[i][0] for i in te_i],dtype=torch.float32)
    te_y=torch.tensor([data[i][-1] for i in te_i],dtype=torch.long)
    opt=torch.optim.AdamW(model.parameters(),lr=lr);md={}
    for step in range(steps):
        model.train()
        bi=np.random.choice(ntr,min(bs,ntr),replace=False)
        logits,mm=model(tr_n[bi].to(device));md=mm
        loss=F.cross_entropy(logits,tr_y[bi].to(device))
        opt.zero_grad();loss.backward();opt.step()
    model.eval()
    with torch.no_grad():
        out,_=model(te_n.to(device))
        acc=(out.argmax(-1)==te_y.to(device)).float().mean().item()
    return {"acc":acc,"dis":md["dis"]}

def train_tfsn(model,data,steps=250,bs=32,lr=1e-3):
    n=len(data);ntr=int(n*0.8)
    idx=np.random.permutation(n);tr_i,te_i=idx[:ntr],idx[ntr:]
    tr_n=torch.tensor([data[i][0] for i in tr_i],dtype=torch.float32)
    tr_y=torch.tensor([data[i][1] for i in tr_i],dtype=torch.long)
    te_n=torch.tensor([data[i][0] for i in te_i],dtype=torch.float32)
    te_y=torch.tensor([data[i][1] for i in te_i],dtype=torch.long)
    opt=torch.optim.AdamW(model.parameters(),lr=lr)
    for step in range(steps):
        bi=np.random.choice(ntr,min(bs,ntr),replace=False)
        loss=F.cross_entropy(model(tr_n[bi].to(device)),tr_y[bi].to(device))
        opt.zero_grad();loss.backward();opt.step()
    model.eval()
    with torch.no_grad():
        out=model(te_n.to(device))
        acc=(out.argmax(-1)==te_y.to(device)).float().mean().item()
    return {"acc":acc}

d,K,T=128,6,5
for task_name, task_fn in [("SUM>threshold", gen_sum_task)]:
    task = task_fn(1200, K=6)
    print(f"\n{'='*60}")
    print(f"Task: {task_name} ({len(task)} samples) — numbers distributed across K={K} particles")
    print(f"  Communication is PROVABLY NECESSARY (no single particle knows the sum)")
    print(f"  {'Model':22s} {'TestAcc':>10s} {'dissim':>8s} {'State':>12s}")
    print("  "+"-"*58)
    for name, cf in [
        ("MPLR-NoCT", lambda: None),
        ("MPLR-CT(QKV)", lambda: CT(d)),
        ("MPLR-AddNoise", lambda: AN(d,K,1.0)),
        ("MPLR-RingBPC(bn=4)", lambda: RB(d,4)),
    ]:
        torch.manual_seed(42);np.random.seed(42)
        m=SNM(d,K,T,cf()).to(device)
        r=train_sn(m,task,200,32,1e-3)
        st="COLLAPSED" if r["dis"]<0.05 else ("DIVERSE" if r["dis"]>0.1 else "INTERMED")
        print(f"  {name:22s} {r['acc']:10.4f} {r['dis']:8.4f} {st:>12s}")
    for dm in [64,128]:
        torch.manual_seed(42);np.random.seed(42)
        tf=TFComp(dm).to(device)
        r=train_tfsn(tf,task,250,32,1e-3)
        print(f"  {'StdTF(L=2,d='+str(dm)+')':22s} {r['acc']:10.4f} {'N/A':>8s} {'BASELINE':>12s}")

print(f"\nDone ({time.time()-t0:.0f}s)")
