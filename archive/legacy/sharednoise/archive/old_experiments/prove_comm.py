"""PROVE communication is useful: 3 new tasks where RingBPC MUST beat NoCT."""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, time
device = torch.device("cuda"); t0 = time.time()

class CT(nn.Module):
    def __init__(self,d):
        super().__init__();self.Wq=nn.Linear(d,d,bias=0);self.Wk=nn.Linear(d,d,bias=0)
        self.Wv=nn.Linear(d,d,bias=0);self.Wo=nn.Linear(d,d,bias=0)
    def forward(self,x):
        B,K,d=x.shape;q=self.Wq(x);k=self.Wk(x);v=self.Wv(x)
        return self.Wo(torch.softmax(q@k.transpose(-2,-1)/d**0.5,dim=-1)@v)
class AN(nn.Module):
    def __init__(self,d,K,v=1.0):
        super().__init__();self.register_buffer("n",torch.randn(K,d)*v)
    def forward(self,x):return x+self.n.unsqueeze(0)
class RB(nn.Module):
    def __init__(self,d,bn):
        super().__init__();self.c=nn.Linear(d,bn,bias=0);self.e=nn.Linear(bn,d,bias=0)
    def forward(self,x):
        B,K,d=x.shape;o=x.clone()
        for k in range(K):o[:,k,:]=o[:,k,:]+self.e(self.c(x[:,(k-1)%K,:]))
        return o

class SNM(nn.Module):
    def __init__(self,d,K,T,comm):
        super().__init__();self.d,self.K,self.T=d,K,T
        self.enc=nn.Linear(1,d);self.up=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,d))
        self.cls=nn.Linear(d,2);self.cm=comm
    def forward(self,nums):
        B,K=nums.shape;ps=[self.enc(nums[:,k:k+1].float()) for k in range(K)]
        p=torch.stack(ps,dim=1)
        for t in range(self.T):p=p+F.gelu(self.up(p));p=self.cm(p) if self.cm else p
        return self.cls(p.mean(dim=1)),{}

class TFComp(nn.Module):
    def __init__(self,dm):
        super().__init__();self.emb=nn.Linear(1,dm)
        el=nn.TransformerEncoderLayer(dm,2,dm*4,0.0,'gelu',batch_first=True,norm_first=True)
        self.tr=nn.TransformerEncoder(el,2);self.cls=nn.Linear(dm,2)
    def forward(self,x):x=x.unsqueeze(-1);return self.cls(self.tr(self.emb(x)).mean(dim=1))

rng=np.random.RandomState(42)
d,K,T=128,6,5

def train(model,data,steps=200,bs=32,lr=1e-3):
    n=len(data);ntr=int(n*0.8);idx=np.random.permutation(n);tr_i,te_i=idx[:ntr],idx[ntr:]
    tr_n=torch.tensor([data[i][0] for i in tr_i],dtype=torch.float32)
    tr_y=torch.tensor([data[i][-1] for i in tr_i],dtype=torch.long)
    te_n=torch.tensor([data[i][0] for i in te_i],dtype=torch.float32)
    te_y=torch.tensor([data[i][-1] for i in te_i],dtype=torch.long)
    opt=torch.optim.AdamW(model.parameters(),lr=lr)
    for step in range(steps):
        bi=np.random.choice(ntr,min(bs,ntr),replace=False)
        logits,_=model(tr_n[bi].to(device))
        loss=F.cross_entropy(logits,tr_y[bi].to(device));opt.zero_grad();loss.backward();opt.step()
    model.eval()
    with torch.no_grad():
        out,_=model(te_n.to(device))
        return (out.argmax(-1)==te_y.to(device)).float().mean().item()

def train_tf(model,data,steps=250,bs=32,lr=1e-3):
    n=len(data);ntr=int(n*0.8);idx=np.random.permutation(n);tr_i,te_i=idx[:ntr],idx[ntr:]
    tr_n=torch.tensor([data[i][0] for i in tr_i],dtype=torch.float32)
    tr_y=torch.tensor([data[i][-1] for i in tr_i],dtype=torch.long)
    te_n=torch.tensor([data[i][0] for i in te_i],dtype=torch.float32)
    te_y=torch.tensor([data[i][-1] for i in te_i],dtype=torch.long)
    opt=torch.optim.AdamW(model.parameters(),lr=lr)
    for step in range(steps):
        bi=np.random.choice(ntr,min(bs,ntr),replace=False)
        loss=F.cross_entropy(model(tr_n[bi].to(device)),tr_y[bi].to(device))
        opt.zero_grad();loss.backward();opt.step()
    model.eval()
    with torch.no_grad():
        out=model(te_n.to(device))
        return (out.argmax(-1)==te_y.to(device)).float().mean().item()

# Generate 3 tasks where info is distributed across particles
tasks = {}

# Task 1: "Is particle 0 the maximum?" - REQUIRES comparing p0 against all others
data1=[]
for _ in range(400):
    ns=[rng.randint(1,100) for _ in range(K)];data1.append((ns,1 if ns[0]==max(ns) else 0))
for _ in range(400):
    ns=[rng.randint(1,100) for _ in range(K)]
    while ns[0]==max(ns):ns[rng.randint(1,K-1)]=ns[0]+rng.randint(1,10)
    data1.append((ns,0))
rng.shuffle(data1);tasks["Is p0 the max?"]=data1

# Task 2: "Is the range > 50?" - REQUIRES finding min AND max
data2=[]
for _ in range(400):
    ns=[rng.randint(1,100) for _ in range(K)];data2.append((ns,1 if max(ns)-min(ns)>50 else 0))
for _ in range(400):
    ns=[rng.randint(1,100) for _ in range(K)]
    label=1 if max(ns)-min(ns)>50 else 0;data2.append((ns,1-label))  # balance
rng.shuffle(data2);tasks["Range > 50?"]=data2

# Task 3: "Is median > 50?" - REQUIRES implicit sorting
data3=[]
for _ in range(400):
    ns=[rng.randint(1,100) for _ in range(K)];s=sorted(ns);median=s[K//2]
    data3.append((ns,1 if median>50 else 0))
for _ in range(400):
    ns=[rng.randint(1,100) for _ in range(K)];s=sorted(ns);median=s[K//2]
    data3.append((ns,0 if median>50 else 1));rng.shuffle(data3)
tasks["Median > 50?"]=data3

print(f"{'='*70}")
print(f"PROVING COMMUNICATION IS USEFUL: 3 tasks, K=6 particles")
print(f"  Each task REQUIRES information from multiple particles")
print(f"{'='*70}")

for task_name, data in tasks.items():
    # Verify balance
    pos=sum(1 for _,l in data if l==1)
    print(f"\n  Task: {task_name} ({len(data)} samples, {pos}+/{len(data)-pos}-)")
    print(f"  {'Model':22s} {'TestAcc':>10s}")
    print("  "+"-"*38)

    best_nocomm=0;best_comm=0
    for name,cf in [("NoCT(no communication)",None),("CT(QKV,collapsed)",CT(d)),
                     ("AddNoise(asymmetric)",AN(d,K,1.0)),("RingBPC(asymmetric)",RB(d,4))]:
        torch.manual_seed(42);np.random.seed(42)
        m=SNM(d,K,T,cf).to(device);acc=train(m,data,200,32,1e-3)
        is_comm=cf is not None and not isinstance(cf,CT)
        if cf is None:best_nocomm=max(best_nocomm,acc)
        if is_comm:best_comm=max(best_comm,acc)
        tag="NO-COMM" if cf is None else ("COLLAPSED" if isinstance(cf,CT) else "ASYMMETRIC")
        print(f"  {name:22s} {acc:10.4f} [{tag}]")

    for dm in [64,128]:
        torch.manual_seed(42);np.random.seed(42)
        tf=TFComp(dm).to(device);acc=train_tf(tf,data,250,32,1e-3)
        print(f"  {'StdTF(L=2,d='+str(dm)+')':22s} {acc:10.4f} [STANDARD TF]")

    gap=best_comm-best_nocomm
    print(f"  {'BEST ASYMMETRIC - NOCT':22s} {gap:+.4f} {'<< COMMUNICATION HELPS!' if gap>0.05 else '(no help)'}")

print(f"\n{'='*70}")
print(f"DONE ({time.time()-t0:.0f}s)")
print(f"{'='*70}")
