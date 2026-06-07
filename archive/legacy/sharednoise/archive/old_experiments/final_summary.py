"""Final summary: Run all models on all multi-hop tasks."""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, time, json, re

device = torch.device("cuda")
torch.manual_seed(42); np.random.seed(42); rng = np.random.RandomState(42)

# ============================================================
# Data setup
# ============================================================
def extract_numbers(text):
    nums = re.findall(r"(?<!\d\.\d)\b\d+(?:\.\d+)?\b", text)
    res = []
    for n in nums:
        try:
            v = float(n)
            if 0 < v < 1000000: res.append(v)
        except: pass
    return res

with open("/root/gsm8k_2k.json") as f:
    raw = json.load(f)

examples = []
for item in raw:
    try: ans = float(str(item["a"]).replace(",", "").replace(" ", ""))
    except: continue
    nums = extract_numbers(item["q"])
    seen = set(); distinct = []
    for n in nums:
        if n not in seen: distinct.append(n); seen.add(n)
        if len(distinct) == 3: break
    if len(distinct) >= 3: examples.append(distinct[:3])

print("GSM8K examples with 3+ numbers:", len(examples))

def make_task(name, compute_label, data=None):
    if data is None: data = examples
    labels = [compute_label(nums) for nums in data]
    pos = [i for i,l in enumerate(labels) if l==1]
    neg = [i for i,l in enumerate(labels) if l==0]
    n = min(len(pos), len(neg))
    pos_idx = rng.choice(pos, n, replace=False)
    neg_idx = rng.choice(neg, n, replace=False)
    sel = [(data[i], labels[i]) for i in list(pos_idx)+list(neg_idx)]
    rng.shuffle(sel)
    train_n = int(len(sel)*0.8)
    return {"train": sel[:train_n], "test": sel[train_n:]}

tasks = {}
tasks["sum_close_100"] = make_task("sum_close_100",
    lambda ns: 1 if abs(sum(ns)-100) <= 5 else 0)
tasks["sum_threshold"] = make_task("sum_threshold",
    lambda ns: 1 if sum(ns) > np.median([sum(e) for e in examples]) else 0)
tasks["arithmetic"] = make_task("arithmetic",
    lambda ns: 1 if ns[0]*ns[1] > ns[2] else 0)
tasks["weighted_sum"] = make_task("weighted_sum",
    lambda ns: 1 if 2*ns[0]+3*ns[1]+ns[2] > np.median([2*e[0]+3*e[1]+e[2] for e in examples]) else 0)

# ============================================================
# Models
# ============================================================
class CT(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.Wq=nn.Linear(d,d,bias=False); self.Wk=nn.Linear(d,d,bias=False)
        self.Wv=nn.Linear(d,d,bias=False); self.Wo=nn.Linear(d,d,bias=False)
    def forward(self, x):
        B,K,d=x.shape; q=self.Wq(x); k=self.Wk(x); v=self.Wv(x)
        return self.Wo(torch.softmax(q@k.transpose(-2,-1)/d**0.5, dim=-1)@v)

class RingBPC(nn.Module):
    def __init__(self, d, bn=8):
        super().__init__()
        self.c=nn.Linear(d,bn,bias=False); self.e=nn.Linear(bn,d,bias=False)
    def forward(self, x):
        B,K,d=x.shape; o=x.clone()
        for k in range(K): o[:,k,:]+=self.e(self.c(x[:,(k-1)%K,:]))
        return o

class MPLRModel(nn.Module):
    def __init__(self, d, K, T, comm, bn=8, nc=2):
        super().__init__()
        self.d,self.K,self.T=d,K,T
        self.enc=nn.Linear(1,d)
        self.up=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,d))
        self.cm=comm
        self.cls=nn.Linear(d,nc)
    def forward(self, nums):
        B,K=nums.shape
        p=torch.stack([self.enc(nums[:,k:k+1].float()) for k in range(K)],dim=1)
        for t in range(self.T):
            p=p+F.gelu(self.up(p))
            if self.cm is not None: p=self.cm(p)
        return self.cls(p.mean(dim=1))

class StdTFModel(nn.Module):
    def __init__(self, d, K, nl=2, nc=2):
        super().__init__()
        self.emb=nn.Linear(1,d); self.pe=nn.Parameter(torch.randn(1,K,d)*0.02)
        el=nn.TransformerEncoderLayer(d,nhead=8,dim_feedforward=d*4,activation="gelu",batch_first=True,norm_first=True)
        self.enc=nn.TransformerEncoder(el,nl); self.cls=nn.Linear(d,nc)
    def forward(self, x):
        B,K=x.shape; h=self.emb(x.unsqueeze(-1).float())+self.pe[:,:K,:]
        return self.cls(self.enc(h).mean(dim=1))

def train_eval(model, train, test, steps=300, bs=32, lr=1e-3, name=""):
    model.train()
    Xt=torch.tensor([d[0] for d in train],dtype=torch.float32)
    yt=torch.tensor([d[1] for d in train],dtype=torch.long)
    Xe=torch.tensor([d[0] for d in test],dtype=torch.float32)
    ye=torch.tensor([d[1] for d in test],dtype=torch.long)
    ntr=len(Xt)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=0.01)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=steps)
    t0=time.time()
    for step in range(steps):
        idx=torch.randint(0,ntr,(bs,))
        xb,yb=Xt[idx].to(device),yt[idx].to(device)
        loss=F.cross_entropy(model(xb),yb)
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    model.eval()
    with torch.no_grad():
        ta=(model(Xt.to(device)).argmax(-1)==yt.to(device)).float().mean().item()
        ea=(model(Xe.to(device)).argmax(-1)==ye.to(device)).float().mean().item()
    return {"train_acc":ta,"test_acc":ea,"time":time.time()-t0}

# ============================================================
# Run all
# ============================================================
cfg = {"d":512,"K":3,"T":5,"steps":300,"bs":32,"lr":1e-3}
results = {}

for tname in ["weighted_sum","sum_threshold","arithmetic","sum_close_100"]:
    sep = "=" * 50
    td, ted = tasks[tname]["train"], tasks[tname]["test"]
    print("\n" + sep)
    print("TASK:", tname, "train:", len(td), "test:", len(ted))
    print(sep)
    if tname not in results: results[tname] = {}

    for label, build_fn in [
        ("NoCT", lambda: MPLRModel(d=cfg["d"],K=cfg["K"],T=cfg["T"],comm=None).to(device)),
        ("CT(QKV)", lambda: MPLRModel(d=cfg["d"],K=cfg["K"],T=cfg["T"],comm=CT(cfg["d"])).to(device)),
        ("RingBPC", lambda: MPLRModel(d=cfg["d"],K=cfg["K"],T=cfg["T"],comm=RingBPC(cfg["d"],8)).to(device)),
        ("StdTF", lambda: StdTFModel(d=cfg["d"],K=cfg["K"],nl=2).to(device)),
    ]:
        torch.manual_seed(42)
        m = build_fn()
        r = train_eval(m, td, ted, steps=cfg["steps"], bs=cfg["bs"], lr=cfg["lr"])
        results[tname][label] = r
        print("  %12s: test=%.4f train=%.4f (%ds)" % (label, r["test_acc"], r["train_acc"], int(r["time"])))

# GPT-2 frozen+head (only on weighted_sum)
print("\nGPT-2 frozen+head (weighted_sum only)...")
td, ted = tasks["weighted_sum"]["train"], tasks["weighted_sum"]["test"]
try:
    from transformers import GPT2Model, GPT2Tokenizer
    class G2H(nn.Module):
        def __init__(self):
            super().__init__()
            self.gpt2=GPT2Model.from_pretrained("gpt2").to(device)
            for p in self.gpt2.parameters(): p.requires_grad=False
            self.tok=GPT2Tokenizer.from_pretrained("gpt2")
            if self.tok.pad_token is None: self.tok.pad_token=self.tok.eos_token
            self.cls=nn.Sequential(nn.Linear(768,768),nn.GELU(),nn.Linear(768,2)).to(device)
        def forward(self, nums):
            B,K=nums.shape; dev=nums.device
            texts=[" ".join([str(int(n.item())) if n.item()==int(n.item()) else "%.1f" % n.item() for n in nums[b]]) for b in range(B)]
            tok=self.tok(texts,return_tensors="pt",padding=True,truncation=True,max_length=32).to(dev)
            with torch.no_grad():
                h=self.gpt2(**tok,output_hidden_states=True).last_hidden_state
            lens=tok["attention_mask"].sum(-1)-1
            return self.cls(h[torch.arange(B,device=dev),lens])
    torch.manual_seed(42)
    m=G2H()
    Xt=torch.tensor([d[0] for d in td],dtype=torch.float32)
    yt=torch.tensor([d[1] for d in td],dtype=torch.long)
    Xe=torch.tensor([d[0] for d in ted],dtype=torch.float32)
    ye=torch.tensor([d[1] for d in ted],dtype=torch.long)
    ntr=len(Xt)
    opt=torch.optim.AdamW(m.cls.parameters(),lr=1e-3,weight_decay=0.01)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=300)
    t0=time.time()
    for step in range(300):
        idx=torch.randint(0,ntr,(8,))
        xb,yb=Xt[idx].to(device),yt[idx].to(device)
        loss=F.cross_entropy(m(xb),yb)
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    m.eval()
    with torch.no_grad():
        ea=(m(Xe.to(device)).argmax(-1)==ye.to(device)).float().mean().item()
        ta=(m(Xt.to(device)).argmax(-1)==yt.to(device)).float().mean().item()
    results["weighted_sum"]["GPT2-frozen+head"] = {"test_acc":ea,"train_acc":ta,"time":time.time()-t0}
    print("  GPT2-frozen+head: test=%.4f train=%.4f" % (ea, ta))
except Exception as e:
    print("GPT-2 error:", e)
    results["weighted_sum"]["GPT2-frozen+head"] = {"test_acc":float("nan"),"train_acc":float("nan"),"time":0}

# ============================================================
# Print summary table
# ============================================================
print("\n\n" + "="*80)
print("FINAL RESULTS: Multi-Hop Reasoning from GSM8K")
print("="*80)
print("config: d=%d, K=%d, T=%d, steps=%d" % (cfg["d"], cfg["K"], cfg["T"], cfg["steps"]))
print()

models = ["NoCT","CT(QKV)","RingBPC","StdTF","GPT2-frozen+head"]
task_names = ["weighted_sum","sum_threshold","arithmetic","sum_close_100"]

header = "%-18s" % "Task"
for m in models:
    header += "  %12s" % m
print(header)
print("-"*(18+14*len(models)))

for tname in task_names:
    row = "%-18s" % tname
    for mname in models:
        if mname in results[tname]:
            row += "    %10.4f" % results[tname][mname]["test_acc"]
        else:
            row += "            -"
    print(row)

print("-"*(18+14*len(models)))
avg_row = "%-18s" % "AVERAGE (4 tasks)"
for mname in models:
    if mname in results["weighted_sum"]:
        vals = [results[t][mname]["test_acc"] for t in task_names if mname in results[t]]
        if vals:
            avg_row += "    %10.4f" % np.mean(vals)
        else:
            avg_row += "            -"
    else:
        avg_row += "            -"
print(avg_row)

print("\n" + "="*80)
print("DONE")
