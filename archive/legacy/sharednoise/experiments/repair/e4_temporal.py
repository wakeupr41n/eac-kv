"""E4 TEMPORAL REPAIR: SN decides WHEN to unshare during training.

Start with all layers sharing ONE block (ng=1). Every N steps, SN measures d_diff.
When d_diff drops (sharing benefit exhausted), UN-SHARE that layer → independent.
SN-guided temporal schedule vs fixed schedule vs random schedule vs CKA schedule.

Only SN can do this: CKA is constant during training (ρ=0.17, p=0.69).
"""
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np, json, os, sys, copy, time
from torch.utils.data import DataLoader, Dataset, TensorDataset
from scipy import stats

DEVICE = torch.device("cuda"); RESULT_DIR = "/root/results"; os.makedirs(RESULT_DIR, exist_ok=True)

DM, NH, NL = 384, 12, 12
STEPS = 1500; CHECK_EVERY = 200
SEEDS = [42,123,456,789,1024]
BATCH = 16; SEQ = 128; VOCAB = 50257  # GPT-2
UNSHARE_WHEN_DDIFF_DROPS = True  # unshare when coupling decreases (sharing benefit gone)

print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"TEMPORAL REPAIR: SN decides WHEN to unshare during training")
print(f"Start: all layers share 1 block. SN monitors d_diff. Unshare when coupling drops.")
print(f"d={DM} | {STEPS} steps | check every {CHECK_EVERY} | {len(SEEDS)} seeds")
sys.stdout.flush()

class Data(Dataset):
    def __init__(self):
        data=np.load("/root/rivermind-data/wikitext_tokens_gpt2.npy")
        n_total=len(data)//SEQ; n=min(1800,n_total); s=int(n*0.8)
        self.all=data[:n*SEQ].reshape(-1,SEQ)
        self.t_data=self.all[:s]; self.v_data=self.all[s:]
    def __len__(self): return len(self.t_data)
    def __getitem__(self,i):
        return (torch.tensor(self.t_data[i,:-1],dtype=torch.long),torch.tensor(self.t_data[i,1:],dtype=torch.long))

class Block(nn.Module):
    def __init__(self):
        super().__init__(); self.ln1=nn.LayerNorm(DM); self.ln2=nn.LayerNorm(DM)
        self.attn=nn.MultiheadAttention(DM,NH,batch_first=True)
        self.mlp=nn.Sequential(nn.Linear(DM,DM*4),nn.GELU(),nn.Linear(DM*4,DM))
    def forward(self,x):
        x=x+self.attn(self.ln1(x),self.ln1(x),self.ln1(x))[0]
        return x+self.mlp(self.ln2(x))

class DynamicModel(nn.Module):
    """All layers start sharing 1 block. Can unshare layers during training."""
    def __init__(self):
        super().__init__(); self.nl=NL
        self.embed=nn.Embedding(VOCAB,DM); self.pos=nn.Embedding(512,DM)
        self.blocks=nn.ModuleList([Block()])  # start with 1 shared block
        self.block_map=[0]*NL  # all layers use block 0
        self.ln_f=nn.LayerNorm(DM); self.head=nn.Linear(DM,VOCAB)
        self.unshared=set()
    def forward(self,x):
        B,S=x.shape
        h=self.embed(x)+self.pos(torch.arange(S,device=x.device).unsqueeze(0))
        for l in range(NL): h=self.blocks[self.block_map[l]](h)
        return self.head(self.ln_f(h))
    @torch.no_grad()
    def get_hs(self,x):
        B,S=x.shape
        h=self.embed(x)+self.pos(torch.arange(S,device=x.device).unsqueeze(0))
        hs=[h.reshape(B,-1)]
        for l in range(NL): h=self.blocks[self.block_map[l]](h); hs.append(h.reshape(B,-1))
        return torch.stack(hs,dim=1)
    def unshare(self, layer_idx):
        if layer_idx in self.unshared: return
        old_blk=self.blocks[self.block_map[layer_idx]]
        new_blk=copy.deepcopy(old_blk)
        self.blocks.append(new_blk)
        self.block_map[layer_idx]=len(self.blocks)-1
        self.unshared.add(layer_idx)

@torch.no_grad()
def measure_all_ddiff(model, x_eval):
    """Pairwise d_diff: for each pair sharing a block, measure coupling."""
    nl=model.nl; ddiff=np.zeros(nl)
    for l in range(nl):
        blk=model.blocks[model.block_map[l]]
        saved={n:p.data.clone() for n,p in blk.named_parameters()}
        hc=model.get_hs(x_eval)
        g=torch.Generator(device=DEVICE).manual_seed(l*1000)
        for p in blk.parameters():
            if p.dim()>=2: p.data.add_(torch.randn_like(p,generator=g)*0.05)
        hp=model.get_hs(x_eval)
        ddiff[l]=float((1-F.cosine_similarity(hc[:,l+1],hp[:,l+1],dim=-1)).mean().cpu())
        for n,p in blk.named_parameters(): p.data.copy_(saved[n])
    return ddiff

def train_temporal(model, dl, vl_x, vl_y, steps, check_every, mode='sn_drop'):
    """mode: 'sn_drop'=SN-guided (unshare when ddiff drops), 'sn_rise', 'random', 'fixed_early', 'fixed_late'"""
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4); s=0
    ddiff_history=[]
    unshare_times=[]

    while s<steps:
        for x,y in dl:
            if s>=steps: break
            x,y=x.to(DEVICE),y.to(DEVICE)
            loss=F.cross_entropy(model(x).reshape(-1,model(x).shape[-1]),y.reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step(); s+=1

            if s>0 and s%check_every==0 and s<steps-200:
                ddiff=measure_all_ddiff(model, next(iter(dl))[0][:8].to(DEVICE))
                ddiff_history.append((s,ddiff.copy()))

                still_shared=[l for l in range(NL) if l not in model.unshared]
                if not still_shared: continue

                if mode=='sn_drop':
                    # Unshare layers whose ddiff DROPPED the most since last check
                    if len(ddiff_history)>=2:
                        prev=ddiff_history[-2][1]
                        drops=prev-ddiff  # positive = coupling decreasing
                        # Unshare top 1/3 most-dropped layers
                        threshold=np.percentile(drops[still_shared],67)
                        for l in still_shared:
                            if drops[l]>=threshold:
                                model.unshare(l); unshare_times.append(s)
                elif mode=='sn_rise':
                    if len(ddiff_history)>=2:
                        prev=ddiff_history[-2][1]
                        rises=ddiff-prev
                        threshold=np.percentile(rises[still_shared],67)
                        for l in still_shared:
                            if rises[l]>=threshold: model.unshare(l)
                elif mode=='random':
                    if len(still_shared)>=3:
                        to_unshare=np.random.choice(still_shared,max(1,len(still_shared)//3),replace=False)
                        for l in to_unshare: model.unshare(l)
                elif mode=='early':
                    if s<=steps//3:
                        if len(still_shared)>=3:
                            to_unshare=np.random.choice(still_shared,max(1,len(still_shared)//3),replace=False)
                            for l in to_unshare: model.unshare(l)
                elif mode=='late':
                    if s>2*steps//3:
                        if len(still_shared)>=3:
                            to_unshare=np.random.choice(still_shared,max(1,len(still_shared)//3),replace=False)
                            for l in to_unshare: model.unshare(l)

                if mode!='none' and len(model.unshared)>0:
                    opt=torch.optim.AdamW(model.parameters(),lr=3e-4)
    return model, len(unshare_times)

def ppl(m,vx,vy,nb=10):
    m.eval(); t,n=0,0
    for i in range(0,min(nb*BATCH,len(vx)-BATCH),BATCH):
        x=vx[i:i+BATCH].to(DEVICE); y=vy[i:i+BATCH].to(DEVICE)
        t+=F.cross_entropy(m(x).reshape(-1,m(x).shape[-1]),y.reshape(-1)).item(); n+=1
    return float(np.exp(t/n))

def main():
    ds=Data(); results={}
    for seed in SEEDS:
        t0=time.time(); torch.manual_seed(seed); np.random.seed(seed)
        td=torch.tensor(ds.t_data.reshape(-1),dtype=torch.long).reshape(-1,SEQ)
        vd=torch.tensor(ds.v_data.reshape(-1),dtype=torch.long).reshape(-1,SEQ)
        dl=DataLoader(TensorDataset(td[:,:-1],td[:,1:]),batch_size=BATCH,shuffle=True)
        vx,vy=vd[:,:-1],vd[:,1:]

        print(f"\n{'='*35} SEED {seed} {'='*35}"); sys.stdout.flush()
        rs={}

        for mode in ['none','sn_drop','sn_rise','random','early','late']:
            torch.manual_seed(seed)
            m=DynamicModel().to(DEVICE)
            n_p=sum(p.numel() for p in m.parameters())
            m,n_unshared=train_temporal(m,dl,vx,vy,STEPS,CHECK_EVERY,mode)
            p=ppl(m,vx,vy); n_final=sum(p.numel() for p in m.parameters())
            rs[f'{mode}_ppl']=p; rs[f'{mode}_params']=n_final; rs[f'{mode}_unshared']=n_unshared
            del m; torch.cuda.empty_cache()

        results[str(seed)]=rs
        best_mode=min(['none','sn_drop','sn_rise','random','early','late'],key=lambda m:rs[f'{m}_ppl'])
        print(f"  none={rs['none_ppl']:.2f} sn_drop={rs['sn_drop_ppl']:.2f} sn_rise={rs['sn_rise_ppl']:.2f} random={rs['random_ppl']:.2f} early={rs['early_ppl']:.2f} late={rs['late_ppl']:.2f}")
        print(f"  BEST: {best_mode} | Time:{(time.time()-t0)/60:.0f}min"); sys.stdout.flush()

    np_arr=[results[str(s)]['none_ppl'] for s in SEEDS]
    sd_arr=[results[str(s)]['sn_drop_ppl'] for s in SEEDS]
    sr_arr=[results[str(s)]['sn_rise_ppl'] for s in SEEDS]
    rd_arr=[results[str(s)]['random_ppl'] for s in SEEDS]
    ea_arr=[results[str(s)]['early_ppl'] for s in SEEDS]
    la_arr=[results[str(s)]['late_ppl'] for s in SEEDS]

    summary={
        'NONE':f"{np.mean(np_arr):.3f}+/-{np.std(np_arr):.3f}",
        'SN_DROP':f"{np.mean(sd_arr):.3f}+/-{np.std(sd_arr):.3f}",
        'SN_RISE':f"{np.mean(sr_arr):.3f}+/-{np.std(sr_arr):.3f}",
        'RANDOM':f"{np.mean(rd_arr):.3f}+/-{np.std(rd_arr):.3f}",
        'EARLY':f"{np.mean(ea_arr):.3f}+/-{np.std(ea_arr):.3f}",
        'LATE':f"{np.mean(la_arr):.3f}+/-{np.std(la_arr):.3f}",
        'sn_drop_vs_none_p':float(stats.ttest_rel(sd_arr,np_arr).pvalue),
        'sn_drop_vs_random_p':float(stats.ttest_rel(sd_arr,rd_arr).pvalue),
    }
    results['summary']=summary
    with open(f"{RESULT_DIR}/e4_temporal.json",'w') as f: json.dump(results,f,indent=2,default=str)
    print(f"\n{'='*50} TEMPORAL REPAIR {'='*50}")
    print(f"NONE(share all): {summary['NONE']}")
    print(f"SN_DROP:          {summary['SN_DROP']}")
    print(f"SN_RISE:          {summary['SN_RISE']}")
    print(f"RANDOM:           {summary['RANDOM']}")
    print(f"EARLY:            {summary['EARLY']}")
    print(f"LATE:             {summary['LATE']}")
    print(f"SN_DROP vs NONE: p={summary['sn_drop_vs_none_p']:.4f}")

if __name__=='__main__': main()
