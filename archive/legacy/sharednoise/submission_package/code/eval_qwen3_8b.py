import torch, numpy as np, json
from transformers import AutoModelForCausalLM, AutoTokenizer
from scipy import stats

DEVICE='cuda'
MODEL='Qwen/Qwen3-8B'
print(f'Loading {MODEL}...', flush=True)
tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True, local_files_only=True)
if tok.pad_token is None: tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(
    MODEL, dtype=torch.float16, device_map='auto',
    attn_implementation='eager', trust_remote_code=True, local_files_only=True)
model.eval()
cfg = model.config
nl = cfg.num_hidden_layers; nh = cfg.num_attention_heads
n_kv = cfg.num_key_value_heads; nr = nh // n_kv
dm = cfg.hidden_size; hd = dm // nh
print(f'Qwen3-8B: L={nl} d={dm} H={nh} KV={n_kv} GQA={nr}:1', flush=True)

TEXTS = [
    'The history of machine learning dates back to the 1950s when researchers explored whether computers could learn.',
    'Climate change requires coordinated international action to reduce greenhouse gas emissions globally.',
    'Quantum computing leverages quantum mechanics to process information in fundamentally new ways.',
    'The Renaissance was a period of cultural transformation in Italy during the 14th century.',
]

@torch.no_grad()
def sn_gqa_8b(model, tok, texts, sigma=0.05):
    all_head_dd = np.full((nl, nh), np.nan)
    sample_layers = list(range(0, nl, max(1, nl//8)))
    for li in sample_layers:
        try:
            layer = model.model.layers[li]; attn = layer.self_attn
            k_proj = attn.k_proj; v_proj = attn.v_proj; q_proj = attn.q_proj
            orig_k = k_proj.weight.data.clone(); orig_v = v_proj.weight.data.clone()
            clean_outs = []; shared_outs = []; control_outs = []
            for text in texts[:3]:
                batch = tok(text, return_tensors='pt', truncation=True, max_length=64)
                batch = {k:v.to(DEVICE) for k,v in batch.items()}
                B=batch['input_ids'].shape[0]; S=batch['input_ids'].shape[1]
                out = model(**batch, output_hidden_states=True); hs=out.hidden_states[li]
                q=q_proj(hs).view(B,S,nh,hd).transpose(1,2)
                k=k_proj(hs).view(B,S,n_kv,hd).transpose(1,2)
                v=v_proj(hs).view(B,S,n_kv,hd).transpose(1,2)
                if nr>1: k=k.repeat_interleave(nr,dim=1); v=v.repeat_interleave(nr,dim=1)
                a=torch.nn.functional.softmax(q@k.transpose(-2,-1)/hd**0.5,dim=-1)
                clean_outs.append((a@v).mean(dim=2).cpu())
                k_proj.weight.data=orig_k+torch.randn_like(orig_k)*sigma
                v_proj.weight.data=orig_v+torch.randn_like(orig_v)*sigma
                ks=k_proj(hs).view(B,S,n_kv,hd).transpose(1,2)
                vs=v_proj(hs).view(B,S,n_kv,hd).transpose(1,2)
                if nr>1: ks=ks.repeat_interleave(nr,dim=1); vs=vs.repeat_interleave(nr,dim=1)
                as_=torch.nn.functional.softmax(q@ks.transpose(-2,-1)/hd**0.5,dim=-1)
                shared_outs.append((as_@vs).mean(dim=2).cpu())
                k_proj.weight.data=orig_k; v_proj.weight.data=orig_v
                knc=torch.zeros_like(orig_k); vnc=torch.zeros_like(orig_v)
                for kvi in range(n_kv):
                    ks_e=kvi*hd; ke_e=(kvi+1)*hd
                    knc[ks_e:ke_e]=torch.randn(hd,dm,device=DEVICE)*sigma
                    vnc[ks_e:ke_e]=torch.randn(hd,dm,device=DEVICE)*sigma
                k_proj.weight.data=orig_k+knc; v_proj.weight.data=orig_v+vnc
                kc=k_proj(hs).view(B,S,n_kv,hd).transpose(1,2)
                vc=v_proj(hs).view(B,S,n_kv,hd).transpose(1,2)
                if nr>1: kc=kc.repeat_interleave(nr,dim=1); vc=vc.repeat_interleave(nr,dim=1)
                ac=torch.nn.functional.softmax(q@kc.transpose(-2,-1)/hd**0.5,dim=-1)
                control_outs.append((ac@vc).mean(dim=2).cpu())
                k_proj.weight.data=orig_k; v_proj.weight.data=orig_v
            clean=torch.cat(clean_outs,dim=0).to(DEVICE)
            shared=torch.cat(shared_outs,dim=0).to(DEVICE)
            control=torch.cat(control_outs,dim=0).to(DEVICE)
            xn_s=torch.nn.functional.normalize(shared.float(),dim=-1)
            xn_c=torch.nn.functional.normalize(control.float(),dim=-1)
            sim_s=xn_s@xn_s.transpose(-2,-1); sim_c=xn_c@xn_c.transpose(-2,-1)
            eye=torch.eye(nh,device=DEVICE)
            for h in range(nh):
                mask=1.0-eye[h]
                val=float(((sim_c[:,h,:]-sim_s[:,h,:])*mask).sum()/max(mask.sum()*clean.shape[0],1))
                if not np.isnan(val): all_head_dd[li,h]=val
        except Exception as e:
            print(f'  Skip L{li}: {e}', flush=True)
    head_to_kv={h:h//nr for h in range(nh)}
    within=[]; across=[]
    for li in sample_layers:
        for h1 in range(nh):
            for h2 in range(h1+1,nh):
                dd1,dd2=all_head_dd[li,h1],all_head_dd[li,h2]
                if np.isnan(dd1) or np.isnan(dd2): continue
                diff=abs(dd1-dd2)
                if head_to_kv[h1]==head_to_kv[h2]: within.append(diff)
                else: across.append(diff)
    within=np.array(within); across=np.array(across)
    t,p=stats.ttest_ind(within,across)
    from sklearn.metrics import roc_auc_score
    labels=np.concatenate([np.zeros(len(within)),np.ones(len(across))])
    scores=np.concatenate([within,across])
    auc=roc_auc_score(labels,scores)
    return auc,p,within.mean(),across.mean(),all_head_dd

print('Running SN GQA diagnosis on 8B model...', flush=True)
auc,p,w_mean,a_mean,head_dd = sn_gqa_8b(model, tok, TEXTS)
detected = w_mean < a_mean and p < 0.05
print(f'Qwen3-8B GQA: AUC={auc:.4f} p={p:.2e}', flush=True)
print(f'  within={w_mean:.6f} across={a_mean:.6f}', flush=True)
print(f'  Detected: {detected}', flush=True)

with open('/root/rivermind-data/wikitext/train.txt') as f: wiki=f.read()
test_texts=[wiki[i:i+500] for i in range(8000000,8500000,500) if len(wiki[i:i+500].strip())>100][:20]
@torch.no_grad()
def quick_ppl(model,tok,texts):
    model.eval(); tl=0.0; tt=0
    for text in texts:
        batch=tok(text,return_tensors='pt',truncation=True,max_length=256)
        batch={k:v.to(DEVICE) for k,v in batch.items()}
        out=model(**batch,labels=batch['input_ids'])
        tl+=out.loss.item()*batch['input_ids'].numel()
        tt+=batch['input_ids'].numel()
    return float(np.exp(tl/max(tt,1)))
ppl=quick_ppl(model,tok,test_texts)
print(f'WikiText-2 PPL: {ppl:.2f}', flush=True)

result={'model':'Qwen3-8B','year':2025,'nl':nl,'nh':nh,'n_kv':n_kv,'gqa_ratio':nr,
    'ppl':ppl,'auc':float(auc),'p':float(p),
    'within_mean':float(w_mean),'across_mean':float(a_mean),'detected':bool(detected)}
with open('/root/results/eval_qwen3_8b.json','w') as f: json.dump(result,f,indent=2)
print('Saved', flush=True)
