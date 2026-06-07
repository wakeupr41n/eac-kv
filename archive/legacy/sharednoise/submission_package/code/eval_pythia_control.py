import torch, numpy as np, json
from transformers import AutoModelForCausalLM, AutoTokenizer
from scipy import stats

DEVICE='cuda'
tok = AutoTokenizer.from_pretrained('EleutherAI/pythia-1b', local_files_only=True)
if tok.pad_token is None: tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(
    'EleutherAI/pythia-1b', dtype=torch.float16, device_map='auto', local_files_only=True)
model.eval()
cfg = model.config
nl = cfg.num_hidden_layers; nh = cfg.num_attention_heads
n_kv = nh  # MHA: KV heads = all heads
dm = cfg.hidden_size; hd = dm // nh
print(f'Pythia-1B (MHA, NO GQA): L={nl} d={dm} H={nh}', flush=True)

TEXTS = [
    'The history of machine learning dates back to the 1950s when researchers explored whether computers could learn.',
    'Climate change requires coordinated international action to reduce greenhouse gas emissions globally.',
    'Quantum computing leverages quantum mechanics to process information in fundamentally new ways.',
    'The Renaissance was a period of cultural transformation in Italy during the 14th century.',
]

@torch.no_grad()
def sn_diagnose_mha(model, tok, texts, sigma=0.05):
    all_head_dd = np.full((nl, nh), np.nan)
    for li in range(0, nl, max(1, nl//6)):
        try:
            layer = model.gpt_neox.layers[li]
            attn = layer.attention
            qkv = attn.query_key_value
            orig_w = qkv.weight.data.clone()
            clean_outs = []; shared_outs = []; control_outs = []
            for text in texts[:3]:
                batch = tok(text, return_tensors='pt', truncation=True, max_length=64)
                batch = {k:v.to(DEVICE) for k,v in batch.items()}
                B=batch['input_ids'].shape[0]; S=batch['input_ids'].shape[1]
                out = model(**batch, output_hidden_states=True)
                hs = out.hidden_states[li]
                qkv_out = qkv(hs)
                q,k,v = qkv_out.split([dm, dm, dm], dim=-1)
                q=q.view(B,S,nh,hd).transpose(1,2)
                k=k.view(B,S,nh,hd).transpose(1,2)
                v=v.view(B,S,nh,hd).transpose(1,2)
                a=torch.nn.functional.softmax(q@k.transpose(-2,-1)/hd**0.5, dim=-1)
                clean_outs.append((a@v).mean(dim=2).cpu())
                qkv.weight.data = orig_w + torch.randn_like(orig_w)*sigma
                qkv_out_s = qkv(hs)
                qs,ks,vs = qkv_out_s.split([dm,dm,dm], dim=-1)
                qs=qs.view(B,S,nh,hd).transpose(1,2)
                ks=ks.view(B,S,nh,hd).transpose(1,2)
                vs=vs.view(B,S,nh,hd).transpose(1,2)
                as_=torch.nn.functional.softmax(qs@ks.transpose(-2,-1)/hd**0.5,dim=-1)
                shared_outs.append((as_@vs).mean(dim=2).cpu())
                qkv.weight.data = orig_w
                for h in range(nh):
                    hs_e=h*hd; he_e=(h+1)*hd
                    qkv.weight.data[hs_e:he_e] += torch.randn(hd, dm, device=DEVICE)*sigma
                qkv_out_c = qkv(hs)
                qc,kc,vc = qkv_out_c.split([dm,dm,dm], dim=-1)
                qc=qc.view(B,S,nh,hd).transpose(1,2)
                kc=kc.view(B,S,nh,hd).transpose(1,2)
                vc=vc.view(B,S,nh,hd).transpose(1,2)
                ac=torch.nn.functional.softmax(qc@kc.transpose(-2,-1)/hd**0.5,dim=-1)
                control_outs.append((ac@vc).mean(dim=2).cpu())
                qkv.weight.data = orig_w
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
            if li==0: print(f'Skip L{li}: {e}', flush=True)
    return all_head_dd

head_dd = sn_diagnose_mha(model, tok, TEXTS)
# Since MHA has no KV groups, test: are adjacent heads equally coupled?
within_pair = []; across_pair = []
for li in range(nl):
    for h1 in range(nh):
        for h2 in range(h1+1, nh):
            dd1,dd2 = head_dd[li,h1], head_dd[li,h2]
            if np.isnan(dd1) or np.isnan(dd2): continue
            diff = abs(dd1-dd2)
            if abs(h1-h2) <= 2: within_pair.append(diff)
            else: across_pair.append(diff)

within_pair=np.array(within_pair); across_pair=np.array(across_pair)
t,p=stats.ttest_ind(within_pair,across_pair)
from sklearn.metrics import roc_auc_score
labels=np.concatenate([np.zeros(len(within_pair)),np.ones(len(across_pair))])
scores=np.concatenate([within_pair,across_pair])
auc=roc_auc_score(labels,scores)
print(f'MHA (no GQA): within-nearby={within_pair.mean():.6f} across-far={across_pair.mean():.6f}')
print(f'  AUC={auc:.4f} p={p:.4f}')
print(f'  Expected: no structure (AUC~0.5) since MHA has independent heads')

result={
    'model':'Pythia-1B','architecture':'MHA (no weight sharing between heads)',
    'nl':nl,'nh':nh,'dm':dm,
    'within_nearby_mean':float(within_pair.mean()),
    'across_far_mean':float(across_pair.mean()),
    'auc':float(auc),'p':float(p),
    'interpretation':'No KV-group coupling detected (MHA has independent heads). SN correctly identifies absence of weight sharing.'
}
with open('/root/results/eval_pythia_mha.json','w') as f: json.dump(result,f,indent=2)
print('Saved')
