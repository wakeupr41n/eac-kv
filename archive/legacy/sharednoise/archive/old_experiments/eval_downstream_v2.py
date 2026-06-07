"""Downstream v2: Fixed HellaSwag + Qwen3-1.7B GQA eval.
Standard HellaSwag: compute PPL of each ending conditioned on context.
"""
import torch, torch.nn.functional as F, numpy as np, json, os
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

DEVICE = "cuda"

# ─── HellaSwag on SmolLM3-3B ───
MODEL_ID = "HuggingFaceTB/SmolLM3-3B"
print(f"Loading {MODEL_ID}...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True, local_files_only=True)
if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, dtype=torch.float16, device_map="auto",
    attn_implementation="eager", trust_remote_code=True, local_files_only=True)
model.eval()

dataset = load_dataset("Rowan/hellaswag", split="validation", trust_remote_code=True)
N_EVAL = 500
dataset = dataset.select(range(N_EVAL))
print(f"HellaSwag: {len(dataset)} samples", flush=True)

@torch.no_grad()
def hellaswag_eval(model, tokenizer, dataset):
    """Standard HellaSwag: pick ending with lowest PPL.
    Important: compute loss on ENDING tokens only (not context).
    """
    model.eval(); correct = 0; total = 0
    for item in dataset:
        ctx = item['ctx']
        endings = item['endings']
        label = int(item['label'])
        if label >= len(endings): continue

        # Tokenize context
        ctx_tokens = tokenizer.encode(ctx, add_special_tokens=False)

        best_ppl = float('inf'); best_idx = -1
        for i, ending in enumerate(endings):
            # Full text
            text = ctx + ' ' + ending
            full_tokens = tokenizer.encode(text, add_special_tokens=False)
            # Loss on ending only: use labels=-100 for context tokens
            input_ids = torch.tensor([full_tokens], device=DEVICE)
            labels = input_ids.clone()
            labels[0, :len(ctx_tokens)] = -100  # Mask context

            out = model(input_ids, labels=labels)
            nll = out.loss.item()
            # PPL on ending tokens only
            n_ending = max(len(full_tokens) - len(ctx_tokens), 1)
            ppl = np.exp(nll * (len(full_tokens) - len(ctx_tokens)) / n_ending)
            if ppl < best_ppl:
                best_ppl = ppl; best_idx = i

        if best_idx == label: correct += 1
        total += 1
        if total % 100 == 0:
            print(f"  {total}/{len(dataset)}: acc={correct/total:.3f}", flush=True)

    return correct / max(total, 1)

print("Evaluating SmolLM3-3B on HellaSwag...", flush=True)
hs_acc = hellaswag_eval(model, tokenizer, dataset)
print(f"HellaSwag accuracy: {hs_acc:.4f}", flush=True)
del model; torch.cuda.empty_cache()

# ─── Qwen3-1.7B GQA Detection ───
MODEL2 = "Qwen/Qwen3-1.7B"
print(f"\nLoading {MODEL2}...", flush=True)
tok2 = AutoTokenizer.from_pretrained(MODEL2, trust_remote_code=True, local_files_only=True)
if tok2.pad_token is None: tok2.pad_token = tok2.eos_token
model2 = AutoModelForCausalLM.from_pretrained(
    MODEL2, dtype=torch.float16, device_map="auto",
    attn_implementation="eager", trust_remote_code=True, local_files_only=True)
model2.eval()
cfg2 = model2.config
nl2 = cfg2.num_hidden_layers; nh2 = cfg2.num_attention_heads
n_kv2 = cfg2.num_key_value_heads; nr2 = nh2 // n_kv2
dm2 = cfg2.hidden_size; hd2 = dm2 // nh2
print(f"Qwen3-1.7B: L={nl2} d={dm2} H={nh2} KV={n_kv2} GQA={nr2}:1", flush=True)

# WikiText-2 PPL
with open("/root/rivermind-data/wikitext/train.txt") as f: wiki = f.read()
test_texts = [wiki[i:i+500] for i in range(8000000, 8500000, 500) if len(wiki[i:i+500].strip()) > 100][:30]

@torch.no_grad()
def quick_ppl(model, tok, texts):
    model.eval(); total_loss = 0.0; total_tokens = 0
    for text in texts:
        batch = tok(text, return_tensors='pt', truncation=True, max_length=256)
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        out = model(**batch, labels=batch['input_ids'])
        total_loss += out.loss.item() * batch['input_ids'].numel()
        total_tokens += batch['input_ids'].numel()
    return float(np.exp(total_loss / max(total_tokens, 1)))

qwen_ppl = quick_ppl(model2, tok2, test_texts)
print(f"Qwen3-1.7B WikiText-2 PPL: {qwen_ppl:.2f}", flush=True)

# SN GQA Detection
TEXTS = [
    "The history of machine learning dates back to the 1950s when researchers explored whether computers could learn.",
    "Climate change requires coordinated international action to reduce greenhouse gas emissions globally.",
    "Quantum computing leverages quantum mechanics to process information in fundamentally new ways.",
    "The Renaissance was a period of cultural transformation in Italy during the 14th century.",
]

@torch.no_grad()
def sn_gqa_eval(model, tok, nl, nh, n_kv, nr, dm, texts, sigma=0.05):
    hd = dm // nh; all_head_dd = np.full((nl, nh), np.nan)
    for li in range(0, nl, max(1, nl//8)):
        try:
            layer = model.model.layers[li]; attn = layer.self_attn
            k_proj = attn.k_proj; v_proj = attn.v_proj; q_proj = attn.q_proj
            orig_k = k_proj.weight.data.clone(); orig_v = v_proj.weight.data.clone()
            clean_outs = []; shared_outs = []; control_outs = []
            for text in texts[:3]:
                batch = tok(text, return_tensors='pt', truncation=True, max_length=64)
                batch = {k: v.to(DEVICE) for k, v in batch.items()}
                B = batch['input_ids'].shape[0]; S = batch['input_ids'].shape[1]
                out = model(**batch, output_hidden_states=True); hs = out.hidden_states[li]
                q = q_proj(hs).view(B,S,nh,hd).transpose(1,2)
                k = k_proj(hs).view(B,S,n_kv,hd).transpose(1,2)
                v = v_proj(hs).view(B,S,n_kv,hd).transpose(1,2)
                if nr>1: k=k.repeat_interleave(nr,dim=1); v=v.repeat_interleave(nr,dim=1)
                a=F.softmax(q@k.transpose(-2,-1)/hd**0.5,dim=-1)
                clean_outs.append((a@v).mean(dim=2).cpu())
                k_proj.weight.data=orig_k+torch.randn_like(orig_k)*sigma
                v_proj.weight.data=orig_v+torch.randn_like(orig_v)*sigma
                ks=k_proj(hs).view(B,S,n_kv,hd).transpose(1,2)
                vs=v_proj(hs).view(B,S,n_kv,hd).transpose(1,2)
                if nr>1: ks=ks.repeat_interleave(nr,dim=1); vs=vs.repeat_interleave(nr,dim=1)
                as_=F.softmax(q@ks.transpose(-2,-1)/hd**0.5,dim=-1)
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
                ac=F.softmax(q@kc.transpose(-2,-1)/hd**0.5,dim=-1)
                control_outs.append((ac@vc).mean(dim=2).cpu())
                k_proj.weight.data=orig_k; v_proj.weight.data=orig_v
            clean=torch.cat(clean_outs,dim=0).to(DEVICE)
            shared=torch.cat(shared_outs,dim=0).to(DEVICE)
            control=torch.cat(control_outs,dim=0).to(DEVICE)
            xn_s=F.normalize(shared.float(),dim=-1); xn_c=F.normalize(control.float(),dim=-1)
            sim_s=xn_s@xn_s.transpose(-2,-1); sim_c=xn_c@xn_c.transpose(-2,-1)
            eye=torch.eye(nh,device=DEVICE)
            for h in range(nh):
                mask=1.0-eye[h]
                val=float(((sim_c[:,h,:]-sim_s[:,h,:])*mask).sum()/max(mask.sum()*clean.shape[0],1))
                if not np.isnan(val): all_head_dd[li,h]=val
        except Exception as e:
            if li==0: print(f"  Skip L{li}: {e}", flush=True)

    head_to_kv={h:h//nr for h in range(nh)}
    within=[]; across=[]
    for li in range(nl):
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
    return auc,p,within.mean(),across.mean()

from scipy import stats
auc_q,p_q,w_q,a_q = sn_gqa_eval(model2, tok2, nl2, nh2, n_kv2, nr2, dm2, TEXTS)
print(f"Qwen3-1.7B GQA: AUC={auc_q:.4f} p={p_q:.2e}")
print(f"  within={w_q:.6f} across={a_q:.6f}")
detected_q = w_q < a_q and p_q < 0.05
print(f"  GQA detected: {detected_q}")

# ─── Results ───
result = {
    "smollm3_hellaswag": hs_acc,
    "qwen3_1.7b": {
        "ppl": qwen_ppl,
        "nl": nl2, "nh": nh2, "n_kv": n_kv2, "gqa_ratio": nr2,
        "auc": float(auc_q), "p": float(p_q),
        "within_mean": float(w_q), "across_mean": float(a_q),
        "detected": detected_q,
    }
}
with open("/root/results/eval_downstream_v2.json", "w") as f:
    json.dump(result, f, indent=2)
print(f"\nSaved to /root/results/eval_downstream_v2.json")
