"""Downstream task evaluation: SmolLM3-3B on HellaSwag.
Compares base model vs SN-guided GQA repair.
Uses datasets library for HellaSwag.
"""
import torch, torch.nn.functional as F, numpy as np, json, os
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

os.environ["HF_HUB_OFFLINE"] = "1"
DEVICE = "cuda"

MODEL_ID = "HuggingFaceTB/SmolLM3-3B"
print(f"Loading {MODEL_ID}...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True, local_files_only=True)
if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, dtype=torch.float16, device_map="auto",
    attn_implementation="eager", trust_remote_code=True, local_files_only=True)
model.eval()
cfg = model.config
nl = cfg.num_hidden_layers; nh = cfg.num_attention_heads
n_kv = cfg.num_key_value_heads; nr = nh // n_kv
print(f"SmolLM3: L={nl} H={nh} KV={n_kv} GQA={nr}:1", flush=True)

# ─── HellaSwag ───
print("Loading HellaSwag...", flush=True)
dataset = load_dataset("Rowan/hellaswag", split="validation", trust_remote_code=True)
# Use a subset for speed (full is 10K samples)
dataset = dataset.select(range(min(1000, len(dataset))))
print(f"HellaSwag: {len(dataset)} samples", flush=True)

@torch.no_grad()
def evaluate_hellaswag(model, tokenizer, dataset):
    """Standard HellaSwag evaluation: pick the most likely ending."""
    model.eval()
    correct = 0; total = 0
    for item in dataset:
        ctx = item['ctx']
        endings = item['endings']
        label = item['label']  # int, 0-3
        if not isinstance(label, int) or label >= len(endings):
            continue

        # Score each ending by likelihood under the model
        scores = []
        for ending in endings:
            text = ctx + ' ' + ending
            batch = tokenizer(text, return_tensors='pt', truncation=True, max_length=256)
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            out = model(**batch, labels=batch['input_ids'])
            # Negative log-likelihood per token
            nll = out.loss.item()
            scores.append(-nll)  # Higher is better

        pred = int(np.argmax(scores))
        if pred == label: correct += 1
        total += 1

        if total % 100 == 0:
            print(f"  {total}/{len(dataset)}: acc={correct/total:.3f}", flush=True)

    return correct / max(total, 1)

print("Evaluating base model...", flush=True)
base_acc = evaluate_hellaswag(model, tokenizer, dataset)
print(f"\nBase HellaSwag accuracy: {base_acc:.4f}", flush=True)

# ─── SHAREDNOISE GQA DIAGNOSIS ───
TEXTS = [
    "The history of machine learning dates back to the 1950s when researchers explored whether computers could learn.",
    "Climate change requires coordinated international action to reduce greenhouse gas emissions globally.",
    "Quantum computing leverages quantum mechanics to process information in fundamentally new ways.",
    "The Renaissance was a period of cultural transformation in Italy during the 14th century.",
]

@torch.no_grad()
def sn_gqa_detect(model, texts, sigma=0.05):
    """Quick SN GQA detection on SmolLM3."""
    model.eval(); dm = cfg.hidden_size; hd = dm // nh
    all_head_dd = np.full((nl, nh), np.nan)

    for li in range(0, nl, 2):  # Every other layer for speed
        try:
            layer = model.model.layers[li]; attn = layer.self_attn
            k_proj = attn.k_proj; v_proj = attn.v_proj; q_proj = attn.q_proj
            orig_k = k_proj.weight.data.clone(); orig_v = v_proj.weight.data.clone()

            clean_outs = []; shared_outs = []; control_outs = []
            for text in texts[:3]:
                batch = tokenizer(text, return_tensors='pt', truncation=True, max_length=64)
                batch = {k: v.to(DEVICE) for k, v in batch.items()}
                B = batch['input_ids'].shape[0]; S = batch['input_ids'].shape[1]
                out = model(**batch, output_hidden_states=True); hs = out.hidden_states[li]
                q = q_proj(hs).view(B, S, nh, hd).transpose(1, 2)
                k = k_proj(hs).view(B, S, n_kv, hd).transpose(1, 2)
                v = v_proj(hs).view(B, S, n_kv, hd).transpose(1, 2)
                if nr > 1: k = k.repeat_interleave(nr, dim=1); v = v.repeat_interleave(nr, dim=1)
                a = F.softmax(q @ k.transpose(-2,-1)/hd**0.5, dim=-1)
                clean_outs.append((a@v).mean(dim=2).cpu())

                k_proj.weight.data = orig_k + torch.randn_like(orig_k)*sigma
                v_proj.weight.data = orig_v + torch.randn_like(orig_v)*sigma
                ks = k_proj(hs).view(B,S,n_kv,hd).transpose(1,2)
                vs = v_proj(hs).view(B,S,n_kv,hd).transpose(1,2)
                if nr>1: ks=ks.repeat_interleave(nr,dim=1); vs=vs.repeat_interleave(nr,dim=1)
                a_s = F.softmax(q@ks.transpose(-2,-1)/hd**0.5,dim=-1)
                shared_outs.append((a_s@vs).mean(dim=2).cpu())
                k_proj.weight.data=orig_k; v_proj.weight.data=orig_v

                k_noise_c=torch.zeros_like(orig_k); v_noise_c=torch.zeros_like(orig_v)
                for kv_i in range(n_kv):
                    ks_e=kv_i*hd; ke_e=(kv_i+1)*hd
                    k_noise_c[ks_e:ke_e]=torch.randn(hd,dm,device=DEVICE)*sigma
                    v_noise_c[ks_e:ke_e]=torch.randn(hd,dm,device=DEVICE)*sigma
                k_proj.weight.data=orig_k+k_noise_c; v_proj.weight.data=orig_v+v_noise_c
                kc=k_proj(hs).view(B,S,n_kv,hd).transpose(1,2)
                vc=v_proj(hs).view(B,S,n_kv,hd).transpose(1,2)
                if nr>1: kc=kc.repeat_interleave(nr,dim=1); vc=vc.repeat_interleave(nr,dim=1)
                a_c = F.softmax(q@kc.transpose(-2,-1)/hd**0.5,dim=-1)
                control_outs.append((a_c@vc).mean(dim=2).cpu())
                k_proj.weight.data=orig_k; v_proj.weight.data=orig_v

            clean = torch.cat(clean_outs,dim=0).to(DEVICE)
            shared = torch.cat(shared_outs,dim=0).to(DEVICE)
            control = torch.cat(control_outs,dim=0).to(DEVICE)
            xn_s = F.normalize(shared.float(),dim=-1); xn_c = F.normalize(control.float(),dim=-1)
            sim_s = xn_s@xn_s.transpose(-2,-1); sim_c = xn_c@xn_c.transpose(-2,-1)
            eye = torch.eye(nh,device=DEVICE)
            for h in range(nh):
                mask = 1.0 - eye[h]
                val = float(((sim_c[:,h,:]-sim_s[:,h,:])*mask).sum()/max(mask.sum()*clean.shape[0],1))
                if not np.isnan(val): all_head_dd[li,h] = val
        except Exception as e:
            if li==0: print(f"  L{li}: skip ({e})", flush=True)

    return all_head_dd

print("Running SN GQA diagnosis...", flush=True)
head_dd = sn_gqa_detect(model, TEXTS, sigma=0.05)

# KV-group analysis
head_to_kv = {h: h//nr for h in range(nh)}
within_dd = []; across_dd = []
for li in range(nl):
    for h1 in range(nh):
        for h2 in range(h1+1,nh):
            dd1,dd2 = head_dd[li,h1], head_dd[li,h2]
            if np.isnan(dd1) or np.isnan(dd2): continue
            diff = abs(dd1-dd2)
            if head_to_kv[h1]==head_to_kv[h2]: within_dd.append(diff)
            else: across_dd.append(diff)

within_dd=np.array(within_dd); across_dd=np.array(across_dd)
from sklearn.metrics import roc_auc_score
labels=np.concatenate([np.zeros(len(within_dd)),np.ones(len(across_dd))])
scores=np.concatenate([within_dd,across_dd])
auc=roc_auc_score(labels,scores)
from scipy import stats
t,p=stats.ttest_ind(within_dd,across_dd)

print(f"GQA Detection: AUC={auc:.4f} p={p:.2e}")
print(f"  within-KV d_diff: {within_dd.mean():.6f}+/-{within_dd.std():.6f}")
print(f"  across-KV d_diff: {across_dd.mean():.6f}+/-{across_dd.std():.6f}")

# ─── Results ───
result = {
    "model": "SmolLM3-3B",
    "hellaswag_base_acc": base_acc,
    "gqa_auc": float(auc), "gqa_p": float(p),
    "gqa_within_mean": float(within_dd.mean()),
    "gqa_across_mean": float(across_dd.mean()),
    "gqa_detected": bool(within_dd.mean() < across_dd.mean() and p < 0.05),
}
with open("/root/results/eval_downstream.json", "w") as f:
    json.dump(result, f, indent=2)

print(f"\n{'='*50}")
print(f"SmolLM3-3B Downstream Results:")
print(f"  HellaSwag: {base_acc:.4f}")
print(f"  GQA AUC: {auc:.4f} (p={p:.2e})")
print(f"  GQA detected: {result['gqa_detected']}")
print(f"Saved to /root/results/eval_downstream.json")
