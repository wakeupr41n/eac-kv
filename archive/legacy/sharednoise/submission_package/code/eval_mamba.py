"""Mamba-370M cross-architecture evaluation."""
import torch, numpy as np, json
from transformers import AutoModelForCausalLM, AutoTokenizer
from scipy import stats

DEVICE = 'cuda'
MODEL_ID = 'state-spaces/mamba-370m'
print(f'Loading {MODEL_ID}...', flush=True)
tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
if tok.pad_token is None: tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, dtype=torch.float16, device_map='auto',
    trust_remote_code=True, local_files_only=True)
model.eval()
cfg = model.config
print(f'Mamba-370M: d={cfg.d_model} L={cfg.n_layer}', flush=True)

# WikiText-2 PPL
with open('/root/rivermind-data/wikitext/train.txt') as f: wiki = f.read()
test_texts = [wiki[i:i+500] for i in range(8000000, 8500000, 500) if len(wiki[i:i+500].strip()) > 100][:30]

@torch.no_grad()
def compute_ppl(model, tok, texts):
    model.eval(); total_loss=0.0; total_tokens=0
    for text in texts:
        batch = tok(text, return_tensors='pt', truncation=True, max_length=256)
        batch = {k:v.to(DEVICE) for k,v in batch.items()}
        out = model(**batch, labels=batch['input_ids'])
        total_loss += out.loss.item()*batch['input_ids'].numel()
        total_tokens += batch['input_ids'].numel()
    return float(np.exp(total_loss/max(total_tokens,1)))

ppl = compute_ppl(model, tok, test_texts)
print(f'Mamba-370M WikiText-2 PPL: {ppl:.2f}', flush=True)

# SN on Mamba: Mamba doesn't have attention heads, so we test layer-level coupling
# Instead of GQA detection, test if adjacent layers show coupling (SSM layers)
TEXTS = [
    'The history of machine learning dates back to the 1950s.',
    'Climate change requires coordinated international action.',
    'Quantum computing leverages quantum mechanics in new ways.',
]

@torch.no_grad()
def sn_mamba_layers(model, tok, texts, sigma=0.05):
    nl = cfg.n_layer; dm = cfg.d_model
    all_hs_clean = []; all_hs_shared = []; all_hs_control = []
    for text in texts[:3]:
        batch = tok(text, return_tensors='pt', truncation=True, max_length=64)
        batch = {k:v.to(DEVICE) for k,v in batch.items()}
        out = model(**batch, output_hidden_states=True)
        hs = out.hidden_states[1:]  # skip embedding
        lv = torch.stack([h.mean(dim=1).squeeze(0) for h in hs])
        all_hs_clean.append(lv.cpu())
    
    lst = torch.stack(all_hs_clean, dim=0).to(DEVICE).float()
    N, nl_a, d = lst.shape
    
    # Representation-level SN (parameter-level not possible for Mamba SSM easily)
    sn_l = torch.randn(1, d, device=DEVICE).repeat(nl_a, 1) * sigma
    cn_l = torch.randn(nl_a, d, device=DEVICE) * sigma
    
    xn_b = torch.nn.functional.normalize(lst, dim=-1)
    xn_s = torch.nn.functional.normalize(lst + sn_l.unsqueeze(0), dim=-1)
    xn_c = torch.nn.functional.normalize(lst + cn_l.unsqueeze(0), dim=-1)
    
    adj_sn = np.zeros(nl_a-1); adj_cka = np.zeros(nl_a-1)
    for l in range(nl_a-1):
        cos_b = float(torch.nn.functional.cosine_similarity(xn_b[:,l,:], xn_b[:,l+1,:], dim=-1).mean().cpu())
        cos_s = float(torch.nn.functional.cosine_similarity(xn_s[:,l,:], xn_s[:,l+1,:], dim=-1).mean().cpu())
        cos_c = float(torch.nn.functional.cosine_similarity(xn_c[:,l,:], xn_c[:,l+1,:], dim=-1).mean().cpu())
        adj_sn[l] = cos_c - cos_s
        adj_cka[l] = cos_b
    
    # Layer-level CKA
    cka_vals = []
    for l1 in range(nl_a):
        for l2 in range(l1+1, nl_a):
            X=lst[:,l1,:]-lst[:,l1,:].mean(0,keepdim=True)
            Y=lst[:,l2,:]-lst[:,l2,:].mean(0,keepdim=True)
            K=X@X.T; L=Y@Y.T; n=K.shape[0]
            H=torch.eye(n,device=DEVICE)-1.0/n
            Kc=H@K@H; Lc=H@L@H
            cka_vals.append(float(torch.trace(Kc@Lc)/max((torch.trace(Kc@Kc)*torch.trace(Lc@Lc)).sqrt(),1e-12)))
    
    return adj_sn, adj_cka, float(np.mean(cka_vals))

adj_sn, adj_cka, l_cka = sn_mamba_layers(model, tok, TEXTS)
print(f'Mamba adj-SN:  {[f"{x:+.4f}" for x in adj_sn]}')
print(f'Mamba adj-CKA: {[f"{x:.4f}" for x in adj_cka]}')
print(f'Mamba layer CKA: {l_cka:.4f}')
print(f'Mamba SN std: {np.std(adj_sn):.4f}')
print(f'Mamba CKA std: {np.std(adj_cka):.4f}')

# Compare: transformer ng=3 had SN drop=0.002 at boundaries
# Mamba has no explicit weight sharing, so should show uniform d_diff
sn_uniform = np.std(adj_sn) < 0.001  # Uniform = no structure detected

result = {
    'model': 'Mamba-370M', 'ppl': ppl,
    'adj_sn': [float(x) for x in adj_sn],
    'adj_cka': [float(x) for x in adj_cka],
    'layer_cka': l_cka,
    'sn_std': float(np.std(adj_sn)),
    'cka_std': float(np.std(adj_cka)),
    'sn_uniform': bool(sn_uniform),
    'interpretation': 'No weight sharing structure detected (uniform d_diff)' if sn_uniform
                      else 'Unexpected structure detected',
}
with open('/root/results/eval_mamba.json', 'w') as f:
    json.dump(result, f, indent=2)
print(f'Saved to /root/results/eval_mamba.json')
