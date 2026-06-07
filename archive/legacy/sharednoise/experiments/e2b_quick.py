"""E2b Quick: SN evaluation on cached decoder models."""
import os, json
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import torch, torch.nn.functional as F, numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = torch.device("cuda")
TEXTS = ["The capital of France is Paris. The capital of Germany is Berlin.",
         "Machine learning requires large amounts of data to train effectively.",
         "The transformer architecture uses self-attention for sequence processing."]
MODELS = [
    ("openai-community/gpt2", "MHA"),
    ("EleutherAI/pythia-160m", "MHA"),
    ("Qwen/Qwen2.5-0.5B", "GQA"),
    ("Qwen/Qwen3-1.7B", "GQA"),
    ("HuggingFaceTB/SmolLM3-3B", "GQA"),
    ("Qwen/Qwen3-8B", "GQA"),
]

results = {}
for model_id, arch in MODELS:
    name = model_id.split("/")[-1]
    print(f"=== {name} ({arch}) ===")
    try:
        tok = AutoTokenizer.from_pretrained(model_id)
        if tok.pad_token is None: tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.float16, output_hidden_states=True).to(DEVICE)
        model.eval()
        cfg = model.config
        nl = cfg.num_hidden_layers
        nh = cfg.num_attention_heads
        n_kv = getattr(cfg, 'num_key_value_heads', nh)
        ratio = nh // n_kv if n_kv else 1

        tokens = tok(TEXTS, return_tensors='pt', padding=True, truncation=True, max_length=64)
        ids = tokens['input_ids'].to(DEVICE)
        mask = tokens['attention_mask'].to(DEVICE)

        # Clean forward + CKA
        with torch.no_grad():
            out = model(ids, attention_mask=mask, output_hidden_states=True)
            hs = []
            for h in out.hidden_states:
                hp = (h.float() * mask.unsqueeze(-1)).sum(1) / (mask.sum(1, keepdim=True) + 1e-8)
                hs.append(hp)
        reps = torch.stack(hs[1:], dim=1)
        reps_n = F.normalize(reps, dim=-1)
        cka = (reps_n @ reps_n.transpose(1,2)).mean(0).cpu().numpy()
        adj_cka = np.array([cka[i,i+1] for i in range(cka.shape[0]-1)])

        # SN: perturb middle layer
        mid = nl // 2
        # Find k_proj param
        k_name = v_name = None
        for n, p in model.named_parameters():
            if 'k_proj' in n and f'.{mid}.' in n.replace(f'.{mid}.', f'.{mid}.'):
                # Get a k_proj from target layer
                parts = n.split('.')
                for i, pt in enumerate(parts):
                    if pt == str(mid):
                        prefix = '.'.join(parts[:i])
                        k_name = f"{prefix}.{mid}.self_attn.k_proj.weight"
                        v_name = f"{prefix}.{mid}.self_attn.v_proj.weight"
                        break
                if k_name: break

        if not k_name:
            results[name] = {'error': 'no_kv_param', 'nl': nl, 'nh': nh, 'n_kv': n_kv, 'ratio': ratio}
            del model; torch.cuda.empty_cache()
            continue

        params = dict(model.named_parameters())
        k_orig = params[k_name].data.clone()
        v_orig = params[v_name].data.clone()

        with torch.no_grad():
            g = torch.Generator(device=DEVICE).manual_seed(42)
            sigma = 0.05
            params[k_name].data.add_(torch.randn_like(k_orig, generator=g) * sigma)
            params[v_name].data.add_(torch.randn_like(v_orig, generator=g) * sigma)
            out_p = model(ids, attention_mask=mask, output_hidden_states=True)
            params[k_name].data.copy_(k_orig)
            params[v_name].data.copy_(v_orig)

        # Measure effect per layer
        effects = []
        for l in range(len(hs)):
            hc = hs[l]
            hp = (out_p.hidden_states[l].float() * mask.unsqueeze(-1)).sum(1) / (mask.sum(1, keepdim=True) + 1e-8)
            cos = F.cosine_similarity(hc, hp, dim=-1)
            effects.append(float((1 - cos).mean().cpu()))

        adj_sn = np.array([abs(effects[i+1]-effects[i]) for i in range(len(effects)-2)])

        results[name] = {
            'arch': arch, 'nl': nl, 'nh': nh, 'n_kv': n_kv, 'ratio': f"{ratio}:1",
            'adj_cka_mean': float(adj_cka.mean()), 'adj_cka_std': float(adj_cka.std()),
            'adj_sn_mean': float(adj_sn.mean()), 'adj_sn_std': float(adj_sn.std()),
        }
        print(f"  CKA={adj_cka.mean():.4f}+/-{adj_cka.std():.4f} SN={adj_sn.mean():.4f}+/-{adj_sn.std():.4f}")
        del model; torch.cuda.empty_cache()
    except Exception as e:
        results[name] = {'error': str(e)[:200]}
        print(f"  ERROR: {e}")

with open("/root/results/e2b_quick.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved {len(results)} models to /root/results/e2b_quick.json")
for n, r in results.items():
    if 'adj_sn_mean' in r:
        print(f"  {n:25s} {r['arch']:5s} | ratio={r['ratio']:5s} | CKA={r['adj_cka_mean']:.4f} | SN={r['adj_sn_mean']:.4f}")
