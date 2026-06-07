"""E2b+E3a Pipeline: Download models, run multi-model eval + Pythia checkpoints."""
import os, json, sys, time
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_CACHE"] = "/root/rivermind-data/cache"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import torch, torch.nn.functional as F
import numpy as np
from transformers import AutoModelForCausalLM, AutoModel, AutoTokenizer, AutoConfig
from scipy import stats

DEVICE = torch.device("cuda")
RESULT_DIR = "/root/results"
os.makedirs(RESULT_DIR, exist_ok=True)

# ── Step 1: Ensure models are downloaded ──────────────────
MODELS_TO_ENSURE = [
    ("EleutherAI/pythia-160m", True),   # for E3a
    ("google-bert/bert-base-uncased", False),
    ("FacebookAI/roberta-base", False),
    ("albert/albert-base-v2", False),
]

print("=== STEP 1: Ensure models downloaded ===")
for model_id, is_causal in MODELS_TO_ENSURE:
    try:
        name = model_id.split("/")[-1]
        print(f"Loading {name}...")
        AutoTokenizer.from_pretrained(model_id)
        if is_causal:
            m = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16)
        else:
            m = AutoModel.from_pretrained(model_id, torch_dtype=torch.float16)
        n = sum(p.numel() for p in m.parameters()) / 1e6
        print(f"  {name}: {n:.0f}M params OK")
        del m; torch.cuda.empty_cache()
    except Exception as e:
        print(f"  {name} FAILED: {e}")

# ── Step 2: E2b Multi-model evaluation ────────────────────
print("\n=== STEP 2: E2b Multi-Model Evaluation ===")

TEST_TEXTS = [
    "The capital of France is Paris. The capital of Germany is Berlin.",
    "Machine learning models require large amounts of data.",
    "The transformer uses self-attention to process sequential data.",
]

def evaluate_model(model_id, is_gqa=None):
    """Run SN GQA detection on a HuggingFace model."""
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # Auto-detect model type
        config = AutoConfig.from_pretrained(model_id)
        is_causal = hasattr(config, 'is_decoder') and config.is_decoder
        if 'bert' in model_id.lower() or 'roberta' in model_id.lower() or 'albert' in model_id.lower():
            is_causal = False

        if is_causal:
            model = AutoModelForCausalLM.from_pretrained(
                model_id, torch_dtype=torch.float16,
                output_hidden_states=True,
            ).to(DEVICE)
        else:
            model = AutoModel.from_pretrained(
                model_id, torch_dtype=torch.float16,
                output_hidden_states=True,
            ).to(DEVICE)
        model.eval()

        cfg = model.config
        nl = cfg.num_hidden_layers
        nh = cfg.num_attention_heads
        n_kv = getattr(cfg, 'num_key_value_heads', nh)
        gqa_ratio = nh // n_kv if n_kv > 0 else 1

        tokens = tokenizer(TEST_TEXTS, return_tensors='pt', padding=True,
                          truncation=True, max_length=64)
        input_ids = tokens['input_ids'].to(DEVICE)
        attn_mask = tokens['attention_mask'].to(DEVICE)
        B, S = input_ids.shape

        # Simplified SN: perturb all attention output weights, measure KV coupling
        with torch.no_grad():
            outputs = model(input_ids, attention_mask=attn_mask, output_hidden_states=True)
            hs_clean = []
            n_hs = len(outputs.hidden_states)
            for l in range(n_hs):
                h = outputs.hidden_states[l]
                h_pool = (h * attn_mask.unsqueeze(-1)).sum(dim=1) / (attn_mask.sum(dim=1, keepdim=True) + 1e-8)
                hs_clean.append(h_pool)

        # CKA
        reps = torch.stack(hs_clean[1:], dim=1)
        reps_n = F.normalize(reps.float(), dim=-1)
        cka_mat = (reps_n @ reps_n.transpose(1, 2)).mean(0).cpu().numpy()
        nl_cka = cka_mat.shape[0]
        adj_cka = np.array([cka_mat[i, i+1] for i in range(nl_cka - 1)])
        adj_cka_mean = float(adj_cka.mean())

        # Quick SN: perturb a middle layer, measure effect
        # For GQA detection, perturb K/V projection
        # Auto-detect layer prefix from k_proj parameter
        mid = nl // 2
        layer_prefix = None
        for name, _ in model.named_parameters():
            if 'k_proj' in name or ('self_attn' in name and 'k_' in name.split('.')[-1]):
                # Extract prefix: everything before the layer number
                # e.g., 'model.layers.0.self_attn.k_proj.weight' -> 'model.layers.'
                parts = name.split('.')
                for i, p in enumerate(parts):
                    if p.isdigit():
                        layer_prefix = '.'.join(parts[:i+1]) + '.'
                        break
                if layer_prefix:
                    break

        if not layer_prefix:
            del model; torch.cuda.empty_cache()
            return {'model': model_id, 'error': 'no_layer_prefix'}

        # Perturb KV weights at middle layer
        # layer_prefix is like 'model.layers.0.' — replace layer number
        prefix_parts = layer_prefix.split('.')
        # Find the digit part and replace with mid
        new_parts = []
        for p in prefix_parts:
            if p.isdigit():
                new_parts.append(str(mid))
            else:
                new_parts.append(p)
        mid_prefix = '.'.join(new_parts) + ('.' if new_parts else '')
        if not mid_prefix.endswith('.'):
            mid_prefix += '.'

        k_name = f"{mid_prefix}self_attn.k_proj.weight"
        v_name = f"{mid_prefix}self_attn.v_proj.weight"

        # Try alternative patterns if not found
        if k_name not in dict(model.named_parameters()):
            k_name = f"{mid_prefix}self_attn.k_proj.weight".replace('self_attn.', 'attn.')
            v_name = k_name.replace('k_proj', 'v_proj')

        with torch.no_grad():
            k_param = dict(model.named_parameters()).get(k_name)
            v_param = dict(model.named_parameters()).get(v_name)

            if k_param is None or v_param is None:
                del model; torch.cuda.empty_cache()
                return {'model': model_id, 'error': 'no_kv_params'}

            k_orig = k_param.data.clone()
            v_orig = v_param.data.clone()
            sigma = 0.05

            # Perturb
            g = torch.Generator(device=DEVICE).manual_seed(42)
            k_param.data.add_(torch.randn_like(k_orig, generator=g) * sigma)
            v_param.data.add_(torch.randn_like(v_orig, generator=g) * sigma)

            outputs_p = model(input_ids, attention_mask=attn_mask, output_hidden_states=True)
            hs_pert = []
            n_hs_p = len(outputs_p.hidden_states)
            for l in range(n_hs_p):
                h = outputs_p.hidden_states[l]
                h_pool = (h * attn_mask.unsqueeze(-1)).sum(dim=1) / (attn_mask.sum(dim=1, keepdim=True) + 1e-8)
                hs_pert.append(h_pool)

            k_param.data.copy_(k_orig)
            v_param.data.copy_(v_orig)

        # Measure cosine distance change at each layer
        effects = []
        n_compare = min(n_hs, n_hs_p) - 1  # skip embedding
        for l in range(n_compare):
            cos_sim = F.cosine_similarity(hs_clean[l+1], hs_pert[l+1], dim=-1)
            effects.append(float((1 - cos_sim).mean().cpu()))

        del model; torch.cuda.empty_cache()

        # Determine predicted GQA: if effects are higher at layers sharing KV heads
        # For now, use adjacent-SN as proxy
        adj_sn = np.array([abs(effects[i] - effects[i+1]) for i in range(nl-1)])

        return {
            'model': model_id.split('/')[-1],
            'model_id': model_id,
            'nl': nl, 'nh': nh, 'n_kv': n_kv, 'gqa_ratio': gqa_ratio,
            'adj_cka_mean': adj_cka_mean,
            'adj_sn_mean': float(adj_sn.mean()),
            'adj_sn_std': float(adj_sn.std()),
            'per_layer_effect': effects,
        }
    except Exception as e:
        return {'model': model_id, 'error': str(e)[:200]}

# Models to evaluate
eval_models = [
    ("Qwen/Qwen2.5-0.5B", True),
    ("Qwen/Qwen3-1.7B", True),
    ("HuggingFaceTB/SmolLM3-3B", True),
    ("Qwen/Qwen3-8B", True),
    ("openai-community/gpt2", False),
    ("EleutherAI/pythia-160m", False),
    ("google-bert/bert-base-uncased", False),
    ("FacebookAI/roberta-base", False),
    ("albert/albert-base-v2", False),
]

e2b_results = {}
for model_id, is_gqa in eval_models:
    name = model_id.split('/')[-1]
    print(f"  Evaluating {name}...")
    r = evaluate_model(model_id)
    e2b_results[name] = r
    if 'adj_sn_mean' in r:
        print(f"    adj_sn={r['adj_sn_mean']:.4f}, adj_cka={r.get('adj_cka_mean',0):.4f}")
    else:
        print(f"    ERROR: {r.get('error','unknown')}")

with open(f"{RESULT_DIR}/e2b_multi_model_v2.json", 'w') as f:
    json.dump(e2b_results, f, indent=2)
print(f"E2b saved: {len(e2b_results)} models")

# ── Step 3: E3a Pythia Checkpoints ─────────────────────────
print("\n=== STEP 3: E3a Pythia Checkpoints ===")

PYTHIA_STEPS = [1000, 2000, 4000, 8000, 16000, 33000, 66000, 143000]
e3a_results = {'model': 'EleutherAI/pythia-160m', 'checkpoints': {}}

for step in PYTHIA_STEPS:
    revision = f"step{step}"
    print(f"  Step {step}...")
    try:
        model = AutoModelForCausalLM.from_pretrained(
            "EleutherAI/pythia-160m", revision=revision,
            torch_dtype=torch.float16, output_hidden_states=True,
        ).to(DEVICE)
        model.eval()
        tokenizer = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m")
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        tokens = tokenizer(TEST_TEXTS, return_tensors='pt', padding=True,
                          truncation=True, max_length=64)
        input_ids = tokens['input_ids'].to(DEVICE)
        attn_mask = tokens['attention_mask'].to(DEVICE)
        nl = model.config.num_hidden_layers

        with torch.no_grad():
            outputs = model(input_ids, attention_mask=attn_mask, output_hidden_states=True)
            n_hs = len(outputs.hidden_states)
            hs = []
            for l in range(n_hs):
                h = outputs.hidden_states[l]
                h_p = (h * attn_mask.unsqueeze(-1)).sum(dim=1) / (attn_mask.sum(dim=1, keepdim=True) + 1e-8)
                hs.append(h_p)

        reps = torch.stack(hs[1:], dim=1)  # skip embedding
        reps_n = F.normalize(reps.float(), dim=-1)
        cka_mat = (reps_n @ reps_n.transpose(1, 2)).mean(0).cpu().numpy()
        nl_actual = cka_mat.shape[0]
        adj_cka = [float(cka_mat[i, i+1]) for i in range(nl_actual - 1)]

        e3a_results['checkpoints'][str(step)] = {
            'step': step,
            'nl': nl_actual,
            'adj_cka_mean': float(np.mean(adj_cka)),
            'adj_cka_std': float(np.std(adj_cka)),
            'adj_cka': adj_cka,
        }
        print(f"    CKA={np.mean(adj_cka):.4f} +/- {np.std(adj_cka):.4f}")

        del model; torch.cuda.empty_cache()
    except Exception as e:
        print(f"    ERROR: {e}")
        e3a_results['checkpoints'][str(step)] = {'step': step, 'error': str(e)[:200]}

# Summary
steps_ok = [int(s) for s in e3a_results['checkpoints'] if 'adj_cka_mean' in e3a_results['checkpoints'][s]]
if len(steps_ok) >= 2:
    steps_ok.sort()
    cka_vals = [e3a_results['checkpoints'][str(s)]['adj_cka_mean'] for s in steps_ok]
    rho, p = stats.spearmanr(steps_ok, cka_vals)
    e3a_results['summary'] = {
        'n_checkpoints': len(steps_ok),
        'cka_first': cka_vals[0], 'cka_last': cka_vals[-1],
        'cka_change': cka_vals[-1] - cka_vals[0],
        'spearman_rho': float(rho), 'spearman_p': float(p),
    }

with open(f"{RESULT_DIR}/e3a_pythia_checkpoints.json", 'w') as f:
    json.dump(e3a_results, f, indent=2)
print(f"E3a saved: {len(e3a_results['checkpoints'])} checkpoints")
print("DONE.")
