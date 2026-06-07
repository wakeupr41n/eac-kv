"""Download models needed for E2b and E3a via HF mirror."""
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_CACHE"] = "/root/rivermind-data/cache"

from transformers import AutoModelForCausalLM, AutoModel, AutoTokenizer
import torch

models = [
    ("bert-base-uncased", "google-bert/bert-base-uncased", False),
    ("roberta-base", "FacebookAI/roberta-base", False),
    ("albert-base-v2", "albert/albert-base-v2", False),
    ("pythia-160m", "EleutherAI/pythia-160m", True),
]

for name, model_id, is_causal in models:
    print(f"Downloading {name}...")
    try:
        tok = AutoTokenizer.from_pretrained(model_id)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        print(f"  Tokenizer OK")

        if is_causal:
            m = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16)
        else:
            m = AutoModel.from_pretrained(model_id, torch_dtype=torch.float16)
        n_params = sum(p.numel() for p in m.parameters()) / 1e6
        print(f"  Model OK ({n_params:.0f}M params)")
        del m
        torch.cuda.empty_cache()
    except Exception as e:
        print(f"  FAILED: {e}")

print("Done.")
