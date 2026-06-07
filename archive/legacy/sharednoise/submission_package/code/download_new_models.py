"""Download 2025-2026 latest models for E2b evaluation.
Downloads: Llama-3.1-8B, Qwen3-8B, Gemma-3-12B, ModernBERT, DeepSeek-V2-Lite, Mixtral, Mamba.
Saves to /root/models/ or HF cache.
"""
import os, sys, time, torch
from transformers import AutoModelForCausalLM, AutoModel, AutoTokenizer

MODELS = [
    # Small encoders (cheap, download first)
    ("answerdotai/ModernBERT-base", "ModernBERT-base", True, "Encoder"),
    ("microsoft/deberta-v3-base", "DeBERTa-v3-base", True, "Encoder"),

    # Small decoders (already have most, filling gaps)
    ("EleutherAI/pythia-1.4b", "Pythia-1.4B", False, "Decoder-MHA"),
    ("openai-community/gpt2-large", "GPT-2-774M", False, "Decoder-MHA"),

    # Medium GQA (may already be cached)
    ("microsoft/Phi-4-mini-instruct", "Phi-4-mini", False, "Decoder-GQA"),
    ("HuggingFaceTB/SmolLM3-3B", "SmolLM3-3B", False, "Decoder-GQA"),

    # Large models (download with care, need disk space)
    ("Qwen/Qwen3-8B", "Qwen3-8B", False, "Decoder-GQA 8:1"),
    ("meta-llama/Llama-3.1-8B", "Llama-3.1-8B", False, "Decoder-GQA 8:1"),
    ("google/gemma-3-12b-it", "Gemma-3-12B", False, "Decoder-GQA"),

    # MoE
    ("deepseek-ai/DeepSeek-V2-Lite", "DeepSeek-V2-Lite", False, "MoE"),
    ("mistralai/Mixtral-8x7B-v0.1", "Mixtral-8x7B", False, "MoE"),

    # Non-transformer (optional)
    ("state-spaces/mamba-2.8b", "Mamba-2.8B", False, "SSM"),
]

os.makedirs("/root/models", exist_ok=True)

print("=" * 60)
print("DOWNLOADING 2025-2026 MODELS")
print(f"{len(MODELS)} models")
print("=" * 60)

results = []
for i, (model_id, name, is_enc, arch) in enumerate(MODELS):
    print(f"\n[{i + 1}/{len(MODELS)}] {name} ({arch})", flush=True)
    print(f"  Model ID: {model_id}", flush=True)

    try:
        t0 = time.time()
        # Download tokenizer first (smaller, validates access)
        print(f"  Tokenizer...", end="", flush=True)
        tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        print(f" OK ({time.time() - t0:.0f}s)", flush=True)

        # Download model (fp16 saves space)
        print(f"  Model (fp16)...", end="", flush=True)
        t1 = time.time()
        if is_enc:
            model = AutoModel.from_pretrained(model_id, torch_dtype=torch.float16,
                                              device_map="cpu", trust_remote_code=True)
        else:
            model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16,
                                                         device_map="cpu", trust_remote_code=True)
        dt = time.time() - t1
        params = sum(p.numel() for p in model.parameters())
        print(f" OK {params / 1e9:.1f}B params ({dt:.0f}s)", flush=True)

        # Quick smoke test
        print(f"  Smoke test...", end="", flush=True)
        test_text = "Hello world"
        batch = tok(test_text, return_tensors="pt")
        with torch.no_grad():
            _ = model(**batch)
        print(f" OK", flush=True)

        del model; torch.cuda.empty_cache()
        results.append({"name": name, "model_id": model_id, "params": params, "status": "OK"})

    except Exception as e:
        print(f"  FAIL: {e}", flush=True)
        results.append({"name": name, "model_id": model_id, "status": f"FAIL: {e}"})
        continue

print("\n" + "=" * 60)
print("DOWNLOAD RESULTS")
print("=" * 60)
for r in results:
    status = r.get("status", "?")
    params_str = f" ({r.get('params', 0) / 1e9:.1f}B)" if r.get("params", 0) > 0 else ""
    print(f"  {r['name']:<25s}: {status}{params_str}")

ok_count = sum(1 for r in results if r.get("status") == "OK")
print(f"\n{ok_count}/{len(MODELS)} downloaded successfully")
