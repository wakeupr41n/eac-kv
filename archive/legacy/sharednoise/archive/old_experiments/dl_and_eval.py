"""Download Qwen3 + Mamba, run downstream eval on SmolLM3."""
import os, sys, json, time, torch, numpy as np
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

# ─── Download Qwen3-1.7B (2025 model, GQA, fits 4090) ───
print("="*50)
print("DOWNLOADING Qwen3-1.7B...")
print("="*50)
from huggingface_hub import snapshot_download
try:
    snapshot_download('Qwen/Qwen3-1.7B', max_workers=4)
    print("Qwen3-1.7B DONE")
except Exception as e:
    print(f"Qwen3 FAILED: {e}")
    # Try alternative
    try:
        snapshot_download('Qwen/Qwen2.5-1.5B', max_workers=4)
        print("Qwen2.5-1.5B DONE (fallback)")
    except Exception as e2:
        print(f"Fallback also failed: {e2}")

# ─── Download Mamba-370M (cross-architecture) ───
print("\n" + "="*50)
print("DOWNLOADING Mamba-370M...")
print("="*50)
try:
    snapshot_download('state-spaces/mamba-370m', max_workers=4)
    print("Mamba-370M DONE")
except Exception as e:
    print(f"Mamba FAILED: {e}")

print("\nAll downloads complete.")
