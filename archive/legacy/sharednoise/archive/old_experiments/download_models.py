"""Download models via direct HTTP requests to HuggingFace."""
import os, sys, time, requests, json

os.environ["HF_HOME"] = "/root/autodl-tmp/hf_cache"
CACHE = "/root/autodl-tmp/hf_cache"

MODELS = {
    "microsoft/Phi-4-mini-instruct": [
        "config.json", "tokenizer.json", "tokenizer_config.json",
        "model.safetensors", "model.safetensors.index.json",
    ],
    "Qwen/Qwen3-1.7B": [
        "config.json", "tokenizer.json", "tokenizer_config.json",
        "model.safetensors", "model.safetensors.index.json",
    ],
}

BASE_URL = "https://huggingface.co/{}/resolve/main/{}"

def download_file(model_id, filename):
    url = BASE_URL.format(model_id, filename)
    dest_dir = os.path.join(CACHE, "models--" + model_id.replace("/", "--"), "snapshots", "main")
    os.makedirs(dest_dir, exist_ok=True)
    dest = os.path.join(dest_dir, filename)

    if os.path.exists(dest):
        print(f"  SKIP (exists): {filename}")
        return True

    for attempt in range(3):
        try:
            r = requests.get(url, timeout=120, stream=True)
            if r.status_code == 200:
                with open(dest, "wb") as f:
                    for chunk in r.iter_content(chunk_size=8192):
                        f.write(chunk)
                size_mb = os.path.getsize(dest) / 1e6
                print(f"  OK: {filename} ({size_mb:.1f}MB)")
                return True
            else:
                print(f"  HTTP {r.status_code}: {filename}")
        except Exception as e:
            print(f"  Attempt {attempt+1}: {type(e).__name__}: {e}")
        if attempt < 2:
            time.sleep(5)
    return False

def try_list_files(model_id):
    """Try to list all files via HF API."""
    url = f"https://huggingface.co/api/models/{model_id}"
    try:
        r = requests.get(url, timeout=30)
        if r.status_code == 200:
            info = r.json()
            siblings = info.get("siblings", [])
            return [s["rfilename"] for s in siblings]
    except Exception:
        pass
    return None

for model_id in MODELS:
    print(f"\n[{model_id}]")
    files = try_list_files(model_id)
    if files is None:
        print("  Cannot list files, using default list")
        files = MODELS[model_id]
    else:
        # Filter to essential files only (skip large safetensors if multiple)
        essential = [f for f in files if not f.endswith(".safetensors")] + \
                    [f for f in files if f.endswith(".safetensors")]
        files = essential[:10]  # Limit to 10 files max
        print(f"  Found {len(files)} files")

    ok = 0
    for f in files:
        if download_file(model_id, f):
            ok += 1
        else:
            print(f"  FAILED: {f}")
    print(f"  Done: {ok}/{len(files)}")

print("\nALL DONE")
