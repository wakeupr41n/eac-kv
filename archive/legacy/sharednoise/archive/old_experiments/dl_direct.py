"""Direct download from hf-mirror.com using requests."""
import os, requests, time, sys

CACHE = "/root/autodl-tmp/hf_cache"
MIRROR = "https://hf-mirror.com"

MODELS = [
    ("microsoft/Phi-4-mini-instruct", "Phi-4-mini"),
    ("Qwen/Qwen3-1.7B", "Qwen3-1.7B"),
    ("google/gemma-3-4b-it", "Gemma-3-4B"),
    ("HuggingFaceTB/SmolLM3-3B", "SmolLM3-3B"),
    ("google/gemma-4-e4b-it", "Gemma-4-E4B"),
]

def download_model(model_id, name):
    """Download all files for a model from hf-mirror."""
    api_url = "{}/api/models/{}".format(MIRROR, model_id)
    print("[{}] Fetching file list...".format(name), flush=True)
    try:
        r = requests.get(api_url, timeout=30)
        if r.status_code != 200:
            print("  API FAIL: {}".format(r.status_code)); return False
        siblings = r.json().get("siblings", [])
        files = [s["rfilename"] for s in siblings if not s["rfilename"].startswith(".")]
        print("  {} files".format(len(files)), flush=True)
    except Exception as e:
        print("  List FAIL: {}".format(e)); return False

    safe_id = model_id.replace("/", "--")
    snap_dir = os.path.join(CACHE, "models--{}".format(safe_id), "snapshots", "main")
    os.makedirs(snap_dir, exist_ok=True)

    ok = 0
    for fname in files:
        url = "{}/{}/resolve/main/{}".format(MIRROR, model_id, fname)
        dest = os.path.join(snap_dir, fname)
        if os.path.exists(dest):
            ok += 1; continue
        for attempt in range(3):
            try:
                resp = requests.get(url, timeout=180, stream=True)
                if resp.status_code == 200:
                    total = int(resp.headers.get("content-length", 0))
                    downloaded = 0
                    with open(dest, "wb") as fout:
                        for chunk in resp.iter_content(8192):
                            fout.write(chunk)
                            downloaded += len(chunk)
                    size_mb = os.path.getsize(dest) / 1e6
                    print("  OK: {} ({:.1f}MB)".format(fname, size_mb), flush=True)
                    ok += 1; break
                else:
                    if attempt == 2:
                        print("  HTTP {}: {}".format(resp.status_code, fname))
            except Exception as e:
                if attempt == 2:
                    print("  FAIL {}: {}".format(fname, e), flush=True)
                else:
                    time.sleep(5)
    print("[{}] {}/{} files done\n".format(name, ok, len(files)), flush=True)
    return ok == len(files)

for mid, name in MODELS:
    download_model(mid, name)
    print("---", flush=True)

print("ALL DONE")
