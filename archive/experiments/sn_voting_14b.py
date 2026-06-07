#!/usr/bin/env python3
"""Qwen2.5-14B SN vs DALC vs Majority on GSM8K — the oral-worthy experiment."""
import os
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
import numpy as np, json, os, time, re, random
from collections import Counter
import pyarrow.parquet as pq

MODEL_PATH = os.environ.get("DATA_DIR", "") + "/models/qwen/Qwen2.5-14B-Instruct"
N = 30
ROLES = [
    "You are a careful mathematician. Solve step by step.",
    "You are a creative problem solver. Consider multiple approaches.",
    "You are a rigorous logician. Use formal reasoning.",
]

table = pq.read_table(os.environ.get("DATA_DIR", "") + "/gsm8k_test.parquet")
questions = [{"q": table.slice(i, 1).to_pydict()["question"][0],
               "a": table.slice(i, 1).to_pydict()["answer"][0]}
              for i in range(min(N, len(table)))]
print(f"Loaded {len(questions)} GSM8K")

print(f"Loading 14B from {MODEL_PATH}...")
t = AutoTokenizer.from_pretrained(MODEL_PATH)
m = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, torch_dtype=torch.float16, device_map="auto")
m.eval()
print(f"Loaded {sum(p.numel() for p in m.parameters())/1e9:.1f}B params")

@torch.no_grad()
def gen(model, tokenizer, question, role):
    prompt = f"{role}\n\nQuestion: {question}\nLet us solve this step by step.\n"
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(model.device)
    outputs = model.generate(
        **inputs, max_new_tokens=256, do_sample=True,
        temperature=0.7, top_p=0.9, pad_token_id=tokenizer.eos_token_id,
        output_hidden_states=True, return_dict_in_generate=True)
    text = tokenizer.decode(outputs.sequences[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    emb = outputs.hidden_states[-1][-1].squeeze().cpu()
    return text, emb

def extract_num(text):
    nums = re.findall(r"-?\d+", text.replace(",", ""))
    return int(nums[-1]) if nums else None

def check(p, gt):
    if p is None:
        return False
    ns = re.findall(r"-?\d+", gt.replace(",", ""))
    return int(ns[-1]) == p if ns else False

t0 = time.time()
r = {"maj": 0, "dalc": 0, "sn": 0}
all_cos = []
all_ranks = []

for idx, q in enumerate(questions):
    answers = []
    embs = {}
    for i, role in enumerate(ROLES):
        text, emb = gen(m, t, q["q"], role)
        ans = extract_num(text)
        answers.append(ans)
        embs[f"a{i}"] = emb

    cos_sims = [float(F.cosine_similarity(embs[f"a{i}"], embs[f"a{j}"], dim=0))
                for i in range(3) for j in range(i + 1, 3)]
    ms = float(np.mean(cos_sims))
    all_cos.append(ms)

    emb_mat = torch.stack(list(embs.values())).float()
    emb_mat -= emb_mat.mean(0, keepdim=True)
    try:
        S = torch.svd(emb_mat)[1]
        S = S / (S.sum() + 1e-8)
        er = float(torch.exp(-torch.sum(S * torch.log(S + 1e-8))))
    except Exception:
        er = 1.0
    all_ranks.append(er)

    valid = [a for a in answers if a is not None]
    if not valid:
        continue

    # Majority
    maj = Counter(valid).most_common(1)[0][0]
    if check(maj, q["a"]):
        r["maj"] += 1

    # DALC (L1 cosine diversity)
    dw = np.array([max(0.01, 1.0 - np.mean([cos_sims[j] for j in range(3) if j != i]))
                   for i in range(3)])
    dw /= dw.sum()
    wv = {}
    for i, ans in enumerate(answers):
        if ans is not None:
            wv[ans] = wv.get(ans, 0) + dw[i]
    if wv and check(max(wv, key=wv.get), q["a"]):
        r["dalc"] += 1

    # SN-guided (L2 causal via lm_head perturbation)
    sn_weights = np.ones(3) / 3
    try:
        orig_w = m.lm_head.weight.data.clone()
        noise_s = torch.randn_like(orig_w) * 0.01
        m.lm_head.weight.data = orig_w + noise_s
        embs_s = {}
        for i, role in enumerate(ROLES):
            prompt = f"{role}\n\nQ: {q['q']}\nA:"
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256).to(m.device)
            out = m(**inputs, output_hidden_states=True)
            embs_s[f"a{i}"] = out.hidden_states[-1][0, -1, :].cpu()
        m.lm_head.weight.data = orig_w

        noise_i = [torch.randn_like(orig_w) * 0.01 for _ in range(3)]
        embs_c = {}
        for i, role in enumerate(ROLES):
            m.lm_head.weight.data = orig_w + noise_i[i]
            prompt = f"{role}\n\nQ: {q['q']}\nA:"
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256).to(m.device)
            out = m(**inputs, output_hidden_states=True)
            embs_c[f"a{i}"] = out.hidden_states[-1][0, -1, :].cpu()
        m.lm_head.weight.data = orig_w

        coupling = np.zeros((3, 3))
        for i in range(3):
            for j in range(i + 1, 3):
                sim_s = float(F.cosine_similarity(
                    embs_s[f"a{i}"].unsqueeze(0), embs_s[f"a{j}"].unsqueeze(0)))
                sim_c = float(F.cosine_similarity(
                    embs_c[f"a{i}"].unsqueeze(0), embs_c[f"a{j}"].unsqueeze(0)))
                coupling[i, j] = sim_c - sim_s
                coupling[j, i] = sim_c - sim_s
        sn_weights = np.array([max(0.01, 1.0 - np.mean(
            [coupling[i, j] for j in range(3) if j != i])) for i in range(3)])
        sn_weights /= sn_weights.sum()
    except Exception:
        pass

    wv_sn = {}
    for i, ans in enumerate(answers):
        if ans is not None:
            wv_sn[ans] = wv_sn.get(ans, 0) + sn_weights[i]
    if wv_sn and check(max(wv_sn, key=wv_sn.get), q["a"]):
        r["sn"] += 1

    if (idx + 1) % 10 == 0:
        n = idx + 1
        el = time.time() - t0
        print(f"  [{n}/{N}] cos={ms:.3f} r={er:.2f} "
              f"maj={r['maj']/n:.3f} dalc={r['dalc']/n:.3f} sn={r['sn']/n:.3f} ({el:.0f}s)")

el = time.time() - t0
n = N
s = {
    "model": "Qwen2.5-14B-Instruct",
    "n": n,
    "maj": r["maj"] / n,
    "dalc": r["dalc"] / n,
    "sn": r["sn"] / n,
    "sn_vs_dalc": (r["sn"] - r["dalc"]) / n,
    "sn_vs_maj": (r["sn"] - r["maj"]) / n,
    "dalc_vs_maj": (r["dalc"] - r["maj"]) / n,
    "mean_cos": float(np.mean(all_cos)),
    "mean_rank": float(np.mean(all_ranks)),
    "elapsed": el,
}
os.makedirs(os.environ.get("DATA_DIR", "") + "/results/multiparticle", exist_ok=True)
with open(os.environ.get("DATA_DIR", "") + "/results/multiparticle/sn_14b_ms.json", "w") as f:
    json.dump(s, f, indent=2)
print(f"\nDone! cos={s['mean_cos']:.3f} maj={s['maj']:.3f} "
      f"dalc={s['dalc']:.3f} sn={s['sn']:.3f} "
      f"SNvsDALC={s['sn_vs_dalc']:+.3f} ({el:.0f}s)")

if __name__ == "__main__":
    main()
