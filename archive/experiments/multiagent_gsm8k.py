#!/usr/bin/env python3
"""GSM8K Multi-Agent LLM Collapse Diagnosis - 2026 Patel-aligned"""
import os
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
import numpy as np, json, os, time, re, random
from collections import Counter
import pyarrow.parquet as pq

MODEL = "Qwen/Qwen3-1.7B"
N = 50

ROLES = [
    "You are a careful mathematician. Solve step by step, verify each step.",
    "You are a creative problem solver. Think outside the box, consider multiple approaches.",
    "You are a rigorous logician. Use formal reasoning and check for edge cases.",
]

# Load GSM8K parquet
table = pq.read_table(os.environ.get("DATA_DIR", "") + "/gsm8k_test.parquet")
questions = []
for i in range(min(N, len(table))):
    row = table.slice(i, 1).to_pydict()
    questions.append({"q": row["question"][0], "a": row["answer"][0]})
print(f"Loaded {len(questions)} GSM8K questions")

print(f"Loading {MODEL}...")
t = AutoTokenizer.from_pretrained(MODEL)
m = AutoModelForCausalLM.from_pretrained(
    MODEL, torch_dtype=torch.float16, device_map="auto")
m.eval()
print(f"Loaded {sum(p.numel() for p in m.parameters())/1e9:.1f}B params")

@torch.no_grad()
def gen_cot(model, tokenizer, question, role):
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

def check_ans(pred, gt):
    if pred is None: return False
    gt_nums = re.findall(r"-?\d+", gt.replace(",", ""))
    return int(gt_nums[-1]) == pred if gt_nums else False

t0 = time.time()
ci = [0, 0, 0]
cm = 0
cd = 0
all_sims = []
all_ranks = []

for idx, q in enumerate(questions):
    answers = []
    embs = {}
    for i, role in enumerate(ROLES):
        text, emb = gen_cot(m, t, q["q"], role)
        ans = extract_num(text)
        answers.append(ans)
        embs[f"a{i}"] = emb
        if check_ans(ans, q["a"]):
            ci[i] += 1

    sims = [F.cosine_similarity(embs[f"a{i}"], embs[f"a{j}"], dim=0).item()
            for i in range(3) for j in range(i+1, 3)]
    ms = float(np.mean(sims))
    all_sims.append(ms)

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
    if valid:
        maj = Counter(valid).most_common(1)[0][0]
        if check_ans(maj, q["a"]):
            cm += 1

    weights = [max(0.01, 1.0 - np.mean([sims[j] for j in range(3) if j != i])) for i in range(3)]
    ws = sum(weights)
    weights = [w / ws for w in weights]
    vote = {}
    for ans, w in zip(answers, weights):
        if ans is not None:
            vote[ans] = vote.get(ans, 0) + w
    if vote:
        da = max(vote, key=vote.get)
        if check_ans(da, q["a"]):
            cd += 1

    if (idx + 1) % 10 == 0:
        n = idx + 1
        elapsed = time.time() - t0
        print(f"  [{n}/{N}] cos={ms:.3f} rank={er:.2f} maj={cm/n:.3f} div={cd/n:.3f} ({elapsed:.0f}s)")

el = time.time() - t0
n = N
s = {
    "model": MODEL, "dataset": "GSM8K", "n_agents": 3, "n_questions": n,
    "individual_acc": [c / n for c in ci],
    "majority_acc": cm / n, "diversity_acc": cd / n,
    "mean_cosine_sim": float(np.mean(all_sims)),
    "std_cosine_sim": float(np.std(all_sims)),
    "mean_effective_rank": float(np.mean(all_ranks)),
    "std_effective_rank": float(np.std(all_ranks)),
    "collapse_severity": float(np.mean(all_sims) * (1 - np.mean(all_ranks) / 3)),
    "elapsed": el,
}

os.makedirs(os.environ.get("DATA_DIR", "") + "/results/multiparticle", exist_ok=True)
with open(os.environ.get("DATA_DIR", "") + "/results/multiparticle/multiagent_gsm8k.json", "w") as f:
    json.dump(s, f, indent=2)

print(f"\n=== GSM8K MULTI-AGENT RESULTS (2026 Patel-aligned) ===")
print(f"Model: {MODEL} | Dataset: GSM8K | Agents: 3 | Questions: {n}")
print(f"Individual acc:  {[f'{a:.3f}' for a in s['individual_acc']]}")
print(f"Majority vote:   {s['majority_acc']:.4f}")
print(f"Diversity-w:     {s['diversity_acc']:.4f}")
print(f"Cosine sim:      {s['mean_cosine_sim']:.4f} +- {s['std_cosine_sim']:.4f}")
print(f"Effective rank:  {s['mean_effective_rank']:.2f} / 3")
print(f"Elapsed:         {el:.0f}s ({el/60:.1f}min)")

if __name__ == "__main__":
    main()
