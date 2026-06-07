#!/usr/bin/env python3
"""
Multi-Agent LLM Representational Collapse (2026-Aligned)
=========================================================
Uses Qwen3-1.7B with 3 role-prompted agents on GSM8K.
Measures cosine similarity + effective rank (Patel Apr 2026).
Compares majority vote vs diversity-weighted consensus (DALC).
"""
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
import numpy as np, json, os, time, re, random
from collections import Counter

MODEL_NAME = "Qwen/Qwen3-1.7B"
N_QUESTIONS = 100
MAX_NEW = 256

ROLES = [
    "You are a careful mathematician. Solve step by step, verify each step.",
    "You are a creative problem solver. Think outside the box, consider multiple approaches.",
    "You are a rigorous logician. Use formal reasoning and check for edge cases.",
]

def load_gsm8k(n=100):
    ds = load_dataset("gsm8k", "main", split="test", trust_remote_code=True)
    return [{"q": item["question"], "a": item["answer"]} for _, item in zip(range(n), ds)]

print(f"Loading {MODEL_NAME}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, torch_dtype=torch.float16, device_map="auto")
model.eval()
print(f"Loaded {sum(p.numel() for p in model.parameters())/1e9:.1f}B params")

@torch.no_grad()
def generate(model, tokenizer, question, role):
    prompt = f"{role}\n\nQuestion: {question}\nLet's solve this step by step.\n"
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(model.device)
    outputs = model.generate(
        **inputs, max_new_tokens=MAX_NEW, do_sample=True,
        temperature=0.7, top_p=0.9, pad_token_id=tokenizer.eos_token_id,
        output_hidden_states=True, return_dict_in_generate=True)
    text = tokenizer.decode(outputs.sequences[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    # hidden_states: tuple of tuples - [-1] = last step, [-1] = last layer
    emb = outputs.hidden_states[-1][-1].squeeze().cpu()  # [dim]
    return text, emb

def extract_num(text):
    nums = re.findall(r"-?\d+", text.replace(",", ""))
    return int(nums[-1]) if nums else None

def check(pred, gt):
    if pred is None: return False
    gt_nums = re.findall(r"-?\d+", gt.replace(",", ""))
    return int(gt_nums[-1]) == pred if gt_nums else False

# Load GSM8K from mirror
try:
    questions = load_gsm8k(N_QUESTIONS)
    print(f"Loaded {len(questions)} GSM8K questions")
except Exception as e:
    print(f"GSM8K failed ({e}), using synthetic math")
    questions = []
    for _ in range(N_QUESTIONS):
        a, b, c = random.randint(2,50), random.randint(2,30), random.randint(2,20)
        op1, op2 = random.choice(["+","-","*"]), random.choice(["+","-","*"])
        expr = f"{a} {op1} {b} {op2} {c}"
        questions.append({"q": f"Calculate: {expr}", "a": str(eval(expr))})
    print(f"Generated {len(questions)} synthetic problems")

t0 = time.time()
correct = [0, 0, 0]; correct_maj = 0; correct_div = 0
all_sims = []; all_ranks = []; results = []

for idx, q in enumerate(questions):
    answers = []; embs = {}
    for i, role in enumerate(ROLES):
        text, emb = generate(model, tokenizer, q["q"], role)
        ans = extract_num(text)
        answers.append(ans); embs[f"a{i}"] = emb
        if check(ans, q["a"]): correct[i] += 1

    # Pairwise cosine similarity
    sims = []
    for i in range(3):
        for j in range(i+1, 3):
            sims.append(F.cosine_similarity(embs[f"a{i}"], embs[f"a{j}"], dim=0).item())
    mean_sim = float(np.mean(sims))
    all_sims.append(mean_sim)

    # Effective rank (entropy of normalized SVs)
    emb_mat = torch.stack(list(embs.values())).float()
    emb_mat -= emb_mat.mean(0, keepdim=True)
    try:
        S = torch.svd(emb_mat)[1]; S = S / (S.sum() + 1e-8)
        eff_rank = float(torch.exp(-torch.sum(S * torch.log(S + 1e-8))))
    except Exception:
        eff_rank = 1.0
    all_ranks.append(eff_rank)

    # Majority vote
    valid = [a for a in answers if a is not None]
    if valid:
        maj = Counter(valid).most_common(1)[0][0]
        if check(maj, q["a"]): correct_maj += 1

    # Diversity-weighted vote (DALC)
    weights = [max(0.01, 1.0 - np.mean([sims[j] for j in range(3) if j != i])) for i in range(3)]
    ws = sum(weights); weights = [w/ws for w in weights]
    vote = {}
    for ans, w in zip(answers, weights):
        if ans is not None: vote[ans] = vote.get(ans, 0) + w
    if vote:
        div_ans = max(vote, key=vote.get)
        if check(div_ans, q["a"]): correct_div += 1

    if (idx+1) % 20 == 0:
        n = idx+1
        print(f"  [{n}/{N_QUESTIONS}] cos={mean_sim:.3f} rank={eff_rank:.2f} "
              f"maj={correct_maj/n:.3f} div={correct_div/n:.3f} ({time.time()-t0:.0f}s)")

elapsed = time.time() - t0; n = N_QUESTIONS
summary = {
    "model": MODEL_NAME, "n_agents": 3, "n_questions": n,
    "individual_acc": [c/n for c in correct],
    "majority_acc": correct_maj/n, "diversity_acc": correct_div/n,
    "mean_cosine_sim": float(np.mean(all_sims)),
    "std_cosine_sim": float(np.std(all_sims)),
    "mean_effective_rank": float(np.mean(all_ranks)),
    "std_effective_rank": float(np.std(all_ranks)),
    "collapse_severity": float(np.mean(all_sims) * (1 - np.mean(all_ranks)/3)),
    "elapsed": elapsed,
}

os.makedirs("/root/rivermind-data/results/multiparticle", exist_ok=True)
with open("/root/rivermind-data/results/multiparticle/multiagent_results.json", "w") as f:
    json.dump(summary, f, indent=2)

print(f"\n{'='*60}")
print(f"MULTI-AGENT LLM RESULTS (2026 Patel-aligned)")
print(f"{'='*60}")
print(f"Model: {MODEL_NAME} | Agents: 3 | Questions: {n}")
print(f"Individual:  {[f'{a:.3f}' for a in summary['individual_acc']]}")
print(f"Majority:    {summary['majority_acc']:.4f}")
print(f"Diversity:   {summary['diversity_acc']:.4f}")
print(f"Cosine sim:  {summary['mean_cosine_sim']:.4f} +- {summary['std_cosine_sim']:.4f}")
print(f"Eff. rank:   {summary['mean_effective_rank']:.2f} / 3")
print(f"Collapse:    {summary['collapse_severity']:.4f}")
print(f"Elapsed:     {elapsed:.0f}s ({elapsed/60:.1f}min)")
