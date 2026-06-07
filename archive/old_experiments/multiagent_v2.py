#!/usr/bin/env python3
"""Multi-Agent LLM Collapse Diagnosis - 2026 Aligned"""
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
import numpy as np, json, os, time, re, random
from collections import Counter

MODEL_NAME = "Qwen/Qwen3-1.7B"
N_QUESTIONS = 50

ROLES = [
    "You are a careful mathematician. Solve step by step.",
    "You are a creative problem solver. Consider multiple approaches.",
    "You are a rigorous logician. Use formal reasoning.",
]

def gen_problems(n=50):
    problems = []
    for _ in range(n):
        a = random.randint(2, 50)
        b = random.randint(2, 30)
        c = random.randint(2, 20)
        op1 = random.choice(["+", "-", "*"])
        op2 = random.choice(["+", "-", "*"])
        expr = f"{a} {op1} {b} {op2} {c}"
        answer = eval(expr)
        problems.append({"q": f"Calculate: {expr}", "a": str(answer)})
    return problems

print(f"Loading {MODEL_NAME}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, local_files_only=True, torch_dtype=torch.float16, device_map="auto")
model.eval()
n_params = sum(p.numel() for p in model.parameters()) / 1e9
print(f"Model loaded. {n_params:.1f}B params")

@torch.no_grad()
def gen_cot(model, tokenizer, question, role):
    prompt = f"{role}\n\nQ: {question}\nA: Let me solve this step by step.\n"
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256).to(model.device)
    outputs = model.generate(
        **inputs, max_new_tokens=200, do_sample=True,
        temperature=0.7, top_p=0.9, pad_token_id=tokenizer.eos_token_id,
        output_hidden_states=True, return_dict_in_generate=True)
    text = tokenizer.decode(outputs.sequences[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    # hidden_states: tuple of tensors, each [gen_steps, batch, 1, dim]
    # Take last generation step, squeeze to [dim]
    last_hidden = outputs.hidden_states[-1]  # [1, 1, dim]
    emb = last_hidden.squeeze().cpu()  # [dim]
    return text, emb

def extract_num(text):
    nums = re.findall(r"-?\d+", text)
    return int(nums[-1]) if nums else None

problems = gen_problems(N_QUESTIONS)
print(f"Generated {len(problems)} math problems")
t0 = time.time()

correct_ind = [0, 0, 0]
correct_maj = 0
correct_div = 0
all_sims = []
all_ranks = []

for idx, p in enumerate(problems):
    answers = []
    embs = {}
    for i, role in enumerate(ROLES):
        text, emb = gen_cot(model, tokenizer, p["q"], role)
        ans = extract_num(text)
        answers.append(ans)
        embs[f"a{i}"] = emb
        if ans is not None and str(ans) == p["a"]:
            correct_ind[i] += 1

    # Cosine similarity between agent embeddings (both are 1D: [d])
    sims = []
    for i in range(3):
        for j in range(i + 1, 3):
            s = F.cosine_similarity(embs[f"a{i}"], embs[f"a{j}"], dim=0).item()
            sims.append(s)
    mean_sim = float(np.mean(sims))
    all_sims.append(mean_sim)

    # Effective rank via entropy of normalized singular values
    emb_mat = torch.stack(list(embs.values())).float()
    emb_mat = emb_mat - emb_mat.mean(0, keepdim=True)
    try:
        S = torch.svd(emb_mat)[1]
        S = S / (S.sum() + 1e-8)
        eff_rank = float(torch.exp(-torch.sum(S * torch.log(S + 1e-8))))
    except Exception:
        eff_rank = 1.0
    all_ranks.append(eff_rank)

    # Majority vote
    valid = [a for a in answers if a is not None]
    if valid:
        maj = Counter(valid).most_common(1)[0][0]
        if str(maj) == p["a"]:
            correct_maj += 1

    # Diversity-weighted vote (DALC-style)
    weights = []
    for i in range(3):
        other_sims = [sims[j] for j in range(3) if j != i]
        diversity = 1.0 - np.mean(other_sims) if other_sims else 0.0
        weights.append(max(0.01, diversity))
    w_sum = sum(weights)
    weights = [w / w_sum for w in weights]

    vote = {}
    for ans, w in zip(answers, weights):
        if ans is not None:
            vote[ans] = vote.get(ans, 0) + w
    if vote:
        div_ans = max(vote, key=vote.get)
        if str(div_ans) == p["a"]:
            correct_div += 1

    if (idx + 1) % 10 == 0:
        n_done = idx + 1
        print(f"  [{n_done}/{N_QUESTIONS}] cos={mean_sim:.4f} rank={eff_rank:.2f} "
              f"maj={correct_maj/n_done:.3f} div={correct_div/n_done:.3f}")

elapsed = time.time() - t0
n = N_QUESTIONS

summary = {
    "model": MODEL_NAME,
    "n_agents": 3,
    "n_questions": n,
    "individual_acc": [c / n for c in correct_ind],
    "majority_acc": correct_maj / n,
    "diversity_acc": correct_div / n,
    "mean_cosine_sim": float(np.mean(all_sims)),
    "std_cosine_sim": float(np.std(all_sims)),
    "mean_effective_rank": float(np.mean(all_ranks)),
    "std_effective_rank": float(np.std(all_ranks)),
    "collapse_severity": float(np.mean(all_sims) * (1.0 - np.mean(all_ranks) / 3)),
    "elapsed": elapsed,
}

os.makedirs("/root/rivermind-data/results/multiparticle", exist_ok=True)
with open("/root/rivermind-data/results/multiparticle/multiagent_results.json", "w") as f:
    json.dump(summary, f, indent=2)

print(f"\n{'='*60}")
print(f"MULTI-AGENT LLM RESULTS (2026-Aligned)")
print(f"{'='*60}")
print(f"Model: {MODEL_NAME}")
print(f"Individual accuracies: {[f'{a:.3f}' for a in summary['individual_acc']]}")
print(f"Majority vote accuracy:  {summary['majority_acc']:.4f}")
print(f"Diversity-weighted acc:  {summary['diversity_acc']:.4f}")
print(f"Mean cosine similarity:  {summary['mean_cosine_sim']:.4f} +- {summary['std_cosine_sim']:.4f}")
print(f"Mean effective rank:     {summary['mean_effective_rank']:.2f} / 3")
print(f"Collapse severity:       {summary['collapse_severity']:.4f}")
print(f"Elapsed: {elapsed:.0f}s ({elapsed/60:.1f}min)")
